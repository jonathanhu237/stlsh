// Builds an index of a data set and times its queries.
//
//   stlsh <data set> --tables <folder> [--alpha 0.01,0.001] [--k 50] [--seed 1] [--directions 4096] [--pairs 4096:384,2048:192]
//         [--law count|hoeff|kl|ord] [--randomized 1] [--sign-test 1] [--int8 1] [--by-bound 0] [--queries 0] [--passes 3] [--threads 1]
//         [--batch 0] [--out answers.jsonl]
//
// Every query runs on one thread. With --threads T, T threads take the queries one by one. With --batch B, the T threads
// answer B queries at a time with one scan of the signs, and the time of a query is the time of its batch divided by its size. The output has one
// line per query, pass and level. --law, --randomized, --sign-test, --int8 and --by-bound are for the ablation study.
#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>

#include "dataset.h"
#include "stlsh/stlsh.h"

namespace {

using Clock = std::chrono::steady_clock;
double Seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

std::vector<std::string> Split(const std::string& text, char at) {
  std::vector<std::string> parts;
  std::istringstream in(text);
  for (std::string part; std::getline(in, part, at);)
    if (!part.empty()) parts.push_back(part);
  return parts;
}

int Run(int argc, char** argv) {
  std::map<std::string, std::string> o{{"tables", ""}, {"alpha", "0.01"}, {"k", "50"}, {"seed", "1"}, {"directions", "4096"}, {"pairs", ""},
                                       {"law", "count"}, {"randomized", "1"}, {"sign-test", "1"}, {"int8", "1"}, {"by-bound", "0"},
                                       {"queries", "0"}, {"passes", "3"}, {"threads", "1"}, {"batch", "0"}, {"out", ""}};
  if (argc < 2 || argc % 2) throw std::runtime_error("usage: stlsh <data set> --tables <folder> [--option value ...], see the top of tools/stlsh.cc");
  for (int i = 2; i < argc; i += 2) {
    const std::string name = argv[i];
    if (name.rfind("--", 0) || !o.count(name.substr(2))) throw std::runtime_error("unknown option " + name);
    o[name.substr(2)] = argv[i + 1];
  }
  const std::vector<int> levels = Levels(o["alpha"]);
  Dataset data = ReadDataset(argv[1]);
  const int asked = std::stoi(o["queries"]), nq = asked > 0 ? std::min(asked, data.queries) : data.queries;
  const int passes = std::stoi(o["passes"]), threads = std::stoi(o["threads"]), batch = std::stoi(o["batch"]);
  if (asked < 0 || passes < 0 || threads < 1 || batch < 0) throw std::runtime_error("--queries, --passes and --batch must be at least 0 and --threads at least 1");

  auto start = Clock::now();
  stlsh::IndexOptions build;
  build.directions = std::stoi(o["directions"]);
  build.seed = std::stoull(o["seed"]);
  const stlsh::Index index(std::move(data.base), data.n, data.d, build);
  std::fprintf(stderr, "built in %.1f s, %.0f MB besides the vectors\n", Seconds(start), index.bytes() / 1e6);

  stlsh::SearchOptions search;
  search.k = std::stoi(o["k"]);
  search.tables = o["tables"];
  search.law = o["law"];
  search.randomized = o["randomized"] != "0";
  search.sign_test = o["sign-test"] != "0";
  search.int8_bound = o["int8"] != "0";
  search.by_bound = o["by-bound"] == "1";
  for (const std::string& pair : Split(o["pairs"], ',')) {
    const auto mt = Split(pair, ':');
    if (mt.size() != 2) throw std::runtime_error("a pair is m:t");
    search.pairs.push_back({std::stoi(mt[0]), std::stoi(mt[1])});
  }
  FILE* out = o["out"].empty() ? nullptr : std::fopen(o["out"].c_str(), "w");
  if (!o["out"].empty() && !out) throw std::runtime_error("cannot write " + o["out"]);

  for (const int level : levels) {
    search.alpha_ppm = level;
    std::vector<stlsh::Searcher> searcher;
    std::unique_ptr<stlsh::BatchSearcher> shared;
    if (batch > 0) shared = std::make_unique<stlsh::BatchSearcher>(index, search, threads);
    else for (int i = 0; i < threads; ++i) searcher.emplace_back(index, search);
    std::vector<std::vector<stlsh::Neighbor>> answer(nq);
    std::vector<stlsh::Statistics> statistics(nq);
    std::vector<double> ms(nq);
    double sum = 0, wall = 0;
    for (int pass = -1; pass < passes; ++pass) {  // pass -1 warms up
      start = Clock::now();
      for (int from = 0; shared && from < nq; from += batch) {
        const int count = std::min(batch, nq - from);
        std::vector<stlsh::Statistics> counts;
        const auto t0 = Clock::now();
        auto found = shared->Search(&data.query[size_t(from) * data.d], count, &counts);
        const double each = 1e3 * Seconds(t0) / count;
        for (int i = 0; i < count; ++i) answer[from + i] = std::move(found[i]), statistics[from + i] = counts[i], ms[from + i] = each;
      }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if (!shared)
      for (int q = 0; q < (shared ? 0 : nq); ++q) {
        const auto t0 = Clock::now();
        answer[q] = searcher[omp_get_thread_num()].Search(&data.query[size_t(q) * data.d], &statistics[q]);
        ms[q] = 1e3 * Seconds(t0);
      }
      if (pass < 0) continue;
      wall += Seconds(start);
      for (int q = 0; q < nq; ++q) {
        sum += ms[q];
        if (!out) continue;
        std::fprintf(out,
                     "{\"alpha\": 0.%06d, \"pass\": %d, \"query\": %d, \"ms\": %.6f, \"m\": %d, \"t\": %d, \"passed\": %ld, \"distances\": %ld, \"ids\": [",
                     level, pass, q, ms[q], statistics[q].m, statistics[q].t, statistics[q].passed, statistics[q].distances);
        for (size_t i = 0; i < answer[q].size(); ++i) std::fprintf(out, "%s%u", i ? ", " : "", answer[q][i].id);
        std::fprintf(out, "]}\n");
      }
    }
    if (passes > 0)
      std::printf("alpha 0.%06d: %.3f ms per query, %.0f queries per second with %d thread(s)\n", level, sum / passes / nq, double(passes) * nq / wall, threads);
  }
  if (out && std::fclose(out)) throw std::runtime_error("cannot write " + o["out"]);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "stlsh: " << e.what() << "\n";
    return 1;
  }
}
