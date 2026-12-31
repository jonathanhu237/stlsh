// Checks the bound behind the guarantee on a data set: how often the test's lower bound of a true neighbor exceeds its distance.
//
//   calibrate <data set> --tables <folder> [--alpha 0.05,0.01,0.005,0.001] [--k 50] [--ranks 100] [--queries 100] [--seeds 1-200]
//
// Every seed draws new directions and new random numbers. The bound of each of the first <ranks> true neighbors exceeds its distance with probability
// at most alpha, and a search for k neighbors misses one of the first k only in this case. The program prints for every level
//   the share of (query, neighbor, seed) with this event over alpha, and its standard error over the seeds,
//   the number of queries whose own share over alpha is more than two standard errors above 1,
//   the misses of the searches, and the misses without this event, which must be 0.
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <memory>

#include "dataset.h"
#include "query_state.h"

namespace {

// The true neighbors of a query, nearest first and equal distances by row, from the ids in ground_truth.bin.
std::vector<stlsh::Neighbor> Truth(const Dataset& data, const std::vector<uint32_t>& pairs, int per_query, int q, int ranks) {
  std::vector<double> query(&data.query[size_t(q) * data.d], &data.query[size_t(q) * data.d] + data.d);
  std::vector<stlsh::Neighbor> all;
  for (int i = 0; i < per_query; ++i) {
    const uint32_t id = pairs[(size_t(q) * per_query + i) * 2 + 1];
    if (id >= uint32_t(data.n)) throw std::runtime_error("ground_truth.bin names a row outside the data");
    all.push_back({stlsh::Distance2(&data.base[size_t(id) * data.d], query.data(), data.d, stlsh::kInfinity), id});
  }
  std::sort(all.begin(), all.end());
  all.resize(ranks);
  return all;
}

struct Mean {
  double value = 0, error = 0;  // the mean and its standard error
};

Mean Average(const std::vector<long>& counts, double unit) {
  Mean m;
  for (long c : counts) m.value += double(c) / unit / double(counts.size());
  double square = 0;
  for (long c : counts) square += (double(c) / unit - m.value) * (double(c) / unit - m.value);
  if (counts.size() > 1) m.error = std::sqrt(square / double(counts.size() - 1) / double(counts.size()));
  return m;
}

int Run(int argc, char** argv) {
  std::map<std::string, std::string> o{{"tables", ""}, {"alpha", "0.05,0.01,0.005,0.001"}, {"k", "50"}, {"ranks", "100"}, {"queries", "100"}, {"seeds", "1-200"}};
  if (argc < 2 || argc % 2) throw std::runtime_error("usage: calibrate <data set> --tables <folder> [--option value ...], see the top of tools/calibrate.cc");
  for (int i = 2; i < argc; i += 2) {
    const std::string name = argv[i];
    if (name.rfind("--", 0) || !o.count(name.substr(2))) throw std::runtime_error("unknown option " + name);
    o[name.substr(2)] = argv[i + 1];
  }
  const std::string folder = argv[1];
  const std::vector<int> levels = Levels(o["alpha"]);
  const Dataset data = ReadDataset(folder);
  const int nq = std::min(std::stoi(o["queries"]), data.queries), ranks = std::stoi(o["ranks"]), k = std::stoi(o["k"]);
  if (nq < 1 || k < 1) throw std::runtime_error("--queries and --k must be at least 1");
  std::ifstream truth_file(folder + "/ground_truth.bin", std::ios::binary | std::ios::ate);
  const long bytes = truth_file ? long(truth_file.tellg()) : 0, row = 8L * data.queries;
  const int per_query = int(bytes / row);
  if (bytes % row || per_query < std::max(ranks, k) || ranks < k) throw std::runtime_error("ground_truth.bin needs at least <ranks> neighbors per query, and ranks >= k");
  std::vector<uint32_t> pairs(size_t(data.queries) * per_query * 2);
  truth_file.seekg(0);
  truth_file.read(reinterpret_cast<char*>(pairs.data()), std::streamsize(pairs.size() * 4));
  std::vector<std::vector<stlsh::Neighbor>> truth(nq);
  for (int q = 0; q < nq; ++q) truth[q] = Truth(data, pairs, per_query, q, ranks);

  const size_t dash = o["seeds"].find('-');
  const int first = std::stoi(o["seeds"]), last = dash == std::string::npos ? first : std::stoi(o["seeds"].substr(dash + 1)), draws = last - first + 1;
  if (draws < 1) throw std::runtime_error("no seeds");

  // events[level][query][draw]
  std::vector<std::vector<std::vector<long>>> events(levels.size(), std::vector<std::vector<long>>(nq, std::vector<long>(draws)));
  std::vector<long> misses(levels.size()), unexplained(levels.size());
  for (int draw = 0; draw < draws; ++draw) {
    stlsh::IndexOptions build;
    build.seed = uint64_t(first + draw);
    const stlsh::Index index(data.base, data.n, data.d, build);
    const auto& x = index.data();
    std::vector<uint32_t> position(x.n);
    for (int p = 0; p < x.n; ++p) position[x.id[p]] = uint32_t(p);
    for (size_t l = 0; l < levels.size(); ++l) {
      stlsh::SearchOptions search;
      search.k = k, search.tables = o["tables"], search.alpha_ppm = levels[l];
      const stlsh::Setup setup(index, search, 1024);
      long missed = 0, alone = 0;
#pragma omp parallel reduction(+ : missed, alone)
      {
        stlsh::QueryState s(setup);
#pragma omp for schedule(dynamic, 1)
        for (int q = 0; q < nq; ++q) {
          s.Begin(&data.query[size_t(q) * data.d]);
          s.SetTest();
          s.CountMismatches();
          std::vector<bool> event(ranks);
          for (int i = 0; i < ranks; ++i) {
            event[i] = s.Bound(int(position[truth[q][i].id])) > truth[q][i].distance2;
            events[l][q][draw] += event[i];
          }
          s.Open();
          s.Sweep(0, x.n, stlsh::kInfinity, true);
          const auto answer = s.Finish(nullptr);
          for (int i = 0; i < k; ++i) {
            const bool found = std::any_of(answer.begin(), answer.end(), [&](const stlsh::Neighbor& hit) { return hit.id == truth[q][i].id; });
            missed += !found, alone += !found && !event[i];
          }
        }
      }
      misses[l] += missed, unexplained[l] += alone;
    }
    std::fprintf(stderr, "seed %d\n", first + draw);
  }

  for (size_t l = 0; l < levels.size(); ++l) {
    const double alpha = levels[l] / 1e6;
    std::vector<long> all(draws);
    int above = 0;
    for (int q = 0; q < nq; ++q) {
      for (int draw = 0; draw < draws; ++draw) all[draw] += events[l][q][draw];
      const Mean own = Average(events[l][q], ranks * alpha);
      above += own.value > 1 + 2 * own.error;
    }
    const Mean rate = Average(all, double(nq) * ranks * alpha);
    std::printf("alpha 0.%06d: share over alpha %.3f +- %.3f with %d seeds, queries above 1 by two standard errors: %d of %d, misses %ld of %ld, without the event %ld\n",
                levels[l], rate.value, rate.error, draws, above, nq, misses[l], long(nq) * k * draws, unexplained[l]);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "calibrate: " << e.what() << "\n";
    return 1;
  }
}
