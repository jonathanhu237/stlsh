// Checks on small synthetic data: test_search <folder with the threshold tables of t = 128, 384 and 512 at the level 0.1>
//   1. A true neighbor is missing only if the test, computed by a plain loop over all signs, drops it.
//   2. Over many draws of the directions, the share of missing neighbors is at most alpha. The level is 0.1 so that some are missing.
//   3. Visits in the order of the bounds keep both properties.
//   4. A batch gives the same answers as its queries one by one.
//   5. With k = n the search returns every point in order, and a point is its own nearest neighbor.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "stlsh/stlsh.h"

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) ++failures, std::printf("FAILED: %s\n", what);
}

std::vector<float> Clusters(int n, int d, int centers, uint64_t seed) {
  std::mt19937_64 random(seed);
  std::normal_distribution<float> normal;
  std::vector<float> center(size_t(centers) * d), x(size_t(n) * d);
  std::mt19937_64 fixed(7);  // the same centers for every set
  for (float& v : center) v = 2 * normal(fixed);
  for (int i = 0; i < n; ++i) {
    const size_t c = random() % centers;
    for (int j = 0; j < d; ++j) x[size_t(i) * d + j] = center[c * d + j] + normal(random) * (1 + float(j % 4));
  }
  return x;
}

std::vector<stlsh::Neighbor> Exact(const std::vector<float>& base, const float* q, int n, int d, int k) {
  std::vector<stlsh::Neighbor> all(n);
  for (int i = 0; i < n; ++i) {
    double s = 0;
    for (int j = 0; j < d; ++j) {
      const double v = double(base[size_t(i) * d + j]) - q[j];
      s += v * v;
    }
    all[i] = {s, uint32_t(i)};
  }
  std::partial_sort(all.begin(), all.begin() + k, all.end());
  all.resize(k);
  return all;
}

bool Holds(const std::vector<uint32_t>& ids, uint32_t id) { return std::find(ids.begin(), ids.end(), id) != ids.end(); }

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return std::printf("usage: test_search <tables>\n"), 2;
  const int n = 20000, d = 48, k = 10, queries = 40;
  const auto base = Clusters(n, d, 30, 1), query = Clusters(queries, d, 30, 2);
  std::vector<std::vector<stlsh::Neighbor>> truth;
  for (int q = 0; q < queries; ++q) truth.push_back(Exact(base, &query[size_t(q) * d], n, d, k));

  struct Case {
    stlsh::Pair pair;
    bool by_bound;
  };
  for (const auto& [pair, by_bound] : {Case{{1024, 128}, false}, Case{{1024, 512}, false}, Case{{1024, 128}, true}, Case{{1024, 512}, true}}) {
    // t = 128 counts in bytes, t = 512 in 16-bit numbers
    long missing = 0, total = 0, kept = 0;
    const int draws = 20, ppm = 100000;
    for (int seed = 1; seed <= draws; ++seed) {
      stlsh::IndexOptions build;
      build.directions = 1024, build.seed = uint64_t(seed);
      const stlsh::Index index(base, n, d, build);
      stlsh::SearchOptions options;
      options.k = k, options.alpha_ppm = ppm, options.tables = argv[1], options.pairs = {pair}, options.by_bound = by_bound;
      stlsh::Searcher searcher(index, options);
      for (int q = 0; q < queries; ++q) {
        stlsh::Statistics statistics;
        const auto answer = searcher.Search(&query[size_t(q) * d], &statistics);
        Check(int(answer.size()) == k && std::is_sorted(answer.begin(), answer.end()), "k neighbors, nearest first");
        std::vector<uint32_t> ids;
        for (const auto& hit : answer) ids.push_back(hit.id);
        const double radius = answer.back().distance2;
        std::vector<uint32_t> slow;
        for (const auto& hit : truth[q]) {
          ++total;
          if (Holds(ids, hit.id)) continue;
          ++missing;
          if (slow.empty()) slow = searcher.KeptBySlowTest(radius * (1 - 1e-6));
          Check(!Holds(slow, hit.id), "a missing neighbor that the test keeps");
        }
        kept += statistics.passed;
      }
    }
    const double rate = double(missing) / total, alpha = ppm / 1e6;
    std::printf("m = %d, t = %d%s: %.4f of the neighbors missing at alpha = %.2f, %.0f points kept per query\n", pair.m, pair.t,
                by_bound ? ", by bound" : "", rate, alpha, double(kept) / draws / queries);
    // The neighbors of a query share the directions, so the count is far from binomial. Four standard deviations of queries that miss all or nothing.
    Check(rate <= alpha + 4 * std::sqrt(alpha / (draws * queries)), "the share of missing neighbors is at most alpha");
    Check(missing > 0, "some neighbors are missing, or this test shows nothing");
  }

  {  // three threads, a batch smaller than the one before, sizes that are no multiple of a pack
    stlsh::IndexOptions build;
    build.directions = 1024;
    const stlsh::Index index(base, n, d, build);
    for (int t : {128, 384}) {
      stlsh::SearchOptions options;
      options.k = k, options.alpha_ppm = 100000, options.tables = argv[1], options.pairs = {{1024, t}};
      stlsh::Searcher alone(index, options);
      stlsh::BatchSearcher batch(index, options, 3);
      for (int count : {queries, 7}) {
        std::vector<stlsh::Statistics> statistics;
        const auto answer = batch.Search(query.data(), count, &statistics);
        for (int q = 0; q < count; ++q) {
          stlsh::Statistics one;
          const auto expected = alone.Search(&query[size_t(q) * d], &one);
          bool same = answer[q].size() == expected.size() && statistics[q].passed == one.passed && statistics[q].distances == one.distances;
          for (size_t i = 0; same && i < expected.size(); ++i) same = answer[q][i].id == expected[i].id && answer[q][i].distance2 == expected[i].distance2;
          Check(same, "a batch and its queries one by one");
        }
      }
    }
  }

  {  // k = n leaves nothing to drop
    const int few = 500;
    const std::vector<float> part(base.begin(), base.begin() + size_t(few) * d);
    stlsh::IndexOptions build;
    build.directions = 1024;
    const stlsh::Index index(part, few, d, build);
    stlsh::SearchOptions options;
    options.k = few, options.alpha_ppm = 100000, options.tables = argv[1], options.pairs = {{1024, 128}};
    stlsh::Searcher searcher(index, options);
    const auto answer = searcher.Search(query.data()), exact = Exact(part, query.data(), few, d, few);
    bool same = answer.size() == exact.size();
    for (size_t i = 0; same && i < exact.size(); ++i) same = answer[i].id == exact[i].id;
    Check(same, "k = n returns every point in order");
    // A query that is a point of the base, and one at the mean, whose signs carry no information.
    options.k = 1;
    stlsh::Searcher one(index, options);
    int self = 0;
    for (int i = 0; i < few; ++i) self += one.Search(&part[size_t(i) * d]).front().id == uint32_t(i);
    Check(self == few, "a point is its own nearest neighbor");
    std::vector<float> mean(d);
    for (int j = 0; j < d; ++j) {
      double s = 0;
      for (int i = 0; i < few; ++i) s += part[size_t(i) * d + j];
      mean[j] = float(s / few);
    }
    Check(one.Search(mean.data()).front().id == Exact(part, mean.data(), few, d, 1).front().id, "a query at the mean");
  }
  if (!failures) std::printf("all checks passed\n");
  return failures > 0;
}
