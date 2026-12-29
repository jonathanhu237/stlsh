// The library in 60 lines: index 100,000 random points, search with a guarantee, and compare with the exact answer.
//
//   make_tables tables --alpha 0.01      once, takes a few minutes
//   example tables
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "stlsh/stlsh.h"

int main(int argc, char** argv) {
  if (argc != 2) return std::printf("usage: example <folder of the threshold tables>\n"), 2;
  const int n = 100000, d = 128, queries = 100, k = 50;

  // A mixture of 200 Gaussian clusters.
  std::mt19937_64 random(1);
  std::normal_distribution<float> normal;
  std::vector<float> center(200 * d);
  for (float& v : center) v = normal(random);
  const auto draw = [&](int count) {
    std::vector<float> x(size_t(count) * d);
    for (int i = 0; i < count; ++i) {
      const float* c = &center[random() % 200 * d];
      for (int j = 0; j < d; ++j) x[size_t(i) * d + j] = c[j] + .6f * normal(random);
    }
    return x;
  };
  const std::vector<float> base = draw(n), query = draw(queries);

  // The index holds the points and one sign per point and random direction.
  const stlsh::Index index(base, n, d);

  // Every true neighbor is missing with probability at most alpha = 0.01. There is nothing to tune.
  stlsh::SearchOptions options;
  options.k = k;
  options.alpha_ppm = 10000;
  options.tables = argv[1];
  stlsh::Searcher searcher(index, options);

  long found = 0;
  double ms = 0;
  for (int q = 0; q < queries; ++q) {
    const float* x = &query[size_t(q) * d];
    const auto start = std::chrono::steady_clock::now();
    const std::vector<stlsh::Neighbor> answer = searcher.Search(x);
    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    std::vector<std::pair<double, uint32_t>> exact(n);
    for (int i = 0; i < n; ++i) {
      double sum = 0;
      for (int j = 0; j < d; ++j) sum += (double(base[size_t(i) * d + j]) - x[j]) * (double(base[size_t(i) * d + j]) - x[j]);
      exact[i] = {sum, uint32_t(i)};
    }
    std::partial_sort(exact.begin(), exact.begin() + k, exact.end());
    for (int i = 0; i < k; ++i)
      found += std::any_of(answer.begin(), answer.end(), [&](const stlsh::Neighbor& hit) { return hit.id == exact[i].second; });
  }
  std::printf("recall %.4f, %.3f ms per query\n", double(found) / (queries * k), ms / queries);
}
