// ADSampling HNSW++ (Gao and Long, SIGMOD 2023), compiled against the unmodified upstream sources
// (github.com/gaoj0017/ADSampling, src/hnswlib, revision in ../README.md). Only the input, output and the parallel build
// loop are ours (the upstream hnswlib takes the same locks for parallel inserts):
//   build  <rotated base> <n> <d> <M> <efConstruction> <index out>     all threads
//   search <index> <queries.bin> <nq> <rotation P (d x d)> <k> <ef list> <epsilon0> <adaptive>
//          adaptive = 1 is HNSW++, 0 is plain HNSW on the same graph. One pass to warm up, then three timed ones.
//          Output lines: IDS <ef> <query> <ms> <dimensions scanned> <ids...>
#define EIGEN_DONT_PARALLELIZE
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#define COUNT_DIMENSION
#include "matrix.h"
#include "utils.h"
#include "hnswlib/hnswlib.h"
using namespace hnswlib;

template <class T> static std::vector<T> read(const std::string& path, size_t count) {
  std::vector<T> v(count);
  std::ifstream f(path, std::ios::binary);
  f.read(reinterpret_cast<char*>(v.data()), count * sizeof(T));
  if (!f || static_cast<size_t>(f.gcount()) != count * sizeof(T)) { std::fprintf(stderr, "short read %s\n", path.c_str()); std::exit(2); }
  return v;
}

static std::vector<int> ints(const std::string& s) {
  std::vector<int> out; std::stringstream ss(s); std::string x;
  while (std::getline(ss, x, ',')) out.push_back(std::stoi(x));
  return out;
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const std::string mode = argv[1];
  if (mode == "build" && argc == 8) {
    const size_t n = std::stoul(argv[3]), d = std::stoul(argv[4]), m = std::stoul(argv[5]), efc = std::stoul(argv[6]);
    auto x = read<float>(argv[2], n * d);
    L2Space space(d);
    HierarchicalNSW<float> g(&space, n, m, efc);
    g.addPoint(x.data(), 0);
#pragma omp parallel for schedule(dynamic, 256)
    for (long i = 1; i < static_cast<long>(n); ++i) g.addPoint(x.data() + i * d, i);
    g.saveIndex(argv[7]);
    std::fprintf(stderr, "built n %zu d %zu M %zu efc %zu\n", n, d, m, efc);
    return 0;
  }
  if (mode == "search" && argc == 10) {
    const size_t nq = std::stoul(argv[4]), k = std::stoul(argv[6]);
    const int adaptive = std::stoi(argv[9]);
    adsampling::epsilon0 = std::stof(argv[8]);
    std::ifstream probe(argv[2], std::ios::binary);
    if (!probe) return 3;
    // The dimension is not stored in the index header: read it from the queries file size.
    std::ifstream qf(argv[3], std::ios::binary | std::ios::ate);
    const size_t d = static_cast<size_t>(qf.tellg()) / 4 / nq;
    L2Space space(d);
    HierarchicalNSW<float> g(&space, argv[2], false);
    adsampling::D = d;
    auto q = read<float>(argv[3], nq * d);
    auto p = read<float>(argv[5], d * d);
    const auto efs = ints(argv[7]);
    std::vector<float> rq(d);
    for (size_t s = 0; s < efs.size(); ++s) {
      g.setEf(efs[s]);
      for (int pass = 0; pass < 4; ++pass) for (size_t i = 0; i < nq; ++i) {  // the first pass warms up
        const unsigned long long before = adsampling::tot_dimension + adsampling::tot_full_dist * d;
        const auto t0 = std::chrono::steady_clock::now();
        const float* qi = &q[i * d];
        for (size_t j = 0; j < d; ++j) rq[j] = 0;
        for (size_t r = 0; r < d; ++r) {
          const float v = qi[r];
          const float* row = &p[r * d];
          for (size_t j = 0; j < d; ++j) rq[j] += v * row[j];
        }
        auto knn = g.searchKnn(rq.data(), k, adaptive);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!pass) continue;
        std::vector<size_t> ids;
        while (!knn.empty()) { ids.push_back(knn.top().second); knn.pop(); }
        std::printf("IDS %d %zu %.6f %llu", efs[s], i, ms,
                    adsampling::tot_dimension + adsampling::tot_full_dist * d - before);
        for (auto it = ids.rbegin(); it != ids.rend(); ++it) std::printf(" %zu", *it);
        std::printf("\n");
      }
    }
    return 0;
  }
  std::fprintf(stderr, "usage: see the header\n");
  return 2;
}
