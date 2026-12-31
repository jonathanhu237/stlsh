// ADSampling IVF++ (Gao and Long, SIGMOD 2023), compiled against the unmodified upstream sources
// (github.com/gaoj0017/ADSampling, src/, revision in ../README.md). Only the input and output are ours:
//   build  <rotated base> <n> <d> <rotated centroids> <C> <assignments u32> <d0> <index out>
//          d0 = 32 gives IVF++ (first 32 dimensions in a separate array), d0 = d gives plain IVF.
//          Lists follow the given assignments (the upstream builder assigns by a serial scan, which gives the
//          same nearest centroids but takes hours on GIST1M).
//   search <index> <queries.bin> <nq> <rotation P (d x d)> <k> <nprobe list> <epsilon0>
//          One pass to warm up, then three timed ones. Each query is
//          rotated inside the timed region, as the upstream program adds the rotation time per query.
//          Output lines: IDS <nprobe> <query> <ms> <dimensions scanned> <ids...>
#define EIGEN_DONT_PARALLELIZE
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#define COUNT_DIMENSION
#include "matrix.h"
#include "utils.h"
#include "ivf/ivf.h"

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
  if (mode == "build" && argc == 10) {
    const size_t n = std::stoul(argv[3]), d = std::stoul(argv[4]), c = std::stoul(argv[6]), d0 = std::stoul(argv[8]);
    auto x = read<float>(argv[2], n * d);
    auto cent = read<float>(argv[5], c * d);
    auto a = read<uint32_t>(argv[7], n);
    IVF ivf;
    ivf.N = n; ivf.D = d; ivf.C = c; ivf.d = d0;
    ivf.start = new size_t[c]; ivf.len = new size_t[c]; ivf.id = new size_t[n];
    std::vector<size_t> fill(c, 0);
    for (size_t i = 0; i < c; ++i) ivf.len[i] = 0;
    for (size_t i = 0; i < n; ++i) { if (a[i] >= c) return 3; ivf.len[a[i]]++; }
    size_t sum = 0;
    for (size_t i = 0; i < c; ++i) { ivf.start[i] = sum; sum += ivf.len[i]; }
    for (size_t i = 0; i < n; ++i) ivf.id[ivf.start[a[i]] + fill[a[i]]++] = i;
    ivf.L1_data = new float[n * d0 + 1];
    ivf.res_data = new float[n * (d - d0) + 1];
    ivf.centroids = new float[c * d];
    for (size_t i = 0; i < n; ++i) {
      const float* src = &x[ivf.id[i] * d];
      std::memcpy(ivf.L1_data + i * d0, src, d0 * sizeof(float));
      std::memcpy(ivf.res_data + i * (d - d0), src + d0, (d - d0) * sizeof(float));
    }
    std::memcpy(ivf.centroids, cent.data(), c * d * sizeof(float));
    std::vector<char> name(argv[9], argv[9] + std::strlen(argv[9]) + 1);
    ivf.save(name.data());
    std::fprintf(stderr, "built n %zu d %zu C %zu d0 %zu\n", n, d, c, d0);
    return 0;
  }
  if (mode == "search" && argc == 9) {
    IVF ivf;
    std::vector<char> name(argv[2], argv[2] + std::strlen(argv[2]) + 1);
    ivf.load(name.data());
    const size_t d = ivf.D, nq = std::stoul(argv[4]), k = std::stoul(argv[6]);
    auto q = read<float>(argv[3], nq * d);
    auto p = read<float>(argv[5], d * d);
    const auto probes = ints(argv[7]);
    adsampling::epsilon0 = std::stof(argv[8]);
    adsampling::D = d;
    std::vector<float> rq(d);
    for (size_t s = 0; s < probes.size(); ++s) {
      for (int pass = 0; pass < 4; ++pass) for (size_t i = 0; i < nq; ++i) {  // the first pass warms up
        const unsigned long long before = adsampling::tot_dimension;
        const auto t0 = std::chrono::steady_clock::now();
        const float* qi = &q[i * d];
        for (size_t j = 0; j < d; ++j) rq[j] = 0;
        for (size_t r = 0; r < d; ++r) {
          const float v = qi[r];
          const float* row = &p[r * d];
          for (size_t j = 0; j < d; ++j) rq[j] += v * row[j];
        }
        ResultHeap knn = ivf.search(rq.data(), k, probes[s]);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!pass) continue;
        std::vector<size_t> ids;
        while (!knn.empty()) { ids.push_back(knn.top().second); knn.pop(); }
        std::printf("IDS %d %zu %.6f %llu", probes[s], i, ms, adsampling::tot_dimension - before);
        for (auto it = ids.rbegin(); it != ids.rend(); ++it) std::printf(" %zu", *it);
        std::printf("\n");
      }
    }
    return 0;
  }
  std::fprintf(stderr, "usage: see the header\n");
  return 2;
}
