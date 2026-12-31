// HNSW with hnswlib 0.8.0 (third_party/), Euclidean distance.
//
//   hnsw build <data set> <index> <M> <efConstruction>     all threads
//   hnsw search <data set> <index> <ef ...>                one thread, three passes, output as in bench.h, BENCH_K neighbors (50)
#include <omp.h>

#include <cstring>

#include "bench.h"
#include "hnswlib/hnswlib.h"

int main(int argc, char** argv) {
  const bool build = argc == 6 && !std::strcmp(argv[1], "build");
  if (!build && (argc < 5 || std::strcmp(argv[1], "search"))) return std::fprintf(stderr, "see the top of hnsw.cc\n"), 2;
  bench::Data data(argv + 1, build);
  hnswlib::L2Space space(data.d);
  if (build) {
    hnswlib::HierarchicalNSW<float> graph(&space, data.n, std::atoi(argv[4]), std::atoi(argv[5]), 100);
    const auto start = bench::Clock::now();
    graph.addPoint(data.point(0), 0);
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 1; i < data.n; ++i) graph.addPoint(data.point(i), i);
    const double seconds = bench::elapsed(start);
    graph.saveIndex(argv[3]);
    std::ifstream file(argv[3], std::ios::binary | std::ios::ate);
    return std::printf("BUILD %.3f %lld\n", seconds, static_cast<long long>(file.tellg())), 0;
  }
  hnswlib::HierarchicalNSW<float> graph(&space, argv[3]);
  const char* k = std::getenv("BENCH_K");
  data.sweep(argc - 2, argv + 2, [&](const float* q, double ef) {
    graph.setEf(size_t(ef));
    auto found = graph.searchKnn(q, k ? std::atoi(k) : 50);
    std::vector<long> ids(found.size());
    for (size_t i = ids.size(); i-- > 0; found.pop()) ids[i] = long(found.top().second);
    return ids;
  }, 3);
}
