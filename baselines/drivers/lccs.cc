#include "bench.h"
#include <tuple>
#include <memory>
#include "hashAlg/e2eigen.h"
#include "bucketAlg/lcs_int.h"

int main(int argc, char** argv) {
  bench::Data data(argv);
  int L = std::atoi(std::getenv("BENCH_L"));
  double r = std::atof(std::getenv("BENCH_WIDTH"));
  auto t = bench::Clock::now();
  E2Eigen hash(data.d, L, r);
  mylccs::LCCS_SORT_INT index(L, 1);
  NDArray<2, int32_t> codes;
  codes.resize({size_t(data.n), size_t(L)});
  for (int i = 0; i < data.n; ++i) hash.getSig(data.point(i), &codes[i][0]);
  index.build(codes);
  bench::build(t, index.get_memory_usage() + codes.get_memory_usage() + hash.get_memory_usage());
  data.sweep(argc, argv, [&](const float* q, double steps) {
    MinK_List best(50);
    index.for_candidates(int(steps), hash.getSig(q), [&](int id) {
      best.insert(calc_l2_dist(data.d, data.point(id), q), id);
    });
    std::vector<int> ids;
    for (int i = 0; i < best.size(); ++i) ids.push_back(best.ith_id(i));
    return ids;
  });
}
