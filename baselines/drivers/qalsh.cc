#include "bench.h"
#include "qalsh.h"

int main(int argc, char** argv) {
  bench::Data data(argv);
  srand(6);
  auto t = bench::Clock::now();
  nns::QALSH<float> index(data.n, data.d, 2, 0, std::atof(std::getenv("BENCH_C")), data.x.data());
  bench::build(t, index.get_memory_usage());
  for (int s = 2; s < argc; ++s) {
    setenv("BENCH_CAP", argv[s], 1);
    for (int i = 0; i < data.nq; ++i) {
      auto tick = bench::Clock::now();
      nns::MinK_List result(50);
      index.knn(50, data.query(i), &result);
      std::vector<int> ids;
      for (int j = 0; j < result.size(); ++j) ids.push_back(result.ith_id(j));
      bench::emit(s-2, i, bench::elapsed(tick)*1000, ids);
    }
  }
}
