#include "common.h"
#include "qalsh.h"

int main(int argc, char** argv) {
  r27::Data data(argv);
  srand(6);
  auto t = r27::Clock::now();
  nns::QALSH<float> index(data.n, data.d, 2, 0, std::atof(std::getenv("R27_C")), data.x.data());
  r27::build(t, index.get_memory_usage());
  for (int s = 4; s < argc; ++s) {
    setenv("R27_CAP", argv[s], 1);
    for (int i = 0; i < 100; ++i) {
      auto tick = r27::Clock::now();
      nns::MinK_List result(50);
      index.knn(50, data.query(i), &result);
      std::vector<int> ids;
      for (int j = 0; j < result.size(); ++j) ids.push_back(result.ith_id(j));
      r27::emit(s-4, i, r27::elapsed(tick)*1000, ids);
    }
  }
}
