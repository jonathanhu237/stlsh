#include "common.h"
#include <limits>
#include <cstring>
#include <iostream>
#include "puffinn.hpp"

int main(int argc, char** argv) {
  r27::Data data(argv);
  puffinn::get_default_random_generator().seed(27);
  auto resident = r27::rss();
  auto t = r27::Clock::now();
  std::vector<double> mean(data.d);
  for (int i = 0; i < data.n; ++i)
    for (int j = 0; j < data.d; ++j) mean[j] += data.point(i)[j];
  for (auto& v : mean) v /= data.n;
  auto norm = [&](const float* x) {
    double s = 0;
    for (int j = 0; j < data.d; ++j) s += (x[j]-mean[j])*(x[j]-mean[j]);
    return s;
  };
  double R2 = 0;
  for (int i = 0; i < data.n; ++i) R2 = std::max(R2, norm(data.point(i)));
  auto lift = [&](const float* x, bool query) {
    std::vector<puffinn::RealVectorFormat::Type> v(data.d+2);
    double r2 = norm(x) / R2;
    double len = query ? std::sqrt(1 + r2) : 1;
    for (int j = 0; j < data.d; ++j) v[j] = (x[j]-mean[j]) / (std::sqrt(R2)*len);
    double z = (1-r2)/2;
    v[data.d] = query ? 1/len : z;
    v[data.d+1] = query ? 0 : std::sqrt(std::max(0., 1-r2-z*z));
    return v;
  };
  using namespace puffinn;
  const char* budget = std::getenv("R27_PUFFINN_GB");  // the memory budget, 4 GiB in rounds 27 and 31
  const unsigned long long gb = budget ? std::strtoull(budget, nullptr, 10) : 4;
  Index<LiftedCosine, SimHash, SimHash> index(data.d+2, gb<<30);
  for (int i = 0; i < data.n; ++i) index.insert(lift(data.point(i), false));
  index.rebuild();
  r27::build(t, r27::rss()-resident);
  omp_set_num_threads(1);
  data.sweep(argc, argv, [&](const float* q, double recall) {
    auto ids = index.search(lift(q, true), 100, float(recall), FilterType::None);
    std::vector<std::pair<double, int>> sorted;
    for (auto id : ids) {
      double sum = 0;
      for (int j = 0; j < data.d; ++j) {
        double v = double(q[j]) - data.point(id)[j];
        sum += v*v;
      }
      sorted.emplace_back(sum, id);
    }
    std::sort(sorted.begin(), sorted.end());
    ids.clear();
    for (auto p : sorted) if (ids.size() < 50) ids.push_back(p.second);
    return ids;
  });
}
