// Same centering, scalar types and reduction as Build, ProjectQuery and Dist2.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" void score(const float* x, const float* q, const double* mean,
                      const uint32_t* ids, int d, int count, double* l2, float* d2) {
  std::vector<float> a(d), b(d);
  for (int j = 0; j < d; ++j) a[j] = float(double(q[j]) - mean[j]);
  for (int i = 0; i < count; ++i) {
    auto p = x + size_t(ids[i]) * d;
    double norm = 0;
#pragma omp simd reduction(+ : norm)
    for (int j = 0; j < d; ++j) {
      b[j] = p[j] - float(mean[j]);
      double v = double(p[j]) - q[j];
      norm += v * v;
    }
    l2[i] = std::sqrt(norm);
    float s = 0.f;
#pragma omp simd reduction(+ : s)
    for (int j = 0; j < d; ++j) {
      const float t = a[j] - b[j];
      s += t * t;
    }
    d2[i] = s;
  }
}
