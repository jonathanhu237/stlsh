// Exhaustive Euclidean search with four independent AVX2 accumulators.
#include <immintrin.h>
#include "bench.h"

static float squared(const float* x, const float* q, int d) {
  __m256 s[4] = {};
  int j = 0;
  for (; j + 32 <= d; j += 32) {
    for (int i = 0; i < 4; ++i) {
      auto delta = _mm256_sub_ps(_mm256_loadu_ps(x + j + 8*i), _mm256_loadu_ps(q + j + 8*i));
      s[i] = _mm256_fmadd_ps(delta, delta, s[i]);
    }
  }
  float lanes[8];
  _mm256_storeu_ps(lanes, _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
  float sum = 0;
  for (auto v : lanes) sum += v;
  for (; j < d; ++j) sum += (x[j] - q[j]) * (x[j] - q[j]);
  return sum;
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;  // <data set> 0
  bench::Data data(argv);
  std::puts("BUILD 0 0");
  data.sweep(argc, argv, [&](const float* q, double) {
    std::priority_queue<std::pair<float, int>> best;
    for (int i = 0; i < data.n; ++i) {
      auto p = std::make_pair(squared(data.point(i), q, data.d), i);
      if (best.size() == 50 && p >= best.top()) continue;
      if (best.size() == 50) best.pop();
      best.push(p);
    }
    std::vector<int> ids(50);
    for (int i = 49; i >= 0; --i) {
      ids[i] = best.top().second;
      best.pop();
    }
    return ids;
  });
}
