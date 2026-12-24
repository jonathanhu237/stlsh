// Round 74: how to fetch the int8 rows of the candidates, visited in storage order. A stand-alone loop with the inner
// product and the row data of order33.h, for a given density of the visited rows.
//   g++ -std=c++17 -O3 -DNDEBUG -march=native prefetch74.cc -o prefetch74 && ./prefetch74 <rows> <bytes per row> <density>
#include <immintrin.h>
#include <sys/mman.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
struct Meta { float s, e; int32_t c2, pad; };
static inline long Dot8(const int8_t* c, const int16_t* k, int len) {
  __m256i s0 = _mm256_setzero_si256(), s1 = s0;
  for (int j = 0; j < len; j += 32) {
    const __m256i a0 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(c + j)));
    const __m256i a1 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(c + j + 16)));
    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + j))));
    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + j + 16))));
  }
  const auto wide = [](__m256i v) { return _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1))); };
  const __m256i w = _mm256_add_epi64(wide(s0), wide(s1));
  const __m128i h = _mm_add_epi64(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
  return long(_mm_cvtsi128_si64(h) + _mm_extract_epi64(h, 1));
}
template <int hint> static void Fetch(const char* p, int len) { for (int l = 0; l < len; l += 64) _mm_prefetch(p + l, _mm_hint(hint)); }
int main(int argc, char** argv) {
  const long n = std::atol(argv[1]);
  const int w = std::atoi(argv[2]);
  const double density = std::atof(argv[3]);
  const size_t big = size_t(2) << 20, size = (size_t(n) * w + big - 1) / big * big;
  int8_t* codes = static_cast<int8_t*>(std::aligned_alloc(big, size));
  madvise(codes, size, MADV_HUGEPAGE);
  std::mt19937_64 rng(74);
  for (size_t i = 0; i + 8 <= size; i += 8) { const uint64_t v = rng(); __builtin_memcpy(codes + i, &v, 8); }
  std::vector<Meta> meta(n, Meta{1.f, 1.f, 100, 0});
  std::vector<int16_t> k(w);
  for (auto& v : k) v = int16_t(rng() % 65535 - 32767);
  std::vector<int> rows;
  for (long i = 0; i < n; i++) if (double(rng() >> 11) * 0x1p-53 < density) rows.push_back(int(i));
  const int m = int(rows.size());
  double keep = 0;
  auto run = [&](const char* name, int ahead, auto&& fetch) {
    std::vector<double> ns;
    for (int rep = 0; rep < 9; rep++) {
      const auto t = std::chrono::steady_clock::now();
      double sum = 0;
      for (int i = 0; i < m; i++) {
        if (ahead && i + ahead < m) { fetch(reinterpret_cast<const char*>(codes + size_t(rows[i + ahead]) * w)); _mm_prefetch(reinterpret_cast<const char*>(&meta[rows[i + ahead]]), _MM_HINT_T0); }
        const int p = rows[i];
        const Meta& q = meta[p];
        sum += double(Dot8(codes + size_t(p) * w, k.data(), w)) * q.s + q.e > 1e18;
      }
      keep += sum;
      ns.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count() / m);
    }
    std::sort(ns.begin(), ns.end());
    std::printf("%-10s ahead %3d: %6.1f ns per row, %5.1f GB/s\n", name, ahead, ns[4], w / ns[4]);
  };
  std::printf("rows %ld of %d bytes, density %.2f, visited %d\n", n, w, density, m);
  run("none", 0, [](const char*) {});
  for (int a : {2, 4, 8, 16, 32, 64}) run("t0", a, [&](const char* p) { Fetch<_MM_HINT_T0>(p, w); });
  for (int a : {2, 4, 8, 16, 32, 64}) run("t1", a, [&](const char* p) { Fetch<_MM_HINT_T1>(p, w); });
  for (int a : {2, 4, 8, 16, 32, 64}) run("nta", a, [&](const char* p) { Fetch<_MM_HINT_NTA>(p, w); });
  for (int a : {4, 8, 16, 32}) run("first", a, [&](const char* p) { _mm_prefetch(p, _MM_HINT_T0); });
  std::printf("%g\n", keep);
}
