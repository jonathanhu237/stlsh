// The inner loops: dot products, distances and the counting of sign mismatches. AVX2 and FMA.
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace stlsh {

// g . z in double precision.
inline double Dot(const float* g, const double* z, int d) {
  double s = 0;
#pragma omp simd reduction(+ : s)
  for (int j = 0; j < d; ++j) s += double(g[j]) * z[j];
  return s;
}

// g . z in single precision. The error is at most (d / 32 + 8) 6e-8 |g| |z|.
inline double DotSingle(const float* g, const float* z, int d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  int j = 0;
  for (; j + 32 <= d; j += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(g + j), _mm256_loadu_ps(z + j), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(g + j + 8), _mm256_loadu_ps(z + j + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(g + j + 16), _mm256_loadu_ps(z + j + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(g + j + 24), _mm256_loadu_ps(z + j + 24), s3);
  }
  alignas(32) float lane[8];
  _mm256_store_ps(lane, _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  double sum = 0;
  for (float v : lane) sum += v;
  for (; j < d; ++j) sum += double(g[j]) * z[j];
  return sum;
}

// The products of rows directions with count queries, both stored one after the other: out[q rows + j] = g_j . z_q. The error is at most
// (d / 8 + 8) 6e-8 |g| |z|.
template <int kRows, int kQueries>
inline void ProductBlock(const float* g, const float* z, int d, float* out, int stride) {
  __m256 s[kRows][kQueries];
  for (auto& row : s)
    for (__m256& v : row) v = _mm256_setzero_ps();
  int j = 0;
  for (; j + 8 <= d; j += 8)
    for (int q = 0; q < kQueries; ++q) {
      const __m256 v = _mm256_loadu_ps(z + size_t(q) * d + j);
      for (int r = 0; r < kRows; ++r) s[r][q] = _mm256_fmadd_ps(_mm256_loadu_ps(g + size_t(r) * d + j), v, s[r][q]);
    }
  for (int q = 0; q < kQueries; ++q)
    for (int r = 0; r < kRows; ++r) {
      alignas(32) float lane[8];
      _mm256_store_ps(lane, s[r][q]);
      double sum = 0;
      for (float v : lane) sum += v;
      for (int i = j; i < d; ++i) sum += double(g[size_t(r) * d + i]) * z[size_t(q) * d + i];
      out[size_t(q) * stride + r] = float(sum);
    }
}

inline void Products(const float* g, int rows, const float* z, int count, int d, float* out) {
  int j = 0;
  for (; j + 4 <= rows; j += 4) {
    const float* from = g + size_t(j) * d;
    int q = 0;
    for (; q + 2 <= count; q += 2) ProductBlock<4, 2>(from, z + size_t(q) * d, d, out + size_t(q) * rows + j, rows);
    if (q < count) ProductBlock<4, 1>(from, z + size_t(q) * d, d, out + size_t(q) * rows + j, rows);
  }
  for (; j < rows; ++j)
    for (int q = 0; q < count; ++q) ProductBlock<1, 1>(g + size_t(j) * d, z + size_t(q) * d, d, out + size_t(q) * rows + j, rows);
}

// c . k for an int8 row and an int16 query, exact. len is a multiple of 32.
inline long DotInt8(const int8_t* c, const int16_t* k, int len) {
  __m256i s0 = _mm256_setzero_si256(), s1 = s0;
  for (int j = 0; j < len; j += 32) {
    const __m256i a0 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(c + j)));
    const __m256i a1 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(c + j + 16)));
    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + j))));
    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + j + 16))));
  }
  const auto wide = [](__m256i v) {
    return _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1)));
  };
  const __m256i w = _mm256_add_epi64(wide(s0), wide(s1));
  const __m128i h = _mm_add_epi64(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
  return long(_mm_cvtsi128_si64(h) + _mm_extract_epi64(h, 1));
}

// Squared distance of a row to the query. Stops at a partial sum above limit and returns that sum: all terms are nonnegative and the
// rounding is monotone, so the full sum would be above limit as well.
inline double Distance2(const float* row, const double* q, int d, double limit) {
  __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
  alignas(32) double lane[4];
  const auto total = [&] {
    _mm256_store_pd(lane, _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
    return (lane[0] + lane[1]) + (lane[2] + lane[3]);
  };
  int j = 0;
  for (; j + 16 <= d; j += 16) {
    const __m256 a = _mm256_loadu_ps(row + j), b = _mm256_loadu_ps(row + j + 8);
    const __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(a)), _mm256_loadu_pd(q + j));
    const __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(a, 1)), _mm256_loadu_pd(q + j + 4));
    const __m256d d2 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(b)), _mm256_loadu_pd(q + j + 8));
    const __m256d d3 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(b, 1)), _mm256_loadu_pd(q + j + 12));
    s0 = _mm256_fmadd_pd(d0, d0, s0);
    s1 = _mm256_fmadd_pd(d1, d1, s1);
    s2 = _mm256_fmadd_pd(d2, d2, s2);
    s3 = _mm256_fmadd_pd(d3, d3, s3);
    if (((j + 16) & 63) == 0 && j + 16 < d) {
      const double part = total();
      if (part > limit) return part;
    }
  }
  double sum = total();
  for (; j < d; ++j) {
    const double v = double(row[j]) - q[j];
    sum += v * v;
  }
  return sum;
}

// ---- Counting mismatches ----
// Bit i of a plane is the sign of point i on one direction. The counts of 64 points are kept bit-sliced: bit i of counter word b is
// bit b of the count of point i. Eight planes at a time enter through a tree of full adders.

constexpr int kCounterBits = 11;   // counts up to 2,047
constexpr long kTileWords = 1024;  // a tile is 65,536 points, whose counters stay in the cache
constexpr long kPad = 24;          // words between the counters, which keep them out of the same cache sets

struct Counters {
  alignas(64) uint64_t word[kCounterBits][kTileWords + kPad];
};

inline void FullAdd(__m256i a, __m256i b, __m256i c, __m256i& sum, __m256i& carry) {
  const __m256i u = _mm256_xor_si256(a, b);
  sum = _mm256_xor_si256(u, c);
  carry = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
}

// Adds eight planes to the counters of words words (a multiple of 4), after an exclusive or with flip: a one is then a mismatch.
template <bool kWide>
inline void AddEight(const uint64_t* const plane[8], const uint64_t flip[8], int bits, long words, Counters& c) {
  __m256i f[8];
  for (int i = 0; i < 8; ++i) f[i] = _mm256_set1_epi64x(int64_t(flip[i]));
  const uint64_t *p0 = plane[0], *p1 = plane[1], *p2 = plane[2], *p3 = plane[3], *p4 = plane[4], *p5 = plane[5], *p6 = plane[6], *p7 = plane[7];
  for (long w = 0; w < words; w += 4) {
    const auto at = [&](const uint64_t* p, int i) { return _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + w)), f[i]); };
    const auto load = [&](int b) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c.word[b] + w)); };
    const auto store = [&](int b, __m256i v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(c.word[b] + w), v); };
    __m256i s1, k1, s2, k2, s3, k3, n0, k4, s5, k5, n1, k6, n2, k, v;
    FullAdd(at(p0, 0), at(p1, 1), at(p2, 2), s1, k1);
    FullAdd(at(p3, 3), at(p4, 4), at(p5, 5), s2, k2);
    FullAdd(at(p6, 6), at(p7, 7), load(0), s3, k3);
    FullAdd(s1, s2, s3, n0, k4);
    FullAdd(k1, k2, k3, s5, k5);
    FullAdd(k4, load(1), s5, n1, k6);
    FullAdd(k5, k6, load(2), n2, k);
    store(0, n0);
    store(1, n1);
    store(2, n2);
    v = load(3), store(3, _mm256_xor_si256(v, k)), k = _mm256_and_si256(k, v);
    v = load(4), store(4, _mm256_xor_si256(v, k)), k = _mm256_and_si256(k, v);
    v = load(5), store(5, _mm256_xor_si256(v, k)), k = _mm256_and_si256(k, v);
    v = load(6), store(6, _mm256_xor_si256(v, k)), k = _mm256_and_si256(k, v);
    v = load(7), store(7, _mm256_xor_si256(v, k));
    if constexpr (kWide) {
      k = _mm256_and_si256(k, v);
      for (int b = 8; b < bits; ++b) v = load(b), store(b, _mm256_xor_si256(v, k)), k = _mm256_and_si256(k, v);
    }
  }
}

// One round of an 8 x 8 bit transpose inside every byte: bit r + S of a trades places with bit r of b.
template <int S>
inline void Exchange(__m256i& a, __m256i& b, __m256i m) {
  const __m256i x = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(a, S), b), m);
  b = _mm256_xor_si256(b, x);
  a = _mm256_xor_si256(a, _mm256_slli_epi16(x, S));
}

// The low eight counter bits x[0..8) of 256 points as bytes: out[k] holds the points 32 k to 32 k + 31.
inline void ToBytes(__m256i x[8], __m256i out[8]) {
  const __m256i m1 = _mm256_set1_epi8(0x55), m2 = _mm256_set1_epi8(0x33), m4 = _mm256_set1_epi8(0x0f);
  for (int b = 0; b < 8; b += 2) Exchange<1>(x[b], x[b + 1], m1);
  Exchange<2>(x[0], x[2], m2), Exchange<2>(x[1], x[3], m2), Exchange<2>(x[4], x[6], m2), Exchange<2>(x[5], x[7], m2);
  for (int b = 0; b < 4; ++b) Exchange<4>(x[b], x[b + 4], m4);
  __m256i a[8], b[8];
  for (int k = 0; k < 4; ++k) {
    a[2 * k] = _mm256_unpacklo_epi8(x[2 * k], x[2 * k + 1]);
    a[2 * k + 1] = _mm256_unpackhi_epi8(x[2 * k], x[2 * k + 1]);
  }
  for (int k = 0; k < 8; k += 4) {
    b[k] = _mm256_unpacklo_epi16(a[k], a[k + 2]);
    b[k + 1] = _mm256_unpackhi_epi16(a[k], a[k + 2]);
    b[k + 2] = _mm256_unpacklo_epi16(a[k + 1], a[k + 3]);
    b[k + 3] = _mm256_unpackhi_epi16(a[k + 1], a[k + 3]);
  }
  for (int k = 0; k < 4; ++k) {
    const __m256i c0 = _mm256_unpacklo_epi32(b[k], b[k + 4]), c1 = _mm256_unpackhi_epi32(b[k], b[k + 4]);
    out[k] = _mm256_permute2x128_si256(c0, c1, 0x20);
    out[k + 4] = _mm256_permute2x128_si256(c0, c1, 0x31);
  }
}

constexpr int kByteCap = 254;  // counts are stored as bytes up to t = kMaxByteSigns, larger ones as this value
constexpr int kDone = 255;     // the byte count of a point that was already visited: no threshold keeps it

// The counts of 64 words points as bytes, capped at kByteCap.
inline void ByteCounts(const Counters& c, int bits, long words, uint8_t* out) {
  const __m256i cap = _mm256_set1_epi8(char(kByteCap));
  for (long w = 0; w < words; w += 4) {
    __m256i x[8], y[8], over = _mm256_setzero_si256();
    const auto load = [&](int b) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c.word[b] + w)); };
    for (int b = 8; b < bits; ++b) over = _mm256_or_si256(over, load(b));
    for (int b = 0; b < 8; ++b) x[b] = _mm256_or_si256(load(b), over);
    ToBytes(x, y);
    for (int k = 0; k < 8; ++k) _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + w * 64 + 32 * k), _mm256_min_epu8(y[k], cap));
  }
}

// The same in one step for t planes, t a multiple of 16 and at most 448: the counter of 256 points stays in registers (Harley and Seal). flip
// holds the flips of the planes. kHigh is the number of counter bits above the lowest four.
template <int kHigh>
inline void CountTile(const uint64_t* const* plane, const uint64_t* flip, int t, long words, uint8_t* out) {
  const __m256i cap = _mm256_set1_epi8(char(kByteCap));
  for (long w = 0; w < words; w += 4) {
    __m256i one = _mm256_setzero_si256(), two = one, four = one, eight = one, high[kHigh];
    for (__m256i& v : high) v = _mm256_setzero_si256();
    for (int s = 0; s < t; s += 16) {
      for (int i = 0; i < 16; ++i) _mm_prefetch(reinterpret_cast<const char*>(plane[s + i] + w + 8), _MM_HINT_T1);
      const auto x = [&](int i) {
        return _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(plane[s + i] + w)), _mm256_set1_epi64x(int64_t(flip[s + i])));
      };
      __m256i a, b, p, q, u, v, carry;
      FullAdd(x(0), x(1), one, one, a), FullAdd(x(2), x(3), one, one, b), FullAdd(a, b, two, two, p);
      FullAdd(x(4), x(5), one, one, a), FullAdd(x(6), x(7), one, one, b), FullAdd(a, b, two, two, q);
      FullAdd(p, q, four, four, u);
      FullAdd(x(8), x(9), one, one, a), FullAdd(x(10), x(11), one, one, b), FullAdd(a, b, two, two, p);
      FullAdd(x(12), x(13), one, one, a), FullAdd(x(14), x(15), one, one, b), FullAdd(a, b, two, two, q);
      FullAdd(p, q, four, four, v);
      FullAdd(u, v, eight, eight, carry);
      for (__m256i& c : high) {
        const __m256i old = c;
        c = _mm256_xor_si256(old, carry), carry = _mm256_and_si256(old, carry);
      }
    }
    __m256i over = _mm256_setzero_si256();
    for (int j = 4; j < kHigh; ++j) over = _mm256_or_si256(over, high[j]);
    __m256i bit[8] = {one, two, four, eight, high[0], high[1], high[2], high[3]}, count[8];
    for (__m256i& v : bit) v = _mm256_or_si256(v, over);
    ToBytes(bit, count);
    for (int k = 0; k < 8; ++k) _mm256_store_si256(reinterpret_cast<__m256i*>(out + w * 64 + 32 * k), _mm256_min_epu8(count[k], cap));
  }
}

// Copies the counts of 64 words points past the caches and notes the smallest of every 64. The caller ends with _mm_sfence().
inline void StoreTile(const uint8_t* from, long words, uint8_t* to, uint8_t* lowest) {
  for (long w = 0; w < words; ++w) {
    const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(from + 64 * w));
    const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(from + 64 * w + 32));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(to + 64 * w), a);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(to + 64 * w + 32), b);
    const __m256i m = _mm256_min_epu8(a, b);
    __m128i v = _mm_min_epu8(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
    v = _mm_and_si128(_mm_min_epu8(v, _mm_srli_epi16(v, 8)), _mm_set1_epi16(255));
    lowest[w] = uint8_t(_mm_cvtsi128_si32(_mm_minpos_epu16(v)));
  }
}

// The counts of 64 words points as 16-bit numbers.
inline void ShortCounts(const Counters& c, int bits, long words, uint16_t* out) {
  for (long w = 0; w < words; w += 4) {
    __m256i x[8], low[8], high[8];
    const auto load = [&](int b) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c.word[b] + w)); };
    for (int b = 0; b < 8; ++b) x[b] = load(b);
    ToBytes(x, low);
    for (int b = 0; b < 8; ++b) x[b] = b + 8 < std::min(bits, kCounterBits) ? load(b + 8) : _mm256_setzero_si256();
    ToBytes(x, high);
    for (int k = 0; k < 8; ++k) {
      const __m256i a = _mm256_unpacklo_epi8(low[k], high[k]), b = _mm256_unpackhi_epi8(low[k], high[k]);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + w * 64 + 32 * k), _mm256_permute2x128_si256(a, b, 0x20));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + w * 64 + 32 * k + 16), _mm256_permute2x128_si256(a, b, 0x31));
    }
  }
}

}  // namespace stlsh
