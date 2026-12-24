// The sign test of the fast mode over one unit of 512 rows. AVX2, 16-bit integers.
// A unit is one contiguous record:
//   2,048 sign planes of 64 bytes | F columns of 4-bit codes, 256 bytes each (row j in the low half of byte j, row j + 256 in the
//   high half): the leading PCA coordinates | |v|^2, one byte per row | length a of the rest, one byte per row | header.
// With every value in steps of delta (the query sets it so that no row can overflow), a row passes when
//   bias + kn |v|^2 + sum over the coordinates of w_c code_c - ka a U(C) <= lim.
#pragma once
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <utility>
namespace scan7 {
using V8 = __m256i;
constexpr int M = 2048, U = 512;  // directions, rows of a unit
#ifndef COORDINATES
#define COORDINATES 32
#endif
constexpr int F = COORDINATES;    // leading PCA coordinates, an even number
struct Header { float n0, dn, da, am; int32_t rows, pad[3]; float lo[F], step[F]; };  // |v|^2 = n0 + dn byte, a = da byte with mean am, coordinate c = lo + step code
constexpr size_t COL = (size_t)M * 64, NORM = COL + (size_t)F * 256, RES = NORM + U, HEAD = RES + U, REC = HEAD + (sizeof(Header) + 63) / 64 * 64;
struct Query {
  int t, n1, plane[256];                      // the chosen planes, those with a positive query projection first (a mismatch there is a 0 bit)
  uint8_t u[64]; int lo;                      // U(C) in steps of 1/255 rounded up for the counts lo .. lo + 63; u[0] = 255
  V8 tab[4]; int nl; uint32_t line[256 + F * 4 + 32];  // set by Ready: byte table, cache lines to fetch
  void Ready() {
    for (int j = 0; j < 4; ++j) tab[j] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(u + 16 * j)));
    nl = 0; for (size_t p = HEAD; p < REC; p += 64) line[nl++] = (uint32_t)p;
    for (int i = 0; i < t; ++i) line[nl++] = (uint32_t)plane[i] * 64;
    for (size_t p = COL; p < HEAD; p += 64) line[nl++] = (uint32_t)p;
  }
};
struct Weights { int8_t w[F + 2]; uint16_t kn, ka; int16_t bias, lim; };  // for one unit; the bytes enter as byte 256 kn / 65,536 and a U ka / 65,536
struct Rows { alignas(32) uint32_t mask[16]; alignas(32) int16_t s[U]; alignas(32) uint8_t u[U]; };  // passing rows; left sides in the order of At; U(C) in row order
static inline int At(int j) { return (j & ~31) | (j & 7) | (j & 8) << 1 | (j & 16) >> 1; }  // where row j sits in Rows::s
static inline void Mask(Rows& R, int16_t lim) {  // the mask for another limit, from the left sides
  const V8 l = _mm256_set1_epi16(lim);
  for (int g = 0; g < 16; ++g) R.mask[g] = ~(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpgt_epi16(_mm256_load_si256((const V8*)(R.s + 32 * g)), l), _mm256_cmpgt_epi16(_mm256_load_si256((const V8*)(R.s + 32 * g + 16)), l)));
}
static inline int Count(const Rows& R, int16_t lim) {  // rows whose left side is at most lim
  const V8 l = _mm256_set1_epi16(lim); V8 c = _mm256_setzero_si256(); for (int i = 0; i < U; i += 16) c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(_mm256_load_si256((const V8*)(R.s + i)), l));
  c = _mm256_madd_epi16(c, _mm256_set1_epi16(1)); __m128i x = _mm_add_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1)); x = _mm_hadd_epi32(x, x); return U - _mm_cvtsi128_si32(_mm_hadd_epi32(x, x));
}
static inline void FA(V8& s, V8& c, V8 a, V8 b, V8 d) { V8 x = _mm256_xor_si256(a, b); c = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(x, d)); s = _mm256_xor_si256(x, d); }
template <class S> static inline void Unit(const uint8_t* r, const Query& Q, const Weights& W, Rows& R, S Step) {  // Step() runs t / 4 + 4 F times, evenly over the work
  const int f = Q.n1 / 8 * 8, t = Q.t; const V8 ones = _mm256_set1_epi8(-1), k1 = _mm256_set1_epi8((char)(f + 1)), lo = _mm256_set1_epi8((char)Q.lo), top = _mm256_set1_epi8(63), nib = _mm256_set1_epi8(15), z = _mm256_setzero_si256();
  for (int h = 0; h < 2; ++h) {  // 1. mismatches of 256 rows in 8 bit slices, then U(C) from the byte table
    V8 b[8]; for (V8& x : b) x = z; const uint8_t* q = r + 32 * h; const int* pl = Q.plane;
    auto Add = [&](auto L) {
      V8 s, c1, c2, c3, c4, d1, d2, e;
      FA(s, c1, L(0), L(1), L(2)); FA(s, c2, s, L(3), L(4)); FA(s, c3, s, L(5), L(6)); FA(b[0], c4, b[0], s, L(7)); FA(s, d1, c1, c2, c3); FA(b[1], d2, b[1], s, c4); FA(b[2], e, b[2], d1, d2);
      for (int k = 3; k < 8; ++k) { V8 n = _mm256_and_si256(b[k], e); b[k] = _mm256_xor_si256(b[k], e); e = n; }
      Step();
    };
    int i = 0; auto Raw = [&](int j) { return _mm256_load_si256((const V8*)(q + 64 * (size_t)pl[i + j])); };
    for (; i < f; i += 8) Add(Raw);
    for (V8& x : b) x = _mm256_xor_si256(x, ones);  // 255 minus the set bits of the first f planes; sums are modulo 256
    if (Q.n1 > f) { Add([&](int j) { V8 x = Raw(j); return i + j < Q.n1 ? _mm256_xor_si256(x, ones) : x; }); i += 8; }
    for (; i < t; i += 8) Add(Raw);
    for (auto [sh, m] : {std::pair{4, 0x0F}, {2, 0x33}, {1, 0x55}}) for (int k = 0; k < 8; ++k) if (!(k & sh)) { V8 x = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(b[k], sh), b[k + sh]), _mm256_set1_epi8((char)m)); b[k] = _mm256_xor_si256(b[k], _mm256_slli_epi16(x, sh)); b[k + sh] = _mm256_xor_si256(b[k + sh], x); }
    for (int k = 0; k < 8; ++k) {
      const V8 x = _mm256_min_epu8(_mm256_subs_epu8(_mm256_add_epi8(b[k], k1), lo), top), b4 = _mm256_slli_epi16(x, 3), b5 = _mm256_slli_epi16(x, 2);  // bits 4 and 5 of the count at the top of a byte
      const V8 y0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(Q.tab[0], x), _mm256_shuffle_epi8(Q.tab[1], x), b4), y1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(Q.tab[2], x), _mm256_shuffle_epi8(Q.tab[3], x), b4);
      _mm256_store_si256((V8*)(R.u + 256 * h + 32 * k), _mm256_blendv_epi8(y0, y1, b5));
    }
  }
  const V8 kn = _mm256_set1_epi16((short)W.kn), ka = _mm256_set1_epi16((short)W.ka), lim = _mm256_set1_epi16(W.lim), bias = _mm256_set1_epi16(W.bias);
  V8 pair[F / 2 + 1]; for (int p = 0; p < F / 2; ++p) pair[p] = _mm256_set1_epi16((short)((uint8_t)W.w[2 * p] | (uint16_t)((uint8_t)W.w[2 * p + 1]) << 8));
  for (int g = 0; g < 8; ++g) {  // 2. the left sides of rows 32 g .. and 256 + 32 g ..
    V8 a[4] = {bias, bias, bias, bias};
    for (int p = 0; p < F / 2; ++p) {
      const V8 x = _mm256_load_si256((const V8*)(r + COL + 512 * p + 32 * g)), y = _mm256_load_si256((const V8*)(r + COL + 512 * p + 256 + 32 * g)), w = pair[p];
      const V8 xl = _mm256_and_si256(x, nib), yl = _mm256_and_si256(y, nib), xh = _mm256_and_si256(_mm256_srli_epi16(x, 4), nib), yh = _mm256_and_si256(_mm256_srli_epi16(y, 4), nib);
      a[0] = _mm256_add_epi16(a[0], _mm256_maddubs_epi16(_mm256_unpacklo_epi8(xl, yl), w)); a[1] = _mm256_add_epi16(a[1], _mm256_maddubs_epi16(_mm256_unpackhi_epi8(xl, yl), w));
      a[2] = _mm256_add_epi16(a[2], _mm256_maddubs_epi16(_mm256_unpacklo_epi8(xh, yh), w)); a[3] = _mm256_add_epi16(a[3], _mm256_maddubs_epi16(_mm256_unpackhi_epi8(xh, yh), w));
      Step();
    }
    for (int h = 0; h < 2; ++h) {
      const int j = 256 * h + 32 * g; const V8 n = _mm256_load_si256((const V8*)(r + NORM + j)), x = _mm256_load_si256((const V8*)(r + RES + j)), y = _mm256_load_si256((const V8*)(R.u + j));
      const V8 s0 = _mm256_sub_epi16(_mm256_add_epi16(a[2 * h], _mm256_mulhi_epu16(_mm256_unpacklo_epi8(z, n), kn)), _mm256_mulhi_epu16(_mm256_mullo_epi16(_mm256_unpacklo_epi8(x, z), _mm256_unpacklo_epi8(y, z)), ka));
      const V8 s1 = _mm256_sub_epi16(_mm256_add_epi16(a[2 * h + 1], _mm256_mulhi_epu16(_mm256_unpackhi_epi8(z, n), kn)), _mm256_mulhi_epu16(_mm256_mullo_epi16(_mm256_unpackhi_epi8(x, z), _mm256_unpackhi_epi8(y, z)), ka));
      R.mask[j / 32] = ~(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpgt_epi16(s0, lim), _mm256_cmpgt_epi16(s1, lim)));
      _mm256_store_si256((V8*)(R.s + j), s0); _mm256_store_si256((V8*)(R.s + j + 16), s1);
    }
  }
}
}  // namespace scan7
