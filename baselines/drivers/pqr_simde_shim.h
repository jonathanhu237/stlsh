// Lets the code of the PQR authors, which is written for AVX-512, run on AVX2. See ../README.md.
// Included before each PQR kernel on AVX2 machines. SIMDe 0.8.2 supplies the
// AVX-512 intrinsics, except the eight below, which are defined here from SIMDe parts.
#pragma once
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx512.h>
#include <stdint.h>

static inline simde__m512i pqr_shim_mm512_cvtepu8_epi16(simde__m256i a) {
  simde__m256i lo = simde_mm256_cvtepu8_epi16(simde_mm256_castsi256_si128(a));
  simde__m256i hi = simde_mm256_cvtepu8_epi16(simde_mm256_extracti128_si256(a, 1));
  return simde_mm512_inserti64x4(simde_mm512_castsi256_si512(lo), hi, 1);
}
static inline simde__m512i pqr_shim_mm512_cvtepu8_epi32(simde__m128i a) {
  simde__m256i lo = simde_mm256_cvtepu8_epi32(a);
  simde__m256i hi = simde_mm256_cvtepu8_epi32(simde_mm_srli_si128(a, 8));
  return simde_mm512_inserti64x4(simde_mm512_castsi256_si512(lo), hi, 1);
}
static inline simde__m256i pqr_shim_mm256_maskz_loadu_epi8(simde__mmask32 k, const void* p) {
  if (k == UINT32_C(0xFFFFFFFF)) return simde_mm256_loadu_si256(p);
  uint8_t buf[32] = {0};
  const uint8_t* s = (const uint8_t*)p;
  for (int i = 0; i < 32; i++) if ((k >> i) & 1) buf[i] = s[i];   // masked-off bytes are never read
  return simde_mm256_loadu_si256(buf);
}
static inline int pqr_shim_mm512_reduce_add_epi32(simde__m512i a) {
  simde__m256i s = simde_mm256_add_epi32(simde_mm512_extracti64x4_epi64(a, 0), simde_mm512_extracti64x4_epi64(a, 1));
  simde__m128i t = simde_mm_add_epi32(simde_mm256_castsi256_si128(s), simde_mm256_extracti128_si256(s, 1));
  t = simde_mm_add_epi32(t, simde_mm_shuffle_epi32(t, 0x4E));
  t = simde_mm_add_epi32(t, simde_mm_shuffle_epi32(t, 0xB1));
  return simde_mm_cvtsi128_si32(t);
}
static inline simde__m512i pqr_shim_mm512_mulhi_epu16(simde__m512i a, simde__m512i b) {
  simde__m256i lo = simde_mm256_mulhi_epu16(simde_mm512_extracti64x4_epi64(a, 0), simde_mm512_extracti64x4_epi64(b, 0));
  simde__m256i hi = simde_mm256_mulhi_epu16(simde_mm512_extracti64x4_epi64(a, 1), simde_mm512_extracti64x4_epi64(b, 1));
  return simde_mm512_inserti64x4(simde_mm512_castsi256_si512(lo), hi, 1);
}
// Same grouping as GCC's _mm512_reduce_add_ps, so the float sum is bit-identical.
static inline float pqr_shim_mm512_reduce_add_ps(simde__m512 a) {
  simde__m256 t3 = simde_mm256_add_ps(simde_mm512_extractf32x8_ps(a, 1), simde_mm512_extractf32x8_ps(a, 0));
  simde__m128 t6 = simde_mm_add_ps(simde_mm256_extractf128_ps(t3, 1), simde_mm256_extractf128_ps(t3, 0));
  simde__m128 t8 = simde_mm_add_ps(t6, simde_mm_shuffle_ps(t6, t6, SIMDE_MM_SHUFFLE(1, 0, 3, 2)));
  float v[4]; simde_mm_storeu_ps(v, t8);
  return v[0] + v[1];
}
static inline simde__m128i pqr_shim_mm_maskz_loadu_epi8(simde__mmask16 k, const void* p) {
  if (k == UINT16_C(0xFFFF)) return simde_mm_loadu_si128(p);
  uint8_t buf[16] = {0};
  const uint8_t* s = (const uint8_t*)p;
  for (int i = 0; i < 16; i++) if ((k >> i) & 1) buf[i] = s[i];
  return simde_mm_loadu_si128(buf);
}
#undef _mm512_cvtepu8_epi16
#undef _mm512_cvtepu8_epi32
#undef _mm256_maskz_loadu_epi8
#undef _mm512_reduce_add_epi32
#define _mm512_cvtepu8_epi16 pqr_shim_mm512_cvtepu8_epi16
#define _mm512_cvtepu8_epi32 pqr_shim_mm512_cvtepu8_epi32
#define _mm256_maskz_loadu_epi8 pqr_shim_mm256_maskz_loadu_epi8
#define _mm512_reduce_add_epi32 pqr_shim_mm512_reduce_add_epi32
#undef _mm512_mulhi_epu16
#undef _mm512_reduce_add_ps
#undef _mm_maskz_loadu_epi8
#undef _mm512_mask_cmp_ps_mask
#define _mm512_mulhi_epu16 pqr_shim_mm512_mulhi_epu16
#define _mm512_reduce_add_ps pqr_shim_mm512_reduce_add_ps
#define _mm_maskz_loadu_epi8 pqr_shim_mm_maskz_loadu_epi8
#define _mm512_mask_cmp_ps_mask(k, a, b, imm) ((simde__mmask16)((k) & simde_mm512_cmp_ps_mask((a), (b), (imm))))
