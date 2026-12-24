// Round 74: the fast mode of STLSH (no guarantee). One thread per query, AVX2.
//   g++ -O3 -march=native -std=c++20 -fopenmp -I<eigen> -DCOORDINATES=32 fast7.cc -o fast7       -DPHASES times the phases, -DCHECK tests the kernels
//   fast7 <base.bin> <queries.bin> <d> <seeds, e.g. 401,402> <plan> <reps> <out prefix> [spare=.03] [rounds=3] [labels=<file>] [order=z|centre] [dirs=h|g]
// spare: empty places, share of the rows; rounds: of balancing; labels: unit of every row, read when the file exists, else written.
// Plan lines: <name> <t> <alpha> <near units> <patience, share of the units> <z2> <z3> <largest share of the units>
//
// The guaranteed mode counts sign mismatches on the t strongest of 2,048 random directions for every row and drops a row when a
// one-sided binomial test at level alpha says that it is farther than the current radius. What passes meets an int8 lower bound,
// and every row that is left gets its exact distance. The fast mode keeps the test and changes three things:
//   1. Near units only. Rows are stored in units of 512, one balanced k-means group each. The units with the nearest centres give a
//      first radius R. The others follow by the z-score of R^2 in the distances of the unit's rows, with D the squared distance to the
//      centre and v the mean squared distance of the rows to it: (D + v - R^2) / sqrt(4 D v + 2 v^2), smallest first (order=centre: by D).
//      The query stops after `patience` units in a row that brought no new neighbour (0: all units).
//   2. A head for every dataset. The F leading PCA coordinates are compared directly, in 4 bits each, and the signs are those of the rest.
//      (The guaranteed mode has such a head of 16 float coordinates only when its rank rule asks for it.) F = 0: no head.
//   3. Estimates in place of the two bounds. A row that passes the test gets a second estimate of its distance from 1,024 signs, each
//      weighted by the query's projection (the estimator of RaBitQ), and stays when it is within z2 standard deviations of the radius
//      (0: no second look). The 50 rows are then found by int8 distances, and only rows whose int8 distance is within z3 standard
//      deviations of its error around the 50th are compared exactly (0: all rows that the error bound of the int8 copy cannot decide).
// With <y_x, y_q> over the F leading coordinates and a the length of the rest, a row passes when
//   |v|^2 + |w|^2 - 2 <y_x, y_q> - 2 a_x a_q U(C) <= R^2 + slack,
// where U(C) is the largest cosine that the test still accepts at C mismatches. The slack widens the test from the standard
// deviation of the signs to that of signs and codes together, at the same level alpha.
// With t = 0 there is no test: every row of the visited units gets its int8 distance (patience 0, z3 0: exact answers).
#include <Eigen/Dense>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "scan7.h"
using V8 = __m256i; using F8 = __m256; using scan7::M; using scan7::U; using scan7::F; using scan7::REC; using scan7::HEAD; using scan7::Header;
#ifndef CENTRE
#define CENTRE 64
#endif
constexpr int K = 50, POOL = 64, GS = 241, G = CENTRE, S = 1024 / 64;  // neighbours; rows of the first radius; cutoffs of the table; PCA coordinates of the centres; words of the signs of a row
static_assert(F % 2 == 0 && F <= G);
constexpr uint32_t NONE = 0xFFFFFFFFu;
static double Now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void Need(bool ok, const char* what) { if (!ok) { fprintf(stderr, "failed: %s\n", what); exit(1); } }
template <class T> T* Alloc(size_t n) {
  size_t b = (n * sizeof(T) + (2u << 20) - 1) >> 21 << 21; void* p = std::aligned_alloc(2u << 20, b);
  Need(p, "allocation"); madvise(p, b, MADV_HUGEPAGE); return (T*)p;
}
template <class T> T* Load(const char* path, size_t& n) {
  FILE* f = fopen(path, "rb"); Need(f, path); fseeko(f, 0, SEEK_END); n = ftello(f) / sizeof(T); rewind(f);
  T* p = Alloc<T>(n); Need(fread(p, sizeof(T), n, f) == n, path); fclose(f); return p;
}
static float Sum(F8 v) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); a = _mm_hadd_ps(a, a); return _mm_cvtss_f32(_mm_hadd_ps(a, a)); }
static int SumI(V8 v) { __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); a = _mm_hadd_epi32(a, a); return _mm_cvtsi128_si32(_mm_hadd_epi32(a, a)); }
static float Dot(const float* a, const float* b, int d) { F8 s = _mm256_setzero_ps(), t = s; for (int i = 0; i < d; i += 16) { s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s); t = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), t); } return Sum(_mm256_add_ps(s, t)); }
static float Dist(const float* a, const float* b, int d) {
  F8 s[4] = {}; for (int i = 0; i < d; i += 32) for (int j = 0; j < 4; ++j) { F8 x = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8 * j), _mm256_loadu_ps(b + i + 8 * j)); s[j] = _mm256_fmadd_ps(x, x, s[j]); }
  return Sum(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
}
static void Hada(float* x) {
  for (int h = 512; h >= 8; h >>= 1) for (int i = 0; i < 1024; i += 2 * h) for (int j = i; j < i + h; j += 8) { F8 a = _mm256_load_ps(x + j), b = _mm256_load_ps(x + j + h); _mm256_store_ps(x + j, _mm256_add_ps(a, b)); _mm256_store_ps(x + j + h, _mm256_sub_ps(a, b)); }
  const F8 z = _mm256_setzero_ps();
  for (int i = 0; i < 1024; i += 8) {
    F8 v = _mm256_load_ps(x + i); v = _mm256_add_ps(_mm256_blend_ps(v, _mm256_sub_ps(z, v), 0xF0), _mm256_permute2f128_ps(v, v, 1));
    v = _mm256_add_ps(_mm256_blend_ps(v, _mm256_sub_ps(z, v), 0xCC), _mm256_permute_ps(v, 0x4E)); v = _mm256_add_ps(_mm256_blend_ps(v, _mm256_sub_ps(z, v), 0xAA), _mm256_permute_ps(v, 0xB1)); _mm256_store_ps(x + i, v);
  }
}
using Mat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>; using CMap = Eigen::Map<const Mat>;
// Nearest of the L centres C for every row of A (n by d).
static void Assign(const float* A, size_t n, int d, const std::vector<float>& C, int L, std::vector<int>& lab) {
  std::vector<float> half(L); for (int c = 0; c < L; ++c) half[c] = Dot(&C[(size_t)c * d], &C[(size_t)c * d], d) / 2; lab.resize(n); CMap c(C.data(), L, d);
#pragma omp parallel
  {
    Mat G;
#pragma omp for schedule(dynamic)
    for (size_t s = 0; s < n; s += 128) {
      const int m = (int)std::min<size_t>(128, n - s); G.noalias() = CMap(A + s * d, m, d) * c.transpose();
      for (int i = 0; i < m; ++i) { const float* g = G.data() + (size_t)i * L; F8 v = _mm256_set1_ps(-INFINITY); int j = 0; for (; j + 8 <= L; j += 8) v = _mm256_max_ps(v, _mm256_sub_ps(_mm256_loadu_ps(g + j), _mm256_loadu_ps(&half[j]))); float x[8], m0 = -INFINITY; _mm256_storeu_ps(x, v); for (float y : x) m0 = std::max(m0, y); for (int k = j; k < L; ++k) m0 = std::max(m0, g[k] - half[k]); int k = 0; while (k < L && g[k] - half[k] != m0) ++k; lab[s + i] = std::min(k, L - 1); }
    }
  }
}
static void Means(const float* A, size_t n, int d, const std::vector<int>& lab, int L, std::vector<float>& C) {  // empty lists keep their centre
  std::vector<size_t> at(L + 1, 0); for (int x : lab) ++at[x + 1]; for (int c = 0; c < L; ++c) at[c + 1] += at[c]; std::vector<uint32_t> o(n); { auto p = at; for (size_t i = 0; i < n; ++i) o[p[lab[i]]++] = (uint32_t)i; }
#pragma omp parallel for schedule(dynamic, 16)
  for (int c = 0; c < L; ++c) if (at[c + 1] > at[c]) { std::vector<double> m(d, 0); for (size_t i = at[c]; i < at[c + 1]; ++i) { const float* x = A + (size_t)o[i] * d; for (int j = 0; j < d; ++j) m[j] += x[j]; } for (int j = 0; j < d; ++j) C[(size_t)c * d + j] = float(m[j] / double(at[c + 1] - at[c])); }
}
struct Row { float s, a, e, pad; };  // in front of the int8 copy of a row: x ~ s c, a = s^2 |c|^2 + e^2, e >= |x - s c|
struct alignas(64) Index {
  int n, d, d0, nu; size_t st; const float* base; std::vector<float> mu, E;                    // mean, G leading PCA directions
  std::vector<uint32_t> perm; std::vector<float> cs, cn, cv; int8_t* c8;                   // stored rows; centres: scale and squared length, mean squared distance of the rows to them, int8 coordinates
  uint8_t* rec; uint64_t* bits; int8_t* q8; float* g;                                      // units, signs by row, int8 copy, M directions
  float dn = 0, da = 0, dc[F] = {}, em = 0; alignas(32) float sg[6][1024]; bool zscore = true, hada = true;  // largest steps over the units, largest error of an int8 row; random signs; build options
};
// The M directions, each with variance |e|^2. dirs=h: random signs and Hadamard transforms, twice 1,024 directions. Each 1,024 are
// orthogonal after e is filled up to 1,024 values, so an estimate from 1,024 signs has 0.36 times the variance that it has with
// independent directions. dirs=g: the Gaussian bank of the guaranteed mode.
static void Project(const Index& I, const float* e, float* z) {
  const int d = I.d;
  if (I.hada) for (int b = 0; b < 2; ++b) {
    float* x = z + 1024 * b; std::copy(e, e + d, x); std::fill(x + d, x + 1024, 0.f);
    for (int k = 0; k < 3; ++k) { const float* g = I.sg[3 * b + k]; for (int j = 0; j < 1024; j += 8) _mm256_store_ps(x + j, _mm256_mul_ps(_mm256_load_ps(x + j), _mm256_load_ps(g + j))); Hada(x); }
    for (int j = 0; j < 1024; ++j) x[j] *= 1.f / 1024;
  }
  if (I.hada) return;
  for (int r = 0; r < M; r += 4) {
    const float* g = I.g + (size_t)r * d; F8 a[4], b[4]; for (int k = 0; k < 4; ++k) a[k] = b[k] = _mm256_setzero_ps();
    for (int j = 0; j < d; j += 16) { const F8 x = _mm256_loadu_ps(e + j), y = _mm256_loadu_ps(e + j + 8); for (int k = 0; k < 4; ++k) { a[k] = _mm256_fmadd_ps(x, _mm256_load_ps(g + (size_t)k * d + j), a[k]); b[k] = _mm256_fmadd_ps(y, _mm256_load_ps(g + (size_t)k * d + j + 8), b[k]); } }
    for (F8& x : a) x = _mm256_add_ps(x, b[&x - a]);
    const F8 u = _mm256_hadd_ps(_mm256_hadd_ps(a[0], a[1]), _mm256_hadd_ps(a[2], a[3])); _mm_storeu_ps(z + r, _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1)));
  }
}
// Rows to L groups of at most cap rows. The first centres come from k-means on 64 rows per group. Then every group gets a price
// that is added to its squared distance. A group with too many rows raises it, at least by what makes the surplus leave, and a
// group with room lowers it. The change of a price grows while its sign stays the same and shrinks when it turns. What is left
// over goes to the nearest group with room.
static void Balance(const float* A, size_t n, int d, int L, int cap, int rounds, std::vector<int>& lab, std::vector<float>& C) {
  double t0 = Now(); std::mt19937_64 g(72); std::vector<uint32_t> id(n); std::iota(id.begin(), id.end(), 0u); const size_t nt = std::min(n, (size_t)64 * L); for (size_t i = 0; i < nt; ++i) std::swap(id[i], id[i + g() % (n - i)]);
  { std::vector<float> S(nt * d); for (size_t i = 0; i < nt; ++i) std::copy_n(A + (size_t)id[i] * d, d, &S[i * d]); C.assign(S.begin(), S.begin() + (size_t)L * d); std::vector<int> l; for (int it = 0; it < 6; ++it) { Assign(S.data(), nt, d, C, L, l); Means(S.data(), nt, d, l, L, C); } }
  const int T = std::min(48, L); std::vector<int> cand(n * T); std::vector<float> dist(n * T); fprintf(stderr, "k-means rounds %.2f s\n", (Now() - t0) / 1e3);
  for (int round = 0; round < rounds; ++round) {
    t0 = Now(); std::vector<float> cn(L), price(L, 0), gap(n); for (int c = 0; c < L; ++c) cn[c] = Dot(&C[(size_t)c * d], &C[(size_t)c * d], d); CMap Cm(C.data(), L, d); std::vector<int> at(L + 1), pick(n); std::vector<uint32_t> o(n); std::vector<float> ch(L, 0); std::vector<int8_t> dir(L, 0); int its = 0;
#pragma omp parallel
    { Mat P; std::vector<std::pair<float, int>> x(L);
#pragma omp for schedule(dynamic)
      for (size_t s = 0; s < n; s += 128) { const int m = (int)std::min<size_t>(128, n - s); P.noalias() = CMap(A + s * d, m, d) * Cm.transpose();
        for (int i = 0; i < m; ++i) { const float xn = Dot(A + (s + i) * d, A + (s + i) * d, d); for (int c = 0; c < L; ++c) x[c] = {xn + cn[c] - 2 * P(i, c), c}; std::nth_element(x.begin(), x.begin() + T - 1, x.end()); std::sort(x.begin(), x.begin() + T); for (int j = 0; j < T; ++j) { cand[(s + i) * T + j] = x[j].second; dist[(s + i) * T + j] = x[j].first; } } } }
    auto Group = [&] { std::fill(at.begin(), at.end(), 0); for (size_t i = 0; i < n; ++i) ++at[cand[i * T + pick[i]] + 1]; for (int c = 0; c < L; ++c) at[c + 1] += at[c]; auto p = at; for (size_t i = 0; i < n; ++i) o[p[cand[i * T + pick[i]]]++] = (uint32_t)i; };
    for (; its < 200; ++its) {
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < n; ++i) { float a = INFINITY, b = INFINITY; int j0 = 0; for (int j = 0; j < T; ++j) { const float y = dist[i * T + j] + price[cand[i * T + j]]; if (y < a) b = a, a = y, j0 = j; else b = std::min(b, y); } pick[i] = j0; gap[i] = b - a; }
      Group(); int over = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : over)
      for (int c = 0; c < L; ++c) { const int l = at[c + 1] - at[c]; if (l > cap) { std::vector<float> y; for (int i = at[c]; i < at[c + 1]; ++i) y.push_back(gap[o[i]]); std::nth_element(y.begin(), y.begin() + (l - cap - 1), y.end()); const float need = y[l - cap - 1] * 1.0001f + 1e-9f; ch[c] = dir[c] > 0 ? std::max(1.3f * ch[c], need) : dir[c] < 0 ? std::max(.5f * ch[c], need) : need; dir[c] = 1; price[c] += ch[c]; over += l - cap; }
        else if (l < cap * 49 / 50 && price[c] > 0) { ch[c] *= dir[c] < 0 ? 1.3f : .5f; dir[c] = -1; price[c] = std::max(0.f, price[c] - ch[c]); } }
      if (over <= (int)(n / 5000)) break;
    }
    std::vector<int> load(L); for (int c = 0; c < L; ++c) load[c] = at[c + 1] - at[c]; lab.resize(n); for (size_t i = 0; i < n; ++i) lab[i] = cand[i * T + pick[i]]; size_t moved = 0, far = 0;
    for (int c = 0; c < L; ++c) if (load[c] > cap) { std::vector<std::pair<float, uint32_t>> y; for (int i = at[c]; i < at[c + 1]; ++i) y.push_back({gap[o[i]], o[i]}); std::sort(y.begin(), y.end()); const int k = load[c] - cap; for (int e = 0; e < k; ++e) { const size_t i = y[e].second; int b = -1; for (int j = 0; j < T && b < 0; ++j) if (load[cand[i * T + j]] < cap) b = cand[i * T + j];
        if (b < 0) { float z = INFINITY; for (int j = 0; j < L; ++j) if (load[j] < cap) { const float t = Dist(A + i * d, &C[(size_t)j * d], d); if (t < z) z = t, b = j; } ++far; } ++load[b]; --load[c]; lab[i] = b; ++moved; } }
    double sum = 0; 
#pragma omp parallel for reduction(+ : sum)
    for (size_t i = 0; i < n; ++i) sum += Dist(A + i * d, &C[(size_t)lab[i] * d], d);
    Means(A, n, d, lab, L, C); fprintf(stderr, "balanced round %d: %d price steps, %zu rows moved at the end (%zu far), mean squared distance %.6g, %.2f s\n", round, its, moved, far, sum / (double)n, (Now() - t0) / 1e3);
  }
}
// The rows of unit u minus the mean (X), and the same without the F leading PCA coordinates (R), a line each.
static void Unpack(const Index& I, int u, Mat& X, Mat& R) {
  const int d = I.d; const uint32_t* p = &I.perm[(size_t)u * U]; int m = 0; while (m < U && p[m] != NONE) ++m;
  X.resize(m, d); for (int j = 0; j < m; ++j) for (int i = 0; i < d; ++i) X(j, i) = I.base[(size_t)p[j] * d + i] - I.mu[i];
  CMap E(I.E.data(), F, d); R = X; if (m) { const Mat Y = X * E.transpose(); R.noalias() -= Y * E; }
}
// Everything that does not depend on the random directions: PCA, units, centres, codes, int8 copy.
static void Partition(Index& I, double spare, int rounds, const std::string& labels) {
  const int d = I.d; const size_t n = I.n; I.nu = std::max((int)((n + U - 1) / U), (int)std::ceil((double)n * (1 + spare) / U));
  double t0 = Now(); auto Say = [&](const char* s) { fprintf(stderr, "%s %.2f s\n", s, (Now() - t0) / 1e3); t0 = Now(); };
  Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(d, d); std::vector<double> mu(d, 0);
#pragma omp parallel
  {
    Eigen::MatrixXd c = Eigen::MatrixXd::Zero(d, d); std::vector<double> m(d, 0); Mat P(d, d);
#pragma omp for schedule(static)
    for (size_t s = 0; s < n; s += 2048) { const int b = (int)std::min<size_t>(2048, n - s); CMap A(I.base + s * d, b, d); P.noalias() = A.transpose() * A; c += P.cast<double>(); for (int i = 0; i < b; ++i) for (int j = 0; j < d; ++j) m[j] += A(i, j); }
#pragma omp critical
    { cov += c; for (int j = 0; j < d; ++j) mu[j] += m[j]; }
  }
  for (double& x : mu) x /= (double)n;
  I.mu.assign(mu.begin(), mu.end()); for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) cov(i, j) = cov(i, j) / (double)n - mu[i] * mu[j];
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cov); I.E.assign((size_t)G * d, 0); for (int k = 0; k < std::min(d, G); ++k) for (int j = 0; j < d; ++j) I.E[(size_t)k * d + j] = (float)es.eigenvectors()(j, d - 1 - k);
  Say("pca");
  std::vector<int> lab(n); FILE* lf = labels.empty() ? nullptr : fopen(labels.c_str(), "rb"); std::vector<float> C;
  if (lf) { Need(fread(lab.data(), 4, n, lf) == n, "labels file"); fclose(lf); }
  else { Balance(I.base, n, d, I.nu, U, rounds, lab, C); if (!labels.empty()) { lf = fopen(labels.c_str(), "wb"); Need(lf && fwrite(lab.data(), 4, n, lf) == n, "labels file"); fclose(lf); } }
  { std::vector<int> to(1 + *std::max_element(lab.begin(), lab.end()), 0); for (int x : lab) to[x] = 1; int k = 0; for (int& x : to) x = x ? k++ : -1; for (int& x : lab) x = to[x]; I.nu = k; }  // no empty units
  const int nu = I.nu; const size_t N = (size_t)nu * U; I.perm.assign(N, NONE); std::vector<int> rows(nu, 0); for (size_t i = 0; i < n; ++i) I.perm[(size_t)lab[i] * U + rows[lab[i]]++] = (uint32_t)i;
  t0 = Now(); I.rec = Alloc<uint8_t>((size_t)nu * REC); I.bits = Alloc<uint64_t>(N * S); I.st = (sizeof(Row) + d + 63) / 64 * 64; I.q8 = Alloc<int8_t>(N * I.st); I.c8 = Alloc<int8_t>((size_t)nu * G); I.cs.resize(nu); I.cn.resize(nu); I.cv.assign(nu + 8, 1);
#pragma omp parallel
  { Mat X, R;
#pragma omp for schedule(static)
    for (int u = 0; u < nu; ++u) {
      const int m = rows[u]; Unpack(I, u, X, R); uint8_t* r = I.rec + (size_t)u * REC; memset(r + scan7::COL, 0, REC - scan7::COL); Header& h = *(Header*)(r + HEAD); h.rows = m;
      // the centre, on the G leading PCA coordinates
      const Eigen::RowVectorXf v = X.colwise().mean(), y = v * CMap(I.E.data(), G, d).transpose(); I.cn[u] = v.squaredNorm(); I.cv[u] = std::max(0.f, X.squaredNorm() / (float)std::max(m, 1) - I.cn[u]); I.cs[u] = std::max(y.cwiseAbs().maxCoeff(), 1e-20f) / 127; for (int c = 0; c < G; ++c) I.c8[(size_t)u * G + c] = (int8_t)std::lrint(y[c] / I.cs[u]);
      // codes: 16 steps between the smallest and the largest value of the unit, |v|^2 and the length of the rest in 8 bits
      const Mat Y = X * CMap(I.E.data(), F, d).transpose(); const Eigen::VectorXf n2 = X.rowwise().squaredNorm(), a = R.rowwise().norm();
      h.n0 = n2.minCoeff(); h.dn = std::max((n2.maxCoeff() - h.n0) / 255, 1e-20f); h.da = std::max(a.maxCoeff(), 1e-20f) / 254.99f; h.am = a.mean();
      for (int c = 0; c < F; ++c) { h.lo[c] = Y.col(c).minCoeff(); h.step[c] = std::max((Y.col(c).maxCoeff() - h.lo[c]) / 15, 1e-20f); for (int j = 0; j < m; ++j) r[scan7::COL + c * 256 + j % 256] |= (uint8_t)(std::clamp((int)std::lrint((Y(j, c) - h.lo[c]) / h.step[c]), 0, 15) << (j < 256 ? 0 : 4)); }
      for (int j = 0; j < m; ++j) { r[scan7::NORM + j] = (uint8_t)std::clamp((int)std::lrint((n2[j] - h.n0) / h.dn), 0, 255); r[scan7::RES + j] = (uint8_t)std::lrint(a[j] / h.da); }
      for (int j = 0; j < U; ++j) {  // int8 copy
        int8_t* q = I.q8 + ((size_t)u * U + j) * I.st; memset(q, 0, I.st); if (j >= m) continue; int8_t* c = q + sizeof(Row); const float st = std::max(X.row(j).cwiseAbs().maxCoeff(), 1e-20f) / 127; double e = 0; int c2 = 0;
        for (int i = 0; i < d; ++i) { const float x = X(j, i); c[i] = (int8_t)std::clamp((int)std::lrint(x / st), -127, 127); const double t = x - c[i] * (double)st; e += t * t; c2 += c[i] * c[i]; } *(Row*)q = {st, float((double)st * st * c2 + e), (float)std::sqrt(e) * 1.00001f, 0};
      }
    } }
  { double s = 0; for (int u = 0; u < nu; ++u) s += I.cv[u]; for (int u = 0; u < nu; ++u) I.cv[u] = std::max(I.cv[u], float(s / nu / 20)); }  // a spread of nearly 0 would dominate the order
  for (int u = 0; u < nu; ++u) { const Header& h = *(const Header*)(I.rec + (size_t)u * REC + HEAD); I.dn = std::max(I.dn, h.dn); I.da = std::max(I.da, h.da); for (int c = 0; c < F; ++c) I.dc[c] = std::max(I.dc[c], h.step[c]); }
  for (size_t s = 0; s < N; ++s) I.em = std::max(I.em, ((const Row*)(I.q8 + s * I.st))->e);
  Say("codes");
}
static float Unscale(const Index& I) { return 2 * 255 * I.da / 65535; }  // step of the scale factors in front of the signs of a row
static void Encode(Index& I, int seed) {  // the signs, by unit and by row; the first 32 signs of a row give their place to a over the scale factor of its estimate
  if (I.hada) { std::mt19937_64 g(seed); for (auto& s : I.sg) for (float& x : s) x = g() >> 63 ? 1.f : -1.f; }
  // the bank of the guaranteed mode for this seed (stlsh.cc: StreamSeed(seed, 1), M x d0 standard normals)
  auto Mix = [](uint64_t x) { x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; return x ^ (x >> 31); };
  uint64_t h = Mix((uint64_t)seed + 0x9E3779B97F4A7C15ull); h = Mix(h ^ (1 * 0xD6E8FEB86659FD93ull + 0x632BE59BD9B4E019ull)); h = Mix(h ^ 0xE7037ED1A0B428DBull);
  std::mt19937_64 rng(h); std::normal_distribution<float> normal(0.f, 1.f); if (!I.g) I.g = Alloc<float>((size_t)M * I.d); memset(I.g, 0, (size_t)M * I.d * 4); for (int r = 0; r < M; ++r) for (int j = 0; j < I.d0; ++j) I.g[(size_t)r * I.d + j] = normal(rng);
#pragma omp parallel
  { alignas(32) float z[M]; Mat X, R;
#pragma omp for schedule(static)
    for (int u = 0; u < I.nu; ++u) { Unpack(I, u, X, R); uint8_t* r = I.rec + (size_t)u * REC; memset(r, 0, scan7::COL); memset(I.bits + (size_t)u * U * S, 0, U * S * 8);
      for (int j = 0; j < (int)R.rows(); ++j) {
        uint64_t* b = I.bits + ((size_t)u * U + j) * S; const float a = std::max(R.row(j).norm(), 1e-20f); Project(I, R.row(j).data(), z);
        uint8_t* q = r + j / 256 * 32 + j % 32; const int sh = j % 256 / 32;  // row j of a half of 256 rows sits in bit j / 32 of byte j % 32
        for (int i = 0; i < M; ++i) q[(size_t)i * 64] |= (uint8_t)((z[i] > 0) << sh);
        float l = 0; for (int i = 32; i < 1024; ++i) { b[i / 64] |= (uint64_t)(z[i] > 0) << (i % 64); l += std::fabs(z[i]); }
        const uint16_t f = (uint16_t)std::min(65535.f, a / std::max(l / (1024 * a), .5f) / Unscale(I) + .5f); memcpy(b, &f, 2);
      } } }
}
// U(C) on a grid of selection cutoffs s. b: 64 bytes per cutoff for the counts lo, lo + 1, ..., U in steps of 1/255 rounded up and
// at least 0; counts up to lo get 1 and counts past the window its last value, so the bytes never lie below U.
struct Table { int t; std::vector<int> lo; std::vector<float> u; std::vector<uint8_t> b; };
static double Phi(double x) { return 0.5 * std::erfc(-x * M_SQRT1_2); }
static float Cut(int g) { return 0.8f + 0.01f * g; }
static Table MakeTable(int t, double alpha) {
  Table T; T.t = t; T.lo.resize(GS); T.u.resize((size_t)GS * (t + 1)); T.b.resize((size_t)GS * 64); std::vector<double> ps(t + 1, 1.0), lg(t + 2); for (int i = 0; i <= t + 1; ++i) lg[i] = std::lgamma(i + 1.0);
  auto tail = [&](int c, double p) { double s = 0; for (int k = c; k <= t; ++k) s += std::exp(lg[t] - lg[k] - lg[t - k] + k * std::log(p) + (t - k) * std::log1p(-p)); return s; };
  for (int c = 1; c <= t; ++c) { double lo = 1e-12, hi = 1 - 1e-12; for (int i = 0; i < 50; ++i) { double m = (lo + hi) / 2; (tail(c, m) > alpha ? hi : lo) = m; } ps[c] = hi; }
  constexpr int NR = 801, NH = 241;
#pragma omp parallel for schedule(dynamic)
  for (int g = 0; g < GS; ++g) {
    const double s = Cut(g); std::vector<double> p(NR), w(NH); double sw = 0; for (int i = 0; i < NH; ++i) { double h = s + 6.0 * i / (NH - 1); w[i] = std::exp(-h * h / 2) * (i == 0 || i == NH - 1 ? .5 : 1); sw += w[i]; }
    for (int k = 0; k < NR; ++k) { double r = std::clamp(-1 + 2.0 * k / (NR - 1), -1 + 1e-9, 1 - 1e-9), q = r / std::sqrt(1 - r * r), x = 0; for (int i = 0; i < NH; ++i) x += w[i] * Phi(-q * (s + 6.0 * i / (NH - 1))); p[k] = x / sw; }  // falls in k
    float* u = &T.u[(size_t)g * (t + 1)]; u[0] = 1;
    for (int c = 1; c <= t; ++c) { int k = int(std::partition_point(p.begin(), p.end(), [&](double x) { return x > ps[c]; }) - p.begin()); if (k == 0) u[c] = -1; else if (k == NR) u[c] = 1; else u[c] = float(-1 + 2.0 / (NR - 1) * (k - 1 + (p[k - 1] - ps[c]) / std::max(p[k - 1] - p[k], 1e-300))); }
    int c0 = 0; while (c0 < t && u[c0] > 0) ++c0; T.lo[g] = std::max(0, c0 - 63); for (int j = 0; j < 64; ++j) T.b[(size_t)g * 64 + j] = j == 0 ? 255 : (uint8_t)std::min(255., std::ceil(255 * (std::max(0.f, u[std::min(t, T.lo[g] + j)]) + 1e-4)));
  }
  return T;
}
struct Plan { std::string name; int t; const Table* T; double za, s2; int units, near, wait; float z2, z3; };  // za: normal quantile of alpha; s2: variance of the cosine estimated from the t signs
struct Out { double ms; std::vector<uint32_t> ids; int units, pass, half, q8, exact; float R2; double ph[5]; };
struct Cand { float d, e; uint32_t s; };
struct Pass { uint32_t s; int k; float p, a, c, e, v; };  // a row that passed the test: place, position of its unit in the order, left side without the residual term, residual length, variance of the codes, second estimate and its variance
#ifdef PHASES
static double Tick() { return Now(); }
#else
static double Tick() { return 0; }
#endif
struct Searcher {
  static constexpr int BATCH = 32, BK = 4096, MAXN = 16;
  const Index& I; std::vector<float> w, e, dist; float* z; std::vector<int> ord, key, tmp; std::vector<int16_t> q16; std::vector<Pass> ps; std::vector<Cand> cand; std::vector<std::pair<float, uint32_t>> ex; int hist[BK + 1];
  std::pair<float, uint32_t> heap[K]; int hn, np, last, nq8, nhalf, ahead; float R2, far, qs8, w2, w2s, qerr, z3, y[G]; const float* q;  // far: int8 distance beyond which a row cannot matter; y: PCA coordinates of the query
  alignas(32) uint64_t sq[S], sm[3][2 * S]; int W; float ka1, kr, zz2, vs; bool twice;  // second look: signs of the query, bits of its weights in low and high nibbles
  uint32_t done[MAXN][16]; scan7::Query qk; scan7::Rows R0, NR[MAXN];
  explicit Searcher(const Index& I) : I(I), w(1024), e(1024), dist(I.nu + 8), z(Alloc<float>(M)), ord(I.nu), key(I.nu), tmp(I.nu), q16(1024), ps(BATCH + U), ahead(std::clamp(int(24 * 64 / I.st), 2, 8)) { cand.reserve(1 << 14); }
  static int Dot8(const int8_t* p, const int16_t* q, int d) {  // int8 vector times the 16-bit query, d a multiple of 32
    V8 c = _mm256_setzero_si256(), n = c;
    for (int i = 0; i < d; i += 32) { c = _mm256_add_epi32(c, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i*)(p + i))), _mm256_loadu_si256((const V8*)(q + i)))); n = _mm256_add_epi32(n, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i*)(p + i + 16))), _mm256_loadu_si256((const V8*)(q + i + 16)))); }
    return SumI(_mm256_add_epi32(c, n));
  }
  int Agree(uint32_t s) const {  // sum of the query's weights over the matching signs of a row minus the sum over the others
    const uint64_t* b = I.bits + (size_t)s * S; const V8 pc = _mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4), p2 = _mm256_add_epi8(pc, pc), p4 = _mm256_add_epi8(p2, p2); V8 a = _mm256_setzero_si256();
    for (int i = 0; i < S; i += 4) {  // at most 4 * 8 * 7 = 224 per byte
      const V8 x = _mm256_xor_si256(_mm256_load_si256((const V8*)(b + i)), _mm256_load_si256((const V8*)(sq + i))), y = _mm256_srli_epi16(x, 4);
      auto P = [&](V8 t, int k) { return _mm256_add_epi8(_mm256_shuffle_epi8(t, _mm256_and_si256(x, _mm256_load_si256((const V8*)(sm[k] + i)))), _mm256_shuffle_epi8(t, _mm256_and_si256(y, _mm256_load_si256((const V8*)(sm[k] + S + i))))); };
      a = _mm256_add_epi8(a, _mm256_add_epi8(P(pc, 0), _mm256_add_epi8(P(p2, 1), P(p4, 2))));
    }
    a = _mm256_sad_epu8(a, _mm256_setzero_si256()); const __m128i c = _mm_add_epi64(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    return W - 2 * (int)(_mm_cvtsi128_si64(c) + _mm_extract_epi64(c, 1));
  }
  uint16_t Scale(uint32_t s) const { return *(const uint16_t*)(I.bits + (size_t)s * S); }
  bool Near(const Pass& r) const { const float x = r.e - R2; return x <= 0 || x * x <= zz2 * r.v; }
  void PreBits(uint32_t s) const { const char* p = (const char*)(I.bits + (size_t)s * S); _mm_prefetch(p, _MM_HINT_T0); _mm_prefetch(p + 64, _MM_HINT_T0); }
  void PreRow(uint32_t s) const { const char* p = (const char*)(I.q8 + (size_t)s * I.st); for (size_t b = 0; b < I.st; b += 64) _mm_prefetch(p + b, _MM_HINT_T0); }
  float Margin(float H, float e) const { if (z3 > 0) return z3 * 2.83f * e * std::sqrt(H / (float)I.d); const float r = std::sqrt(H) + e + I.em + 2 * qerr; return (r * r - H) * 1.0001f; }  // z3 0: a row farther than this is not among the 50, a row closer than this is
  void Eval(uint32_t s, int k) {  // int8 distance of a row of the k-th unit; the 50 smallest ones give the radius
    const int8_t* p = I.q8 + (size_t)s * I.st; const Row& r = *(const Row*)p; const float d = w2s + r.a - 2 * r.s * qs8 * (float)Dot8(p + sizeof(Row), q16.data(), I.d); ++nq8;
    if (d > far) return;
    cand.push_back({d, r.e, s}); if (hn == K && d >= R2) return;
    if (hn == K) { std::pop_heap(heap, heap + K); --hn; } heap[hn++] = {d, s}; std::push_heap(heap, heap + hn); if (hn == K) R2 = heap[0].first, far = R2 + Margin(R2, I.em); last = std::max(last, k);
  }
  void Verify() {  // the rows in ps, after the second look the best estimates first
    int n = np; np = 0;
    if (twice) {
      int m = 0; for (int i = 0; i < n; ++i) { Pass r = ps[i]; const float ar = std::min(r.a, (float)Agree(r.s) * kr * Scale(r.s)); r.e = r.p - ka1 * ar; r.v = ka1 * ka1 * vs * std::max(0.f, r.a * r.a - ar * ar) + r.c; ps[m] = r; m += Near(r); }  // ar: residual length times the estimated cosine
      nhalf += n = m; std::sort(ps.begin(), ps.begin() + n, [](const Pass& a, const Pass& b) { return a.e < b.e; }); for (int i = 0; i < std::min(n, ahead); ++i) PreRow(ps[i].s);
    }
    for (int i = 0; i < n; ++i) { if (i + ahead < n && (!twice || Near(ps[i + ahead]))) PreRow(ps[i + ahead].s); if (!twice || Near(ps[i])) Eval(ps[i].s, ps[i].k); }  // the radius may have fallen
  }
  void Sort(int from) {  // the units from place `from` on by dist, smallest first: counting sort on 4,096 steps
    const int nu = I.nu; float lo = INFINITY, hi = -INFINITY; for (int i = from; i < nu; ++i) { lo = std::min(lo, dist[ord[i]]); hi = std::max(hi, dist[ord[i]]); }
    const float g = (BK - 1) / std::max(hi - lo, 1e-20f); memset(hist, 0, sizeof hist); for (int i = from; i < nu; ++i) { key[i] = (int)((dist[ord[i]] - lo) * g); ++hist[key[i] + 1]; } for (int b = 0; b < BK; ++b) hist[b + 1] += hist[b];
    for (int i = from; i < nu; ++i) tmp[hist[key[i]]++] = ord[i]; std::copy_n(tmp.data(), nu - from, ord.data() + from);
  }
  void Reorder(int from) {  // the units from place `from` on by their z-score at the present radius
    const F8 w = _mm256_set1_ps(w2), r2 = _mm256_set1_ps(R2), two = _mm256_set1_ps(2), four = _mm256_set1_ps(4), z0 = _mm256_setzero_ps(), tiny = _mm256_set1_ps(1e-20f);
    for (int u = 0; u < I.nu; u += 8) { const F8 x = _mm256_max_ps(_mm256_add_ps(_mm256_loadu_ps(&dist[u]), w), z0), v = _mm256_loadu_ps(&I.cv[u]);
      _mm256_storeu_ps(&dist[u], _mm256_mul_ps(_mm256_sub_ps(_mm256_add_ps(x, v), r2), _mm256_rsqrt_ps(_mm256_fmadd_ps(_mm256_mul_ps(four, x), v, _mm256_fmadd_ps(_mm256_mul_ps(two, v), v, tiny))))); }
    Sort(from);
  }
  void Route(const float* query, const Plan& P) {  // the units by the distance of their centres on the G leading PCA coordinates, nearest first; with the z-score only the near units
    const int d = I.d, nu = I.nu; q = query; hn = nq8 = nhalf = np = 0; last = -1; R2 = far = INFINITY; z3 = P.z3; cand.clear();
    float mq = 1e-20f, my = 1e-20f; for (int i = 0; i < d; ++i) { w[i] = q[i] - I.mu[i]; mq = std::max(mq, std::fabs(w[i])); }
    qs8 = mq / 8000; double er = 0, sw = 0; for (int i = 0; i < d; ++i) { q16[i] = (int16_t)_mm_cvtss_si32(_mm_set_ss(w[i] / qs8)); const float x = w[i] - q16[i] * qs8; er += x * x; sw += (double)q16[i] * q16[i]; } qerr = (float)std::sqrt(er) * 1.00001f; w2s = (float)(sw * qs8 * qs8); w2 = Dot(w.data(), w.data(), d);
    int16_t y16[G]; for (int c = 0; c < G; ++c) { y[c] = Dot(w.data(), &I.E[(size_t)c * d], d); my = std::max(my, std::fabs(y[c])); } const float ys = my / 8000; for (int c = 0; c < G; ++c) y16[c] = (int16_t)std::lrint(y[c] / ys);
    for (int u = 0; u < nu; ++u) dist[u] = I.cn[u] - 2 * I.cs[u] * ys * (float)Dot8(I.c8 + (size_t)u * G, y16, G);
    std::iota(ord.begin(), ord.end(), 0); if (!I.zscore || !P.t) { Sort(0); return; }
    const int nn = std::min(P.near, nu); std::pair<float, int> b[MAXN + 1]; int m = 0;  // the near units, nearest first
    for (int u = 0; u < nu; ++u) { if (m == nn && dist[u] >= b[m - 1].first) continue; int i = m < nn ? m++ : m - 1; while (i && b[i - 1].first > dist[u]) { b[i] = b[i - 1]; --i; } b[i] = {dist[u], u}; }
    std::sort(b, b + m, [](auto& x, auto& y) { return x.second < y.second; }); for (int i = 0, u = 0, at = m; u < nu; ++u) { if (i < m && b[i].second == u) ++i; else ord[at++] = u; } std::sort(b, b + m); for (int i = 0; i < m; ++i) ord[i] = b[i].second;
  }
  void Finish(Out& o) {  // rows whose int8 distance is clearly below the 50th are kept, the ones around it get exact distances
    const int d = I.d; ex.clear(); size_t nk = 0; for (const Cand& c : cand) { const float g = Margin(R2, c.e); if (c.d < R2 - g) ex.push_back({c.d, I.perm[c.s]}); else if (c.d <= R2 + g) cand[nk++] = c; }
    auto PreX = [&](size_t i) { if (i < nk) { const char* p = (const char*)(I.base + (size_t)I.perm[cand[i].s] * d); for (int b = 0; b < 4 * d; b += 64) _mm_prefetch(p + b, _MM_HINT_T0); } };
    PreX(0); for (size_t i = 0; i < nk; ++i) { PreX(i + 1); const uint32_t id = I.perm[cand[i].s]; ex.push_back({Dist(q, I.base + (size_t)id * d, d), id}); }
    const size_t nr = std::min<size_t>(K, ex.size()); std::partial_sort(ex.begin(), ex.begin() + nr, ex.end()); o.ids.resize(nr); for (size_t i = 0; i < nr; ++i) o.ids[i] = ex[i].second; o.half = nhalf; o.q8 = nq8; o.exact = (int)nk; o.R2 = nr ? ex[nr - 1].first : 0;
  }
  const uint8_t* Rec(int k) const { return I.rec + (size_t)ord[k] * REC; }
  Out Scan8(const float* query, const Plan& P) {  // no test: the int8 distance of every row
    Out o = {}; const double start = Now(); double t0 = Tick(), t1; Route(query, P); const int nt = std::min(P.units, I.nu); int k = 0; t1 = Tick(); o.ph[0] = t1 - t0; t0 = t1;
    for (; k < nt; ++k) { const uint32_t f = (uint32_t)ord[k] * U, m = (uint32_t)((const Header*)(Rec(k) + HEAD))->rows; for (uint32_t s = f; s < f + m; ++s) { PreRow(s + 4); Eval(s, k); } if (P.wait && k - last >= P.wait) { ++k; break; } }
    t1 = Tick(); o.ph[3] = t1 - t0; t0 = t1; Finish(o); o.ph[4] = Tick() - t0; o.units = k; o.ms = Now() - start; return o;
  }
  Out Run(const float* query, const Plan& P) {
    if (!P.t) return Scan8(query, P);
    Out o = {}; const double start = Now(); double t0 = Tick(), t1; auto Lap = [&](int i) { t1 = Tick(); o.ph[i] += t1 - t0; t0 = t1; };
    // 1. the units, nearest first
    Route(query, P); const int d = I.d, t = P.t, nt = std::min(P.units, I.nu), nn = std::min({P.near, nt, MAXN}); Lap(0);
    // 2. the query without its F leading coordinates, and the t directions on which the rest is strongest, by counting on 1,024 levels
    std::copy_n(w.data(), d, e.data()); for (int c = 0; c < F; ++c) { const F8 yy = _mm256_set1_ps(y[c]); const float* v = &I.E[(size_t)c * d]; for (int i = 0; i < d; i += 8) _mm256_storeu_ps(&e[i], _mm256_fnmadd_ps(yy, _mm256_loadu_ps(v + i), _mm256_loadu_ps(&e[i]))); }
    const float aq = std::max(std::sqrt(Dot(e.data(), e.data(), d)), 1e-20f); Project(I, e.data(), z);
    alignas(32) float az[M]; alignas(32) int lv[M]; const F8 am = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)); F8 mv = _mm256_setzero_ps(); for (int i = 0; i < M; i += 8) { const F8 x = _mm256_and_ps(am, _mm256_load_ps(z + i)); _mm256_store_ps(az + i, x); mv = _mm256_max_ps(mv, x); }
    float mz = 1e-20f; { alignas(32) float x[8]; _mm256_store_ps(x, mv); for (float v : x) mz = std::max(mz, v); } const float lf = 1023 / mz; for (int i = 0; i < M; i += 8) _mm256_store_si256((V8*)(lv + i), _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_load_ps(az + i), _mm256_set1_ps(lf))));
    int lh[1026] = {}, L = 1023, left = t; for (int i = 0; i < M; ++i) ++lh[lv[i]]; while (left > lh[L]) left -= lh[L--]; const float cut = (float)L / lf;  // all above level L and `left` of level L
    qk.t = t; qk.n1 = 0; int neg[256], nm = 0; for (int i = 0; i < M; ++i) if (lv[i] >= L) { if (lv[i] == L && left-- <= 0) continue; if (z[i] > 0) qk.plane[qk.n1++] = i; else neg[nm++] = i; } std::copy_n(neg, nm, qk.plane + qk.n1);
    const int g = std::clamp((int)((cut / aq - 0.8f) * 100), 0, GS - 1); memcpy(qk.u, &P.T->b[(size_t)g * 64], 64); qk.lo = P.T->lo[g]; qk.Ready(); ka1 = 2 * aq; twice = P.z2 > 0;
    if (twice) {  // weights 0 to 7 in steps of 0.47 standard deviations of a projection; the first 32 signs do not count
      const F8 k = _mm256_set1_ps(1 / (.47f * aq)); W = 0; memset(sq, 0, sizeof sq); memset(sm, 0, sizeof sm);
      for (int i = 32; i < 1024; i += 8) { const V8 v = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(az + i), k)), _mm256_set1_epi32(7)); W += SumI(v);
        for (int b = 0; b < 3; ++b) sm[b][i / 64] |= (uint64_t)(unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(v, 31 - b))) << (i % 64);
        sq[i / 64] |= (uint64_t)(unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(z + i), _mm256_setzero_ps(), _CMP_GT_OQ)) << (i % 64); }
      for (auto& b : sm) for (int i = 0; i < S; ++i) { b[S + i] = b[i] >> 4 & 0x0F0F0F0F0F0F0F0Full; b[i] &= 0x0F0F0F0F0F0F0F0Full; }
      kr = .47f / 1024 * Unscale(I); zz2 = P.z2 * P.z2; vs = (I.hada ? .5708f : 1.5708f) * 1.05f / (1024 - 33);  // pi / 2 - 1 with orthogonal directions, pi / 2 with independent ones
    }
    // the step of the 16-bit sums: weights stay within 127 and no row can overflow
    alignas(32) float y2[F]; float mw = 0, range = 255 * I.dn + 2 * aq * I.da * 255; for (int c = 0; c < F; ++c) { y2[c] = -2 * y[c]; const float x = std::fabs(y2[c]) * I.dc[c]; mw = std::max(mw, x); range += 15 * x; }
    const float dl = std::max({mw / 127, range / 64000, 1e-20f}), dv = 1 / dl, za = (float)P.za, vq = 4 * aq * aq * (float)P.s2; scan7::Weights Wt; float c0, sk, vc;
    auto Prep = [&](const Header& h) {  // left side = c0 + dl times the kernel's sum; vc: variance of the codes; sk: slack
      float c = w2 + h.n0, v = 0; int low = 0;
      for (int i = 0; i < F; ++i) { const float s = y2[i] * h.step[i], x = s * dv; const int r = _mm_cvtss_si32(_mm_set_ss(x)); Wt.w[i] = (int8_t)r; c += y2[i] * h.lo[i] + (x - (float)r) * 7.5f * dl; low += std::min(r, 0); v += s * s; }
      const float ka = 2 * aq * h.da * dv; Wt.kn = (uint16_t)std::min(65535.f, 256 * h.dn * dv); Wt.ka = (uint16_t)std::min(65535.f, 65536 / 255.f * ka + .5f); const int bias = -32000 - 15 * low + (int)(255 * ka) + 1; Wt.bias = (int16_t)bias; c0 = c - dl * (float)bias; vc = v / 12;
      const float s2 = vq * h.am * h.am; sk = za * (std::sqrt(s2 + vc) - std::sqrt(s2));
    };
    auto Limit = [&](float x) { x = (x - c0) * dv; return (int16_t)(x >= 32767 ? 32767 : x <= -32768 ? -32768 : (int)std::floor(x)); };
    const int steps = t / 4 + 4 * F, per = (qk.nl + steps - 1) / steps; int upto = I.zscore ? nn : nt;  // the order after place `upto` is not known yet
    auto Fetch = [&](int k) { if (k < nt) for (int i = 0; i < qk.nl; ++i) _mm_prefetch((const char*)Rec(k) + qk.line[i], _MM_HINT_T0); };
    auto Scan = [&](int k, scan7::Rows& R) {  // the next unit is fetched while this one is scanned
      if (k + 1 < upto) { const uint8_t* next = Rec(k + 1); int i = 0; scan7::Unit(Rec(k), qk, Wt, R, [&] { for (int e = std::min(i + per, qk.nl); i < e; ++i) _mm_prefetch((const char*)next + qk.line[i], _MM_HINT_T0); }); } else scan7::Unit(Rec(k), qk, Wt, R, [] {});
      const int rows = ((const Header*)(Rec(k) + HEAD))->rows; if (rows < U) for (int g = 0; g < 16; ++g) R.mask[g] &= rows >= 32 * (g + 1) ? 0xFFFFFFFFu : rows <= 32 * g ? 0u : (1u << (rows - 32 * g)) - 1;
    };
    Fetch(0); Lap(1);
    // 3. first radius: int8 distances of the 64 to 80 smallest left sides in the near units
    float n0[MAXN], lo = INFINITY, hi = -INFINITY; for (int k = 0; k < nn; ++k) { memset(done[k], 0, sizeof done[k]); const Header& h = *(const Header*)(Rec(k) + HEAD); Prep(h); Wt.lim = 32767; Scan(k, NR[k]); n0[k] = c0; for (int j = h.rows; j < U; ++j) NR[k].s[scan7::At(j)] = 32767; lo = std::min(lo, c0 - 32768 * dl); hi = std::max(hi, c0 + 32766 * dl); }
    auto At0 = [&](int k, float x) { c0 = n0[k]; return std::min<int16_t>(Limit(x), 32766); };
    for (int it = 0; it < 20; ++it) { const float x = (lo + hi) / 2; int c = 0; for (int k = 0; k < nn; ++k) c += scan7::Count(NR[k], At0(k, x)); (c >= POOL ? hi : lo) = x; if (c >= POOL && c <= POOL + 16) break; }
    uint32_t best[2 * POOL]; int nb = 0, at[MAXN + 1] = {}; for (int k = 0; k < nn; ++k) { scan7::Mask(NR[k], At0(k, hi)); for (int g = 0; g < 16; ++g) for (uint32_t m = NR[k].mask[g]; m && nb < 2 * POOL; m &= m - 1) { const int j = 32 * g + __builtin_ctz(m); done[k][g] |= 1u << (j % 32); best[nb] = (uint32_t)ord[k] * U + (uint32_t)j; PreRow(best[nb++]); } at[k + 1] = nb; }
    for (int k = 0; k < nn; ++k) for (int i = at[k]; i < at[k + 1]; ++i) Eval(best[i], k);
    last = nn - 1; if (I.zscore) { Reorder(nn); upto = nt; } Lap(2); double tv = 0;
    // 4. all units in order, the near ones without counting again; rows that pass are verified in batches
    int k = 0;
    for (; k < nt; ++k) {
      const uint8_t* r = Rec(k); const Header& h = *(const Header*)(r + HEAD); Prep(h); Wt.lim = Limit(R2 + sk); scan7::Rows& R = k < nn ? NR[k] : R0;
      if (k < nn) { scan7::Mask(R, std::min<int16_t>(Wt.lim, 32766)); for (int g = 0; g < 16; ++g) R.mask[g] &= ~done[k][g]; if (k + 1 == nn) Fetch(nn); } else Scan(k, R);
      for (int g = 0; g < 16; ++g) for (uint32_t m = R.mask[g]; m; m &= m - 1) { const int j = 32 * g + __builtin_ctz(m); const uint32_t a = r[scan7::RES + j], s = (uint32_t)ord[k] * U + (uint32_t)j; ps[np++] = {s, k, c0 + dl * (float)(R.s[scan7::At(j)] + (int)(a * R.u[j] * Wt.ka >> 16)), (float)a * h.da, vc, 0, 0}; if (twice) PreBits(s); }
      const bool stop = P.wait && k - last >= P.wait; if (np >= BATCH || k + 1 == nt || stop) { const double a = Tick(); o.pass += np; Verify(); tv += Tick() - a; if (P.wait && k - last >= P.wait) { ++k; break; } }
    }
    t1 = Tick(); o.ph[3] = t1 - t0 - tv; t0 = t1; Finish(o); o.ph[4] = tv; Lap(4); o.ms = Now() - start; o.units = k;
#ifdef CHECK
    Mat X, Q; alignas(32) float x[M];
    for (int k = 0; k < std::min(nt, 12); ++k) { const uint8_t* r = Rec(k); const Header& h = *(const Header*)(r + HEAD); Prep(h); Wt.lim = Limit(R2 + sk); scan7::Rows& R = R0; Scan(k, R); Unpack(I, ord[k], X, Q);
      for (int j = 0; j < h.rows; j += 7) {
        const float n2 = X.row(j).squaredNorm(), a = Q.row(j).norm(); double L = n2 + w2, tol = h.dn * .51 + (F + 8) * dl; for (int c = 0; c < F; ++c) { L -= 2 * y[c] * Dot(X.row(j).data(), &I.E[(size_t)c * d], d); tol += 2 * std::fabs(y[c]) * h.step[c] * .51; }
        Project(I, Q.row(j).data(), x); int c = 0; for (int i = 0; i < t; ++i) { const int p = qk.plane[i]; c += (x[p] > 0) != (z[p] > 0); }
        const float uf = P.T->u[(size_t)g * (t + 1) + c], ub = R.u[j] / 255.f; Need(ub >= uf && (c <= qk.lo || c >= qk.lo + 63 || ub <= std::max(0.f, uf) + .005f), "byte table"); L -= 2 * aq * a * ub; tol += 2 * aq * (h.da * .51 + a / 255 * .01);
        const float got = c0 + dl * (float)R.s[scan7::At(j)]; Need(std::fabs(got - L) <= tol, "left side"); Need((bool)(R.mask[j / 32] >> (j % 32) & 1) == (R.s[scan7::At(j)] <= Wt.lim), "mask");
        if (twice) { const uint32_t s = (uint32_t)ord[k] * U + (uint32_t)j; int sum = 0; float l = 0; for (int i = 32; i < 1024; ++i) { const int v = std::min(7, (int)std::nearbyint(az[i] / (.47f * aq))); sum += (x[i] > 0) == (z[i] > 0) ? v : -v; l += std::fabs(x[i]); }
          Need(std::abs(sum - Agree(s)) <= 14, "weighted signs"); const float f = a / std::max(l / (1024 * a), .5f); Need(std::fabs(Scale(s) * Unscale(I) - f) <= Unscale(I) + 1e-3f * f, "scale factor"); }
      } }
#endif
    return o;
  }
};
int main(int argc, char** argv) {
  Need(argc >= 8, "usage: fast7 base queries d seeds plan reps out-prefix [spare=.03] [rounds=3] [labels=file] [order=z|centre] [dirs=h|g]"); Eigen::setNbThreads(1); size_t nb, nqf; Index I; I.base = Load<float>(argv[1], nb); const float* Q = Load<float>(argv[2], nqf); const size_t d0 = atoi(argv[3]); I.d = int((d0 + 31) / 32 * 32); I.d0 = (int)d0; I.g = nullptr;
  Need(I.d <= 1024 && nb % d0 == 0 && nqf % d0 == 0, "dimensions"); I.n = int(nb / d0); const int nq = int(nqf / d0), reps = atoi(argv[6]), d = I.d; double spare = .03; int rounds = 3; std::string labels;
  for (int i = 8; i < argc; ++i) { const std::string a = argv[i]; const size_t e = a.find('='); Need(e != a.npos, "build options are key=value"); const std::string k = a.substr(0, e), v = a.substr(e + 1); if (k == "spare") spare = atof(v.c_str()); else if (k == "rounds") rounds = atoi(v.c_str()); else if (k == "order") { Need(v == "z" || v == "centre", "order=z or order=centre"); I.zscore = v == "z"; } else if (k == "dirs") { Need(v == "h" || v == "g", "dirs=h or dirs=g"); I.hada = v == "h"; } else if (k == "labels") labels = v; else Need(false, "build option"); }
  if (d0 < (size_t)d) { auto Pad = [&](const float* a, size_t n) { float* b = Alloc<float>(n * d); for (size_t i = 0; i < n; ++i) { std::copy(a + i * d0, a + (i + 1) * d0, b + i * d); std::fill(b + i * d + d0, b + (i + 1) * d, 0.f); } free((void*)a); return b; }; I.base = Pad(I.base, I.n); Q = Pad(Q, nq); }
  double t0 = Now(); Partition(I, spare, rounds, labels); const double tp = (Now() - t0) / 1e3; std::vector<Plan> plans; std::map<std::pair<int, double>, Table> tables; std::ifstream in(argv[5]); std::string l;
  auto Half = [](double q) { double lo = -9, hi = 9; for (int i = 0; i < 60; ++i) { const double m = (lo + hi) / 2; (Phi(-m) > q ? lo : hi) = m; } return lo; };  // the point with probability q above it
  while (std::getline(in, l)) {
    std::istringstream s(l); Plan p; double alpha, wait, share; if (!(s >> p.name >> p.t >> alpha >> p.near >> wait >> p.z2 >> p.z3 >> share)) continue; Need(p.t % 8 == 0 && (p.t >= 16 || p.t == 0) && p.t <= 248 && p.near >= 1 && p.near <= Searcher::MAXN && share > 0 && share <= 1, "plan");
    p.units = std::max(1, (int)std::lrint(share * I.nu)); p.wait = wait > 0 ? std::max(1, (int)std::lrint(wait * I.nu)) : 0; p.za = Half(alpha); p.T = nullptr; p.s2 = 0;
    if (p.t) { const auto k = std::make_pair(p.t, alpha); if (!tables.count(k)) tables[k] = MakeTable(p.t, alpha); p.T = &tables[k]; const double h = Half((double)p.t / M / 2), m1 = 2 * std::exp(-h * h / 2) / std::sqrt(2 * M_PI) / ((double)p.t / M); p.s2 = M_PI / 2 / (p.t * m1 * m1); }  // m1: mean strength of the t strongest directions
    plans.push_back(p);
  }
  std::istringstream seeds(argv[4]); while (std::getline(seeds, l, ',')) {
    t0 = Now(); Encode(I, atoi(l.c_str())); const double te = (Now() - t0) / 1e3, N = (double)I.nu * U;
    fprintf(stderr, "seed %s: partition %.2f s, encode %.2f s, build %.2f s, index %.3f GB (units %.3f, signs by row %.3f, int8 copy %.3f), raw vectors %.3f GB\n", l.c_str(), tp, te, tp + te, (I.nu * (double)(REC + G + 8) + N * (S * 8 + (double)I.st + 4)) / 1e9, (double)I.nu * REC / 1e9, N * S * 8 / 1e9, N * (double)I.st / 1e9, (double)I.n * d0 * 4 / 1e9);
    FILE* out = fopen((std::string(argv[7]) + "-" + l + ".jsonl").c_str(), "w"); Need(out, argv[7]); Searcher s(I); std::vector<Out> res(nq); for (int i = 0; i < std::min(nq, 50) && !plans.empty(); ++i) s.Run(Q + (size_t)i * d, plans[0]);
    for (auto& p : plans) for (int rep = 0; rep < reps; ++rep) {
      for (int i = 0; i < nq; ++i) res[i] = s.Run(Q + (size_t)i * d, p);
      for (int i = 0; i < nq; ++i) { auto& o = res[i]; fprintf(out, "{\"plan\": \"%s\", \"rep\": %d, \"q\": %d, \"ms\": %.6f, \"units\": %d, \"pass\": %d, \"half\": %d, \"q8\": %d, \"exact\": %d, \"t\": %d, \"c\": %d, \"R2\": %.6g, \"ph\": [%.4f, %.4f, %.4f, %.4f, %.4f], \"ids\": [", p.name.c_str(), rep, i, o.ms, o.units, o.pass, o.half, o.q8, o.exact, p.t, p.t ? F : 0, o.R2, o.ph[0], o.ph[1], o.ph[2], o.ph[3], o.ph[4]);
        for (size_t j = 0; j < o.ids.size(); ++j) fprintf(out, "%s%u", j ? ", " : "", o.ids[j]);
        fprintf(out, "]}\n"); }
    }
    fclose(out);
  }
}
