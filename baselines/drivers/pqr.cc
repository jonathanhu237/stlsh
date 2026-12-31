// PQR-Search (Loh and Lee, arXiv 2611.07579) for processors with AVX2. The authors' fast scan needs AVX-512.
//
//   pqr <data set> <index of pqr_build.py> <beta ...>      output as in bench.h
//
// For every beta it runs the first stage on 128 bits, 256 bits and the full code, each with 0 and 1 partitions that are searched exactly.
// The settings are numbered in this order. This is Algorithm 2 of the paper: partitions by the distance of their centroids, the triangle
// inequality on the sorted residual norms, the bound at every stage, and exact distances for the points that pass.
#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>

#include "bench.h"

namespace {

[[noreturn]] void Die(const std::string& msg) {
  std::fprintf(stderr, "%s\n", msg.c_str());
  std::exit(1);
}

std::string ReadText(const std::string& path) {
  std::ifstream f(path);
  if (!f) Die("cannot read " + path);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

long JsonInt(const std::string& s, const std::string& key) {
  const auto p = s.find("\"" + key + "\"");
  if (p == std::string::npos) Die("json lacks " + key);
  return std::stol(s.substr(s.find(':', p) + 1));
}

std::vector<int> JsonInts(const std::string& s, const std::string& key) {  // a list of integers, empty if absent
  std::vector<int> v;
  const auto p = s.find("\"" + key + "\"");
  if (p == std::string::npos) return v;
  const auto a = s.find('[', p), b = s.find(']', a);
  std::stringstream ss(s.substr(a + 1, b - a - 1));
  for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stoi(t));
  return v;
}

// A .npy file (C order) read straight into a vector of T, descr must match (for example "<f4", "<i8", "|u1").
template <typename T>
std::vector<T> LoadNpy(const std::string& path, const std::string& descr, std::vector<size_t>* shape) {
  std::ifstream in(path, std::ios::binary);
  if (!in) Die("cannot read " + path);
  char magic[6];
  uint8_t ver[2];
  in.read(magic, 6);
  in.read(reinterpret_cast<char*>(ver), 2);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) Die("not a npy file: " + path);
  uint32_t hlen = 0;
  if (ver[0] == 1) {
    uint16_t h;
    in.read(reinterpret_cast<char*>(&h), 2);
    hlen = h;
  } else {
    in.read(reinterpret_cast<char*>(&hlen), 4);
  }
  std::string hdr(hlen, ' ');
  in.read(&hdr[0], hlen);
  const auto dp = hdr.find("'descr'");
  const auto q1 = hdr.find('\'', hdr.find(':', dp)), q2 = hdr.find('\'', q1 + 1);
  if (hdr.substr(q1 + 1, q2 - q1 - 1) != descr) Die(path + ": descr " + hdr.substr(q1 + 1, q2 - q1 - 1) + ", want " + descr);
  if (hdr.find("'fortran_order': True") != std::string::npos) Die(path + ": Fortran order");
  const auto s0 = hdr.find('(', hdr.find("'shape'")), s1 = hdr.find(')', s0);
  shape->clear();
  std::stringstream ss(hdr.substr(s0 + 1, s1 - s0 - 1));
  for (std::string t; std::getline(ss, t, ',');)
    if (t.find_first_of("0123456789") != std::string::npos) shape->push_back(std::stoull(t));
  size_t count = 1;
  for (size_t v : *shape) count *= v;
  std::vector<T> v(count);
  if (!in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)))) Die("short " + path);
  return v;
}

// Regularized incomplete beta I_x(a, b) and its complement, by the continued fraction (Numerical Recipes, betacf).
double BetaCF(double a, double b, double x) {
  const double fpmin = 1e-300;
  const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
  double c = 1.0, d = 1.0 - qab * x / qap;
  if (std::fabs(d) < fpmin) d = fpmin;
  d = 1.0 / d;
  double h = d;
  for (int m = 1; m <= 100000; ++m) {
    const double m2 = 2.0 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < fpmin) d = fpmin;
    c = 1.0 + aa / c;
    if (std::fabs(c) < fpmin) c = fpmin;
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < fpmin) d = fpmin;
    c = 1.0 + aa / c;
    if (std::fabs(c) < fpmin) c = fpmin;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) < 1e-16) break;
  }
  return h;
}

double BetaIncC(double a, double b, double x) {  // 1 - I_x(a, b), computed on the accurate side
  if (x <= 0.0) return 1.0;
  if (x >= 1.0) return 0.0;
  const double lbt = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log1p(-x);
  if (x < (a + 1.0) / (a + b + 2.0)) return 1.0 - std::exp(lbt) * BetaCF(a, b, x) / a;
  return std::exp(lbt) * BetaCF(b, a, 1.0 - x) / b;
}

// eps with G_D(-eps) = delta (Eq. 5): the upper 2 delta quantile of Beta(1/2, (D - 2) / 2), times D - 1, square root
// (scipy: sqrt((D - 1) * betainccinv(0.5, (D - 2) / 2, 2 delta))).
double EpsFor(int D, double delta) {
  const double a = 0.5, b = (D - 2) / 2.0, y = 2.0 * delta;
  double lo = 0.0, hi = 1.0;
  for (int it = 0; it < 200; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (BetaIncC(a, b, mid) > y) lo = mid; else hi = mid;
  }
  return std::sqrt((D - 1) * 0.5 * (lo + hi));
}

inline float Dist2(const float* a, const float* b, int d) {
  float s = 0.f;
#pragma omp simd reduction(+ : s)
  for (int i = 0; i < d; ++i) {
    const float t = a[i] - b[i];
    s += t * t;
  }
  return s;
}

// fast-scan of one block of 32 points: chunk h holds code groups 2h and 2h + 1 (4 bits each), byte j < 16 has point j's
// nibble of group 2h in its low half and point j + 16's in its high half, bytes 16..31 the same for group 2h + 1.
// luts[h]: lane 0 = the 8-bit LUT of group 2h, lane 1 = that of group 2h + 1. tot[i] = sum of point i's LUT values.
inline void ScanBlock(const uint8_t* codes, const __m256i* luts, int nch, uint32_t* tot) {
  const __m256i m4 = _mm256_set1_epi8(0x0F), z = _mm256_setzero_si256();
  for (int i = 0; i < 32; ++i) tot[i] = 0;
  for (int h0 = 0; h0 < nch; h0 += 256) {  // 256 chunks add at most 256 * 255 to a 16-bit lane
    const int h1 = std::min(nch, h0 + 256);
    __m256i a0 = z, a1 = z, a2 = z, a3 = z;
    for (int h = h0; h < h1; ++h) {
      const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + 32 * static_cast<size_t>(h)));
      const __m256i lo = _mm256_and_si256(c, m4);
      const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), m4);
      const __m256i rl = _mm256_shuffle_epi8(luts[h], lo);  // points 0..15 (lane 0: group 2h, lane 1: group 2h + 1)
      const __m256i rh = _mm256_shuffle_epi8(luts[h], hi);  // points 16..31
      a0 = _mm256_add_epi16(a0, _mm256_unpacklo_epi8(rl, z));  // points 0..7
      a1 = _mm256_add_epi16(a1, _mm256_unpackhi_epi8(rl, z));  // points 8..15
      a2 = _mm256_add_epi16(a2, _mm256_unpacklo_epi8(rh, z));  // points 16..23
      a3 = _mm256_add_epi16(a3, _mm256_unpackhi_epi8(rh, z));  // points 24..31
    }
    alignas(32) uint16_t t[4][16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(t[0]), a0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(t[1]), a1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(t[2]), a2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(t[3]), a3);
    for (int g = 0; g < 4; ++g)
      for (int i = 0; i < 8; ++i) tot[8 * g + i] += static_cast<uint32_t>(t[g][i]) + t[g][8 + i];
  }
}

// The index of pqr_build.py (storage order: partition, then x) plus the raw vectors copied into that order.
struct Index {
  int n = 0, d = 0, D = 0, N = 0;
  std::vector<int64_t> order, starts;
  std::vector<float> x;      // residual norm per point, sorted inside each partition
  std::vector<uint8_t> bits; // n * D / 8, the 1-bit code of all D coordinates (np.packbits order: first coordinate in bit 7)
  std::vector<float> P;      // D x D rotation, y = (q padded to D) P
  std::vector<float> cent;   // N x d centroids
  std::vector<float> raw;    // n * d raw vectors in storage order
  std::map<int, std::pair<const float*, const float*>> pref;  // prefix m -> (A row, B row), storage order
  std::vector<float> Abase, Bbase, Aext, Bext;
};

// The per-configuration data of stage 1 (prefix m1): fast-scan blocks per partition and four floats per point for the
// prefilter, all in units of sqrt(D) * S (S = <xbar, y> over the first m1 coordinates).
struct Stage1 {
  int m1 = 0, G = 0, nch = 0;
  std::vector<size_t> blk;      // first block of each partition
  std::vector<uint8_t> codes;   // blocks of nch * 32 bytes
  std::vector<float> Bs, us, x2, ws;  // threshold T = Bs + us (x2 + Phi^2 - r^2) - Phi f eps ws, storage order, padded
};

Stage1 MakeStage1(const Index& ix, int m1) {
  Stage1 s;
  s.m1 = m1;
  s.G = m1 / 4;
  s.nch = s.G / 2;
  const int nb = ix.D / 8;
  const double sq = std::sqrt(static_cast<double>(ix.D));
  s.blk.resize(ix.N + 1);
  size_t tot = 0;
  for (int p = 0; p < ix.N; ++p) {
    s.blk[p] = tot;
    tot += (ix.starts[p + 1] - ix.starts[p] + 31) / 32;
  }
  s.blk[ix.N] = tot;
  s.codes.assign(tot * s.nch * 32, 0);
  auto nib = [&](int64_t pos, int g) -> uint8_t {
    const uint8_t b = ix.bits[static_cast<size_t>(pos) * nb + g / 2];
    return g % 2 == 0 ? b >> 4 : b & 15;
  };
  for (int p = 0; p < ix.N; ++p) {
    const int64_t lo = ix.starts[p], hi = ix.starts[p + 1];
    for (size_t bk = s.blk[p]; bk < s.blk[p + 1]; ++bk) {
      const int64_t b0 = lo + 32 * static_cast<int64_t>(bk - s.blk[p]);
      uint8_t* out = &s.codes[bk * s.nch * 32];
      for (int h = 0; h < s.nch; ++h)
        for (int half = 0; half < 2; ++half)
          for (int j = 0; j < 16; ++j) {
            const int g = 2 * h + half;
            const uint8_t a = b0 + j < hi ? nib(b0 + j, g) : 0, c = b0 + j + 16 < hi ? nib(b0 + j + 16, g) : 0;
            out[32 * h + 16 * half + j] = static_cast<uint8_t>(a | (c << 4));
          }
    }
  }
  const size_t pad = static_cast<size_t>(ix.n) + 64;
  s.Bs.assign(pad, 0.f);
  s.us.assign(pad, 0.f);
  s.x2.assign(pad, 0.f);
  s.ws.assign(pad, 0.f);
  const float* A = ix.pref.at(m1).first;
  const float* B = ix.pref.at(m1).second;
  for (int64_t i = 0; i < ix.n; ++i) {
    const double xx = ix.x[i], a = A[i];
    if (xx == 0.0 || a <= 0.0) {  // passes untested
      s.Bs[i] = -1e30f;
      continue;
    }
    const double kap = std::sqrt(std::max(static_cast<double>(m1) / ix.D - a * a, 0.0)) / (std::max(a, 1e-30) * std::sqrt(ix.D - 1.0));
    s.Bs[i] = static_cast<float>(B[i] * sq);
    s.us[i] = static_cast<float>(a / (2.0 * xx) * sq);
    s.x2[i] = static_cast<float>(xx * xx);
    s.ws[i] = static_cast<float>(a * kap * sq);
  }
  return s;
}

struct QueryOut {
  std::vector<std::pair<float, int64_t>> top;  // (distance, id)
};

// One query of Algorithm 2. stages: {m1, D} or {D}, eps per stage.
class Searcher {
 public:
  Searcher(const Index& ix, const Stage1& s1, int k, int nprobe, double eps, bool two)
      : ix_(ix), s1_(s1), k_(k), nprobe_(nprobe), eps_(eps), two_(two) {
    y_.assign(ix.D, 0.f);
    lutb_.assign(static_cast<size_t>(ix.D / 8) * 256, 0.f);
    luts_.resize(s1.nch);
    phi_.resize(ix.N);
    parts_.resize(ix.N);
    sq_ = std::sqrt(static_cast<double>(ix.D));
    A1_ = ix.pref.at(s1.m1).first;
    B1_ = ix.pref.at(s1.m1).second;
    AD_ = ix.pref.at(ix.D).first;
    BD_ = ix.pref.at(ix.D).second;
  }

  void Run(const float* q, QueryOut* out) {
    out_ = out;
    out->top.clear();
    q_ = q;
    const int d = ix_.d, D = ix_.D, nb = D / 8;
    // y = P^T q (q padded with zeros to D)
    std::fill(y_.begin(), y_.end(), 0.f);
    for (int i = 0; i < d; ++i) {
      const float qi = q[i];
      const float* row = &ix_.P[static_cast<size_t>(i) * D];
      float* y = y_.data();
#pragma omp simd
      for (int j = 0; j < D; ++j) y[j] += qi * row[j];
    }
    // exact LUT per code byte: lutb[b][v] = sum over the byte's 8 coordinates of +y (bit set) or -y
    for (int b = 0; b < nb; ++b) {
      float* L = &lutb_[static_cast<size_t>(b) * 256];
      const float* yb = &y_[8 * b];
      float neg = 0.f;
      for (int i = 0; i < 8; ++i) neg -= yb[i];
      L[0] = neg;
      for (int v = 1; v < 256; ++v) {
        const int low = v & -v;
        const int t = __builtin_ctz(v);  // bit t <-> coordinate 8b + 7 - t
        L[v] = L[v ^ low] + 2.f * yb[7 - t];
      }
    }
    // 8-bit LUTs of stage 1 (16 entries per 4 coordinates), one step for all groups
    const int G = s1_.G;
    std::vector<float>& lf = lutf_;
    lf.resize(static_cast<size_t>(G) * 16);
    float step = 0.f;
    summin_ = 0.0;
    l1_ = 0.0;
    gmin_.resize(G);
    for (int g = 0; g < G; ++g) {
      const float* yg = &y_[4 * g];
      float mn = 1e30f, mx = -1e30f;
      for (int v = 0; v < 16; ++v) {
        float s = 0.f;
        for (int i = 0; i < 4; ++i) s += ((v >> (3 - i)) & 1) ? yg[i] : -yg[i];
        lf[16 * g + v] = s;
        mn = std::min(mn, s);
        mx = std::max(mx, s);
      }
      summin_ += mn;
      step = std::max(step, mx - mn);
      for (int i = 0; i < 4; ++i) l1_ += std::fabs(yg[i]);
      gmin_[g] = mn;
    }
    step = step > 0.f ? step / 255.f : 1.f;
    step_ = step;
    for (int h = 0; h < s1_.nch; ++h) {
      alignas(32) uint8_t t[32];
      for (int half = 0; half < 2; ++half) {
        const int g = 2 * h + half;
        for (int v = 0; v < 16; ++v) {
          const long qv = std::lrint((lf[16 * g + v] - gmin_[g]) / step);
          t[16 * half + v] = static_cast<uint8_t>(std::min(255L, std::max(0L, qv)));
        }
      }
      luts_[h] = _mm256_load_si256(reinterpret_cast<const __m256i*>(t));
    }
    slack_ = 0.5 * G * step;
    // partitions in increasing Phi
    for (int p = 0; p < ix_.N; ++p) {
      const float* c = &ix_.cent[static_cast<size_t>(p) * d];
      double s = 0.0;
#pragma omp simd reduction(+ : s)
      for (int i = 0; i < d; ++i) {
        const double t = static_cast<double>(c[i]) - q[i];
        s += t * t;
      }
      phi_[p] = std::sqrt(s);
      parts_[p] = p;
    }
    std::stable_sort(parts_.begin(), parts_.end(), [&](int a, int b) { return phi_[a] < phi_[b]; });
    for (int t = 0; t < ix_.N; ++t) {
      const int p = parts_[t];
      int64_t lo = ix_.starts[p], hi = ix_.starts[p + 1];
      if (hi == lo) continue;
      if (t < nprobe_) {
        for (int64_t pos = lo; pos < hi; ++pos) Exact(pos);
        continue;
      }
      const double ph = phi_[p];
      const double r = Radius();
      if (std::isfinite(r)) {
        const float* xs = &ix_.x[lo];
        const int64_t len = hi - lo;
        const int64_t a = std::lower_bound(xs, xs + len, ph - r, [](float v, double w) { return v < w; }) - xs;
        const int64_t b = std::upper_bound(xs, xs + len, ph + r, [](double w, float v) { return w < v; }) - xs;
        const int64_t plo = lo;
        lo = plo + a;
        hi = plo + b;
        if (hi <= lo) continue;
        if (ph > 0.0) {
          ScanRange(p, lo, hi, ph);
          continue;
        }
      }
      for (int64_t pos = lo; pos < hi; ++pos) Candidate(pos, ph);  // radius infinite at the start, or Phi = 0
    }
    out->top = heap_;
    std::sort(out->top.begin(), out->top.end());
    heap_.clear();
  }

 private:
  double Radius() const { return static_cast<int>(heap_.size()) >= k_ ? heap_.front().first : std::numeric_limits<double>::infinity(); }

  void Exact(int64_t pos) {
    const float dist = std::sqrt(Dist2(&ix_.raw[static_cast<size_t>(pos) * ix_.d], q_, ix_.d));
    Insert(dist, ix_.order[pos]);
  }
  void Insert(float dist, int64_t id) {
    if (static_cast<int>(heap_.size()) < k_) {
      heap_.emplace_back(dist, id);
      std::push_heap(heap_.begin(), heap_.end());
    } else if (std::make_pair(dist,id) < heap_.front()) {
      std::pop_heap(heap_.begin(), heap_.end());
      heap_.back() = {dist, id};
      std::push_heap(heap_.begin(), heap_.end());
    }
  }

  double SPrefix(int64_t pos, int b0, int b1) const {  // sqrt(D) * S over code bytes [b0, b1)
    const uint8_t* c = &ix_.bits[static_cast<size_t>(pos) * (ix_.D / 8)];
    double s = 0.0;
    for (int b = b0; b < b1; ++b) s += lutb_[static_cast<size_t>(b) * 256 + c[b]];
    return s;
  }

  // Eq. (9) at stage s (0 or 1) with radius rr, before the exact distance
  bool Passes(int64_t pos, int s, double S, double ph, double rr) const {
    const double xx = ix_.x[pos];
    const double A = s == 0 ? A1_[pos] : AD_[pos], B = s == 0 ? B1_[pos] : BD_[pos];
    if (xx == 0.0 || A <= 0.0 || !std::isfinite(rr)) return true;
    if (ph == 0.0) return xx <= rr;
    const int m = s == 0 ? s1_.m1 : ix_.D;
    const double kap = std::sqrt(std::max(static_cast<double>(m) / ix_.D - A * A, 0.0)) / (std::max(A, 1e-30) * std::sqrt(ix_.D - 1.0));
    const double rho = (S - B) / (ph * A);
    const double th = (xx * xx + ph * ph - rr * rr) / (2.0 * xx * ph);
    const double f = s == 0 ? std::min(1.0, rr / ph) : std::sqrt(std::max(0.0, 1.0 - std::pow(std::max(th, 0.0), 2)));
    return rho + f * kap * eps_ >= th;
  }

  void Candidate(int64_t pos, double ph) {
    const double rr = Radius();
    const int b1 = s1_.m1 / 8, nb = ix_.D / 8;
    const double s1 = SPrefix(pos, 0, b1);
    if (!Passes(pos, 0, s1 / sq_, ph, rr)) return;
    if (two_) {
      const double s2 = s1 + SPrefix(pos, b1, nb);
      if (!Passes(pos, 1, s2 / sq_, ph, rr)) return;
    }
    Exact(pos);
  }

  // stage 1 of the points [lo, hi) of partition p by fast-scan, then the exact tests of the points that pass
  void ScanRange(int p, int64_t lo, int64_t hi, double ph) {
    const int64_t sp = ix_.starts[p];
    const size_t bk0 = (lo - sp) / 32, bk1 = (hi - 1 - sp) / 32;
    alignas(32) uint32_t tot[32];
    alignas(32) float lhs[32];
    const float fsum = static_cast<float>(summin_ + slack_), fstep = step_;
    const float fl1 = static_cast<float>(l1_);
    for (size_t bk = bk0; bk <= bk1; ++bk) {
      ScanBlock(&s1_.codes[(s1_.blk[p] + bk) * s1_.nch * 32], luts_.data(), s1_.nch, tot);
      for (int i = 0; i < 32; ++i) lhs[i] = fsum + fstep * static_cast<float>(tot[i]);
      const int64_t b0 = sp + 32 * static_cast<int64_t>(bk);
      for (int g = 0; g < 4; ++g) {
        const int64_t p0 = b0 + 8 * g;
        if (p0 + 8 <= lo || p0 >= hi) continue;
        const double r = Radius();
        const double f = std::min(1.0, r / ph);
        const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        const __m256 c1 = _mm256_set1_ps(static_cast<float>(ph * ph - r * r));
        const __m256 c2 = _mm256_set1_ps(static_cast<float>(ph * f * eps_));
        const __m256 Bs = _mm256_loadu_ps(&s1_.Bs[p0]), us = _mm256_loadu_ps(&s1_.us[p0]);
        const __m256 x2 = _mm256_loadu_ps(&s1_.x2[p0]), ws = _mm256_loadu_ps(&s1_.ws[p0]);
        const __m256 tu = _mm256_mul_ps(us, _mm256_add_ps(x2, c1));
        const __m256 tw = _mm256_mul_ps(c2, ws);
        const __m256 T = _mm256_sub_ps(_mm256_add_ps(Bs, tu), tw);
        // rounding margin: the terms of T and the estimate in float, x2 + c1 counted before its cancellation
        const __m256 tm = _mm256_mul_ps(us, _mm256_add_ps(x2, _mm256_and_ps(c1, absm)));
        const __m256 mag = _mm256_add_ps(_mm256_add_ps(_mm256_and_ps(Bs, absm), tm),
                                         _mm256_add_ps(_mm256_and_ps(tw, absm), _mm256_set1_ps(fl1)));
        const __m256 L = _mm256_add_ps(_mm256_load_ps(&lhs[8 * g]), _mm256_mul_ps(_mm256_set1_ps(4e-6f), mag));
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(L, T, _CMP_GE_OQ));
        while (mask) {
          const int i = __builtin_ctz(mask);
          mask &= mask - 1;
          const int64_t pos = p0 + i;
          if (pos < lo || pos >= hi) continue;
          Candidate(pos, ph);
        }
      }
    }
  }

  const Index& ix_;
  const Stage1& s1_;
  const int k_, nprobe_;
  const double eps_;
  const bool two_;
  double sq_ = 1.0, summin_ = 0.0, slack_ = 0.0, l1_ = 0.0;
  float step_ = 1.f;
  const float *A1_ = nullptr, *B1_ = nullptr, *AD_ = nullptr, *BD_ = nullptr;
  const float* q_ = nullptr;
  QueryOut* out_ = nullptr;
  std::vector<float> y_, lutb_, lutf_, gmin_;
  std::vector<__m256i> luts_;
  std::vector<double> phi_;
  std::vector<int> parts_;
  std::vector<std::pair<float, int64_t>> heap_;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) Die("usage: pqr <data set> <index> <beta ...>");
  const bench::Data data(argv, false);
  const std::string idx = argv[2], info = ReadText(idx + "/info.json");
  constexpr int k = 50;
  Index ix;
  ix.n = static_cast<int>(JsonInt(info, "n"));
  ix.d = static_cast<int>(JsonInt(info, "d"));
  ix.D = static_cast<int>(JsonInt(info, "D"));
  ix.N = static_cast<int>(JsonInt(info, "N"));
  if (ix.n != data.n || ix.d != data.d) Die("index and data disagree on n or d");
  std::vector<size_t> sh;
  ix.order = LoadNpy<int64_t>(idx + "/order.npy", "<i8", &sh);
  ix.starts = LoadNpy<int64_t>(idx + "/starts.npy", "<i8", &sh);
  ix.x = LoadNpy<float>(idx + "/x.npy", "<f4", &sh);
  ix.bits = LoadNpy<uint8_t>(idx + "/bits.npy", "|u1", &sh);
  if (sh.size() != 2 || static_cast<int>(sh[1]) != ix.D / 8) Die("bits.npy shape");
  ix.P = LoadNpy<float>(idx + "/P.npy", "<f4", &sh);
  ix.cent = LoadNpy<float>(idx + "/cent.npy", "<f4", &sh);
  ix.Abase = LoadNpy<float>(idx + "/A.npy", "<f4", &sh);
  ix.Bbase = LoadNpy<float>(idx + "/B.npy", "<f4", &sh);
  const std::vector<int> prefixes = JsonInts(info, "prefixes");
  for (size_t j = 0; j < prefixes.size(); ++j)
    ix.pref[prefixes[j]] = {&ix.Abase[j * static_cast<size_t>(ix.n)], &ix.Bbase[j * static_cast<size_t>(ix.n)]};
  if (!ix.pref.count(ix.D)) Die("no coefficients for the full code");
  std::vector<int64_t> place(ix.n);
  for (int64_t pos = 0; pos < ix.n; ++pos) place[ix.order[pos]] = pos;
  ix.raw.resize(static_cast<size_t>(ix.n) * ix.d);  // the vectors in storage order
  std::ifstream base(data.folder + "/base.bin", std::ios::binary);
  for (int i = 0; i < ix.n; ++i)
    if (!base.read(reinterpret_cast<char*>(&ix.raw[static_cast<size_t>(place[i]) * ix.d]), ix.d * sizeof(float))) Die("base.bin");

  int setting = 0;
  for (int a = 3; a < argc; ++a)
    for (const auto& [m1, coefficients] : ix.pref) {
      const Stage1 s1 = MakeStage1(ix, m1);
      const bool two = m1 < ix.D;
      const double eps = EpsFor(ix.D, std::atof(argv[a]) / (two ? 2 : 1));
      for (int nprobe : {0, 1}) {
        Searcher searcher(ix, s1, k, nprobe, eps, two);
        QueryOut found;
        for (int pass = 0; pass < 4; ++pass)  // the first one warms up
          for (int q = 0; q < data.nq; ++q) {
            const auto start = bench::Clock::now();
            searcher.Run(data.query(q), &found);
            const double ms = 1000 * bench::elapsed(start);
            std::vector<int64_t> ids;
            for (const auto& [distance, id] : found.top) ids.push_back(id);
            if (pass) bench::emit(setting, q, ms, ids);
          }
        std::fflush(stdout);
        ++setting;
      }
    }
}
