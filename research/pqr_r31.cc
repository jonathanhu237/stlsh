// Round 31 AVX2 comparison. The heap key uses the original ID.
// The full scan uses a single stage and a radius independent error factor.
// A separate empirical run ranks all estimates without exact reranking.
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double Sec(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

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

std::vector<double> SplitDoubles(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stod(t));
  return v;
}

template <typename T>
std::vector<T> ReadBin(const std::string& path, size_t count) {
  std::vector<T> v(count);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T))))
    Die("cannot read " + path);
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
// (scipy: sqrt((D - 1) * betainccinv(0.5, (D - 2) / 2, 2 delta)), as pqr_disk.py).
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

struct Stats {
  double mean, p50, p99, rec, minrec, below99, below95;
};

Stats Summarize(const std::vector<double>& ms, const std::vector<double>& rec) {
  Stats s{};
  const size_t n = rec.size();
  std::vector<double> t = ms;
  std::sort(t.begin(), t.end());
  s.mean = std::accumulate(t.begin(), t.end(), 0.0) / t.size();
  s.p50 = t[t.size() / 2];
  s.p99 = t[std::min(t.size() - 1, static_cast<size_t>(std::ceil(0.99 * t.size())) - 1)];
  s.rec = std::accumulate(rec.begin(), rec.end(), 0.0) / n;
  s.minrec = *std::min_element(rec.begin(), rec.end());
  for (double r : rec) {
    s.below99 += r < 0.99 - 1e-9 ? 1.0 / n : 0.0;
    s.below95 += r < 0.95 - 1e-9 ? 1.0 / n : 0.0;
  }
  return s;
}

// The index of pqr_disk.py (storage order: partition, then x) plus the raw vectors copied into that order.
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

struct Audit {
  bool enabled = false, oracle = false;
  int page = 0;
  long clipped = 0, scalar = 0, filtered = 0, ranges = 0;
  double rotate = 0, lookup = 0;
  std::vector<uint8_t> first, suffix, raw;

  void mark(std::vector<uint8_t>& v, long lo, long hi, long stride) {
    if (hi <= lo) return;
    long begin = lo*stride/page, end = ((hi*stride-1)/page)+1;
    if (end > long(v.size())) v.resize(end);
    std::fill(v.begin()+begin, v.begin()+end, 1);
  }
  long pages(const std::vector<uint8_t>& v) const {
    return std::count(v.begin(), v.end(), 1);
  }
};

struct QueryOut {
  std::vector<std::pair<float, int64_t>> top;  // (distance, original ID)
  long exact = 0, tested = 0, cand = 0, stage2 = 0;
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

  int scan = 0;
  Audit audit;
  void Run(const float* q, QueryOut* out) {
    const auto t0 = audit.enabled ? Clock::now() : Clock::time_point{};
    out_ = out;
    out->top.clear();
    out->exact = out->tested = out->cand = out->stage2 = 0;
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
    const auto t1 = audit.enabled ? Clock::now() : Clock::time_point{};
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
    if (audit.enabled) {
      audit.rotate = Sec(t0, t1);
      audit.lookup = Sec(t1, Clock::now());
    }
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
      if (scan) {
        out_->tested += hi-lo;
        if (scan == 1 && ph>0 && std::isfinite(r)) ScanRange(p,lo,hi,ph);
        else for (int64_t pos=lo; pos<hi; ++pos) Candidate(pos,ph);
        continue;
      }
      if (std::isfinite(r)) {
        const float* xs = &ix_.x[lo];
        const int64_t len = hi - lo;
        const int64_t a = std::lower_bound(xs, xs + len, ph - r, [](float v, double w) { return v < w; }) - xs;
        const int64_t b = std::upper_bound(xs, xs + len, ph + r, [](double w, float v) { return w < v; }) - xs;
        const int64_t plo = lo;
        lo = plo + a;
        hi = plo + b;
        if (audit.enabled) {
          audit.clipped += len-(hi-lo);
          ++audit.ranges;
          if (audit.oracle) {
            for (int64_t i=plo; i<plo+len; ++i) {
              if ((std::abs(double(ix_.x[i])-ph)<=r) != (i>=lo && i<hi))
                Die("range and scalar comparison disagree");
            }
          }
        }
        if (hi <= lo) continue;
        out_->tested += hi - lo;
        if (audit.enabled) audit.mark(audit.first,lo,hi,s1_.m1/8+8);
        if (ph > 0.0) {
          ScanRange(p, lo, hi, ph);
          continue;
        }
      } else {
        if (audit.enabled) audit.mark(audit.first,lo,hi,s1_.m1/8+8);
        out_->tested += hi - lo;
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
    ++out_->exact;
    if (audit.enabled) {
      int64_t pg=pos/(audit.page/(4*ix_.d));
      if (pg>=int64_t(audit.raw.size())) audit.raw.resize(pg+1);
      audit.raw[pg]=1;
    }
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

  // Eq. (9) at stage s (0 or 1) with radius rr, as pqr_disk.py's passes()
  bool Passes(int64_t pos, int s, double S, double ph, double rr) const {
    const double xx = ix_.x[pos];
    const double A = s == 0 ? A1_[pos] : AD_[pos], B = s == 0 ? B1_[pos] : BD_[pos];
    if (xx == 0.0 || A <= 0.0 || !std::isfinite(rr)) return true;
    if (ph == 0.0) return xx <= rr;
    const int m = s == 0 ? s1_.m1 : ix_.D;
    const double kap = std::sqrt(std::max(static_cast<double>(m) / ix_.D - A * A, 0.0)) / (std::max(A, 1e-30) * std::sqrt(ix_.D - 1.0));
    const double rho = (S - B) / (ph * A);
    const double th = (xx * xx + ph * ph - rr * rr) / (2.0 * xx * ph);
    const double f = scan ? 1.0 : s == 0 ? std::min(1.0, rr / ph) : std::sqrt(std::max(0.0, 1.0 - std::pow(std::max(th, 0.0), 2)));
    return rho + f * kap * eps_ >= th;
  }

  void Candidate(int64_t pos, double ph) {
    const double rr = Radius();
    const int b1 = s1_.m1 / 8, nb = ix_.D / 8;
    if (audit.enabled) ++audit.scalar;
    const double s1 = SPrefix(pos, 0, b1);
    if (scan == 2) {
      const double x=ix_.x[pos], a=A1_[pos];
      double est=x*x+ph*ph;
      if (x>0 && a>0) est-=2*x*(s1/sq_-B1_[pos])/a;
      Insert(std::sqrt(std::max(0.,est)),ix_.order[pos]);
      return;
    }
    if (!Passes(pos, 0, s1 / sq_, ph, rr)) return;
    if (two_) {
      ++out_->stage2;
      if (audit.enabled) audit.mark(audit.suffix,pos,pos+1,(ix_.D-s1_.m1)/8+8);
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
        const double f = scan ? 1.0 : std::min(1.0, r / ph);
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
        if (audit.oracle) {
          for (int i=0; i<8; ++i) {
            auto pos=p0+i;
            if (pos<lo || pos>=hi || (mask&(1<<i))) continue;
            ++audit.filtered;
            if (Passes(pos,0,SPrefix(pos,0,s1_.m1/8)/sq_,ph,r))
              Die("SIMD excluded a scalar survivor");
          }
        }
        while (mask) {
          const int i = __builtin_ctz(mask);
          mask &= mask - 1;
          const int64_t pos = p0 + i;
          if (pos < lo || pos >= hi) continue;
          ++out_->cand;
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
  std::map<std::string, std::string> opt;
  for (int i = 1; i + 1 < argc; i += 2) opt[std::string(argv[i]).substr(2)] = argv[i + 1];
  auto get = [&](const std::string& key, const std::string& dflt) { return opt.count(key) ? opt[key] : dflt; };
  const std::string dir = get("data", ""), idx = get("idx", "");
  if (dir.empty() || idx.empty()) Die("usage: pqr_time_<tag> --data DIR --idx DIR [--k 50 --beta 0.01,0.1 --m1 ... --nprobe 0,1 --passes 3 --set NAME --out FILE]");
  const int k = std::stoi(get("k", "50"));
  const int passes = std::stoi(get("passes", "3"));
  const std::vector<double> betas = SplitDoubles(get("beta", "0.01,0.1"));
  const std::vector<double> m1s = SplitDoubles(get("m1", "64,128,256,512,1024,2048,0"));
  const std::vector<double> nprobes = SplitDoubles(get("nprobe", "0,1"));
  const std::string set = get("set", "");
  const auto t_load = Clock::now();

  const std::string meta = ReadText(dir + "/metadata.json");
  const int n = static_cast<int>(JsonInt(meta, "num_points_in_base")), d = static_cast<int>(JsonInt(meta, "num_dimensions"));
  int nq = static_cast<int>(JsonInt(meta, "num_queries"));
  const int kgt = static_cast<int>(JsonInt(meta, "k"));
  const std::string info = ReadText(idx + "/info.json");
  Index ix;
  ix.n = static_cast<int>(JsonInt(info, "n"));
  ix.d = static_cast<int>(JsonInt(info, "d"));
  ix.D = static_cast<int>(JsonInt(info, "D"));
  ix.N = static_cast<int>(JsonInt(info, "N"));
  if (ix.n != n || ix.d != d) Die("index and data disagree on n or d");
  std::vector<size_t> sh;
  ix.order = LoadNpy<int64_t>(idx + "/order.npy", "<i8", &sh);
  ix.starts = LoadNpy<int64_t>(idx + "/starts.npy", "<i8", &sh);
  ix.x = LoadNpy<float>(idx + "/x.npy", "<f4", &sh);
  ix.bits = LoadNpy<uint8_t>(idx + "/bits.npy", "|u1", &sh);
  if (sh.size() != 2 || static_cast<int>(sh[1]) != ix.D / 8) Die("bits.npy shape");
  ix.P = LoadNpy<float>(idx + "/P.npy", "<f4", &sh);
  ix.cent = LoadNpy<float>(idx + "/cent.npy", "<f4", &sh);
  const std::vector<int> pb = JsonInts(info, "prefixes"), pe = JsonInts(info, "ext");
  ix.Abase = LoadNpy<float>(idx + "/A.npy", "<f4", &sh);
  ix.Bbase = LoadNpy<float>(idx + "/B.npy", "<f4", &sh);
  for (size_t j = 0; j < pb.size(); ++j)
    ix.pref[pb[j]] = {&ix.Abase[j * static_cast<size_t>(n)], &ix.Bbase[j * static_cast<size_t>(n)]};
  if (!pe.empty()) {
    ix.Aext = LoadNpy<float>(idx + "/A_ext.npy", "<f4", &sh);
    ix.Bext = LoadNpy<float>(idx + "/B_ext.npy", "<f4", &sh);
    for (size_t j = 0; j < pe.size(); ++j)
      if (!ix.pref.count(pe[j])) ix.pref[pe[j]] = {&ix.Aext[j * static_cast<size_t>(n)], &ix.Bext[j * static_cast<size_t>(n)]};
  }
  if (!ix.pref.count(ix.D)) Die("no coefficients for the full code");
  // raw vectors in storage order (base.bin mapped, copied row by row)
  {
    const std::string path = dir + "/base.bin";
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) Die("cannot open " + path);
    const size_t bytes = static_cast<size_t>(n) * d * sizeof(float);
    void* mp = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED) Die("cannot map " + path);
    const float* base = static_cast<const float*>(mp);
    ix.raw.resize(static_cast<size_t>(n) * d);
    for (int64_t pos = 0; pos < n; ++pos)
      std::memcpy(&ix.raw[static_cast<size_t>(pos) * d], &base[static_cast<size_t>(ix.order[pos]) * d], d * sizeof(float));
    munmap(mp, bytes);
    close(fd);
  }
  nq = std::min(nq, std::stoi(get("queries", std::to_string(nq))));
  const auto queries = ReadBin<float>(dir + "/queries.bin", static_cast<size_t>(nq) * d);
  const auto gt = ReadBin<uint32_t>(dir + "/ground_truth.bin", static_cast<size_t>(nq) * kgt * 2);
  std::vector<std::vector<uint32_t>> tids(nq);
  std::vector<double> kth(nq);
  for (int q = 0; q < nq; ++q) {
    for (int i = 0; i < k; ++i) tids[q].push_back(gt[(static_cast<size_t>(q) * kgt + i) * 2 + 1]);
    std::sort(tids[q].begin(), tids[q].end());
    float kd;
    std::memcpy(&kd, &gt[(static_cast<size_t>(q) * kgt + k - 1) * 2], 4);
    kth[q] = kd;
  }
  const double load_s = Sec(t_load, Clock::now());
  std::fprintf(stderr, "pqr %s n=%d d=%d D=%d N=%d nq=%d load %.1fs\n", set.c_str(), n, d, ix.D, ix.N, nq, load_s);

  FILE* out = std::fopen(get("out", "/dev/stdout").c_str(), "a");
  const bool emit = get("answers", "0") == "1";
  int setting = 0;
  const int scan=std::stoi(get("scan","0"));
  const int page=std::stoi(get("page","0"));
  const bool oracle=get("oracle","0")=="1";
  const int warm=std::stoi(get("warm","1"));
  if (scan && (m1s!=std::vector<double>{0} || nprobes!=std::vector<double>{0}))
    Die("the full scan requires m1 and nprobe equal to zero");
  std::vector<int> mlist;
  for (double v : m1s) {
    int m = static_cast<int>(v);
    if (m <= 0 || m >= ix.D) m = ix.D;
    if (std::find(mlist.begin(), mlist.end(), m) == mlist.end()) mlist.push_back(m);
  }
  for (int m1 : mlist) {
    if (!ix.pref.count(m1) || m1 % 8 != 0) {
      std::fprintf(stderr, "skip m1=%d: no coefficients for this prefix\n", m1);
      continue;
    }
    const auto t_prep = Clock::now();
    const Stage1 s1 = MakeStage1(ix, m1);
    const double prep_s = Sec(t_prep, Clock::now());
    const bool two = m1 < ix.D;
    const int L = two ? 2 : 1;
    for (double beta : betas) {
      const double eps = EpsFor(ix.D, beta / L);
      for (double npv : nprobes) {
        const int nprobe = static_cast<int>(npv);
        Searcher se(ix, s1, k, nprobe, eps, two);
        se.scan=scan;
        std::vector<std::vector<double>> tm(nq);
        std::vector<double> rec(nq), recd(nq);
        std::vector<long> nex(nq);
        double tested = 0, cand = 0, st2 = 0;
        QueryOut qo;
        for (int ps = -warm; ps < passes; ++ps)
          for (int q = 0; q < nq; ++q) {
            const auto t0 = Clock::now();
            se.Run(&queries[static_cast<size_t>(q) * d], &qo);
            const auto t1 = Clock::now();
            if (ps<0) continue;
            tm[q].push_back(1e3 * Sec(t0, t1));
            if (emit) {
              std::printf("R31 %d %d %d %.9f %ld",setting,ps,q,tm[q].back(),qo.exact);
              for (auto entry:qo.top) std::printf(" %ld",long(entry.second));
              std::puts("");
            }
            if (ps == 0) {
              int hit = 0, hitd = 0;
              for (const auto& [dist, id] : qo.top) {
                hit += std::binary_search(tids[q].begin(), tids[q].end(), static_cast<uint32_t>(id));
                hitd += dist <= kth[q] * (1 + 1e-6);
              }
              rec[q] = static_cast<double>(hit) / k;
              recd[q] = static_cast<double>(hitd) / k;
              nex[q] = qo.exact;
              tested += qo.tested;
              cand += qo.cand;
              st2 += qo.stage2;
            }
          }
        if (page) for (int q=0; q<nq; ++q) {
          se.audit = Audit{};
          auto &v=se.audit;
          v.page=page;
          v.enabled=true;
          v.oracle=oracle;
          se.Run(&queries[size_t(q)*d],&qo);
          if (qo.exact!=nex[q] || (scan && qo.tested!=n)) Die("diagnostic mismatch");
          std::printf("AUDIT %d %d %ld %ld %ld %ld %ld %ld %ld %ld %ld %.9f %.9f\n",
                      setting,q,v.ranges,v.clipped,v.scalar,qo.stage2,qo.exact,v.filtered,
                      v.pages(v.first),v.pages(v.suffix),v.pages(v.raw),v.rotate*1000,v.lookup*1000);
        }
        std::vector<double> ms(nq);
        for (int q = 0; q < nq; ++q) {
          std::sort(tm[q].begin(), tm[q].end());
          ms[q] = tm[q][tm[q].size() / 2];
        }
        const Stats s = Summarize(ms, rec);
        const double rd = std::accumulate(recd.begin(), recd.end(), 0.0) / nq;
        const double ex = std::accumulate(nex.begin(), nex.end(), 0.0) / nq;
        std::fprintf(out,
                     "{\"set\": \"%s\", \"method\": \"pqr\", \"beta\": %g, \"m1\": %d, \"D\": %d, \"stages\": %d, \"nprobe\": %d, "
                     "\"eps\": %.6f, \"k\": %d, \"passes\": %d, \"ms\": %.4f, \"ms_p50\": %.4f, \"ms_p99\": %.4f, "
                     "\"recall\": %.5f, \"recall_dist\": %.5f, \"min_recall\": %.3f, \"below_099\": %.3f, \"below_095\": %.3f, "
                     "\"exact\": %.1f, \"tested\": %.1f, \"cand\": %.1f, \"stage2\": %.1f, \"prep_s\": %.2f, \"load_s\": %.1f, "
                     "\"q_recall\": [",
                     set.c_str(), beta, m1, ix.D, L, nprobe, eps, k, passes, s.mean, s.p50, s.p99, s.rec, rd, s.minrec,
                     s.below99, s.below95, ex, tested / nq, cand / nq, st2 / nq, prep_s, load_s);
        for (int q = 0; q < nq; ++q) std::fprintf(out, "%s%.3f", q ? ", " : "", rec[q]);
        std::fprintf(out, "], \"q_ms\": [");
        for (int q = 0; q < nq; ++q) std::fprintf(out, "%s%.4f", q ? ", " : "", ms[q]);
        std::fprintf(out, "], \"q_exact\": [");
        for (int q = 0; q < nq; ++q) std::fprintf(out, "%s%ld", q ? ", " : "", nex[q]);
        std::fprintf(out, "]}\n");
        ++setting;
        std::fflush(out);
        std::fprintf(stderr, "beta %g m1 %d nprobe %d eps %.4f ms %.3f recall %.4f (dist %.4f) min %.2f exact %.1f cand %.1f\n",
                     beta, m1, nprobe, eps, s.mean, s.rec, rd, s.minrec, ex, cand / nq);
      }
    }
  }
  std::fclose(out);
  return 0;
}
