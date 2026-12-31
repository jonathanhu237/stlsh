// Writes the threshold tables of the sign test.
//
//   make_tables <folder> [--alpha 0.01,0.005,0.001] [law ...]
//
// A law is a name and a number of signs t: count192 (the exact randomized test of STLSH), and for the ablation study hoeff192 and kl192 (Hoeffding and
// Chernoff bounds) and ord192 (the first t directions instead of the t strongest). Default: count with t = 128, 192, 256, 384, 512, 768, 1024.
//
// The law. Let z be the query and s the largest |g . z| / |z| of the directions that were not chosen. Given s, the chosen directions are independent,
// and each mismatches a point at cosine r with probability
//   p(s, r) = P(sign differs | |g . z| / |z| > s) = [arccos(r) / (2 pi) - int_0^s phi(h) Phi(-r h / sqrt(1 - r^2)) dh] / P(N(0, 1) > s),
// so the number of mismatches is binomial with t trials. The program computes an upper bound on p for every cell of s and every cosine of the grid,
// with outward rounding (MPFR), and then the thresholds of the randomized test: a count C with a uniform u in 0..15 is rejected if
//   P(X > C) (1 - (u + 1) / 16) + P(X >= C) (u + 1) / 16 < alpha,  X binomial with that p.
// Entry (cell of s, C, u) of <folder>/<law>-<alpha in millionths>.bin (uint16) is the first cosine of the grid that rejects the count, or 1 if none
// does. No smaller cosine of the grid rejects it, so the entry bounds the cosines that the test keeps.
#include <mpfr.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "../src/law.h"
#include "dataset.h"

namespace {

using stlsh::kCosines;
using stlsh::kCuts;
using stlsh::kCutSteps;
using stlsh::kLevels;
using stlsh::kZeroCosine;
using Wide = long double;

constexpr int kMesh = 2048;           // steps of the integral per unit of h
constexpr int kLastCut = kCuts / kCutSteps;
constexpr double kTailRoom = 1e-9;    // added to every tail in double precision, far above its rounding error

void Require(bool ok, const char* what) {
  if (!ok) std::fprintf(stderr, "make_tables: %s\n", what), std::exit(1);
}
double Up(double a) { return std::nextafter(a, INFINITY); }
double Down(double a) { return std::nextafter(a, -INFINITY); }
double RoundUp(double p) { return std::min(1., std::ceil(std::max(0., p) * 0x1p40) * 0x1p-40); }

struct Real {
  mpfr_t x;
  explicit Real(long a = 0) { mpfr_init2(x, 80), Set(a); }
  Real(const Real&) = delete;
  ~Real() { mpfr_clear(x); }
  void Set(long a) { mpfr_set_si(x, a, MPFR_RNDD); }
};

std::vector<double> selected(size_t(kCuts) * kCosines);  // upper bound on p(s, r) in the cell of s
double ordinary[kCosines];                               // on arccos(r) / pi, the law without a selection
double density[kMesh * kLastCut + 1];                    // the normal density, rounded down
double tail[kCuts + 1];                                  // P(N(0, 1) > cut), rounded down

void Constants() {
  Real a, b, c, pi, two(2), scale(2L * kMesh * kMesh), width(kCutSteps);
  mpfr_const_pi(pi.x, MPFR_RNDU);
  mpfr_mul(a.x, two.x, pi.x, MPFR_RNDU);
  mpfr_sqrt(a.x, a.x, MPFR_RNDU);
  for (long i = 0; i <= kMesh * kLastCut; ++i) {
    b.Set(-i * i);
    mpfr_div(b.x, b.x, scale.x, MPFR_RNDD);
    mpfr_exp(b.x, b.x, MPFR_RNDD);
    mpfr_div(c.x, b.x, a.x, MPFR_RNDD);
    density[i] = mpfr_get_d(c.x, MPFR_RNDD);
  }
  mpfr_sqrt(a.x, two.x, MPFR_RNDD);
  for (int i = 0; i <= kCuts; ++i) {
    b.Set(i);
    mpfr_div(b.x, b.x, width.x, MPFR_RNDU);
    mpfr_div(b.x, b.x, a.x, MPFR_RNDU);
    mpfr_erfc(b.x, b.x, MPFR_RNDD);
    tail[i] = mpfr_get_d(b.x, MPFR_RNDD) * .5;
  }
}

void Integrate(int g) {
  const int n = g - kZeroCosine;  // the cosine is n / 500
  if (g == kCosines - 1) return;  // cosine 1: no mismatch
  Real a(n), b(500), p, pi, h, scale(kMesh);
  mpfr_div(p.x, a.x, b.x, MPFR_RNDD);
  mpfr_acos(p.x, p.x, MPFR_RNDU);
  mpfr_const_pi(pi.x, MPFR_RNDD);
  mpfr_div(p.x, p.x, pi.x, MPFR_RNDU);
  const double all = mpfr_get_d(p.x, MPFR_RNDU);
  ordinary[g] = RoundUp(all);
  b.Set(2L * (500 * 500 - n * n));
  mpfr_sqrt(b.x, b.x, n < 0 ? MPFR_RNDU : MPFR_RNDD);
  mpfr_div(a.x, a.x, b.x, MPFR_RNDU);
  mpfr_div(a.x, a.x, scale.x, MPFR_RNDU);
  // Simpson's rule from 0 to 3 with steps of 1/2048. The fourth derivative stays below 13,900 for every cosine of the grid, so the error of every
  // prefix is below 1.4e-11, and the guard covers it.
  constexpr double kGuard = 1.3e-10;
  std::vector<double> rest(kCuts + 1);  // half of arccos(r) / pi minus the integral up to the cut
  rest[0] = all * .5;
  double sum = 0, previous = density[0] * .5;
  for (int i = 1; i <= kLastCut * kMesh; ++i) {
    h.Set(i);
    mpfr_mul(p.x, a.x, h.x, MPFR_RNDU);
    mpfr_erfc(p.x, p.x, MPFR_RNDD);
    const double f = std::max(0., Down(mpfr_get_d(p.x, MPFR_RNDD) * .5 * density[i]));
    sum = Down(sum + ((i & 1) ? 4 : 1) * f);
    if (i & 1) continue;
    sum = Down(sum + previous);
    previous = f;
    if (i % (kMesh / kCutSteps) == 0) rest[i / (kMesh / kCutSteps)] = Up(Up(rest[0] - Down(sum / (3 * kMesh))) + kGuard);
  }
  for (int i = 0; i < kCuts; ++i) {
    const int end = i + (n < 0);  // p falls with s for a positive cosine and grows for a negative one
    selected[size_t(i) * kCosines + g] = RoundUp(Up(rest[end] / tail[end]));
  }
}

// The binomial distribution, by squaring in double precision and by ratios from the mode in extended precision.
std::vector<double> Product(const std::vector<double>& a, const std::vector<double>& b) {
  std::vector<double> c(a.size() + b.size() - 1);
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] != 0)
      for (size_t j = 0; j < b.size(); ++j) c[i + j] += a[i] * b[j];
  return c;
}
std::vector<double> BinomialBySquaring(double p, int n) {
  std::vector<double> a{1 - p, p}, b{1};
  while (n) {
    if (n & 1) b = Product(b, a);
    n /= 2;
    if (n) a = Product(a, a);
  }
  return b;
}
std::vector<Wide> BinomialByRatios(Wide p, int n) {
  const int mode = std::min(n, int((n + 1) * p));
  std::vector<Wide> q(n + 1);
  q[mode] = 1;
  for (int i = mode; i > 0; --i) q[i - 1] = q[i] * i * (1 - p) / ((n - i + 1) * p);
  for (int i = mode; i < n; ++i) q[i + 1] = q[i] * (n - i) * p / ((i + 1) * (1 - p));
  Wide sum = 0;
  for (Wide v : q) sum += v;
  for (Wide& v : q) v /= sum;
  return q;
}

// The first count that a concentration bound rejects at mismatch probability p, t + 1 if none.
int FirstRejected(bool chernoff, double p, int t, double alpha) {
  const double log_alpha = Up(std::log(Up(1 / alpha)));
  if (!chernoff) return int(std::min(double(t + 1), std::floor(Up(Up(p + Up(std::sqrt(Up(log_alpha / (2 * t))))) * t)) + 1));
  for (int c = 0; c <= t; ++c) {
    const Wide q = Wide(c) / t, r = p;
    if (q <= r) continue;
    Wide divergence = q * logl(q / r);
    if (q < 1) divergence += (1 - q) * logl((1 - q) / (1 - r));
    if (Wide(t) * divergence * (1 - 1e-12L) - 1e-12L > Wide(log_alpha)) return c;
  }
  return t + 1;
}

void WriteTables(const std::string& folder, const std::string& law, int t, const std::vector<int>& levels) {
  const auto start = std::chrono::steady_clock::now();
  const size_t count = levels.size();
  std::vector<std::vector<uint16_t>> table(count, std::vector<uint16_t>(size_t(kCuts) * (t + 1) * kLevels, kCosines - 1));
#pragma omp parallel for schedule(dynamic)
  for (int cut = 0; cut < kCuts; ++cut) {
    std::vector<int> last(count * kLevels, t + 1);  // per level and u: every smaller count is not yet rejected
    for (int g = 0; g < kCosines; ++g) {
      const double p = law == "ord" ? ordinary[g] : selected[size_t(cut) * kCosines + g];
      std::vector<double> q = BinomialBySquaring(p, t);
      std::vector<Wide> z = BinomialByRatios(p, t);
      q.push_back(0), z.push_back(0);
      for (int i = t; i >= 0; --i) {
        q[i] += q[i + 1], z[i] += z[i + 1];
        Require(std::abs(double(q[i] - z[i])) < 1e-11, "the two binomial tails differ");
      }
      for (size_t l = 0; l < count; ++l) {
        const double alpha = levels[l] / 1e6;
        int c = t;
        while (q[c] + kTailRoom < alpha) --c;
        const int bound = law == "hoeff" || law == "kl" ? FirstRejected(law == "kl", p, t, alpha) : -1;
        for (int u = 1; u <= kLevels; ++u) {
          const auto level_at = [&](const auto& tails, int k) { return tails[k + 1] * (1 - u / 16.L) + tails[k] * (u / 16.L); };
          int first = bound;
          if (bound < 0) first = c + (q[c + 1] * (1 - u / 16.) + q[c] * (u / 16.) + kTailRoom >= alpha);
          if (first <= t) Require(level_at(z, first) < alpha, "a rejected count above the level");
          // The rejected counts only grow in number with the cosine, so the first cosine that rejects a count is found once.
          int& before = last[l * kLevels + u - 1];
          while (before > first) table[l][(size_t(cut) * (t + 1) + --before) * kLevels + u - 1] = uint16_t(g);
        }
      }
    }
  }
  for (size_t l = 0; l < count; ++l) {
    const std::string path = folder + "/" + law + std::to_string(t) + "-" + std::to_string(levels[l]) + ".bin";
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(table[l].data()), std::streamsize(table[l].size() * sizeof(uint16_t)));
    out.close();
    Require(bool(out), "cannot write a table");
  }
  std::printf("%s%d: %.1f s\n", law.c_str(), t, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) try {
  static_assert(std::numeric_limits<Wide>::digits >= 64, "needs the extended precision of x86");
  Require(argc >= 2, "usage: make_tables <folder> [--alpha 0.01,0.005,0.001] [law ...]");
  std::vector<int> levels{10000, 5000, 1000};
  std::vector<std::string> laws;
  for (int i = 2; i < argc; ++i) {
    if (std::string(argv[i]) != "--alpha") {
      laws.push_back(argv[i]);
      continue;
    }
    Require(++i < argc, "--alpha needs values");
    levels = Levels(argv[i]);
  }
  std::error_code error;
  std::filesystem::create_directories(argv[1], error);
  Require(std::filesystem::is_directory(argv[1], error), "cannot make the folder of the tables");
  if (laws.empty())
    for (int t : {128, 192, 256, 384, 512, 768, 1024}) laws.push_back("count" + std::to_string(t));
  std::vector<std::pair<std::string, int>> tests;
  for (const std::string& law : laws) {
    const size_t at = law.find_first_of("0123456789");
    const std::string name = law.substr(0, at);
    Require(at != std::string::npos && (name == "count" || name == "hoeff" || name == "kl" || name == "ord"), "a law is count, hoeff, kl or ord with t");
    const std::string digits = law.substr(at);
    const int t = digits.size() <= 4 && digits.find_first_not_of("0123456789") == std::string::npos ? std::stoi(digits) : 0;
    Require(t >= 128 && t <= 1024 && t % 8 == 0, "t is not a multiple of 8 from 128 to 1024");
    tests.emplace_back(name, t);
  }
  Constants();
#pragma omp parallel for schedule(dynamic)
  for (int g = 0; g < kCosines; ++g) Integrate(g);
  for (const auto& [name, t] : tests) WriteTables(argv[1], name, t, levels);
} catch (const std::exception& e) {
  std::fprintf(stderr, "make_tables: %s\n", e.what());
  return 1;
}
