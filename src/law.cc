#include "law.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace stlsh {

double NormalUpper(double p) {
  if (p >= 0.5) return p == 0.5 ? 0. : -NormalUpper(1 - p);
  double lo = 0, hi = 40;
  for (int i = 0; i < 200; ++i) {
    const double mid = (lo + hi) / 2;
    if (0.5 * std::erfc(mid / std::sqrt(2.)) > p) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

float GridCosine(int i) { return i == kCosines - 1 ? 1.f : std::nextafter(float((i - kZeroCosine) / 500.), 1.f); }

ThresholdTable::ThresholdTable(const std::string& folder, const std::string& law, int t, int alpha_ppm)
    : t_(t), cosine_(size_t(kCuts) * (t + 1) * kLevels) {
  const std::string path = folder + "/" + law + std::to_string(t) + "-" + std::to_string(alpha_ppm) + ".bin";
  std::ifstream in(path, std::ios::binary);
  const std::streamsize size = std::streamsize(cosine_.size() * sizeof(uint16_t));
  if (!in.read(reinterpret_cast<char*>(cosine_.data()), size) || in.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error("no table " + path + " of the right size, run make_tables");
  // More mismatches never allow a larger cosine. The search relies on it.
  for (size_t cut = 0; cut < size_t(kCuts); ++cut)
    for (int i = 0; i < (t + 1) * kLevels; ++i) {
      const uint16_t* row = &cosine_[cut * (t + 1) * kLevels];
      if (row[i] >= kCosines || (i >= kLevels && row[i] > row[i - kLevels])) throw std::runtime_error("damaged table " + path);
    }
}

std::vector<float> MismatchScores(int m, int t) {
  // One of the t strongest directions has |g . z| / |z| = h with the normal density above the estimated cut s, and it mismatches a point at
  // cosine r with probability P(N(0, 1) > r h / sqrt(1 - r^2)).
  constexpr int kNodes = 256;
  const double s = NormalUpper(double(t) / (2.0 * m));
  double weight[kNodes], h[kNodes], sum = 0;
  for (int i = 0; i < kNodes; ++i) {
    h[i] = s + (i + .5) * 7 / kNodes;
    weight[i] = std::exp(-h[i] * h[i] / 2);
    sum += weight[i];
  }
  std::vector<float> score(2049);
#pragma omp parallel for schedule(static)
  for (int i = 0; i <= 2048; ++i) {
    const double r = std::clamp(i / 1024. - 1, -1 + 1e-9, 1 - 1e-9), a = r / std::sqrt(2 * (1 - r * r));
    double p = 0;
    for (int j = 0; j < kNodes; ++j) p += weight[j] * .5 * std::erfc(a * h[j]);
    score[i] = float(128 * std::sqrt(double(t)) * std::asin(std::sqrt(std::min(1., p / sum))));
  }
  return score;
}

}  // namespace stlsh
