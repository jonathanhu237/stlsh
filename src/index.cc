#include "index_data.h"

#include <omp.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

#include "random.h"

namespace stlsh {
namespace {

constexpr int kChunk = 1024;  // points that a thread handles at a time
constexpr uint64_t kSampleSeed = 0x4c414e444d41524bull;

using RowMatrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// out[j * rows + i] = direction j . point i
void Project(const float* direction, int count, const float* points, int rows, int d, float* out) {
  Eigen::Map<RowMatrix>(out, count, rows).noalias() =
      Eigen::Map<const RowMatrix>(direction, count, d) * Eigen::Map<const RowMatrix>(points, rows, d).transpose();
}

// The order of the points by their first 64 signs, as position -> row.
std::vector<uint32_t> SignOrder(const Index::Data& x) {
  const int bits = std::min(64, x.directions);
  std::vector<std::pair<uint64_t, uint32_t>> key(x.n);
#pragma omp parallel for schedule(dynamic)
  for (int begin = 0; begin < x.n; begin += kChunk) {
    const int rows = std::min(x.n - begin, kChunk);
    std::vector<float> v(size_t(rows) * x.d), dot(size_t(rows) * bits);
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < x.d; ++j) v[size_t(i) * x.d + j] = float(double(x.base[size_t(begin + i) * x.d + j]) - x.mean[j]);
    Project(x.direction.data(), bits, v.data(), rows, x.d, dot.data());
    for (int i = 0; i < rows; ++i) {
      uint64_t k = 0;
      for (int j = 0; j < bits; ++j) k = 2 * k + (dot[size_t(j) * rows + i] >= 0);
      key[begin + i] = {k, uint32_t(begin + i)};
    }
  }
  std::sort(key.begin(), key.end());
  std::vector<uint32_t> id(x.n);
  for (int p = 0; p < x.n; ++p) id[p] = key[p].second;
  return id;
}

// Lengths and signs. A single-precision product may have the wrong sign when it is close to zero: those are computed again in double
// precision, so the stored signs are the signs of the exact products up to an error of about d 2^-53.
void StoreSigns(Index::Data& x) {
  const int n = x.n, d = x.d, m = x.directions;
  x.words = (n + 255) / 256 * 4;
  x.planes.assign(size_t(m) * x.words, 0);
  x.length.assign(n, 0);
  std::vector<double> size(m);
  for (int j = 0; j < m; ++j) {
    double s = 0;
    for (int c = 0; c < d; ++c) s += double(x.direction[size_t(j) * d + c]) * x.direction[size_t(j) * d + c];
    size[j] = std::sqrt(s) * (1 + 1e-9);
    x.longest_direction = std::max(x.longest_direction, size[j]);
  }
  const double unit = std::ldexp(1.0, -24) * (d + 4) * 1.01;
#pragma omp parallel for schedule(dynamic)
  for (int begin = 0; begin < n; begin += kChunk) {
    const int rows = std::min(n - begin, kChunk);
    std::vector<float> v(size_t(rows) * d), dot(size_t(rows) * m);
    std::vector<double> exact(size_t(rows) * d), length(rows);
    for (int i = 0; i < rows; ++i) {
      const float* row = &x.base[size_t(x.id[begin + i]) * d];
      double s = 0;
      for (int c = 0; c < d; ++c) {
        const double e = row[c] - x.mean[c];
        exact[size_t(i) * d + c] = e;
        v[size_t(i) * d + c] = float(e);
        s += e * e;
      }
      length[i] = std::sqrt(s);
      x.length[begin + i] = float(length[i]);
    }
    Project(x.direction.data(), m, v.data(), rows, d, dot.data());
    for (int j = 0; j < m; ++j) {
      const float* g = &x.direction[size_t(j) * d];
      uint64_t* plane = &x.planes[size_t(j) * x.words];
      for (int i = 0; i < rows; ++i) {
        const float p = dot[size_t(j) * rows + i];
        bool positive = p >= 0;
        if (std::abs(double(p)) <= unit * size[j] * length[i]) {
          double e = 0;
          for (int c = 0; c < d; ++c) e += double(g[c]) * exact[size_t(i) * d + c];
          positive = e >= 0;
        }
        plane[(begin + i) / 64] |= uint64_t(positive) << (i % 64);
      }
    }
  }
}

template <int kCount>
void GroupByLength(const std::vector<float>& length, LengthGroups<kCount>& g) {
  const size_t n = length.size();
  std::vector<float> sorted(length);
  std::sort(sorted.begin(), sorted.end());
  float edge[kCount - 1];
  for (int k = 1; k < kCount; ++k) edge[k - 1] = sorted[size_t(k) * n / kCount];
  g.of.assign(n, 0);
  std::fill_n(g.low, kCount, std::numeric_limits<float>::infinity());
  for (size_t p = 0; p < n; ++p) {
    const int k = int(std::upper_bound(edge, edge + kCount - 1, length[p]) - edge);
    g.of[p] = uint8_t(k);
    g.low[k] = std::min(g.low[k], length[p]);
    g.high[k] = std::max(g.high[k], length[p]);
  }
  for (int k = 0; k < kCount; ++k)
    if (g.low[k] > g.high[k]) g.low[k] = g.high[k] = 0;
}

void StoreCodes(Index::Data& x) {
  x.code_bytes = (x.d + 31) / 32 * 32;
  x.row_bytes = (x.d + int(sizeof(RowTerms)) + 63) / 64 * 64;
  if (long(x.code_bytes) * 127 * 32767 / 16 >= (1L << 31)) throw std::invalid_argument("too many dimensions for the int8 copy");
  x.codes.assign(size_t(x.n) * x.row_bytes, 0);
#pragma omp parallel for schedule(static)
  for (int p = 0; p < x.n; ++p) {
    const float* row = &x.base[size_t(x.id[p]) * x.d];
    double largest = 0, v2 = 0;
    for (int j = 0; j < x.d; ++j) {
      const double v = double(row[j]) - x.mean[j];
      largest = std::max(largest, std::abs(v));
      v2 += v * v;
    }
    const float scale = float(largest / 127);
    int8_t* c = &x.codes[size_t(p) * x.row_bytes];
    double e2 = 0;
    long c2 = 0;
    for (int j = 0; j < x.d; ++j) {
      const double v = double(row[j]) - x.mean[j];
      const long k = scale > 0 ? std::clamp(std::lrint(v / double(scale)), -127L, 127L) : 0;
      c[j] = int8_t(k);
      const double r = v - double(scale) * double(k);
      e2 += r * r;
      c2 += k * k;
    }
    const double e = std::sqrt(e2) * (1 + 1e-6) + 1e-7 * std::sqrt(v2);  // rounded up
    float error = float(e);
    if (double(error) < e) error = std::nextafter(error, std::numeric_limits<float>::infinity());
    const RowTerms terms{scale, error, int32_t(c2), 0};
    std::memcpy(c + x.row_bytes - sizeof(terms), &terms, sizeof(terms));
  }
}

// Points drawn without looking at the directions.
void StoreSample(Index::Data& x) {
  x.sample = std::min(x.n, kSample);
  x.sample_codes.assign(size_t(x.sample) * x.row_bytes, 0);
  x.sample_length.resize(x.sample);
  std::vector<uint32_t> row(x.n), position(x.n);
  std::iota(row.begin(), row.end(), 0u);
  for (int p = 0; p < x.n; ++p) position[x.id[p]] = uint32_t(p);
  std::mt19937_64 random(kSampleSeed);
  for (int i = 0; i < x.sample; ++i) {
    std::swap(row[i], row[i + int(random() % uint64_t(x.n - i))]);
    const uint32_t p = position[row[i]];
    std::memcpy(&x.sample_codes[size_t(i) * x.row_bytes], x.Row(p), x.row_bytes);
    x.sample_length[i] = x.length[p];
  }
}

}  // namespace

Index::Index(std::vector<float> base, int n, int d, const IndexOptions& options) : data_(new Data) {
  if (n < 1 || d < 1 || base.size() != size_t(n) * d) throw std::invalid_argument("the base set is not n x d");
  if (options.directions < 64 || options.directions % 64) throw std::invalid_argument("the number of directions is not a multiple of 64");
  Eigen::setNbThreads(1);
  Data& x = *data_;
  x.n = n, x.d = d, x.directions = options.directions;
  x.base = std::move(base);
  x.mean.assign(d, 0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < d; ++j) x.mean[j] += x.base[size_t(i) * d + j];
  for (double& v : x.mean)
    if (!std::isfinite(v /= n)) throw std::invalid_argument("a coordinate is not finite");
  x.direction.resize(size_t(x.directions) * d);
  std::mt19937_64 random(StreamSeed(options.seed, kDirections));
  std::normal_distribution<float> normal(0.f, 1.f);
  for (float& v : x.direction) v = normal(random);
  x.id = SignOrder(x);
  StoreSigns(x);
  GroupByLength(x.length, x.group);
  GroupByLength(x.length, x.band);
  x.uniform.resize(n);
  const uint64_t seed = StreamSeed(options.seed, kUniforms);
  for (int p = 0; p < n; ++p) x.uniform[p] = uint8_t(Mix(seed + 0x9E3779B97F4A7C15ull * (uint64_t(x.id[p]) + 1)) >> 60);
  StoreCodes(x);
  StoreSample(x);
}

Index::~Index() = default;
Index::Index(Index&&) noexcept = default;
Index& Index::operator=(Index&&) noexcept = default;

int Index::size() const { return data_->n; }
int Index::dimension() const { return data_->d; }
int Index::directions() const { return data_->directions; }

size_t Index::bytes() const {
  const Data& x = *data_;
  return x.planes.size() * 8 + x.codes.size() + x.sample_codes.size() + size_t(x.n) * (4 + 4 + 3) + x.direction.size() * 4 + x.mean.size() * 8 +
         x.sample_length.size() * 4;
}

}  // namespace stlsh
