// One query: its choice of (m, t), its counts, the test and the visits. Searcher runs one of these per query, BatchSearcher many side by side.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>

#include "index_data.h"
#include "kernels.h"
#include "law.h"

namespace stlsh {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr int kMaxByteSigns = 448;  // up to here the counts are bytes
constexpr int kBlock = 1024;        // points between two looks at the k-th distance
constexpr int kOpeningSample = 4096;
constexpr int kAhead = 8;           // points whose int8 rows are fetched ahead
constexpr int kBatch = 32;          // points that meet the same radius
constexpr double kRandomRead = 3;   // cost of a byte of a row read on its own, in bytes read in order
constexpr uint16_t kShortDone = 32767;

// A lower bound on the squared distance of a point at length a, when its cosine with the query of length b is at most cosine. The length is
// enclosed by a factor 1 +- 1e-6, and 8e-6 norms, with norms the sum of the squared lengths, covers the rounding.
inline float LowerBound(float a, float b, float cosine, float norms) {
  const float v = std::min(a * 1.000001f, std::max(a * .999999f, b * cosine));
  const float value = std::fma(-2 * v, b * cosine, std::fma(v, v, b * b));
  return std::max(0.f, std::fma(-8e-6f, norms, value));
}

// The same for all points whose lengths lie in [low, high], in double precision and with a wider margin for the rounding.
inline double GroupBound(double low, double high, double b, double cosine) {
  const double lo = low * .999999 * (1 - 1e-7), hi = high * 1.000001 * (1 + 1e-7);
  const double p = b * cosine, v = std::min(hi, std::max(lo, p));
  return v * v + b * b - 2 * v * p - 8e-6 * (high * high + b * b) * (1 + 1e-5) - 1e-6 * (hi * hi + b * b);
}

// What all queries of a searcher have in common.
struct Setup {
  // One pair (m, t) that a query can choose.
  struct Choice {
    int m, t;
    std::shared_ptr<const ThresholdTable> table;
    std::vector<float> score;  // MismatchScores
  };

  const Index::Data& x;
  SearchOptions options;
  std::vector<Choice> choices;
  std::vector<double> radius_weight;  // of the smallest sample distances in the estimate of the squared k-th distance
  std::vector<float> normal_cdf;      // steps of 1/64 from -8 to 8
  std::vector<uint8_t> constant_uniform;
  const uint8_t* uniform;
  float cosine[kCosines];
  int most = 0;  // the largest t of the pairs

  // Without pairs in the options, the queries choose among all pairs with t <= largest_t.
  Setup(const Index& index, const SearchOptions& o, int largest_t) : x(index.data()), options(o) {
    if (options.k < 1 || options.k > x.n) throw std::invalid_argument("k is not in 1..n");
    if (options.alpha_ppm < 1 || options.alpha_ppm >= 1000000) throw std::invalid_argument("alpha is not in (0, 1)");
    std::vector<Pair> pairs = options.pairs;
    if (pairs.empty())
      for (int t : {128, 192, 256, 384, 512, 768, 1024})
        for (int m : {512, 1024, 2048, 4096})
          if (t <= largest_t && 2 * t <= m && m <= x.directions) pairs.push_back({m, t});
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.t != b.t ? a.t < b.t : a.m < b.m; });
    if (pairs.empty()) throw std::invalid_argument("the index has fewer than 512 directions, name the pairs (m, t)");
    std::map<int, std::shared_ptr<const ThresholdTable>> tables;
    for (const Pair& p : pairs) {
      if (p.t < 128 || p.t > 1024 || p.t % 8 || p.t > p.m || p.m > x.directions) throw std::invalid_argument("a pair (m, t) does not fit");
      auto& table = tables[p.t];
      if (!table) table = std::make_shared<ThresholdTable>(options.tables, options.law, p.t, options.alpha_ppm);
      choices.push_back({p.m, p.t, table, MismatchScores(p.m, p.t)});
      most = std::max(most, p.t);
    }
    FitRadius();
    normal_cdf.resize(1025);
    for (int i = 0; i <= 1024; ++i) normal_cdf[i] = float(.5 * std::erfc((8 - i / 64.) * std::sqrt(.5)));
    for (int i = 0; i < kCosines; ++i) cosine[i] = GridCosine(i);
    if (!options.randomized) constant_uniform.assign(x.n, kLevels - 1);
    uniform = options.randomized ? x.uniform.data() : constant_uniform.data();
  }

  // If the squared distances are normal near their lower end, their l-th smallest among S points lies on a line in the normal score of l / S.
  // The line through the smallest sample distances, taken at the score of k / n, is a weighted sum of these distances.
  void FitRadius() {
    const int count = std::clamp(x.sample / 16, std::min(8, x.sample), 64);
    std::vector<double> u(count);
    double mean = 0, variance = 0;
    for (int l = 0; l < count; ++l) {
      u[l] = -NormalUpper((l + .625) / (double(x.sample) + .25));
      mean += u[l] / count;
    }
    for (double v : u) variance += (v - mean) * (v - mean);
    const double at = -NormalUpper(std::min(.5, double(options.k) / x.n));
    radius_weight.resize(count);
    for (int l = 0; l < count; ++l) radius_weight[l] = 1. / count + (count > 1 ? (at - mean) * (u[l] - mean) / variance : 0.);
  }
};

struct QueryState {
  const Setup& setup;
  const Index::Data& x;
  const SearchOptions& options;
  const uint8_t* uniform;

  // The query.
  std::vector<double> query, centered;
  std::vector<float> centered_single;
  float length = 0;  // |q - mean|
  std::vector<int16_t> code;  // q - mean in units of code_unit
  double code_unit = 0, code_norm2 = 0, code_error = 0;

  // The test.
  int t = 0;
  std::vector<double> strength;  // |g . z| / |z|
  std::vector<uint64_t> flip;    // all ones where g . z >= 0
  std::vector<int> chosen;
  std::vector<uint64_t> chosen_flip;  // the flips of the chosen directions
  std::vector<float> count_cosine;     // [16 count + u]: the largest cosine that the test keeps
  std::vector<float> evidence_cosine;  // [16 count + 15 - u]: the largest over this and all larger evidence
  std::unique_ptr<Counters> counters;  // none in a batch, which counts elsewhere
  AlignedVector<uint8_t> own_count;
  uint8_t* byte_count;
  uint8_t* lowest;   // null, or the smallest byte count of every 64 points: a batch skips the lines without a point that can pass
  uint8_t* sampled;  // null, or the byte counts of the points that the opening samples
  std::vector<uint16_t> short_count;
  bool bytes = true;              // which of the two holds the counts
  uint16_t limit[kGroups] = {};   // bytes: the smallest evidence at which all points of the group are too far
  alignas(32) uint8_t top[kGroups];   // the same as two bytes: a point stays if its count is below top,
  alignas(32) uint8_t part[kGroups];  // or equal to top with a uniform above part
  uint8_t highest_top = 0;
  uint16_t band_limit[kBands] = {};  // otherwise: the smallest count at which all points of the band are too far
  std::vector<float> band_cosine;    // [count]: the largest of the 16 values of count_cosine

  std::vector<Neighbor> best;  // a heap, the farthest on top
  std::vector<int> list;       // points that passed the test and wait for their int8 bound
  std::vector<float> bound;    // and their bounds, when the counts are not bytes
  std::vector<float> sample;
  long passed = 0, distances = 0;
  const Setup::Choice* pair = nullptr;
  int m = 0;
  double limit_radius2 = kInfinity;  // the squared radius of the limits
  bool fresh = true;                 // there are no limits yet

  // A batch passes the memory of the byte counts, of their minima and of the sampled counts, and fills it.
  explicit QueryState(const Setup& s, uint8_t* counts = nullptr, uint8_t* lowest_counts = nullptr, uint8_t* sampled_counts = nullptr)
      : setup(s), x(s.x), options(s.options), uniform(s.uniform), byte_count(counts), lowest(lowest_counts), sampled(sampled_counts) {
    query.resize(x.d), centered.resize(x.d), centered_single.resize(x.d);
    code.assign(x.code_bytes, 0);
    strength.resize(x.directions), flip.resize(x.directions), chosen.reserve(x.directions);
    const size_t values = size_t(setup.most + 1) * kLevels;
    count_cosine.resize(values), evidence_cosine.resize(values), band_cosine.resize(setup.most + 1);
    if (!byte_count) {
      own_count.assign(size_t(x.words) * 64, 0), byte_count = own_count.data();
      counters = std::make_unique<Counters>();
    }
    if (setup.most > kMaxByteSigns) short_count.assign(size_t(x.words) * 64, 0);
  }
  QueryState(const QueryState&) = delete;

  double Radius2() const { return int(best.size()) == options.k ? best.front().distance2 : kInfinity; }

  // ---- The choice of (m, t) ----

  // The pair with the least cost 4 m d + n t / 8 + 3 f n b, in bytes: the directions, the signs, and the int8 rows (b bytes) of the share f of the
  // points that pass the test. A sample point at squared distance D passes with probability about Phi(z + S(needed) - S(cosine)), with z the normal
  // quantile of 1 - alpha, S the scores of the pair, and needed the cosine that the point would have at the k-th distance. The sample is
  // drawn with a seed of its own, and neither the directions nor the signs are read here, so the guarantee holds for the chosen pair.
  const Setup::Choice& Choose() {
    const auto& choices = setup.choices;
    if (choices.size() == 1 || !(length > 0)) return choices.front();
    const double b = std::sqrt(std::inner_product(centered.begin(), centered.end(), centered.begin(), 0.));
    const int s = x.sample, count = int(setup.radius_weight.size());
    std::vector<float> distance2(s);
    for (int l = 0; l < s; ++l) {
      const int8_t* row = &x.sample_codes[size_t(l) * x.row_bytes];
      const RowTerms& e = x.Terms(row);
      const double scale = e.scale, dot = scale * code_unit * double(DotInt8(row, code.data(), x.code_bytes));
      distance2[l] = float(scale * scale * double(e.norm2) - 2 * dot + code_unit * code_unit * code_norm2);
    }
    std::vector<float> near(distance2);
    std::partial_sort(near.begin(), near.begin() + count, near.end());
    double r2 = 0;
    for (int l = 0; l < count; ++l) r2 += setup.radius_weight[l] * double(near[l]);
    const float estimate = float(std::max(r2, 0.));
    std::vector<int> is(s), needed(s);  // cosines in steps of 1/1024 from -1
    const auto cell = [](double c) { return int((std::clamp(c, -1., 1.) + 1) * 1024 + .5); };
    for (int l = 0; l < s; ++l) {
      const double a = x.sample_length[l], twice = 2 * a * b;
      const double c = twice > 0 ? (a * a + b * b - distance2[l]) / twice : 0;
      is[l] = cell(c);
      needed[l] = cell(twice > 0 ? c + (distance2[l] - estimate) / twice : 0);
    }
    const float top = (float(NormalUpper(options.alpha_ppm / 1e6)) + 8) * 64 + .5f;
    const Setup::Choice* chosen_pair = &choices.front();
    double least = kInfinity;
    for (const Setup::Choice& c : choices) {
      const double fixed = 4. * c.m * x.d + double(x.n) * c.t / 8;
      if (fixed >= least) continue;
      const float *score = c.score.data(), *phi = setup.normal_cdf.data();
      const int *at = is.data(), *to = needed.data();
      float pass = 0;
#pragma omp simd reduction(+ : pass)
      for (int l = 0; l < s; ++l) pass += phi[int(std::min(std::max(top + score[to[l]] - score[at[l]], 0.f), 1024.f))];
      const double cost = fixed + double(x.n) * (kRandomRead * double(pass) / s) * x.row_bytes;
      if (cost < least) least = cost, chosen_pair = &c;
    }
    return *chosen_pair;
  }

  // ---- The query ----

  void SetQuery(const float* q) {
    double largest = 0, norm2 = 0;
    for (int j = 0; j < x.d; ++j) {
      query[j] = q[j];
      centered[j] = double(q[j]) - x.mean[j];
      centered_single[j] = float(centered[j]);
      largest = std::max(largest, std::abs(centered[j]));
      norm2 += centered[j] * centered[j];
    }
    length = float(std::sqrt(norm2));
    code_unit = largest / 32767;
    double error2 = 0;
    long k2 = 0;
    for (int j = 0; j < x.d; ++j) {
      const long k = code_unit > 0 ? std::clamp(std::lrint(centered[j] / code_unit), -32767L, 32767L) : 0;
      code[j] = int16_t(k);
      const double r = centered[j] - code_unit * double(k);
      error2 += r * r;
      k2 += k * k;
    }
    code_norm2 = double(k2);
    code_error = std::sqrt(error2) * (1 + 1e-6) + 1e-7 * std::sqrt(norm2);  // rounded up
  }

  // The t strongest of the first m directions, and the cut. The products are computed in single precision. Those so close to the cut or to zero
  // that rounding could matter are computed again in double precision. A batch passes its products.
  double Select(const float* product) {
    const double b = std::sqrt(std::inner_product(centered.begin(), centered.end(), centered.begin(), 0.));
    const auto exact = [&](int j) {
      const double v = Dot(&x.direction[size_t(j) * x.d], centered.data(), x.d);
      strength[j] = b > 0 ? std::abs(v) / b : 0;
      flip[j] = v >= 0 ? ~0ull : 0;
    };
    chosen.resize(m);
    std::iota(chosen.begin(), chosen.end(), 0);
    if (options.law == "ord") {  // ablation: the first t directions, whatever the query
      for (int j = 0; j < t; ++j) exact(j);
      chosen.resize(t);
      return 0;
    }
    for (int j = 0; j < m; ++j) {
      const double v = product ? double(product[j]) : DotSingle(&x.direction[size_t(j) * x.d], centered_single.data(), x.d);
      strength[j] = b > 0 ? std::abs(v) / b : 0;
      flip[j] = v >= 0 ? ~0ull : 0;
    }
    const double error = (x.d / (product ? 8. : 32.) + 8) * 6e-8 * x.longest_direction;
    if (!(b > 0) || t == m) {
      for (int j = 0; j < t; ++j)
        if (strength[j] <= error) exact(j);
      chosen.resize(t);
      return 0;
    }
    const auto stronger = [&](int i, int j) { return strength[i] != strength[j] ? strength[i] > strength[j] : i < j; };
    std::nth_element(chosen.begin(), chosen.begin() + t, chosen.end(), stronger);
    const double near = strength[chosen[t]];
    std::vector<int> tie;
    int above = 0;
    for (int j = 0; j < m; ++j) {
      const bool close = std::abs(strength[j] - near) <= 2 * error, over = strength[j] > near;
      if (close || strength[j] <= error) exact(j);
      if (close) tie.push_back(j);
      else if (over) chosen[above++] = j;
    }
    std::sort(tie.begin(), tie.end(), stronger);
    for (int i = above; i < t; ++i) chosen[i] = tie[i - above];
    const double cut = strength[tie[t - above]];
    chosen.resize(t);
    std::sort(chosen.begin(), chosen.end());
    return cut;
  }

  void SetCosines(const ThresholdTable& table, double cut) {
    const uint16_t* row = table.Row(cut);
    const int size = (t + 1) * kLevels;
    for (int i = 0; i < size; ++i) count_cosine[i] = row ? setup.cosine[row[i]] : 1.f;
    float largest = -2;
    for (int e = size - 1; e >= 0; --e) evidence_cosine[e] = largest = std::max(largest, count_cosine[e ^ (kLevels - 1)]);
    for (int c = 0; c <= t; ++c) band_cosine[c] = *std::max_element(&count_cosine[c * kLevels], &count_cosine[c * kLevels] + kLevels);
  }

  void CountMismatches() {
    int bits = 8;
    while ((1 << bits) <= t) ++bits;
    for (long from = 0; from < x.words; from += kTileWords) {
      const long words = std::min(kTileWords, x.words - from);
      for (int b = 0; b < bits; ++b) std::memset(counters->word[b], 0, size_t(words) * 8);
      for (int s = 0; s < t; s += 8) {
        const uint64_t* plane[8];
        uint64_t f[8];
        for (int i = 0; i < 8; ++i) plane[i] = &x.planes[size_t(chosen[s + i]) * x.words + from], f[i] = chosen_flip[s + i];
        if (bits > 8) AddEight<true>(plane, f, bits, words, *counters);
        else AddEight<false>(plane, f, bits, words, *counters);
      }
      if (bytes) ByteCounts(*counters, bits, words, &byte_count[size_t(from) * 64]);
      else ShortCounts(*counters, bits, words, &short_count[size_t(from) * 64]);
    }
  }

  // ---- The test ----

  int Count(int p) const { return bytes ? byte_count[p] : short_count[p]; }

  // The lower bound of point p that the test gives. The test drops p at the squared radius r2 if the bound is above r2.
  float Bound(int p) const { return Bound(p, Count(p)); }
  float Bound(int p, int count) const {
    const float a = x.length[p];
    return LowerBound(a, length, count_cosine[count * kLevels + uniform[p]], std::fma(a, a, length * length));
  }

  // The limits at a squared radius. fresh: there was no radius before. Otherwise the radius has shrunk and the limits only go down.
  void SetLimits(double r2, bool fresh) {
    const auto lower = [&](auto& value, int size, const auto& above) {
      int hi = fresh ? size : value;
      if (fresh)
        for (int lo = 0; lo < hi;) {
          const int mid = (lo + hi) / 2;
          if (above(mid)) hi = mid;
          else lo = mid + 1;
        }
      else
        while (hi > 0 && above(hi - 1)) --hi;
      value = uint16_t(hi);
    };
    if (bytes) {
      highest_top = 0;
      for (int g = 0; g < kGroups; ++g) {
        lower(limit[g], (t + 1) * kLevels, [&](int e) { return GroupBound(x.group.low[g], x.group.high[g], length, evidence_cosine[e]) > r2; });
        // A count that was capped at 254 is read as 254, for which more points stay.
        const int e = std::min<int>(limit[g], kLevels * kDone);
        top[g] = uint8_t(e / kLevels), part[g] = uint8_t(kLevels - 1 - e % kLevels);
        highest_top = std::max(highest_top, top[g]);
      }
    } else {
      for (int g = 0; g < kBands; ++g)
        lower(band_limit[g], t + 1, [&](int c) { return GroupBound(x.band.low[g], x.band.high[g], length, band_cosine[c]) > r2; });
    }
  }

  // Appends the points of [begin, end) that the test keeps to the list, in storage order.
  void Test(int begin, int end, double r2) {
    if (bytes) TestBytes(begin, end);
    else TestShorts(begin, end, r2);
  }

  void TestBytes(int begin, int end) {
    __m256i tops[4], parts[4];
    for (int j = 0; j < 4; ++j) {
      tops[j] = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(top + 16 * j)));
      parts[j] = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(part + 16 * j)));
    }
    const uint8_t *group = x.group.of.data(), *count = byte_count;
    int found[kBlock], size = 0;
    const auto test = [&](int p, int to_end) {
      for (; p + 32 <= to_end; p += 32) {
        const auto load = [&](const uint8_t* from) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + p)); };
        const __m256i c = load(count), g = load(group);
        const __m256i bit4 = _mm256_slli_epi16(g, 3), bit5 = _mm256_slli_epi16(g, 2);
        const auto look = [&](const __m256i* v) {  // v[group]
          return _mm256_blendv_epi8(_mm256_blendv_epi8(_mm256_shuffle_epi8(v[0], g), _mm256_shuffle_epi8(v[1], g), bit4),
                                    _mm256_blendv_epi8(_mm256_shuffle_epi8(v[2], g), _mm256_shuffle_epi8(v[3], g), bit4), bit5);
        };
        const __m256i to = look(tops), at_most = _mm256_cmpeq_epi8(_mm256_min_epu8(c, to), c);
        if (_mm256_testz_si256(at_most, at_most)) continue;
        const __m256i more = _mm256_cmpgt_epi8(load(uniform), look(parts));
        unsigned keep = unsigned(_mm256_movemask_epi8(_mm256_andnot_si256(_mm256_andnot_si256(more, _mm256_cmpeq_epi8(c, to)), at_most)));
        for (; keep; keep &= keep - 1) found[size++] = p + __builtin_ctz(keep);
      }
      for (; p < to_end; ++p)
        if (count[p] < top[group[p]] || (count[p] == top[group[p]] && uniform[p] > part[group[p]])) found[size++] = p;
    };
    if (lowest) {
      static_assert(kBlock == 16 * 64);
      const __m128i low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lowest + begin / 64));
      unsigned lines = unsigned(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(low, _mm_set1_epi8(char(highest_top))), low)));
      for (; lines; lines &= lines - 1) {
        const int from = begin + 64 * __builtin_ctz(lines);
        if (from < end) test(from, std::min(from + 64, end));
      }
    } else {
      test(begin, end);
    }
    list.insert(list.end(), found, found + size);
    passed += size;
  }

  // More than 448 signs: a first look by band, then the bound of every point that is left.
  void TestShorts(int begin, int end, double r2) {
    alignas(16) uint8_t low[kBands], high[kBands];
    for (int g = 0; g < kBands; ++g) low[g] = uint8_t(band_limit[g] & 255), high[g] = uint8_t(band_limit[g] >> 8);
    const __m128i lows = _mm_load_si128(reinterpret_cast<const __m128i*>(low)), highs = _mm_load_si128(reinterpret_cast<const __m128i*>(high));
    int found[kBlock], size = 0, p = begin;
    for (; p + 16 <= end; p += 16) {
      const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&short_count[p]));
      const __m128i g = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&x.band.of[p]));
      const __m128i lo = _mm_shuffle_epi8(lows, g), hi = _mm_shuffle_epi8(highs, g);
      const __m256i to = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
      unsigned keep = unsigned(_mm256_movemask_epi8(_mm256_cmpgt_epi16(to, c))) & 0x55555555u;
      for (; keep; keep &= keep - 1) found[size++] = p + __builtin_ctz(keep) / 2;
    }
    for (; p < end; ++p)
      if (short_count[p] < band_limit[x.band.of[p]]) found[size++] = p;
    float a[kBlock], c[kBlock], value[kBlock];
    for (int i = 0; i < size; ++i) {
      const int q = found[i];
      a[i] = x.length[q];
      c[i] = count_cosine[short_count[q] * kLevels + uniform[q]];
    }
#pragma omp simd
    for (int i = 0; i < size; ++i) value[i] = LowerBound(a[i], length, c[i], std::fma(a[i], a[i], length * length));
    size_t to = list.size();
    list.resize(to + size), bound.resize(to + size);
    for (int i = 0; i < size; ++i) {
      list[to] = found[i], bound[to] = value[i];
      to += size_t(value[i] <= r2);
    }
    passed += long(to - (list.size() - size));
    list.resize(to), bound.resize(to);
  }

  // ---- The visit ----

  // |x - q| >= |scale c - unit k| - error - code_error. True if this shows that point p is farther than root.
  bool FartherByInt8(int p, double root) const {
    const int8_t* row = x.Row(p);
    const RowTerms& e = x.Terms(row);
    const double scale = e.scale, a = scale * scale * double(e.norm2);
    const double b = 2 * scale * code_unit * double(DotInt8(row, code.data(), x.code_bytes));
    const double z = code_unit * code_unit * code_norm2, w = root + double(e.error) + code_error;
    return a - b + z - 1e-9 * (a + std::abs(b) + z) > w * w * (1 + 1e-12);
  }

  const float* Vector(int p) const { return &x.base[size_t(x.id[p]) * x.d]; }

  void Verify(int p) {
    ++distances;
    const Neighbor hit{Distance2(Vector(p), query.data(), x.d, Radius2()), x.id[p]};
    if (int(best.size()) == options.k) {
      if (!(hit < best.front())) return;
      std::pop_heap(best.begin(), best.end());
      best.pop_back();
    }
    best.push_back(hit);
    std::push_heap(best.begin(), best.end());
  }

  // Int8 bound and exact distance of the points in the list, which it empties.
  void Visit() {
    const int size = int(list.size());
    const auto fetch = [&](int p) {
      const char* from = options.int8_bound ? reinterpret_cast<const char*>(x.Row(p)) : reinterpret_cast<const char*>(Vector(p));
      const int length = options.int8_bound ? x.row_bytes : std::min(256, 4 * x.d);
      for (int l = 0; l < length; l += 64) _mm_prefetch(from + l, _MM_HINT_T0);
    };
    for (int i = 0; i < std::min(kAhead, size); ++i) fetch(list[i]);
    for (int i = 0; i < size;) {
      int left[kBatch], count = 0;
      const double r2 = Radius2(), root = std::sqrt(r2) * (1 + 1e-12);
      for (int slots = 0; slots < kBatch && i < size; ++i) {
        if (i + kAhead < size) fetch(list[i + kAhead]);
        if (!bound.empty() && bound[i] > r2) continue;
        ++slots;
        if (options.int8_bound && FartherByInt8(list[i], root)) continue;
        left[count++] = list[i];
        _mm_prefetch(reinterpret_cast<const char*>(Vector(list[i])), _MM_HINT_T2);
      }
      for (int j = 0; j < count; ++j) Verify(left[j]);
    }
    list.clear(), bound.clear();
  }

  // Tests the points of [begin, end) in storage order, begin a multiple of kBlock. The radius is the smaller of most and the k-th distance so
  // far, which shrinks on the way.
  void Sweep(int begin, int end, double most, bool visit) {
    for (; begin < end; begin += kBlock) {
      const double r2 = std::min(most, Radius2());
      if (fresh || r2 != limit_radius2) SetLimits(r2, fresh || limit_radius2 == kInfinity);
      limit_radius2 = r2, fresh = false;
      Test(begin, std::min(end, begin + kBlock), r2);
      if (visit && list.size() >= 256) Visit();
    }
  }

  // The opening: the points with the smallest bounds, about max(n / 1024, 4 k) of them, give a first k-th distance. The radius that keeps that
  // many is a quantile of the bounds of points spread evenly over the storage order.
  void Open() {
    const int step = std::max(1, x.n / kOpeningSample);
    sample.clear();
    for (int p = step / 2; p < x.n; p += step) sample.push_back(Bound(p, sampled ? sampled[sample.size()] : Count(p)));
    const double share = std::max(1. / 1024, 4. * options.k / x.n);
    const int take = std::clamp(int(double(sample.size()) * share + .999999), 1, int(sample.size()));
    std::nth_element(sample.begin(), sample.begin() + take - 1, sample.end());
    fresh = true;
    Sweep(0, x.n, sample[take - 1], false);
    fresh = true;
    if (bytes) {
      for (int p : list) byte_count[p] = kDone;
    } else {
      for (int p : list) short_count[p] = kShortDone;
      std::vector<std::pair<float, int>> order(list.size());
      for (size_t i = 0; i < order.size(); ++i) order[i] = {bound[i], list[i]};
      std::sort(order.begin(), order.end());
      for (size_t i = 0; i < order.size(); ++i) bound[i] = order[i].first, list[i] = order[i].second;
    }
    Visit();
  }

  // In place of the last sweep: all remaining points whose bound is within the k-th distance of the opening, by their bounds.
  void VisitByBound() {
    const double r2 = Radius2();
    std::vector<std::pair<float, int>> order;
    for (int p = 0; p < x.n; ++p) {
      if (bytes ? byte_count[p] == kDone : short_count[p] == kShortDone) continue;
      if (const float b = Bound(p); b <= r2) order.push_back({b, p});
    }
    std::sort(order.begin(), order.end());
    for (const auto& [b, p] : order) bound.push_back(b), list.push_back(p);
    passed += int64_t(order.size());
    Visit();
  }

  // In place of the test: one pass over all points in storage order with the int8 bound and the exact distance. The answer is exact.
  void ScanInt8() {
    double root = kInfinity;
    for (int p = 0; p < x.n; ++p) {
      if (int(best.size()) == options.k && FartherByInt8(p, root)) continue;
      Verify(p);
      root = std::sqrt(Radius2()) * (1 + 1e-12);
    }
  }

  // ---- The steps of a search ----

  void Begin(const float* q) {
    best.clear(), list.clear(), bound.clear();
    passed = distances = 0;
    SetQuery(q);
    if (!options.sign_test) return;
    pair = &Choose();
    m = pair->m, t = pair->t;
    bytes = t <= kMaxByteSigns;
  }

  // product: null, or the products of the query with the first m directions.
  void SetTest(const float* product = nullptr) {
    SetCosines(*pair->table, Select(product));
    chosen_flip.resize(t);
    for (int i = 0; i < t; ++i) chosen_flip[i] = flip[chosen[i]];
  }

  std::vector<Neighbor> Finish(Statistics* statistics) {
    Visit();
    std::sort_heap(best.begin(), best.end());
    if (statistics) *statistics = {m, t, passed, distances};
    return best;
  }
};

}  // namespace stlsh
