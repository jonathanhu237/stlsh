// One scan for a batch of queries. Alone, every query reads the directions, its planes of signs and the int8 rows of its candidates from memory.
// Here the queries read them together: the products with the directions are a matrix product, the counts are made tile by tile for all queries,
// and then the queries of a thread go over the points side by side. Every query takes the same steps with the same radius at every block as
// when it runs alone, so its answer and its guarantee are the same. The counts of a batch do not fit the caches. The smallest count of every
// 64 points is kept next to them, and the later passes read only the lines in which a point can pass.
#include <omp.h>

#include "query_state.h"

namespace stlsh {
namespace {

constexpr int kLargestT = 384;     // a byte per count is enough for it, and larger counts would make the scan longer
constexpr long kSharedWords = 64;  // of a tile: 4,096 points
constexpr int kRun = 4 * kBlock;   // points that a query tests before the next query of the thread takes over
constexpr int kPack = 64;          // queries whose products with the directions are computed together

long RoundUp(long v, long to) { return (v + to - 1) / to * to; }

}  // namespace

struct BatchSearcher::State {
  Setup setup;
  int threads;
  std::vector<int> sampled;  // the points that the opening of a query samples
  AlignedVector<uint8_t> memory;
  std::vector<std::unique_ptr<QueryState>> query;

  State(const Index& index, const SearchOptions& options, int t) : setup(index, options, kLargestT), threads(t) {
    if (threads < 1) throw std::invalid_argument("threads < 1");
    if (options.by_bound) throw std::invalid_argument("a batch visits the points in storage order");
    if (!options.sign_test) throw std::invalid_argument("a batch shares the scan of the signs, so it needs the sign test");
    for (const auto& c : setup.choices)
      if (c.t > kMaxByteSigns || c.t % 16) throw std::invalid_argument("a batch needs t <= 448, a multiple of 16");
    const int n = setup.x.n, step = std::max(1, n / kOpeningSample);
    for (int p = step / 2; p < n; p += step) sampled.push_back(p);
  }

  void Reserve(int count) {
    if (count <= int(query.size())) return;
    // Per query: a byte per point, the minima (a block may read 16 of them at once) and the sampled counts. The extra line keeps the counts of
    // two queries out of the same cache sets.
    const size_t counts = RoundUp(setup.x.words * 64, 4096) + 64, minima = RoundUp(setup.x.words + 32, 64), sample = RoundUp(long(sampled.size()), 64);
    query.clear();
    memory.assign((counts + minima + sample) * count, 0);
    for (int i = 0; i < count; ++i) {
      uint8_t* rest = memory.data() + counts * count + (minima + sample) * i;
      query.push_back(std::make_unique<QueryState>(setup, memory.data() + counts * i, rest, rest + minima));
    }
  }

  // Every query of a pack chooses its pair and its directions.
  void Prepare(const float* queries, int from, int count, std::vector<float>& z, std::vector<float>& product) {
    const int d = setup.x.d;
    int most = 0;
    z.resize(size_t(kPack) * d);
    for (int i = 0; i < count; ++i) {
      QueryState& s = *query[from + i];
      s.Begin(queries + size_t(from + i) * d);
      std::copy(s.centered_single.begin(), s.centered_single.end(), z.begin() + size_t(i) * d);
      most = std::max(most, s.m);
    }
    product.resize(size_t(kPack) * most);
    Products(setup.x.direction.data(), most, z.data(), count, d, product.data());
    for (int i = 0; i < count; ++i) query[from + i]->SetTest(&product[size_t(i) * most]);
  }

  // The counts of all queries on the points of a tile, whose signs are read from memory once.
  void Count(long from, long words, int count, uint8_t* tile) {
    const auto& x = setup.x;
    const uint64_t* plane[kMaxByteSigns];
    const auto first = std::lower_bound(sampled.begin(), sampled.end(), int(from * 64));
    const auto last = std::lower_bound(first, sampled.end(), int(std::min<long>(x.n, (from + words) * 64)));
    for (int q = 0; q < count; ++q) {
      QueryState& s = *query[q];
      for (int i = 0; i < s.t; ++i) plane[i] = &x.planes[size_t(s.chosen[i]) * x.words + from];
      if (s.t < 256) CountTile<4>(plane, s.chosen_flip.data(), s.t, words, tile);
      else CountTile<5>(plane, s.chosen_flip.data(), s.t, words, tile);
      StoreTile(tile, words, s.byte_count + from * 64, s.lowest + from);
      for (auto p = first; p != last; ++p) s.sampled[p - sampled.begin()] = tile[*p - from * 64];
    }
    _mm_sfence();
  }
};

BatchSearcher::BatchSearcher(const Index& index, const SearchOptions& options, int threads) : state_(new State(index, options, threads)) {}
BatchSearcher::~BatchSearcher() = default;
BatchSearcher::BatchSearcher(BatchSearcher&&) noexcept = default;

std::vector<std::vector<Neighbor>> BatchSearcher::Search(const float* queries, int count, std::vector<Statistics>* statistics) {
  State& s = *state_;
  s.Reserve(count);
  const int n = s.setup.x.n, pack = std::clamp(count / (2 * s.threads), 1, kPack);
  const long words = s.setup.x.words;
  std::vector<std::vector<Neighbor>> answer(count);
  if (statistics) statistics->resize(count);
#pragma omp parallel num_threads(s.threads)
  {
    std::vector<float> z, product;
#pragma omp for schedule(dynamic, 1)
    for (int from = 0; from < count; from += pack) s.Prepare(queries, from, std::min(pack, count - from), z, product);

    AlignedVector<uint8_t> tile(kSharedWords * 64);
#pragma omp for schedule(dynamic, 1)
    for (long from = 0; from < words; from += kSharedWords) s.Count(from, std::min(kSharedWords, words - from), count, tile.data());

    const int me = omp_get_thread_num(), team = omp_get_num_threads();
    const int first = int(long(count) * me / team), last = int(long(count) * (me + 1) / team);
    for (int q = first; q < last; ++q) s.query[q]->Open();
    for (int begin = 0; begin < n; begin += kRun)
      for (int q = first; q < last; ++q) s.query[q]->Sweep(begin, std::min(n, begin + kRun), kInfinity, true);
    for (int q = first; q < last; ++q) answer[q] = s.query[q]->Finish(statistics ? &(*statistics)[q] : nullptr);
  }
  return answer;
}

}  // namespace stlsh
