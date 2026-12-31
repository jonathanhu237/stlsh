// STLSH: k-nearest-neighbor search under Euclidean distance with sign tests.
//
// The index stores the signs of M random projections of every point. A query counts, on its t strongest directions among the first m,
// how often the sign of a point differs from its own, and a binomial test at level alpha drops the points that are farther than the
// current k-th distance. What the test keeps meets an int8 lower bound on its distance and then its exact distance.
//
// Guarantee: for every data set and query that do not depend on the seed, each of the k nearest points is missing from the answer with
// probability at most alpha, over the random directions and the random numbers of the test. The choice of (m, t) uses neither, so it affects the time only.
// The proof assumes exact arithmetic and independent random numbers. The code uses floating-point numbers and adds a margin for rounding to every bound that
// drops a point. The coordinates must be finite, and nonzero distances to the mean of the data should lie between 1e-18 and 1e18.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stlsh {

struct Neighbor {
  double distance2;  // squared Euclidean distance
  uint32_t id;       // row of the base set
  bool operator<(const Neighbor& o) const { return distance2 != o.distance2 ? distance2 < o.distance2 : id < o.id; }
};

struct IndexOptions {
  int directions = 4096;  // M, a multiple of 64
  uint64_t seed = 1;      // of the random directions and of the random numbers of the test
};

class Index {
 public:
  // base: n x d floats, row by row. The index keeps this array. Uses all OpenMP threads.
  Index(std::vector<float> base, int n, int d, const IndexOptions& options = {});
  ~Index();
  Index(Index&&) noexcept;
  Index& operator=(Index&&) noexcept;

  int size() const;
  int dimension() const;
  int directions() const;
  size_t bytes() const;  // of the signs, the int8 copy and the per-point numbers, without the vectors

  struct Data;
  const Data& data() const { return *data_; }

 private:
  std::unique_ptr<Data> data_;
};

// A pair that a query can choose: the t strongest of the first m directions.
struct Pair {
  int m, t;
};

struct SearchOptions {
  int k = 50;
  int alpha_ppm = 10000;  // the level alpha in millionths, one of the levels of the tables
  std::string tables;     // folder that make_tables wrote
  // The pairs. Empty: every m in {512, 1024, 2048, 4096} and t in {128, 192, 256, 384, 512, 768, 1024} with 2 t <= m <= M.
  std::vector<Pair> pairs;

  // For the ablation study. The defaults are the method.
  std::string law = "count";  // the test: count (exact, randomized), hoeff, kl (Hoeffding and Chernoff bounds), ord (the first t directions)
  bool randomized = true;     // false: the exact test without randomization
  bool sign_test = true;      // false: no test, every point meets the int8 lower bound, and the answer is exact
  bool int8_bound = true;     // false: no int8 lower bound before the exact distance
  bool by_bound = false;      // true: after the opening, the points are sorted by their bounds and visited in this order
};

struct Statistics {
  int m = 0, t = 0;    // the pair that the query chose
  long passed = 0;     // points that the test kept
  long distances = 0;  // points whose exact distance was computed, in full or up to the first partial sum above the radius
};

// Holds the buffers of one thread. Several searchers can share an index.
class Searcher {
 public:
  Searcher(const Index& index, const SearchOptions& options);
  ~Searcher();
  Searcher(Searcher&&) noexcept;

  // The k nearest points found, nearest first.
  std::vector<Neighbor> Search(const float* query, Statistics* statistics = nullptr);

  // Tests: the points that the test of the last query keeps at the squared radius r2, by a plain loop over all signs.
  std::vector<uint32_t> KeptBySlowTest(double r2) const;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

// Answers batches of queries with one scan of the signs. The answers are those of a Searcher with the same pairs (m, t).
class BatchSearcher {
 public:
  // The counts take one byte per point and query. The queries choose among the pairs with t <= 384. Other pairs need t <= 448, a multiple of 16.
  BatchSearcher(const Index& index, const SearchOptions& options, int threads);
  ~BatchSearcher();
  BatchSearcher(BatchSearcher&&) noexcept;

  // queries: count vectors one after the other. The k nearest points found for each, nearest first.
  std::vector<std::vector<Neighbor>> Search(const float* queries, int count, std::vector<Statistics>* statistics = nullptr);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace stlsh
