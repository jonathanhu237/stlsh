// STLSH: k-nearest-neighbor search under Euclidean distance with sign tests.
//
// The index stores the signs of M random projections of every point. A query counts, on its t strongest directions among the first m,
// how often the sign of a point differs from its own, and a binomial test at level alpha drops the points that are farther than the
// current k-th distance. What the test keeps meets an int8 lower bound on its distance and then its exact distance.
//
// Guarantee: for every query, each of the k nearest points is missing from the answer with probability at most alpha, over the random
// directions and the random numbers of the test. The choice of (m, t) uses neither, so it affects the time only.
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

}  // namespace stlsh
