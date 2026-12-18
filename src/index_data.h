// What the index stores.
#pragma once
#include <vector>

#include "aligned.h"
#include "stlsh/stlsh.h"

namespace stlsh {

constexpr int kGroups = 64;    // groups of equal size by the length |x - mean|, which share a threshold of the test
constexpr int kBands = 16;     // the same for a first look when a query counts more than kMaxByteSigns signs
constexpr int kSample = 1024;  // points from which a query estimates its cost and its k-th distance

// The int8 copy of a point v = x - mean is c = round(v / scale). These numbers end its row.
struct RowTerms {
  float scale, error;  // error >= |v - scale c|
  int32_t norm2;       // |c|^2
  int32_t unused;
};

// Points in groups of equal size by length, with the smallest and the largest length of every group.
template <int kCount>
struct LengthGroups {
  std::vector<uint8_t> of;  // group of every point
  float low[kCount] = {}, high[kCount] = {};
};

struct Index::Data {
  int n = 0, d = 0, directions = 0;
  std::vector<float> base;       // n x d, in the order of the input
  std::vector<double> mean;      // of the points
  std::vector<float> direction;  // directions x d standard normal numbers
  double longest_direction = 0;

  // Everything below is in storage order: the points sorted by their first 64 signs, so that near points tend to lie together.
  std::vector<uint32_t> id;  // position -> row of the input
  long words = 0;            // of a sign plane, a multiple of 4
  AlignedVector<uint64_t> planes;  // directions x words: bit i of plane j is the sign of point i on direction j
  std::vector<float> length;       // |x - mean|
  std::vector<uint8_t> uniform;    // 4 random bits per point for the randomized test
  LengthGroups<kGroups> group;
  LengthGroups<kBands> band;

  int row_bytes = 0, code_bytes = 0;  // of an int8 row with its terms, and the part that a dot product reads
  AlignedVector<int8_t> codes;
  const int8_t* Row(long p) const { return codes.data() + size_t(p) * row_bytes; }

  int sample = 0;  // min(n, kSample)
  AlignedVector<int8_t> sample_codes;
  std::vector<float> sample_length;

  const RowTerms& Terms(const int8_t* row) const { return *reinterpret_cast<const RowTerms*>(row + row_bytes - sizeof(RowTerms)); }
};

}  // namespace stlsh
