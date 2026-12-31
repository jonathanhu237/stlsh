// The laws behind the test and behind the choice of its parameters.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stlsh {

// x with P(N(0, 1) > x) = p.
double NormalUpper(double p);

// The layout of a threshold table. Let s be the largest |g . z| / |z| among the directions that the query did not choose, its cut, and C the
// number of mismatches of a point. For the cut's cell, C and a uniform u in 0..15, the table gives an upper bound on the cosines between the point
// and the query that the randomized test at level alpha does not reject: the first cosine of the grid that it rejects, or 1.
constexpr int kCuts = 768, kCutSteps = 256;       // cells of width 1/256 from 0 to 3
constexpr int kCosines = 801, kZeroCosine = 300;  // cosines -0.6, -0.598, ..., 1
constexpr int kLevels = 16;                       // values of the uniform

class ThresholdTable {
 public:
  // Reads <folder>/<law><t>-<alpha_ppm>.bin, written by make_tables.
  ThresholdTable(const std::string& folder, const std::string& law, int t, int alpha_ppm);
  // The cosines for the counts 0..t, 16 values of u each. Null beyond the last cut, where 1 bounds every cosine.
  const uint16_t* Row(double cut) const {
    return cut >= 0 && cut < double(kCuts) / kCutSteps ? &cosine_[size_t(int(cut * kCutSteps)) * (t_ + 1) * kLevels] : nullptr;
  }

 private:
  int t_;
  std::vector<uint16_t> cosine_;
};

// Cosine number i of the grid, rounded up. A larger cosine gives a smaller lower bound on the distance.
float GridCosine(int i);

// The count C of the t strongest of m signs as a normal variable of variance 1: Score(cosine) = 2 sqrt(t) arcsin sqrt(p(cosine)), p the
// probability of a mismatch, on 2,049 cosines from -1 to 1 in steps of 1/1024. The values are 64 times the scores.
std::vector<float> MismatchScores(int m, int t);

}  // namespace stlsh
