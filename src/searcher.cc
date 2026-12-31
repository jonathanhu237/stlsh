#include "query_state.h"

namespace stlsh {

struct Searcher::State {
  Setup setup;
  QueryState query;
  State(const Index& index, const SearchOptions& options) : setup(index, options, 1024), query(setup) {}
};

Searcher::Searcher(const Index& index, const SearchOptions& options) : state_(new State(index, options)) {}
Searcher::~Searcher() = default;
Searcher::Searcher(Searcher&&) noexcept = default;

std::vector<Neighbor> Searcher::Search(const float* q, Statistics* statistics) {
  QueryState& s = state_->query;
  s.Begin(q);
  if (!s.options.sign_test) {
    s.ScanInt8();
    return s.Finish(statistics);
  }
  s.SetTest();
  s.CountMismatches();
  s.Open();
  if (s.options.by_bound) s.VisitByBound();
  else s.Sweep(0, s.x.n, kInfinity, true);
  return s.Finish(statistics);
}

std::vector<uint32_t> Searcher::KeptBySlowTest(double r2) const {
  const QueryState& s = state_->query;
  std::vector<uint32_t> kept;
  for (int p = 0; p < s.x.n; ++p) {
    int count = 0;
    for (int j : s.chosen) count += int(((s.x.planes[size_t(j) * s.x.words + p / 64] ^ s.flip[j]) >> (p % 64)) & 1);
    const float a = s.x.length[p];
    const float cosine = s.count_cosine[count * kLevels + s.uniform[p]];
    if (LowerBound(a, s.length, cosine, std::fma(a, a, s.length * s.length)) <= r2) kept.push_back(s.x.id[p]);
  }
  return kept;
}

}  // namespace stlsh
