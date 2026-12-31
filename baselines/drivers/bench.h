// What the drivers share: the data set, the timers and the output format.
//   BUILD <seconds> <bytes>                    once
//   RESULT <setting> <query> <ms> <ids ...>    per setting, timed pass and query
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <queue>
#include <string>
#include <vector>
#include <unistd.h>

namespace bench {
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}
inline long rss() {
  std::ifstream stat("/proc/self/statm");
  long pages, resident;
  if (!(stat >> pages >> resident)) std::abort();
  return resident * sysconf(_SC_PAGESIZE);
}
inline void build(Clock::time_point start, long bytes) {
  std::printf("BUILD %.9f %ld\n", elapsed(start), bytes);
}
template<class Range>
void emit(int setting, int q, double ms, const Range& ids) {
  std::printf("RESULT %d %d %.9f", setting, q, ms);
  for (auto id : ids) std::printf(" %ld", static_cast<long>(id));
  std::puts("");
}
// argv: <data set> <settings ...>. The data set is a folder with metadata.json, base.bin and queries.bin.
struct Data {
  std::string folder;
  int n, d, nq;
  std::vector<float> x, q;
  static int number(const std::string& text, const std::string& key) {
    auto at = text.find("\"" + key + "\"");
    if (at == std::string::npos) std::abort();
    return std::stoi(text.substr(text.find(':', at) + 1));
  }
  // A search whose index holds the vectors passes points = false, so that they are in memory only once.
  explicit Data(char** argv, bool points = true) : folder(argv[1]) {
    std::ifstream meta(folder + "/metadata.json");
    std::string text((std::istreambuf_iterator<char>(meta)), std::istreambuf_iterator<char>());
    n = number(text, "num_points_in_base"), d = number(text, "num_dimensions"), nq = number(text, "num_queries");
    auto load = [&](const char* file, std::vector<float>& v, int rows) {
      v.resize(size_t(rows) * d);
      std::ifstream f(folder + file, std::ios::binary);
      if (!f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(float))) std::abort();
    };
    if (points) load("/base.bin", x, n);
    load("/queries.bin", q, nq);
  }
  const float* point(int i) const { return x.data() + size_t(i) * d; }
  const float* query(int i) const { return q.data() + size_t(i) * d; }
  // Times every query <passes> times. With more than one pass, another one goes first to warm up.
  template<class Search>
  void sweep(int argc, char** argv, Search search, int passes = 1) const {
    for (int s = 2; s < argc; ++s) {
      for (int pass = passes > 1 ? -1 : 0; pass < passes; ++pass)
        for (int i = 0; i < nq; ++i) {
          auto t = Clock::now();
          auto ids = search(query(i), std::atof(argv[s]));
          double ms = 1000 * elapsed(t);
          if (pass >= 0) emit(s - 2, i, ms, ids);
        }
      std::fflush(stdout);
    }
  }
};
}
