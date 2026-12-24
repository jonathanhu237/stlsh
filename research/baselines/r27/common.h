#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <queue>
#include <string>
#include <vector>
#include <unistd.h>

namespace r27 {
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
  std::printf("R27BUILD %.9f %ld\n", elapsed(start), bytes);
}
template<class Range>
void emit(int setting, int q, double ms, const Range& ids) {
  std::printf("R27 %d %d %.9f", setting, q, ms);
  for (auto id : ids) std::printf(" %ld", static_cast<long>(id));
  std::puts("");
}
struct Data {
  int n, d;
  std::vector<float> x, q;
  Data(char** argv) : n(std::atoi(argv[2])), d(std::atoi(argv[3])),
                      x(size_t(n) * d), q(100 * d) {
    auto load = [&](const char* file, std::vector<float>& v) {
      std::ifstream f(std::string(argv[1]) + file, std::ios::binary);
      if (!f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(float))) std::abort();
    };
    load("/base.bin", x);
    load("/queries.bin", q);
  }
  const float* point(int i) const { return x.data() + size_t(i) * d; }
  const float* query(int i) const { return q.data() + size_t(i) * d; }
  template<class Search>
  void sweep(int argc, char** argv, Search search) const {
    for (int s = 4; s < argc; ++s) {
      for (int i = 0; i < 100; ++i) {
        auto t = Clock::now();
        auto ids = search(query(i), std::atof(argv[s]));
        double ms = 1000 * elapsed(t);
        emit(s - 4, i, ms, ids);
      }
      std::fflush(stdout);
    }
  }
};
}
