// HNSW baseline for the STLSH timing (round 20, 2026-12-13): hnswlib 0.8.0 (third_party/), Euclidean distance.
//
// Three modes, all reading a dataset directory in the STLSH format (metadata.json, base.bin, queries.bin,
// ground_truth.bin with (distance, id) pairs):
//   design  draws --design data points (fixed seed) as design queries and writes their exact k nearest neighbours
//           among the other points (the point itself excluded) to --design-out, by brute force on all job threads.
//           File: int32 nd, int32 k, nd point ids, nd * k neighbour ids (nearest first).
//   build   builds one graph (--M, --efc) on all job threads and saves it to --index.
//   search  loads a graph and, for every ef in --ef, runs every real query alone on one thread, --passes times over
//           the whole query set (so a query never finds its own work still in cache), and keeps each query's median
//           time. It also runs the design queries once per ef (recall only), asking for k + 1 neighbours and dropping
//           the query point itself. ef is the only knob a user of HNSW can set at query time.
// Recall@k counts the returned ids among the true k nearest, as STLSH does. Output: one JSON line per ef with
// the mean, median and 99th percentile time, the mean and minimum recall, the share of queries below 0.99 and 0.95,
// the same for the design queries, and the per-query recall and time.
//
// Usage:
//   hnsw_time_<tag> design --data DIR --k 50 --design 200 --design-out FILE
//   hnsw_time_<tag> build  --data DIR --M 32 --efc 200 --index FILE
//   hnsw_time_<tag> search --data DIR --index FILE --design-in FILE --k 50 --ef 50,64,... --passes 3 --set NAME --out FILE
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "hnswlib/hnswlib.h"

namespace {

using Clock = std::chrono::steady_clock;
double Sec(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

long JsonInt(const std::string& s, const std::string& key) {
  const auto p = s.find("\"" + key + "\"");
  if (p == std::string::npos) { std::fprintf(stderr, "metadata lacks %s\n", key.c_str()); std::exit(1); }
  return std::stol(s.substr(s.find(':', p) + 1));
}

template <typename T>
std::vector<T> ReadBin(const std::string& path, size_t count) {
  std::vector<T> v(count);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)))) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    std::exit(1);
  }
  return v;
}

std::vector<int> SplitInts(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stoi(t));
  return v;
}

struct Meta {
  int n, d, nq, kgt;
};

Meta ReadMeta(const std::string& dir) {
  std::ifstream mf(dir + "/metadata.json");
  const std::string m((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
  return {static_cast<int>(JsonInt(m, "num_points_in_base")), static_cast<int>(JsonInt(m, "num_dimensions")),
          static_cast<int>(JsonInt(m, "num_queries")), static_cast<int>(JsonInt(m, "k"))};
}

inline float Dist2(const float* a, const float* b, int d) {
  float s = 0.f;
#pragma omp simd reduction(+ : s)
  for (int i = 0; i < d; ++i) {
    const float t = a[i] - b[i];
    s += t * t;
  }
  return s;
}

struct Stats {
  double mean, p50, p99, rec, minrec, below99, below95;
};

Stats Summarize(const std::vector<double>& ms, const std::vector<double>& rec) {
  Stats s{};
  const size_t n = rec.size();
  if (!ms.empty()) {
    std::vector<double> t = ms;
    std::sort(t.begin(), t.end());
    s.mean = std::accumulate(t.begin(), t.end(), 0.0) / t.size();
    s.p50 = t[t.size() / 2];
    s.p99 = t[std::min(t.size() - 1, static_cast<size_t>(std::ceil(0.99 * t.size())) - 1)];
  }
  s.rec = std::accumulate(rec.begin(), rec.end(), 0.0) / n;
  s.minrec = *std::min_element(rec.begin(), rec.end());
  for (double r : rec) {
    s.below99 += r < 0.99 - 1e-9 ? 1.0 / n : 0.0;
    s.below95 += r < 0.95 - 1e-9 ? 1.0 / n : 0.0;
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: hnsw_time_<tag> design|build|search --key value ...\n"); return 2; }
  const std::string mode = argv[1];
  std::map<std::string, std::string> kv;
  for (int i = 2; i + 1 < argc; i += 2) kv[std::string(argv[i]).substr(2)] = argv[i + 1];
  auto get = [&](const std::string& k, const std::string& def) { return kv.count(k) ? kv[k] : def; };
  const std::string dir = get("data", "");
  const Meta mt = ReadMeta(dir);
  const int n = mt.n, d = mt.d;
  const int k = std::stoi(get("k", "50"));
  hnswlib::L2Space space(d);

  if (mode == "design") {
    const int nd = std::stoi(get("design", "200"));
    const auto base = ReadBin<float>(dir + "/base.bin", static_cast<size_t>(n) * d);
    std::mt19937_64 rng(std::stoull(get("seed", "20261213")));
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    for (int i = 0; i < nd; ++i) std::swap(idx[i], idx[i + rng() % (n - i)]);
    std::vector<int32_t> ids(idx.begin(), idx.begin() + nd), nn(static_cast<size_t>(nd) * k);
    const auto t0 = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nd; ++i) {
      const float* q = &base[static_cast<size_t>(ids[i]) * d];
      std::vector<std::pair<float, int>> best;  // max-heap of the k nearest so far
      best.reserve(k + 1);
      for (int p = 0; p < n; ++p) {
        if (p == ids[i]) continue;
        const float v = Dist2(q, &base[static_cast<size_t>(p) * d], d);
        if (static_cast<int>(best.size()) < k) {
          best.emplace_back(v, p);
          std::push_heap(best.begin(), best.end());
        } else if (v < best.front().first) {
          std::pop_heap(best.begin(), best.end());
          best.back() = {v, p};
          std::push_heap(best.begin(), best.end());
        }
      }
      std::sort_heap(best.begin(), best.end());
      for (int j = 0; j < k; ++j) nn[static_cast<size_t>(i) * k + j] = best[j].second;
    }
    std::ofstream out(get("design-out", ""), std::ios::binary);
    const int32_t hdr[2] = {nd, k};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
    out.write(reinterpret_cast<const char*>(nn.data()), static_cast<std::streamsize>(nn.size() * 4));
    std::fprintf(stderr, "design n=%d d=%d nd=%d k=%d in %.1fs threads %d\n", n, d, nd, k, Sec(t0, Clock::now()),
                 omp_get_max_threads());
    return 0;
  }

  if (mode == "build") {
    const int M = std::stoi(get("M", "32")), efc = std::stoi(get("efc", "200"));
    std::vector<float> base = ReadBin<float>(dir + "/base.bin", static_cast<size_t>(n) * d);
    hnswlib::HierarchicalNSW<float> g(&space, n, M, efc, 100);
    const auto t0 = Clock::now();
    g.addPoint(base.data(), 0);
#pragma omp parallel for schedule(dynamic, 64)
    for (int p = 1; p < n; ++p) g.addPoint(&base[static_cast<size_t>(p) * d], p);
    const double build_s = Sec(t0, Clock::now());
    g.saveIndex(get("index", ""));
    // graph bytes per point: the level-0 links and label, plus the upper-level links actually allocated
    size_t upper = 0;
    for (int p = 0; p < n; ++p) upper += g.element_levels_[p] > 0 ? g.size_links_per_element_ * g.element_levels_[p] : 0;
    const double graph_bpp = static_cast<double>(g.size_data_per_element_ - g.data_size_) + static_cast<double>(upper) / n;
    std::printf("{\"mode\": \"build\", \"n\": %d, \"d\": %d, \"M\": %d, \"efc\": %d, \"build_s\": %.1f, \"threads\": %d, "
                "\"graph_bytes_per_point\": %.1f, \"vector_bytes_per_point\": %zu}\n",
                n, d, M, efc, build_s, omp_get_max_threads(), graph_bpp, g.data_size_);
    std::fprintf(stderr, "built n=%d d=%d M=%d efc=%d in %.1fs\n", n, d, M, efc, build_s);
    return 0;
  }

  if (mode != "search") { std::fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }
  const int passes = std::stoi(get("passes", "3"));
  const std::vector<int> efs = SplitInts(get("ef", "50,64,80,100,128,160,200,256,320,400,512,640,800,1024"));
  const auto t_load = Clock::now();
  hnswlib::HierarchicalNSW<float> g(&space, get("index", ""));
  const double load_s = Sec(t_load, Clock::now());
  const int nq = mt.nq;
  const auto queries = ReadBin<float>(dir + "/queries.bin", static_cast<size_t>(nq) * d);
  const auto gt = ReadBin<uint32_t>(dir + "/ground_truth.bin", static_cast<size_t>(nq) * mt.kgt * 2);
  std::vector<std::vector<uint32_t>> tids(nq);
  for (int q = 0; q < nq; ++q) {
    for (int i = 0; i < k; ++i) tids[q].push_back(gt[(static_cast<size_t>(q) * mt.kgt + i) * 2 + 1]);
    std::sort(tids[q].begin(), tids[q].end());
  }
  // design queries: their vectors come from the graph itself, their neighbours from the design file
  int nd = 0;
  std::vector<int32_t> dids, dnn;
  std::vector<std::vector<float>> dq;
  if (!get("design-in", "").empty()) {
    std::ifstream in(get("design-in", ""), std::ios::binary);
    int32_t hdr[2];
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    nd = hdr[0];
    if (hdr[1] < k) { std::fprintf(stderr, "design file has k=%d < %d\n", hdr[1], k); return 2; }
    dids.resize(nd);
    std::vector<int32_t> all(static_cast<size_t>(nd) * hdr[1]);
    in.read(reinterpret_cast<char*>(dids.data()), static_cast<std::streamsize>(nd * 4));
    in.read(reinterpret_cast<char*>(all.data()), static_cast<std::streamsize>(all.size() * 4));
    dnn.resize(static_cast<size_t>(nd) * k);
    for (int i = 0; i < nd; ++i) {
      std::vector<int32_t> row(all.begin() + static_cast<size_t>(i) * hdr[1], all.begin() + static_cast<size_t>(i) * hdr[1] + k);
      std::sort(row.begin(), row.end());
      std::copy(row.begin(), row.end(), dnn.begin() + static_cast<size_t>(i) * k);
      dq.push_back(g.getDataByLabel<float>(static_cast<hnswlib::labeltype>(dids[i])));
    }
  }
  FILE* out = std::fopen(get("out", "").c_str(), "a");
  const std::string set = get("set", "");
  std::fprintf(stderr, "search %s n=%d d=%d M=%zu load %.1fs nq=%d nd=%d\n", set.c_str(), n, d, g.M_, load_s, nq, nd);
  const bool emit = get("answers", "0") == "1";
  int setting = 0;
  for (int ef : efs) {
    g.setEf(ef);
    std::vector<std::vector<double>> tm(nq);
    std::vector<double> rec(nq);
    for (int ps = 0; ps < passes; ++ps)
      for (int q = 0; q < nq; ++q) {
        const auto t0 = Clock::now();
        auto res = g.searchKnn(&queries[static_cast<size_t>(q) * d], k);
        const auto t1 = Clock::now();
        tm[q].push_back(1e3 * Sec(t0, t1));
        if (ps == 0) {
          int hit = 0;
          std::vector<uint32_t> ids;
          while (!res.empty()) {
            if (emit) ids.push_back(res.top().second);
            hit += std::binary_search(tids[q].begin(), tids[q].end(), static_cast<uint32_t>(res.top().second));
            res.pop();
          }
          if (emit) {
            std::printf("R27 %d %d %.9f", setting, q, tm[q].back());
            for (auto it = ids.rbegin(); it != ids.rend(); ++it) std::printf(" %u", *it);
            std::puts("");
          }
          rec[q] = static_cast<double>(hit) / k;
        }
      }
    std::vector<double> ms(nq);
    for (int q = 0; q < nq; ++q) {
      std::sort(tm[q].begin(), tm[q].end());
      ms[q] = tm[q][tm[q].size() / 2];
    }
    std::vector<double> drec(nd);
    for (int i = 0; i < nd; ++i) {
      auto res = g.searchKnn(dq[i].data(), k + 1);
      std::vector<std::pair<float, int32_t>> v;
      while (!res.empty()) { v.emplace_back(res.top().first, static_cast<int32_t>(res.top().second)); res.pop(); }
      std::sort(v.begin(), v.end());
      int hit = 0, used = 0;
      for (const auto& [dist, id] : v) {
        if (id == dids[i] || used == k) continue;  // drop the query point itself, keep the k nearest of the rest
        ++used;
        hit += std::binary_search(dnn.begin() + static_cast<size_t>(i) * k, dnn.begin() + static_cast<size_t>(i + 1) * k, id);
      }
      drec[i] = static_cast<double>(hit) / k;
    }
    const Stats s = Summarize(ms, rec);
    const Stats ds = nd > 0 ? Summarize({}, drec) : Stats{};
    std::fprintf(out,
                 "{\"set\": \"%s\", \"M\": %zu, \"ef\": %d, \"k\": %d, \"passes\": %d, \"ms\": %.4f, \"ms_p50\": %.4f, "
                 "\"ms_p99\": %.4f, \"recall\": %.5f, \"min_recall\": %.3f, \"below_099\": %.3f, \"below_095\": %.3f, "
                 "\"design_recall\": %.5f, \"design_min\": %.3f, \"design_below_099\": %.3f, \"load_s\": %.1f, \"q_recall\": [",
                 set.c_str(), g.M_, ef, k, passes, s.mean, s.p50, s.p99, s.rec, s.minrec, s.below99, s.below95, ds.rec,
                 ds.minrec, ds.below99, load_s);
    for (int q = 0; q < nq; ++q) std::fprintf(out, "%s%.3f", q ? ", " : "", rec[q]);
    std::fprintf(out, "], \"q_ms\": [");
    for (int q = 0; q < nq; ++q) std::fprintf(out, "%s%.4f", q ? ", " : "", ms[q]);
    std::fprintf(out, "]}\n");
    std::fflush(out);
    std::fprintf(stderr, "ef %d ms %.3f recall %.4f min %.2f design %.4f\n", ef, s.mean, s.rec, s.minrec, ds.rec);
    ++setting;
    if (!emit && s.minrec >= 1.0 && (nd == 0 || ds.minrec >= 1.0)) break;  // every query exact: larger ef only costs time
  }
  std::fclose(out);
  return 0;
}
