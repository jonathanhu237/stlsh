// RoarGraph (VLDB 2024), github.com/matchyc/RoarGraph at commit 7c9ef95 with roargraph.patch: index construction from the exact neighbours of
// training queries (roargraph_knn.py), and single queries on one thread. If all points have length 1, the program uses the inner product, which then
// gives the order of the L2 distance. Otherwise it uses the L2 distance itself.
//   roargraph build <base.bin> <d> <knn.bin> <index> <N_q> <M> <L> <threads>
//   roargraph search <base.bin> <d> <queries.bin> <index> <k> <L,L,...> <out.jsonl> <ground_truth.bin> <stop>
//       one warm and three timed passes per L, until the recall reaches <stop>. The truth has 100 pairs (distance, id) per query.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "index_bipartite.h"
#include <omp.h>

namespace {

struct Roar : efanna2e::IndexBipartite {
    using IndexBipartite::IndexBipartite;
    void Data(const float *x, size_t n) {  // instead of LoadSearchNeededData, which reads another file format
        data_bp_ = x;
        nd_ = n;
    }
};

using Buffer = std::unique_ptr<float, decltype(&std::free)>;

Buffer Load(const char *path, size_t &count) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) std::exit((std::cerr << "cannot open " << path << "\n", 1));
    const size_t bytes = f.tellg();
    count = bytes / sizeof(float);
    Buffer x(static_cast<float *>(std::aligned_alloc(64, (bytes + 127) / 64 * 64)), &std::free);
    f.seekg(0);
    if (!x || !f.read(reinterpret_cast<char *>(x.get()), bytes)) std::exit((std::cerr << "cannot read " << path << "\n", 1));
    return x;
}

efanna2e::Metric MetricOf(const float *x, size_t n, unsigned d) {
    bool unit = true;
#pragma omp parallel for reduction(&& : unit)
    for (size_t i = 0; i < n; ++i) {
        double s = 0;
        for (unsigned j = 0; j < d; ++j) s += double(x[i * d + j]) * x[i * d + j];
        unit = unit && s > 1 - 1e-4 && s < 1 + 1e-4;
    }
    std::cerr << (unit ? "points of length 1, inner product\n" : "L2 distance\n");
    return unit ? efanna2e::INNER_PRODUCT : efanna2e::L2;
}

double Ms(std::chrono::steady_clock::time_point a) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); }

}  // namespace

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    size_t cells = 0, nq = 0;
    if (mode == "build" && argc == 10) {
        const unsigned d = std::stoul(argv[3]), threads = std::stoul(argv[9]);
        const Buffer base = Load(argv[2], cells);
        uint32_t trained = 0;
        std::ifstream(argv[4], std::ios::binary).read(reinterpret_cast<char *>(&trained), 4);
        efanna2e::Parameters p;
        p.Set<uint32_t>("M_sq", std::stoul(argv[6]));
        p.Set<uint32_t>("M_pjbp", std::stoul(argv[7]));
        p.Set<uint32_t>("L_pjpq", std::stoul(argv[8]));
        p.Set<uint32_t>("num_threads", threads);
        efanna2e::IndexBipartite index(d, cells / d + trained, MetricOf(base.get(), cells / d, d), nullptr);
        index.LoadLearnBaseKNN(argv[4]);
        omp_set_num_threads(threads);
        const auto t = std::chrono::steady_clock::now();
        index.BuildRoarGraph(trained, nullptr, cells / d, base.get(), p);
        std::cerr << "{\"build_s\": " << Ms(t) / 1e3 << ", \"threads\": " << threads << ", \"points\": " << cells / d << ", \"training_queries\": " << trained << "}\n";
        index.SaveProjectionGraph(argv[5]);
        return 0;
    }
    if (mode != "search" || argc != 11) return std::cerr << "usage: see the top of roargraph.cc\n", 2;
    const unsigned d = std::stoul(argv[3]), k = std::stoul(argv[6]);
    const Buffer base = Load(argv[2], cells), queries = Load(argv[4], nq);
    nq /= d;
    size_t pairs = 0;
    const Buffer truth = Load(argv[9], pairs);
    const auto *near = reinterpret_cast<const uint32_t *>(truth.get());
    if (pairs != nq * 200) return std::cerr << "truth size\n", 1;
    Roar index(d, cells / d, MetricOf(base.get(), cells / d, d), nullptr);
    index.Data(base.get(), cells / d);
    index.LoadProjectionGraph(argv[5]);
    index.InitVisitedListPool(1);
    omp_set_num_threads(1);
    FILE *out = std::fopen(argv[8], "w");
    if (!out) return std::cerr << "cannot write\n", 1;
    std::vector<unsigned> ids(k);
    std::vector<float> dists(k);
    std::stringstream list(argv[7]);
    for (std::string l; std::getline(list, l, ',');) {
        efanna2e::Parameters p;
        p.Set<uint32_t>("L_pq", std::stoul(l));
        p.Set<uint32_t>("num_threads", 1);
        size_t hits = 0;
        for (int pass = -1; pass < 3; ++pass)
            for (size_t q = 0; q < nq; ++q) {
                const auto t = std::chrono::steady_clock::now();
                index.SearchRoarGraph(queries.get() + q * d, k, q, p, ids.data(), dists);
                const double ms = Ms(t);
                if (pass < 0) {
                    for (unsigned id : ids)
                        for (unsigned j = 0; j < k; ++j) hits += near[q * 200 + 2 * j + 1] == id;
                    continue;
                }
                std::fprintf(out, "{\"plan\": \"L%s\", \"rep\": %d, \"q\": %zu, \"ms\": %.6f, \"ids\": [", l.c_str(), pass, q, ms);
                for (unsigned i = 0; i < k; ++i) std::fprintf(out, i ? ", %u" : "%u", ids[i]);
                std::fputs("]}\n", out);
            }
        const double recall = double(hits) / double(nq * k);
        std::cerr << "L " << l << " recall " << recall << "\n";
        if (recall >= std::stod(argv[10])) break;
    }
    return std::fclose(out) ? 1 : 0;
}
