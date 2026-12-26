// STLSH in C++ (round 19, 2026-12-12): k-nearest-neighbour search with a per-neighbour recall guarantee from
// query-chosen sign bits and exact Poisson-binomial count tests. It implements the design that the Python simulators
// of rounds 15c and 16a settled, as a real search with real query times.
//
// Index (built in memory):
//   * a bank of M Gaussian directions g_j (seed, or --bank: M x d float32 from a file, for checks against Python);
//   * the origin mu: the data mean or 0 (--center auto: the mean when the raw data is not unit length);
//   * M sign planes, plane j holding bit [g_j . (x - mu) >= 0] of every point, stored back to back (ceil(n/8) bytes);
//   * a 1-byte norm band per point (256 quantile bands of |x - mu|, or one band when the norms are nearly equal);
//   * the raw vectors (minus mu) in the RP storage order of the rank file, vpp = page / (4 d) per page.
// Every array is kept in RP order, so the raw page of the point at position i is i / vpp.
//
// Query q: z_j = g_j . (q - mu) / |q - mu|. A point x at cosine rho to q - mu has sign bit j different from the
// query's with probability p_j(rho) = Phi(-rho |z_j| / sqrt(1 - rho^2)), independently over j given z. The query
// reads t planes, chosen by --policy:
//   top     the t largest |z_j| (round 15);
//   fisher  the t largest Fisher informations about rho at a reference cosine theta0 (round 16), theta0 fixed at
//           build time (median, over data points used as queries, of the null cosine of the k-th neighbour at radius
//           r_k / c). The choice depends only on z and theta0, never on the data's bits, so the test stays exact.
// It counts each point's mismatches C(x) and visits points in order of an estimated distance. A visited point whose
// count passes the test at the current radius R has its raw page read and every vector on it verified; R is the k-th
// smallest verified distance. The test for a point of norm band b: C(x) <= c_t(theta_b), the (1 - alpha) quantile of
// the Poisson-binomial count at the band's null cosine theta_b, the smallest cosine a point of the band can have and
// still be within R / c of q (exact, on a grid of cosines rounded down, so conservative). A band that cannot reach
// R / c at all is rejected outright. Every unread point failed the test at some radius R' >= the final R, so each true
// neighbour is missed with probability at most alpha (c = 1), and with c > 1 each true neighbour x_i is returned or
// every returned point lies within c r_i (THEORY.md Theorem 2; the c-k-ANN statements follow by a union bound).
//
// Counting uses bit-sliced counters over tiles of 65,536 points (the counters stay in L2), fed eight planes at a
// time through a carry-save tree, and turns each tile's counters into one 16-bit count per point with a byte-spread
// table. Flip probabilities, cosine estimates and the estimate table (per norm band and count) are computed only for
// the grid points and counts a query needs. The warm list comes from one pass with a bounded heap and vector
// prefilters, and survivors of one norm band are put in order with a counting sort. None of this changes a result:
// pages and recall equal those of the plain version query by query. Query time is measured per query on one thread:
// z and the bit order, the counts up to t,
// the distance estimates, and the walk with its thresholds and exact distances. Each (t, alpha, c) row reports the
// time of a search that reads exactly t planes.
//
// Output (one JSON line per row): policy, c, bits t, alpha, io = plane pages + norm-code pages + raw pages, recall,
// min recall, overall ratio (mean of r_hat_i / r_i), max ratio, the share of queries meeting c-k-ANN (max ratio <= c),
// the share with the exact top k, and the query time (mean, p50, p90) with its parts.
//
// Sparse offset lists (--lists u, round 21): in place of the M sign planes, two
// sorted lists of positions per direction, L_j^+ = {i : g_j . xbar_i >= u} and L_j^- = {i : g_j . xbar_i <= -u}, with
// xbar_i = (x_i - mu) / |x_i - mu|. The position gaps are Rice coded (gap - 1 = q 2^l + r: q zero bits, a one bit, then
// r in l = --rice bits, least significant bit first), each list starts on a byte, and the lists lie back to back in the
// order (0, +), (0, -), (1, +), ... A query takes the t largest |z_j| among the eligible directions (|z_j| >= u; fewer
// than t if fewer are eligible) and reads only the list on the side of sign(z_j). A point missing from a chosen list is a
// mismatch: given z it happens with probability p_j(rho) = Phi((u - rho h_j) / sqrt(1 - rho^2)), h_j = |z_j|,
// independently over j, and p_j falls in rho because h_j >= u. So the count test, the estimates and the walk above are
// unchanged; only the flip probabilities, the counting (decode the lists, count hits, mismatches = t - hits) and the
// page count (the union of the chosen lists' byte ranges) differ. Policy top only. The list directory (12 bytes per
// list) and the bank stay in memory, like the bank of the sign planes.
//
// Validity fixes (round 22, 2026-12-14, THEORY.md): labeled random streams for the bank, the page uniforms, the
// design points and the reference sample (--legacy-seeds 1 restores the old seeds, for checks only); page uniforms as
// 53-bit integers with the randomized rejection rounded down; no norm floor, exact handling of zero norms and of a
// query with no eligible direction, outward norm-band ends; the result heap under (distance, original id), with a
// tie-aware recall (recall_t) next to the id recall. The header reports streams, certified (0 with --bands compat or a
// bank from a file) and the tie order.
//
// PCA residual test (--pca r, THEORY.md section 8). PcaBasis finds r orthonormal directions V on all centred points.
// A fixed start and sums in 64 fixed blocks keep V independent of the bank and the thread count.
// Each query reads every point's y(x) = V xbar (r float32 per point, pca_pages in all). The lists or sign planes and
// the norm bands are built on the residual xbar - V^T y. Since |x - q|^2 = pi(x) + |xbar_perp - q_perp|^2 with
// pi(x) = |y(x) - y_q|^2, a point with pi(x) > R^2 is ruled out exactly, and every other point is tested on its residual
// at its own radius R_perp(x) = sqrt(R^2 - pi(x)) (PointThr), with margins for float32 rounding. Points at the origin of
// the test (zero norm, or zero residual) are kept or ruled out by their exact distance and never tested on counts
// (ZeroKeep; this also fixes the round 22 handling of zero norms, found in the audit of round 24).
//
// Build (in qalsh-h-cmax100:local; Eigen is optional, and without AVX2 the AVX variant of the vector erfc is used):
//   g++ -std=c++17 -O3 -DNDEBUG -march=native -fopenmp -I/usr/include/eigen3 stlsh.cc -o stlsh_r24 -lmvec
// Usage:
//   stlsh_r24 <dataset dir> --rank out/rank/rank-sift.bin --page 4096 [--k 50] [--alpha 0.1,0.01] [--c 1]
//               [--levels 32,48,64,96,128,192,256,384,512] [--policy top,fisher] [--M 1024] [--seed 15]
//               [--center auto|0|1] [--bands auto|compat] [--dead 1|0] [--bank file] [--theta0 auto|<cosine>]
//               [--samples 128] [--queries 0] [--perq 0|1] [--rand 0,1] [--design 0] [--qthreads 0]
//               [--lists 0|u] [--rice 5] [--layout 1] [--chunk 8192] [--check 0|1|2] [--savebank file]
//               [--dump prefix --dumpn 0] [--pca 0|r] [--pca-check 0|1]
//               [--route-s 96 --route-s2 192 --ladder 0.6,0.45] [--ladder-ref 0|1]
//               [--bank-m M] [--jl m] [--fast-top 1] [--qthreads-proj t] [--build-threads t] [--timing-plan file]
//               [--screen 8] [--screen-check 1]
// --screen 8 uses two signed byte passes for top selection. Only exact projections reach the search.
// --screen-check 1 pairs each timing plan row with its unscreened control and checks both after timing.
// --bank-m is an alias for --M. With --jl the bank has m columns and uses a separate Gaussian map.
// --fast-top sorts just the eligible lists. --qthreads-proj partitions the projection rows of one query.
// --timing-plan runs independent fixed and ladder timings on prefixes of one index. See run_r28.sh.
// --order-plan FILE runs the round 31 grid. Use basis in place of FILE to fit
// the head rows. --order-basis PREFIX names the saved rows. --order-tables DIR
// names the offline tables. --order-scalar 1 uses direct score cutoffs.
// --check N compares the first N queries in both visit orders on this path.
// --ladder c1,c2 runs one search at c = 1 per test query and setting. The last request is max(levels).
// --ladder-ref 1 adds the round 25 estimate after timing. --check 1 also checks the union and every test.
// For small fixtures, --check 2 also checks every threshold against a full long double recurrence.
// --lists u > 0 builds sparse lists (with --M 3000 --policy top in round 21). --layout 0 stores each list's Rice codes
// one after another (round 21c), --layout 1 the same bits split: all l-bit remainders first, then all unary parts, so
// that a position does not wait on the decoding of the one before (same bytes per list, same pages). --chunk B builds
// the counts B points at a time in a small buffer (0: one hit counter per point, as in round 21c). --check 1 decodes
// every list and checks it against the projections of sampled points. --savebank writes the bank (M x d float32). --dump writes, for the first
// --dumpn queries at the last level, first alpha and rand setting: the chosen directions, the thresholds of every band
// at the final radius (<prefix>.q<i>.json) and every point's count (<prefix>.q<i>.cnt, uint16, storage order).
// --qthreads sets the threads that run queries (0: all); the build always uses every thread. For query times on one
// thread, run with all of a job's threads and --qthreads 1.
// --bands compat --dead 0 --bank <numpy bank> reproduces the round 15c Python search (one band with |x| = 1 for unit data, no
// outright rejection), for checking this program against the Python search.

#if __has_include(<Eigen/Dense>)
#include <Eigen/Dense>
#define SIGN_SEARCH_EIGEN 1
#endif
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__AVX2__)
extern "C" __m256d _ZGVdN4v_erfc(__m256d);  // glibc libmvec (link with -lmvec): erfc of 4 doubles, a few ulps
#define VEC_ERFC _ZGVdN4v_erfc
#else
extern "C" __m256d _ZGVcN4v_erfc(__m256d);  // the AVX variant, for CPUs without AVX2
#define VEC_ERFC _ZGVcN4v_erfc
#endif

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kNbit = 11;     // counts up to 2047
constexpr int kK0 = 128;      // warm list
constexpr int kChunk = 32;    // thresholds are refreshed every 32 visited points
constexpr int kGrid = 534;    // cosine grid -0.6, -0.597, ..., 0.999 (as numpy arange(-0.6, 0.9995, 0.003))
constexpr long kTileWords = 1024;  // counting tile: 65,536 points (1,024 to 4,096 words time the same)
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr int kMaxPca = 64;   // round 24: most PCA directions

double Sec(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
double GridTheta(int g) { return -0.6 + 0.003 * g; }

// Validity fixes (round 22, 2026-12-14). Every random source of a run has its own stream, keyed by the run seed and a
// label, so the Gaussian bank, the page uniforms, the design points and the reference sample are modeled as independent
// sources (the theorem assumes this for the ideal random functions). A setting chosen from design rows must be used only
// on runs with other seeds: the design rows of a run share its bank. --legacy-seeds 1 restores the old seed expressions,
// for checks against runs made before these fixes.
enum StreamLabel : uint64_t { kStreamBank = 1, kStreamPageU = 2, kStreamDesign = 3, kStreamTheta = 4, kStreamJL = 5, kStreamRowU = 74 };
inline uint64_t Mix64(uint64_t z) {  // SplitMix64 finalizer
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
inline uint64_t StreamSeed(uint64_t seed, uint64_t label, uint64_t idx = 0) {
  uint64_t h = Mix64(seed + 0x9E3779B97F4A7C15ull);
  h = Mix64(h ^ (label * 0xD6E8FEB86659FD93ull + 0x632BE59BD9B4E019ull));
  return Mix64(h ^ (idx * 0xA0761D6478BD642Full + 0xE7037ED1A0B428DBull));
}

struct Args {
  std::string dir, rank, bank, out = "-", savebank, dump;
  std::string order, basis, cells, tables;
  std::string ts;  // round 74: the numbers of signs that a query of a plan with t = 0 chooses from, e.g. 192,384. 192:2048,384:4096 gives each its own number of directions to choose from (round 81)
  int scalar = 0, order_passes = 3, order_version = 31;  // 33: order33.h (round 33 visit order)
  int order_calib = 0;  // round 42: per query, own-radius events of the true first order_calib neighbours
  // Round 44: pf_sig is the second-test signature prefetch distance, pf_row = 1 prefetches whole rows before verifying,
  // p6 > 0 sorts the candidates in two parts (order33.h).
  int pf_sig = 8, pf_row = 0, p6 = 0;
  int pf_lines = 99;  // round 74, visit 3: cache lines of an int8 row fetched ahead, all of them by default (0: the visit of rounds 45 to 73)
  int look8 = 1;      // round 74, ablation: 0 leaves out the int8 lower bound in the visit of --direct
  int uniforms = 1;   // round 74, ablation: 0 sets the uniform of every row to 1, the exact test without randomization
  int wide = 0;       // round 75, ablation: 1 tests a query whose cut is 2 or more with one more bin (Table::Load), 0 keeps all its rows
  int terms = 1;      // round 74: 1 keeps the scale, error and length of an int8 row in the row itself, 0 in an array of their own
  int bytes = 1;     // round 74: the screen reads the counts as bytes (0: as 16-bit numbers, before 2026-12-23 17:00)
  // Round 74, visit 3 without a head. 1: one comparison per row, 64 groups by norm, one uniform per row, and an opening that runs the same
  // test at a guessed radius. 2: the opening takes the rows with the fewest mismatches instead. 0: a bound per row and page uniforms.
  int direct = 1;
  double order_rho = 3;  // round 74: what an int8 row read on its own costs against a row read in order, measured on Centaurus
  int fproj = 1;     // round 74: project the query in single precision, on the directions within the depth only (0: as before)
  int block = 1024;   // round 74, visit 3: rows of a block, at most 1,024 and a multiple of 32
  int blocks = 0;     // round 74, visit 3 with the one-step test: 0 reads the blocks in storage order, 1 reads the blocks where most rows pass first
  double all = 0;  // round 78, visit 3: every row is read without the test when more than this share of the sampled rows passes it (0: never)
  int pilot = 1024;  // round 78: rows of the sample from which a query chooses its number of signs, the landmarks first (--order-ts)
  double dense = 0;  // round 74, visit 3: a block is read whole when more than this share of its rows passes the test (0: never, -1: 1 / order_rho)
  int first = 1024;  // round 74, visit 3: about n / first rows are visited before the sweep, 0 for none (order33.h)
  int q8 = 0;  // round 45: 1 = an int8 lower bound on the distance before the full row is read (order33.h)
  int shift = 0;  // round 49 (order33.h): query vector z = (q - gamma mu) - H^T t; 0 off, 1 mean shift only, 2 rank rule, 3 bottom rank always, 4 (round 52) rank rule with no shift when it picks rank 0
  int shift_rank = -1;  // round 49: rank of the stored bottom subspace, -1 = the variance rule
  int order_exact = 1;  // round 42 (default 1 since 2026-12-19): exact data signs, double query norm, wider second-table margin (order33.h)
  std::string timing_plan;
  int jl = 0, fast_top = 0, proj_threads = 1, build_threads = 0;
  int screen = 0, screen_check = 0;
  int page = 0, k = 50, M = 1024, queries = 0, samples = 128, dead = 1, perq = 0, design = 0, qthreads = 0;
  double lists = 0;  // sparse lists with this u (0: sign planes)
  int rice = 5, check = 0, dumpn = 0, layout = 1, chunk = 8192;
  int pca = 0, pca_check = 0;  // Number of PCA directions fitted to all points. Zero turns PCA off.
  uint64_t seed = 15;
  int legacy_seeds = 0;  // 1: the seed expressions of rounds 19 to 21 (checks only)
  std::string center = "auto", bands = "auto", theta0 = "auto";
  std::vector<double> alphas{0.1, 0.01}, cs{1.0};
  std::vector<int> levels{32, 48, 64, 96, 128, 192, 256, 384, 512};
  // round 21h: log the inputs of a rule for t. route_s > 0 names the short level s of the distance-cutoff route: per
  // query and cutoff cosine, the extra raw pages the long route reads to keep the short test (see --route-s below)
  int route_s = 0;
  std::vector<double> route_cos{0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
  // round 21i: the middle rung of a three-level ladder. route_s2 > 0 names the middle level: per query and pair of
  // cutoffs (the first from --route-cos at route_s, the second from --route-cos2 at route_s2), the extra raw pages the
  // longest route reads to keep both shorter tests
  int route_s2 = 0;
  std::vector<double> route_cos2{0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
  std::vector<double> ladder;
  int ladder_ref = 0;
  std::vector<std::string> policies{"top", "fisher"};
  std::vector<int> rands{0};
};

std::vector<std::string> Split(const std::string& s) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(x);
  return v;
}

Args ParseArgs(int argc, char** argv) {
  Args a;
  if (argc < 2) { std::fprintf(stderr, "usage: stlsh <dataset dir> --rank <file> --page <bytes> [...]\n"); std::exit(2); }
  a.dir = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string f = argv[i];
    if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", f.c_str()); std::exit(2); }
    const std::string v = argv[++i];
    if (f == "--rank") a.rank = v;
    else if (f == "--order-plan") a.order = v;
    else if (f == "--order-basis") a.basis = v;
    else if (f == "--order-cells") a.cells = v;
    else if (f == "--order-tables") a.tables = v;
    else if (f == "--order-ts") a.ts = v;
    else if (f == "--order-scalar") a.scalar = std::stoi(v);
    else if (f == "--order-passes") a.order_passes = std::stoi(v);
    else if (f == "--order-exact") a.order_exact = std::stoi(v);
    else if (f == "--pf-sig") a.pf_sig = std::stoi(v);
    else if (f == "--pf-row") a.pf_row = std::stoi(v);
    else if (f == "--pf-lines") a.pf_lines = std::stoi(v);
    else if (f == "--terms") a.terms = std::stoi(v);
    else if (f == "--look8") a.look8 = std::stoi(v);
    else if (f == "--uniforms") a.uniforms = std::stoi(v);
    else if (f == "--wide") a.wide = std::stoi(v);
    else if (f == "--p6") a.p6 = std::stoi(v);
    else if (f == "--bytes") a.bytes = std::stoi(v);
    else if (f == "--order-rho") a.order_rho = std::stod(v);
    else if (f == "--fproj") a.fproj = std::stoi(v);
    else if (f == "--direct") a.direct = std::stoi(v);
    else if (f == "--dense") a.dense = std::stod(v);
    else if (f == "--all") a.all = std::stod(v);
    else if (f == "--pilot") a.pilot = std::stoi(v);
    else if (f == "--blocks") a.blocks = std::stoi(v);
    else if (f == "--block") a.block = std::stoi(v);
    else if (f == "--first") a.first = std::stoi(v);
    else if (f == "--q8") a.q8 = std::stoi(v);
    else if (f == "--shift") a.shift = std::stoi(v);
    else if (f == "--shift-rank") a.shift_rank = std::stoi(v);
    else if (f == "--order-calib") a.order_calib = std::stoi(v);
    else if (f == "--order-version") a.order_version = std::stoi(v);
    else if (f == "--bank") a.bank = v;
    else if (f == "--out") a.out = v;
    else if (f == "--page") a.page = std::stoi(v);
    else if (f == "--k") a.k = std::stoi(v);
    else if (f == "--M" || f == "--bank-m") a.M = std::stoi(v);
    else if (f == "--jl") a.jl = std::stoi(v);
    else if (f == "--fast-top") a.fast_top = std::stoi(v);
    else if (f == "--screen") a.screen = std::stoi(v);
    else if (f == "--screen-check") a.screen_check = std::stoi(v);
    else if (f == "--qthreads-proj") a.proj_threads = std::stoi(v);
    else if (f == "--timing-plan") a.timing_plan = v;
    else if (f == "--build-threads") a.build_threads = std::stoi(v);
    else if (f == "--queries") a.queries = std::stoi(v);
    else if (f == "--samples") a.samples = std::stoi(v);
    else if (f == "--dead") a.dead = std::stoi(v);
    else if (f == "--perq") a.perq = std::stoi(v);
    else if (f == "--design") a.design = std::stoi(v);
    else if (f == "--qthreads") a.qthreads = std::stoi(v);
    else if (f == "--rand") { a.rands.clear(); for (auto& x : Split(v)) a.rands.push_back(std::stoi(x)); }
    else if (f == "--seed") a.seed = std::stoull(v);
    else if (f == "--legacy-seeds") a.legacy_seeds = std::stoi(v);
    else if (f == "--center") a.center = v;
    else if (f == "--bands") a.bands = v;
    else if (f == "--theta0") a.theta0 = v;
    else if (f == "--alpha") { a.alphas.clear(); for (auto& x : Split(v)) a.alphas.push_back(std::stod(x)); }
    else if (f == "--c") { a.cs.clear(); for (auto& x : Split(v)) a.cs.push_back(std::stod(x)); }
    else if (f == "--levels") { a.levels.clear(); for (auto& x : Split(v)) a.levels.push_back(std::stoi(x)); }
    else if (f == "--route-s") a.route_s = std::stoi(v);
    else if (f == "--route-cos") { a.route_cos.clear(); for (auto& x : Split(v)) a.route_cos.push_back(std::stod(x)); }
    else if (f == "--route-s2") a.route_s2 = std::stoi(v);
    else if (f == "--route-cos2") { a.route_cos2.clear(); for (auto& x : Split(v)) a.route_cos2.push_back(std::stod(x)); }
    else if (f == "--ladder") {
      std::istringstream in(v);
      double c1, c2;
      char comma;
      if (!(in >> c1 >> comma >> c2) || comma != ',' || !(in >> std::ws).eof() ||
          !(1 >= c1 && c1 >= c2 && c2 >= -1)) {
        std::fprintf(stderr, "--ladder needs two cosines with 1 >= c1 >= c2 >= -1\n");
        std::exit(2);
      }
      a.ladder = {c1, c2};
    }
    else if (f == "--ladder-ref") a.ladder_ref = std::stoi(v);
    else if (f == "--policy") a.policies = Split(v);
    else if (f == "--lists") a.lists = std::stod(v);
    else if (f == "--rice") a.rice = std::stoi(v);
    else if (f == "--layout") a.layout = std::stoi(v);
    else if (f == "--chunk") a.chunk = std::stoi(v);
    else if (f == "--check") a.check = std::stoi(v);
    else if (f == "--savebank") a.savebank = v;
    else if (f == "--dump") a.dump = v;
    else if (f == "--dumpn") a.dumpn = std::stoi(v);
    else if (f == "--pca") a.pca = std::stoi(v);
    else if (f == "--pca-check") a.pca_check = std::stoi(v);
    else { std::fprintf(stderr, "unknown option %s\n", f.c_str()); std::exit(2); }
  }
  if (a.jl < 0 || a.build_threads < 0 || a.proj_threads < 1 || (a.proj_threads > 1 && a.qthreads > 1) ||
      (a.fast_top && !(a.lists > 0))) {
    std::fprintf(stderr, "need jl >= 0, positive projection threads for one query, and lists for fast-top\n");
    std::exit(2);
  }
  if (a.proj_threads > 1) a.qthreads = 1;
  if ((a.screen != 0 && a.screen != 8) || (a.screen && a.policies != std::vector<std::string>{"top"}) ||
      (a.screen_check && (a.screen != 8 || a.timing_plan.empty() || a.screen_check != 1))) {
    std::fprintf(stderr, "use --screen 8 with --policy top, add --timing-plan for --screen-check 1\n");
    std::exit(2);
  }
#ifndef __AVX2__
  if (a.screen) { std::fprintf(stderr, "--screen needs AVX2\n"); std::exit(2); }
#endif
  if (a.jl) {
    for (double alpha : a.alphas) if (!(alpha > 0 && alpha < 1)) {
      std::fprintf(stderr, "--jl needs 0 < alpha < 1\n");
      std::exit(2);
    }
  }
  if (a.lists < 0 || a.rice < 1 || a.rice > 24) { std::fprintf(stderr, "--lists must be >= 0 and --rice in 1..24\n"); std::exit(2); }
  if ((a.layout != 0 && a.layout != 1) || a.chunk < 0) { std::fprintf(stderr, "--layout must be 0 or 1, --chunk >= 0\n"); std::exit(2); }
  if (a.lists > 0)
    for (auto& p : a.policies)
      if (p != "top") { std::fprintf(stderr, "sparse lists take policy top only\n"); std::exit(2); }
  if (a.pca < 0 || a.pca > kMaxPca) { std::fprintf(stderr, "--pca must be in 0..%d\n", kMaxPca); std::exit(2); }
  if (a.rank.empty() || a.page <= 0) { std::fprintf(stderr, "--rank and --page are required\n"); std::exit(2); }
  if (a.levels.empty()) { std::fprintf(stderr, "missing levels\n"); std::exit(2); }
  std::sort(a.levels.begin(), a.levels.end());
  if (a.screen && a.levels.front() < 1) { std::fprintf(stderr, "screen needs positive levels\n"); std::exit(2); }
  if (!a.ladder.empty()) {
    a.levels.erase(std::unique(a.levels.begin(), a.levels.end()), a.levels.end());
    if (a.cs != std::vector<double>{1} || a.design || a.k <= 0 || a.route_s <= 0 ||
        a.route_s >= a.route_s2 || a.route_s2 >= a.levels.back()) {
      std::fprintf(stderr, "--ladder needs test queries, c = 1, k > 0 and 0 < route-s < route-s2 < max(levels)\n");
      std::exit(2);
    }
    for (int t : {a.route_s, a.route_s2}) {
      auto it = std::lower_bound(a.levels.begin(), a.levels.end(), t);
      if (*it != t) a.levels.insert(it, t);
    }
    a.route_cos = {a.ladder[0]};
    a.route_cos2 = {a.ladder[1]};
  } else if (a.ladder_ref) {
    std::fprintf(stderr, "--ladder-ref requires --ladder\n");
    std::exit(2);
  }
  if (a.levels.back() > a.M || a.levels.back() >= (1 << kNbit)) { std::fprintf(stderr, "levels exceed the bank\n"); std::exit(2); }
  for (double c : a.cs) if (c < 1.0) { std::fprintf(stderr, "c must be >= 1\n"); std::exit(2); }
  for (auto& p : a.policies)
    if (p != "top" && p != "fisher" && p.rfind("fisherq:", 0) != 0 && p.rfind("fisher:", 0) != 0) { std::fprintf(stderr, "unknown policy %s\n", p.c_str()); std::exit(2); }
  if (a.dense < 0) a.dense = 1 / a.order_rho;
  if (a.block < 32 || a.block > 1024 || a.block % 32 || a.order_rho <= 0) { std::fprintf(stderr, "--block must be a multiple of 32 up to 1024, --order-rho positive\n"); std::exit(2); }
  return a;
}

long JsonInt(const std::string& text, const std::string& key) {
  auto p = text.find("\"" + key + "\"");
  if (p == std::string::npos) { std::fprintf(stderr, "metadata lacks %s\n", key.c_str()); std::exit(1); }
  p = text.find(':', p);
  return std::stol(text.substr(p + 1));
}

template <class T>
std::vector<T> ReadBin(const std::string& path, size_t count) {
  std::vector<T> v(count);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)))) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    std::exit(1);
  }
  return v;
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

// Flip probability of a bit with projection h for a point at cosine th: Phi(-th h / sqrt(1 - th^2)).
inline double FlipP(double h, double lam) { return 0.5 * std::erfc(lam * h * M_SQRT1_2); }
inline double Lambda(double th) {
  th = std::min(std::max(th, -0.999999), 0.999999);
  return th / std::sqrt(1.0 - th * th);
}

// Upper tail at m * scale2. Start with shape 1 or 1/2, then use the upper gamma recurrence.
// Sum from the last term down so that the leading exponential need not fit in double.
long double JLTail(int m, long double scale2) {
  const long double x = m * scale2 / 2;
  const long double base = m % 2 ? 0.5L : 1.0L;
  long double sum = m % 2 ? std::erfc(std::sqrt(x)) : std::exp(-x);
  long double shape = 0.5L * m - 1;
  if (shape < base) return sum;
  long double term = std::exp(shape * std::log(x) - x - std::lgamma(shape + 1));
  for (; shape >= base; --shape) {
    sum += term;
    term *= shape / x;
  }
  return sum;
}

double JLScale2(int m, double alpha) {
  const long double delta = 0.25L * alpha;
  long double lo = 1, hi = 2;
  while (JLTail(m, hi) > delta) hi *= 2;
  for (int it = 0; it < 64; ++it) {
    const long double mid = (lo + hi) / 2;
    if (JLTail(m, mid) > delta) lo = mid;
    else hi = mid;
  }
  return std::nextafter(static_cast<double>(hi), kInf);
}

struct ByteBank {
  struct Row {
    double scale, norm, coarse_error, fine_error;
  };
  int stride = 0;
  std::vector<int8_t> coarse, fine;
  std::vector<Row> rows;
};

struct Index {
  int n = 0, d = 0, M = 0, vpp = 0, npages = 0, nb = 1, code_pages = 0;
  long nw = 0, plane_bytes = 0;
  bool center = false;
  std::vector<float> X;           // n x d, minus mu, RP order
  bool certified = true;          // round 22: false with --bands compat or a bank from a file (checks only)
  std::vector<uint32_t> perm;     // position -> original id
  std::vector<uint32_t> pos_of;   // original id -> position
  std::vector<uint64_t> planes;   // M x nw
  std::vector<uint8_t> band;      // per position
  std::vector<double> blo, bhi, bmid, mu;
  std::vector<float> G;           // Gaussian bank with M rows
  ByteBank bytes;
  int jl = 0;
  int TestDim() const { return jl ? jl : d; }
  std::vector<float> map;         // jl by d, applied to centered vectors or PCA residuals
  std::vector<std::pair<double, double>> scales;
  double Scale2(double alpha) const {
    for (auto [level, scale] : scales) if (level == alpha) return scale;
    std::abort();
  }
  double CountAlpha(double alpha) const { return jl ? 0.75 * alpha : alpha; }
  // sparse lists (u > 0): list 2j + s (s = 0: g_j . xbar >= u, s = 1: <= -u), Rice coded with l = rice
  double u = 0;
  int rice = 5;
  int layout = 1;                 // 0: Rice codes one after another, 1: split (remainders, then unary parts)
  std::vector<uint8_t> lpay;      // all lists back to back, then 16 zero bytes (8-byte loads never run off)
  std::vector<uint64_t> loff;     // 2M + 1 byte offsets
  std::vector<uint32_t> lcnt;     // entries per list
  // round 24: the PCA residual test (pr = 0: off) and the points at the origin of the test
  int pr = 0, pca_pages = 0, pca_passes = 0, nzero = 0;
  double pca_share = 0, pca_secs = 0;  // Share of all centred energy on V and time to find V
  double amax = 0;  // Largest |x - mu|
  std::vector<double> V;           // pr x d, orthonormal rows
  std::vector<float> Y;            // n x pr: V (x - mu) rounded to float32, storage order
  std::vector<uint8_t> zflag;      // per position: zero norm, or zero residual
  std::vector<int> zpos;           // their positions
};

// Mask of the 16 counts c[0..15] below lim, two bits per count (as _mm256_movemask_epi8 of a 16-bit compare).
inline unsigned Below16(const uint16_t* c, int lim) {
#if defined(__AVX2__)
  const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c));
  return static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(_mm256_set1_epi16(static_cast<short>(lim)), v)));
#else
  const __m128i l = _mm_set1_epi16(static_cast<short>(lim));
  const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c));
  const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 8));
  return static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpgt_epi16(l, a))) |
         (static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpgt_epi16(l, b))) << 16);
#endif
}

// P (rows x cnt, row major) = G X^T: the projections of cnt points (d floats each) on rows directions.
void Project(const float* G, int rows, const float* X, int cnt, int d, float* P) {
#ifdef SIGN_SEARCH_EIGEN
  using RowMat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Eigen::Map<RowMat> Pm(P, rows, cnt);
  Pm.noalias() = Eigen::Map<const RowMat>(G, rows, d) * Eigen::Map<const RowMat>(X, cnt, d).transpose();
#else
  constexpr int kB = 64;  // points per sub-block, kept in cache while every direction passes over them
  for (int i0 = 0; i0 < cnt; i0 += kB) {
    const int i1 = std::min(cnt, i0 + kB);
    for (int j = 0; j < rows; ++j) {
      const float* g = G + static_cast<size_t>(j) * d;
      float* out = P + static_cast<size_t>(j) * cnt;
      for (int i = i0; i < i1; ++i) {
        const float* x = X + static_cast<size_t>(i) * d;
        float s = 0.f;
#pragma omp simd reduction(+ : s)
        for (int k = 0; k < d; ++k) s += g[k] * x[k];
        out[i] = s;
      }
    }
  }
#endif
}

// ---- round 24: the PCA residual test (THEORY.md section 8) ----

// Orthonormal rows by modified Gram-Schmidt, run twice (rows x d, row major). A row that vanishes becomes zero.
void OrthoRows(std::vector<double>& Q, int rows, int d) {
  for (int pass = 0; pass < 2; ++pass)
    for (int i = 0; i < rows; ++i) {
      double* qi = &Q[static_cast<size_t>(i) * d];
      for (int k = 0; k < i; ++k) {
        const double* qk = &Q[static_cast<size_t>(k) * d];
        double s = 0;
        for (int j = 0; j < d; ++j) s += qi[j] * qk[j];
        for (int j = 0; j < d; ++j) qi[j] -= s * qk[j];
      }
      double s = 0;
      for (int j = 0; j < d; ++j) s += qi[j] * qi[j];
      s = std::sqrt(s);
      for (int j = 0; j < d; ++j) qi[j] = s > 0 ? qi[j] / s : 0.0;
    }
}

// Eigenvalues (w, descending) and eigenvectors (columns of U, k x k row major) of a symmetric k x k matrix A, by cyclic
// Jacobi rotations.
void JacobiEigen(std::vector<double> A, int k, std::vector<double>& w, std::vector<double>& U) {
  U.assign(static_cast<size_t>(k) * k, 0.0);
  for (int i = 0; i < k; ++i) U[static_cast<size_t>(i) * k + i] = 1.0;
  auto at = [&](std::vector<double>& m, int i, int j) -> double& { return m[static_cast<size_t>(i) * k + j]; };
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0, tot = 0;
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j) { tot += at(A, i, j) * at(A, i, j); if (i != j) off += at(A, i, j) * at(A, i, j); }
    if (off <= 1e-30 * tot) break;
    for (int p = 0; p < k; ++p)
      for (int q = p + 1; q < k; ++q) {
        const double apq = at(A, p, q);
        if (std::fabs(apq) < 1e-300) continue;
        const double tau = (at(A, q, q) - at(A, p, p)) / (2.0 * apq);
        const double t = (tau >= 0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t), sn = t * c;
        for (int r = 0; r < k; ++r) {  // A <- A J
          const double arp = at(A, r, p), arq = at(A, r, q);
          at(A, r, p) = c * arp - sn * arq;
          at(A, r, q) = sn * arp + c * arq;
        }
        for (int r = 0; r < k; ++r) {  // A <- J^T A
          const double apr = at(A, p, r), aqr = at(A, q, r);
          at(A, p, r) = c * apr - sn * aqr;
          at(A, q, r) = sn * apr + c * aqr;
        }
        for (int r = 0; r < k; ++r) {  // U <- U J
          const double urp = at(U, r, p), urq = at(U, r, q);
          at(U, r, p) = c * urp - sn * urq;
          at(U, r, q) = sn * urp + c * urq;
        }
      }
  }
  std::vector<int> o(k);
  std::iota(o.begin(), o.end(), 0);
  std::sort(o.begin(), o.end(), [&](int i, int j) { return at(A, i, i) > at(A, j, j); });
  std::vector<double> U2(static_cast<size_t>(k) * k);
  w.resize(k);
  for (int c = 0; c < k; ++c) {
    w[c] = at(A, o[c], o[c]);
    for (int r = 0; r < k; ++r) U2[static_cast<size_t>(r) * k + c] = at(U, r, o[c]);
  }
  U.swap(U2);
}

// Block subspace iteration on all centred points starts with min(d, r + 10) directions from a fixed Gaussian seed.
// Each pass forms B and G together. The top r Ritz values of B give the energy captured in the current space.
// Stop when their sum grows by at most one part per million, or after 500 passes. Return the orthonormal rows
// of V, their share of the total energy and the pass count. Fixed blocks keep the sums in the same order for
// any number of threads. The guarantee needs only fixed orthonormal rows.
std::vector<double> PcaBasis(const Index& ix, int r, double* share, int* passes) {
  constexpr int kBlocks = 64, kExtra = 10;
  const int n = ix.n, d = ix.d, k = std::min(d, r + kExtra);
  const size_t dk = static_cast<size_t>(d) * k, kk = static_cast<size_t>(k) * k;
  std::mt19937_64 rng(0x5CA1AB1E2024ull);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> Q(dk), Qt(dk), w, U;
  for (auto& v : Q) v = nd(rng);
  OrthoRows(Q, k, d);
  std::vector<double> G[kBlocks], B[kBlocks];
  double energy[kBlocks], total = 0, previous = 0;
  for (int pass = 1; ; ++pass) {
    // Keep the k directions side by side for each coordinate.
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < k; ++j) Qt[static_cast<size_t>(i) * k + j] = Q[static_cast<size_t>(j) * d + i];
#pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < kBlocks; ++b) {
      const size_t begin = static_cast<size_t>(b) * n / kBlocks, end = static_cast<size_t>(b + 1) * n / kBlocks;
      G[b].assign(dk, 0.0);
      B[b].assign(kk, 0.0);
      double sum = 0, z[kMaxPca + kExtra];
      for (size_t p = begin; p < end; ++p) {
        const float* x = &ix.X[p * d];
        std::fill_n(z, k, 0.0);
        for (int i = 0; i < d; ++i) {  // z = Q x
          const double xi = x[i];
          if (pass == 1) sum += xi * xi;
          const double* q = &Qt[static_cast<size_t>(i) * k];
#pragma omp simd
          for (int j = 0; j < k; ++j) z[j] += xi * q[j];
        }
        for (int i = 0; i < k; ++i) {  // B += z z^T
          double* row = &B[b][static_cast<size_t>(i) * k];
          const double zi = z[i];
#pragma omp simd
          for (int j = 0; j < k; ++j) row[j] += zi * z[j];
        }
        for (int i = 0; i < d; ++i) {  // G += x z^T
          double* row = &G[b][static_cast<size_t>(i) * k];
          const double xi = x[i];
#pragma omp simd
          for (int j = 0; j < k; ++j) row[j] += xi * z[j];
        }
      }
      if (pass == 1) energy[b] = sum;
    }
    for (int b = 1; b < kBlocks; ++b) {
      for (size_t e = 0; e < dk; ++e) G[0][e] += G[b][e];
      for (size_t e = 0; e < kk; ++e) B[0][e] += B[b][e];
    }
    if (pass == 1) total = std::accumulate(energy, energy + kBlocks, 0.0);
    JacobiEigen(B[0], k, w, U);
    const double captured = std::accumulate(w.begin(), w.begin() + r, 0.0);
    if (pass == 500 || (pass >= 2 && captured <= previous * (1.0 + 1e-6))) {
      *share = total > 0 ? captured / total : 0.0;
      *passes = pass;
      break;
    }
    previous = captured;
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < k; ++j) Q[static_cast<size_t>(j) * d + i] = G[0][static_cast<size_t>(i) * k + j];
    OrthoRows(Q, k, d);
    // If the data span fewer than k directions, complete the basis from the same fixed stream.
    bool refill = false;
    for (int j = 0; j < k; ++j) {
      double* q = &Q[static_cast<size_t>(j) * d];
      if (std::all_of(q, q + d, [](double v) { return v == 0; })) {
        for (int i = 0; i < d; ++i) q[i] = nd(rng);
        refill = true;
      }
    }
    if (refill) OrthoRows(Q, k, d);
  }
  std::vector<double> V(static_cast<size_t>(r) * d, 0.0);
  for (int i = 0; i < r; ++i)
    for (int c = 0; c < k; ++c) {
      const double u = U[static_cast<size_t>(c) * k + i];
      const double* q = &Q[static_cast<size_t>(c) * d];
      double* v = &V[static_cast<size_t>(i) * d];
      for (int j = 0; j < d; ++j) v[j] += u * q[j];
    }
  OrthoRows(V, r, d);
  return V;
}

// y = V x in double (stored rounded to float32) and the residual x - V^T y with that double y (rounded to float32), for
// one centred point. noinline: the build and the list check must round in exactly the same way.
__attribute__((noinline)) void ResidualRow(const Index& ix, const float* x, float* y, float* res) {
  const int d = ix.d, r = ix.pr;
  double yd[kMaxPca];
  for (int i = 0; i < r; ++i) {
    const double* v = &ix.V[static_cast<size_t>(i) * d];
    double s = 0;
    for (int j = 0; j < d; ++j) s += v[j] * x[j];
    yd[i] = s;
    y[i] = static_cast<float>(s);
  }
  for (int j = 0; j < d; ++j) {
    double s = x[j];
    for (int i = 0; i < r; ++i) s -= yd[i] * ix.V[static_cast<size_t>(i) * d + j];
    res[j] = static_cast<float>(s);
  }
}

// A query's y_q = V qc and residual qc - V^T y_q (both double). Returns |residual|.
double QueryResidual(const Index& ix, const std::vector<double>& qc, std::vector<double>& qy, std::vector<double>& qres) {
  const int d = ix.d, r = ix.pr;
  qy.assign(r, 0.0);
  for (int i = 0; i < r; ++i) {
    const double* v = &ix.V[static_cast<size_t>(i) * d];
    double s = 0;
    for (int j = 0; j < d; ++j) s += v[j] * qc[j];
    qy[i] = s;
  }
  qres = qc;
  double nr = 0;
  for (int j = 0; j < d; ++j) {
    for (int i = 0; i < r; ++i) qres[j] -= qy[i] * ix.V[static_cast<size_t>(i) * d + j];
    nr += qres[j] * qres[j];
  }
  return std::sqrt(nr);
}

// pi(x) = |y(x) - y_q|^2 shaded down for rounding: (max(0, |y(x) - y_q| - e))^2, e = 1e-6 (|y(x)| + |y_q|) + 1e-9 amax,
// which covers the float32 rounding of y(x) (relative 2^-24 per coordinate) with a wide margin.
inline double ShadedPi(const Index& ix, int x, const double* qy, double nqy) {
  const float* y = &ix.Y[static_cast<size_t>(x) * ix.pr];
  double p2 = 0, ny = 0;
  for (int i = 0; i < ix.pr; ++i) {
    const double t = static_cast<double>(y[i]) - qy[i];
    p2 += t * t;
    ny += static_cast<double>(y[i]) * y[i];
  }
  const double s = std::sqrt(p2) - (1e-6 * (std::sqrt(ny) + nqy) + 1e-9 * ix.amax);
  return s > 0 ? s * s : 0.0;
}

// Rice code of increasing positions: gap - 1 = q 2^l + r (first gap = position + 1) as q zero bits, a one bit and r
// in l bits, least significant bit first, from the start of out (whole bytes).
void RiceEncode(const std::vector<uint32_t>& pos, int l, std::vector<uint8_t>& out) {
  std::vector<uint64_t> w(2, 0);
  uint64_t bp = 0;
  long prev = -1;
  for (uint32_t p : pos) {
    const uint64_t v = static_cast<uint64_t>(static_cast<long>(p) - prev - 1);
    prev = p;
    bp += v >> l;  // q zero bits
    const size_t need = ((bp + 1 + l) >> 6) + 2;
    if (w.size() < need) w.resize(need, 0);
    const uint64_t code = 1ull | ((v & ((1ull << l) - 1)) << 1);
    const int o = static_cast<int>(bp & 63);
    w[bp >> 6] |= code << o;
    if (o + 1 + l > 64) w[(bp >> 6) + 1] |= code >> (64 - o);
    bp += 1 + l;
  }
  out.resize((bp + 7) >> 3);
  std::memcpy(out.data(), w.data(), out.size());  // little endian: byte i holds bits 8i..8i+7
}

// The same codes split (layout 1): the remainder r_i of entry i at bits i l .. i l + l - 1, then from bit m l on the
// unary parts (q_i zero bits and a one bit each). The same number of bits as RiceEncode, so the same bytes per list.
void SplitEncode(const std::vector<uint32_t>& pos, int l, std::vector<uint8_t>& out) {
  const uint64_t m = pos.size();
  uint64_t bits = m * static_cast<uint64_t>(l);
  long prev = -1;
  for (uint32_t p : pos) {
    bits += (static_cast<uint64_t>(static_cast<long>(p) - prev - 1) >> l) + 1;
    prev = p;
  }
  std::vector<uint64_t> w((bits >> 6) + 2, 0);
  auto put = [&w](uint64_t bp, uint64_t code, int len) {
    const int o = static_cast<int>(bp & 63);
    w[bp >> 6] |= code << o;
    if (o + len > 64) w[(bp >> 6) + 1] |= code >> (64 - o);
  };
  prev = -1;
  uint64_t ub = m * static_cast<uint64_t>(l);
  for (uint64_t i = 0; i < m; ++i) {
    const uint64_t v = static_cast<uint64_t>(static_cast<long>(pos[i]) - prev - 1);
    prev = pos[i];
    put(i * l, v & ((1ull << l) - 1), l);
    ub += v >> l;
    put(ub, 1, 1);
    ++ub;
  }
  out.resize((bits + 7) >> 3);
  std::memcpy(out.data(), w.data(), out.size());
}

constexpr long kEndPos = std::numeric_limits<long>::max();

inline uint64_t Load64(const uint8_t* p) {
  uint64_t w;
  std::memcpy(&w, p, 8);
  return w;
}

// Cursor over a list of layout 0: Next() gives the positions in increasing order, then kEndPos.
struct RiceCur {
  const uint8_t* b = nullptr;
  uint64_t bp = 0;
  long pos = -1, left = 0;
  int l = 5;
  void Open(const Index& ix, int L) {
    b = ix.lpay.data() + ix.loff[L];
    bp = 0;
    pos = -1;
    left = ix.lcnt[L];
    l = ix.rice;
  }
  inline long Next() {
    if (left == 0) return kEndPos;
    --left;
    uint64_t w, q = 0;
    int o;
    for (;;) {
      w = Load64(b + (bp >> 3));
      o = static_cast<int>(bp & 7);
      w >>= o;
      if (w) break;
      q += 64 - o;
      bp += 64 - o;
    }
    const int z = __builtin_ctzll(w);
    q += z;
    const uint64_t rmask = (1ull << l) - 1;
    uint64_t r;
    if (z + 1 + l <= 64 - o) {
      r = (w >> (z + 1)) & rmask;
    } else {
      const uint64_t p2 = bp + z + 1;
      r = (Load64(b + (p2 >> 3)) >> (p2 & 7)) & rmask;
    }
    bp += z + 1 + l;
    pos += static_cast<long>((q << l) | r) + 1;
    return pos;
  }
};

// Cursor over a list of layout 1. The unary part is read 56 bits at a time (w), the remainders K = 57 / l at a time
// (rw, refilled by one load). Entry i's position is 2^l h_i + S_i - 1, where h_i = q_0 + ... + q_i is the index of its
// one bit in the unary part minus i (kept as c + the bit's offset in the window) and S_i the sum of r_j + 1 over j <= i.
// Only w, c, rw and S carry from one entry to the next, each by one cheap operation.
struct SplitCur {
  const uint8_t* b = nullptr;
  uint64_t ub = 0, w = 0, rb = 0, rw = 0, rmask = 31;
  long c = 0, i = 0, m = 0, S = -1;
  int l = 5, rn = 0, kbits = 55;
  inline uint64_t Window(uint64_t bit) const { return (Load64(b + (bit >> 3)) >> (bit & 7)) & ((1ull << 56) - 1); }
  void Open(const Index& ix, int L) {
    b = ix.lpay.data() + ix.loff[L];
    m = ix.lcnt[L];
    l = ix.rice;
    rmask = (1ull << l) - 1;
    kbits = (57 / l) * l;
    i = 0;
    S = -1;
    rb = 0;
    rw = 0;
    rn = 0;
    ub = static_cast<uint64_t>(m) * l;
    c = 0;
    w = m ? Window(ub) : 0;
  }
  // the bytes the next entries need: the current window of unary bits and of remainders
  inline const uint8_t* UnaryAt() const { return b + (ub >> 3); }
  inline const uint8_t* RemAt() const { return b + (rb >> 3); }
  inline long Next() {
    if (i == m) return kEndPos;
    while (!w) {
      ub += 56;
      c += 56;
      w = Window(ub);
    }
    const long h = c + __builtin_ctzll(w);
    w &= w - 1;
    --c;
    if (rn < l) {
      rw = Load64(b + (rb >> 3)) >> (rb & 7);
      rb += kbits;
      rn = kbits;
    }
    S += static_cast<long>(rw & rmask) + 1;
    rw >>= l;
    rn -= l;
    ++i;
    return (h << l) + S;
  }
};

// Calls f(position) for every entry of list L, in increasing order.
template <class F>
inline void DecodeList(const Index& ix, int L, F&& f) {
  if (ix.layout == 1) {
    SplitCur c;
    c.Open(ix, L);
    for (long p; (p = c.Next()) != kEndPos;) f(static_cast<int>(p));
    return;
  }
  const uint8_t* b = ix.lpay.data() + ix.loff[L];
  const uint32_t cnt = ix.lcnt[L];
  const int l = ix.rice;
  const uint64_t rmask = (1ull << l) - 1;
  uint64_t bp = 0;
  long pos = -1;
  for (uint32_t e = 0; e < cnt; ++e) {
    uint64_t w, q = 0;
    int o;
    for (;;) {  // at least 57 valid bits per load; a run of zeros longer than that takes more loads
      std::memcpy(&w, b + (bp >> 3), 8);
      o = static_cast<int>(bp & 7);
      w >>= o;
      if (w) break;
      q += 64 - o;
      bp += 64 - o;
    }
    const int z = __builtin_ctzll(w);
    q += z;
    uint64_t r;
    if (z + 1 + l <= 64 - o) {
      r = (w >> (z + 1)) & rmask;
    } else {
      const uint64_t p2 = bp + z + 1;
      uint64_t w2;
      std::memcpy(&w2, b + (p2 >> 3), 8);
      r = (w2 >> (p2 & 7)) & rmask;
    }
    bp += z + 1 + l;
    pos += static_cast<long>((q << l) | r) + 1;
    f(static_cast<int>(pos));
  }
}

// Sparse lists of the bank for the points in ix.X (minus mu, storage order), with their norms.
void BuildLists(Index& ix, const Args& a, const std::vector<double>& norms) {
  const int n = ix.n, d = ix.TestDim(), M = ix.M;
  constexpr int kDB = 32;    // directions per task
  constexpr int kPB = 4096;  // points per projection block
  ix.u = a.lists;
  ix.rice = a.rice;
  ix.layout = a.layout;
  const float uf = static_cast<float>(a.lists);
  std::vector<float> nrf(n);
  for (int p = 0; p < n; ++p) nrf[p] = static_cast<float>(norms[p]);
  std::vector<std::vector<uint8_t>> enc(2 * static_cast<size_t>(M));
  ix.lcnt.assign(2 * static_cast<size_t>(M), 0);
  const int ntask = (M + kDB - 1) / kDB;
#pragma omp parallel
  {
    std::vector<float> P;
    std::vector<std::vector<uint32_t>> pos(2 * kDB);
#pragma omp for schedule(dynamic)
    for (int task = 0; task < ntask; ++task) {
      const int j0 = task * kDB, nd = std::min(kDB, M - j0);
      for (auto& v : pos) v.clear();
      for (int p0 = 0; p0 < n; p0 += kPB) {
        const int cnt = std::min(kPB, n - p0);
        P.resize(static_cast<size_t>(nd) * cnt);
        Project(&ix.G[static_cast<size_t>(j0) * d], nd, &ix.X[static_cast<size_t>(p0) * d], cnt, d, P.data());
        for (int j = 0; j < nd; ++j) {
          const float* row = &P[static_cast<size_t>(j) * cnt];
          for (int i = 0; i < cnt; ++i) {
            if (!(nrf[p0 + i] > 0.f)) continue;  // a point at the origin
            const float y = row[i] / nrf[p0 + i];  // as the pilot: (x - mu) . g / |x - mu| in float32
            if (y >= uf) pos[2 * j].push_back(p0 + i);
            else if (y <= -uf) pos[2 * j + 1].push_back(p0 + i);
          }
        }
      }
      for (int j = 0; j < 2 * nd; ++j) {
        ix.lcnt[2 * static_cast<size_t>(j0) + j] = static_cast<uint32_t>(pos[j].size());
        if (ix.layout == 1) SplitEncode(pos[j], ix.rice, enc[2 * static_cast<size_t>(j0) + j]);
        else RiceEncode(pos[j], ix.rice, enc[2 * static_cast<size_t>(j0) + j]);
      }
    }
  }
  ix.loff.assign(2 * static_cast<size_t>(M) + 1, 0);
  for (size_t L = 0; L < enc.size(); ++L) ix.loff[L + 1] = ix.loff[L] + enc[L].size();
  ix.lpay.assign(ix.loff.back() + 16, 0);
  for (size_t L = 0; L < enc.size(); ++L)
    if (!enc[L].empty()) std::memcpy(&ix.lpay[ix.loff[L]], enc[L].data(), enc[L].size());
}

// Smallest cosine a point of each norm band can have and still be within sqrt(r2) of the query (|q - mu| = qn).
// The ends blo, bhi enclose every norm of the band. f(a) = (a^2 + s) / (2 a qn) with s = qn^2 - r2 is smallest at a = blo
// when s <= 0 and at sqrt(s) clamped to the band otherwise. Zero norms are exact (round 22): a query at the origin has
// every distance equal to the point's norm, and a point at the origin has distance qn.
inline double BandTheta(const Index& ix, int b, double r2, double qn) {
  if (!(qn > 0)) return ix.blo[b] * ix.blo[b] > r2 ? kInf : -kInf;
  const double s = qn * qn - r2;
  const double a = s <= 0 ? ix.blo[b] : std::min(std::max(std::sqrt(s), ix.blo[b]), ix.bhi[b]);
  if (!(a > 0)) return s > 0 ? kInf : (s < 0 ? -kInf : 0.0);  // a band reaching the origin: f -> s / (2 a qn) as a -> 0
  return (a * a + s) / (2.0 * a * qn);
}

// The error budget and exponent limits are proved in consult/r29/proof.md.
// All scale times code products in the error norms are exact in binary64.
constexpr double kRoom = 0x1p-30;
double NormUpper(double sum2) { return std::sqrt(sum2) * (1 + kRoom); }

bool ScreenArithmetic() {
  return (_mm_getcsr() & (0x6000 | 0x8040)) == 0;  // nearest, no flush to zero
}

bool ScreenInput(double v) {
  return v == 0 || (std::abs(v) >= 0x1p-100 && std::abs(v) <= 0x1p100);
}

void BuildBytes(Index& ix) {
  const int d = ix.TestDim();
  if (!ScreenArithmetic() || d < 1 || d > 16384) return;
  auto& bank = ix.bytes;
  bank.stride = (d + 15) & ~15;
  bank.coarse.resize(size_t(ix.M) * bank.stride);
  bank.fine.resize(bank.coarse.size());
  bank.rows.resize(ix.M);
#pragma omp parallel for
  for (int j = 0; j < ix.M; ++j) {
    auto& row = bank.rows[j];
    const float* g = ix.G.data() + size_t(j) * d;
    double peak = 0, a2 = 0, e2 = 0, f2 = 0;
    bool safe = true;
    for (int i = 0; i < d; ++i) {
      safe &= ScreenInput(g[i]);
      peak = std::max(peak, std::abs(double(g[i])));
      a2 += double(g[i]) * g[i];
    }
    if (!safe || peak == 0) continue;  // A zero scale forces the original dot.
    row.scale = static_cast<float>(peak / 127);
    for (int i = 0; i < d; ++i) {
      const size_t p = size_t(j) * bank.stride + i;
      const int hi = std::clamp(int(std::nearbyint(g[i] / row.scale)), -127, 127);
      const double diff = g[i] - hi * row.scale;
      const int lo = std::clamp(int(std::nearbyint(diff * 256 / row.scale)), -127, 127);
      bank.coarse[p] = hi;
      bank.fine[p] = lo;
      e2 += diff * diff;
      const double rest = g[i] - (256 * hi + lo) * (row.scale / 256);
      f2 += rest * rest;
    }
    row.norm = NormUpper(a2);
    row.coarse_error = NormUpper(e2);
    row.fine_error = NormUpper(f2);
  }
}

Index Build(const Args& a, std::vector<float>& base, int n, int d, double* build_s) {
  const auto t0 = Clock::now();
  Index ix;
  ix.n = n;
  ix.d = d;
  ix.M = a.M;
  ix.jl = a.jl;
  if (ix.jl >= d) { std::fprintf(stderr, "--jl must be below d\n"); std::exit(2); }
  const int dim = ix.TestDim();
  ix.vpp = a.page / (4 * d);
  if (ix.vpp < 1) { std::fprintf(stderr, "a vector does not fit in a page\n"); std::exit(2); }
  ix.npages = (n + ix.vpp - 1) / ix.vpp;
  ix.nw = (n + 63) / 64;
  ix.plane_bytes = (n + 7) / 8;
  // storage order
  const auto rank = ReadBin<uint32_t>(a.rank, n);
  ix.perm.assign(n, UINT32_MAX);
  ix.pos_of.assign(n, 0);
  for (int i = 0; i < n; ++i) {
    if (rank[i] >= static_cast<uint32_t>(n) || ix.perm[rank[i]] != UINT32_MAX) { std::fprintf(stderr, "rank file is not a permutation\n"); std::exit(1); }
    ix.perm[rank[i]] = i;
    ix.pos_of[i] = rank[i];
  }
  // origin
  ix.mu.assign(d, 0.0);
  bool raw_unit = true;
  {
    std::vector<double> mu(d, 0.0);
    for (int i = 0; i < n; ++i) {
      const float* x = &base[static_cast<size_t>(i) * d];
      double s = 0;
      for (int j = 0; j < d; ++j) { mu[j] += x[j]; s += static_cast<double>(x[j]) * x[j]; }
      if (std::fabs(std::sqrt(s) - 1.0) > 1e-3) raw_unit = false;
    }
    for (int j = 0; j < d; ++j) mu[j] /= n;
    ix.center = a.center == "1" || (a.center == "auto" && !raw_unit);
    if (ix.center) ix.mu = mu;
  }
  std::vector<float> mu32(d);
  for (int j = 0; j < d; ++j) mu32[j] = static_cast<float>(ix.mu[j]);
  ix.X.resize(static_cast<size_t>(n) * d);
#pragma omp parallel for schedule(static)
  for (int p = 0; p < n; ++p) {
    const float* x = &base[static_cast<size_t>(ix.perm[p]) * d];
    float* y = &ix.X[static_cast<size_t>(p) * d];
    for (int j = 0; j < d; ++j) y[j] = x[j] - mu32[j];
  }
  std::vector<float>().swap(base);
  // bank
  ix.G.resize(static_cast<size_t>(a.M) * dim);
  if (!a.bank.empty()) {
    ix.G = ReadBin<float>(a.bank, ix.G.size());
  } else {
    std::mt19937_64 rng(a.legacy_seeds ? a.seed : StreamSeed(a.seed, kStreamBank));
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& g : ix.G) g = nd(rng);
  }
  if (!a.savebank.empty()) {
    std::ofstream bo(a.savebank, std::ios::binary);
    bo.write(reinterpret_cast<const char*>(ix.G.data()), static_cast<std::streamsize>(ix.G.size() * sizeof(float)));
  }
  // norms |x - mu|
  std::vector<double> norms(n);
#pragma omp parallel for schedule(static)
  for (int p = 0; p < n; ++p) {
    const float* x = &ix.X[static_cast<size_t>(p) * d];
    double s = 0;
    for (int j = 0; j < d; ++j) s += static_cast<double>(x[j]) * x[j];
    norms[p] = std::sqrt(s);
  }
  for (double v : norms) ix.amax = std::max(ix.amax, v);
  // round 24: PCA residual. The lists or planes and the norm bands are built on the residual (swapped into ix.X for the
  // build, then swapped back: ix.X keeps the centred vectors for the exact distances).
  std::vector<float> Xr;
  if (a.pca > 0) {
    if (a.pca >= d) { std::fprintf(stderr, "--pca must be below d\n"); std::exit(2); }
    ix.pr = a.pca;
    const auto pca_start = Clock::now();
    ix.V = PcaBasis(ix, ix.pr, &ix.pca_share, &ix.pca_passes);
    ix.pca_secs = Sec(pca_start, Clock::now());
    ix.Y.resize(static_cast<size_t>(n) * ix.pr);
    Xr.resize(static_cast<size_t>(n) * d);
#pragma omp parallel for schedule(static)
    for (int p = 0; p < n; ++p) {
      float* r = &Xr[static_cast<size_t>(p) * d];
      ResidualRow(ix, &ix.X[static_cast<size_t>(p) * d], &ix.Y[static_cast<size_t>(p) * ix.pr], r);
      double s = 0;
      for (int j = 0; j < d; ++j) s += static_cast<double>(r[j]) * r[j];
      norms[p] = std::sqrt(s);
    }
    ix.pca_pages = static_cast<int>((4L * n * ix.pr + a.page - 1) / a.page);
    ix.X.swap(Xr);
  }
  if (ix.jl) {
    for (double alpha : a.alphas) ix.scales.emplace_back(alpha, JLScale2(dim, alpha));
    std::mt19937_64 rng(StreamSeed(a.seed, kStreamJL));
    std::normal_distribution<float> normal(0, 1 / std::sqrt(double(dim)));
    ix.map.resize(static_cast<size_t>(dim) * d);
    for (auto& value : ix.map) value = normal(rng);
    std::vector<float> projected(static_cast<size_t>(n) * dim);
#pragma omp parallel
    {
      constexpr int block = 512;
      std::vector<float> tmp(static_cast<size_t>(block) * dim);
#pragma omp for schedule(static)
      for (int begin = 0; begin < n; begin += block) {
        const int count = std::min(block, n - begin);
        Project(ix.map.data(), dim, &ix.X[static_cast<size_t>(begin) * d], count, d, tmp.data());
        for (int i = 0; i < count; ++i) {
          float* y = &projected[static_cast<size_t>(begin + i) * dim];
          double norm2 = 0;
          for (int j = 0; j < dim; ++j) {
            y[j] = tmp[static_cast<size_t>(j) * count + i];
            norm2 += static_cast<double>(y[j]) * y[j];
          }
          norms[begin + i] = std::sqrt(norm2);
        }
      }
    }
    // Xr holds the original centered points until the list or plane build finishes.
    if (!ix.pr) ix.X.swap(Xr);
    ix.X.swap(projected);
  }
  // A projected zero needs the expanded geometric test, never a count test.
  ix.zflag.assign(n, 0);
  for (int p = 0; p < n; ++p)
    if (!(norms[p] > 0)) { ix.zflag[p] = 1; ix.zpos.push_back(p); }
  ix.nzero = static_cast<int>(ix.zpos.size());
  if (a.lists > 0) {
    // sparse lists. A point at the origin enters no list. Its band test is exact through BandTheta: it is kept at every
    // radius r >= qn, its distance.
    BuildLists(ix, a, norms);
  } else {
    // sign planes
    ix.planes.assign(static_cast<size_t>(a.M) * ix.nw, 0);
    const int B = 4096;
    const int nblocks = (n + B - 1) / B;
#pragma omp parallel
    {
      std::vector<float> Pt;
#pragma omp for schedule(dynamic)
      for (int bi = 0; bi < nblocks; ++bi) {
        const int p0 = bi * B, cnt = std::min(B, n - p0);
        Pt.resize(static_cast<size_t>(a.M) * cnt);
        Project(ix.G.data(), a.M, &ix.X[static_cast<size_t>(p0) * dim], cnt, dim, Pt.data());
        for (int j = 0; j < a.M; ++j) {
          const float* row = Pt.data() + static_cast<size_t>(j) * cnt;
          uint64_t* pl = &ix.planes[static_cast<size_t>(j) * ix.nw + p0 / 64];
          for (int w = 0; w * 64 < cnt; ++w) {
            uint64_t bits = 0;
            const int e = std::min(64, cnt - w * 64);
            for (int b = 0; b < e; ++b) bits |= static_cast<uint64_t>(row[w * 64 + b] >= 0.f) << b;
            pl[w] = bits;
          }
        }
      }
    }
  }
  if (ix.pr > 0 || ix.jl) {
    ix.X.swap(Xr);
    std::vector<float>().swap(Xr);
  }
  // norm bands
  ix.band.assign(n, 0);
  bool one = false;
  if (a.bands == "compat") {
    double dev = 0;
    for (double v : norms) dev = std::max(dev, std::fabs(v - 1.0));
    if (dev <= 1e-3) { one = true; ix.blo = ix.bhi = {1.0}; }
  } else {
    const auto mm = std::minmax_element(norms.begin(), norms.end());
    if (*mm.second - *mm.first <= 1e-3 * *mm.second) { one = true; ix.blo = {*mm.first}; ix.bhi = {*mm.second}; }
  }
  ix.certified = a.bands != "compat" && a.bank.empty();
  if (one) {
    ix.nb = 1;
    ix.code_pages = 0;
  } else {
    ix.nb = 256;
    std::vector<double> s = norms;
    std::sort(s.begin(), s.end());
    std::vector<double> edges(257);
    for (int e = 0; e <= 256; ++e) {  // numpy.quantile, linear interpolation
      const double h = (n - 1) * (e / 256.0);
      const long lo = static_cast<long>(std::floor(h));
      const long hi = std::min<long>(lo + 1, n - 1);
      edges[e] = s[lo] + (h - lo) * (s[hi] - s[lo]);
    }
    ix.blo.resize(256);
    ix.bhi.resize(256);
    for (int b = 0; b < 256; ++b) {
      ix.blo[b] = edges[b];
      ix.bhi[b] = std::max(edges[b + 1], ix.blo[b]);
    }
    for (int p = 0; p < n; ++p) {  // searchsorted(edges[1:-1], norm, side="right")
      const long b = std::upper_bound(edges.begin() + 1, edges.end() - 1, norms[p]) - (edges.begin() + 1);
      ix.band[p] = static_cast<uint8_t>(std::min<long>(std::max<long>(b, 0), 255));
    }
    ix.code_pages = (n + a.page - 1) / a.page;
  }
  ix.bmid.resize(ix.nb);
  for (int b = 0; b < ix.nb; ++b) ix.bmid[b] = 0.5 * (ix.blo[b] + ix.bhi[b]);
  if (ix.certified) {
    // Outward ends (round 22): a norm computed in double from float32 coordinates is within (d + 2) 2^-53 of the exact
    // norm of the stored vector, relatively, so these ends enclose the exact norms.
    const double eps = std::max(1e-12, 4.0 * (dim + 2) * 1.12e-16);
    for (int b = 0; b < ix.nb; ++b) { ix.blo[b] *= 1.0 - eps; ix.bhi[b] *= 1.0 + eps; }
  }
  if (a.screen) BuildBytes(ix);
  *build_s = Sec(t0, Clock::now());
  return ix;
}

// Split rows across threads without changing the reduction order within a row.
inline double QueryDot(const float* g, const double* q, int d) {
  double s = 0;
#pragma omp simd reduction(+ : s)
  for (int i = 0; i < d; ++i) s += static_cast<double>(g[i]) * q[i];
  return s;
}

double JLQuery(const Index& ix, const std::vector<double>& x, std::vector<double>& y, int threads) {
  y.resize(ix.jl);
#pragma omp parallel for if(threads > 1) num_threads(threads) schedule(static)
  for (int j = 0; j < ix.jl; ++j)
    y[j] = QueryDot(&ix.map[static_cast<size_t>(j) * ix.d], x.data(), ix.d);
  return std::sqrt(std::inner_product(y.begin(), y.end(), y.begin(), 0.0));
}

// Reference cosines for the Fisher choice: over sample points used as queries, the null cosine of their k-th
// neighbour's band at radius r_k / c, sorted, one sample per c. Uses exact distances only, never the sign bits.
// Policy fisher takes the median, fisherq:<q> the q quantile, fisher:<x> the fixed cosine x.
std::vector<std::vector<double>> ThetaSample(const Index& ix, const Args& a) {
  const int n = ix.n, d = ix.d, S = std::min(a.samples, n);
  std::mt19937_64 rng(a.legacy_seeds ? a.seed + 7 : StreamSeed(a.seed, kStreamTheta));
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  for (int i = 0; i < S; ++i) std::swap(idx[i], idx[i + rng() % (n - i)]);
  std::vector<std::vector<double>> th(a.cs.size(), std::vector<double>(S));
#pragma omp parallel
  {
    std::vector<std::pair<float, int>> dist(n);
#pragma omp for schedule(dynamic)
    for (int s = 0; s < S; ++s) {
      const float* q = &ix.X[static_cast<size_t>(idx[s]) * d];
      double qn = 0;
      for (int j = 0; j < d; ++j) qn += static_cast<double>(q[j]) * q[j];
      qn = std::sqrt(qn);
      for (int p = 0; p < n; ++p) dist[p] = {p == idx[s] ? std::numeric_limits<float>::infinity() : Dist2(q, &ix.X[static_cast<size_t>(p) * d], d), p};
      std::nth_element(dist.begin(), dist.begin() + (a.k - 1), dist.end());
      const double r2 = dist[a.k - 1].first;
      const int b = ix.band[dist[a.k - 1].second];
      if (ix.pr > 0) {  // round 24: the residual's null cosine at the radius left after pi (a reference cosine only)
        std::vector<double> qc(q, q + d), qy, qres;
        double qt = QueryResidual(ix, qc, qy, qres);
        std::vector<double> mapped;
        if (ix.jl) qt = JLQuery(ix, qres, mapped, 1);
        const float* y = &ix.Y[static_cast<size_t>(dist[a.k - 1].second) * ix.pr];
        double p2 = 0;
        for (int i = 0; i < ix.pr; ++i) p2 += (y[i] - qy[i]) * (y[i] - qy[i]);
        for (size_t ci = 0; ci < a.cs.size(); ++ci) {
          const double rc = r2 / (a.cs[ci] * a.cs[ci]);
          th[ci][s] = p2 > rc ? 1.0 : BandTheta(ix, b, rc - p2, qt);
        }
        continue;
      }
      if (ix.jl) {
        std::vector<double> qc(q, q + d), mapped;
        qn = JLQuery(ix, qc, mapped, 1);
      }
      for (size_t ci = 0; ci < a.cs.size(); ++ci) th[ci][s] = BandTheta(ix, b, r2 / (a.cs[ci] * a.cs[ci]), qn);
    }
  }
  for (auto& v : th) std::sort(v.begin(), v.end());
  return th;
}

// Cosine at which a policy chooses bits for setting c index ci (0 for top).
double PolicyTheta(const std::string& pol, const std::vector<std::vector<double>>& smp, size_t ci, const Args& a) {
  if (pol == "top") return 0.0;
  if (pol.rfind("fisher:", 0) == 0) return std::stod(pol.substr(7));
  const double q = pol == "fisher" ? 0.5 : std::stod(pol.substr(8));
  if (a.theta0 != "auto") return std::stod(a.theta0);
  const auto& v = smp[ci];
  const size_t i = std::min(v.size() - 1, static_cast<size_t>(q * v.size()));
  return std::min(std::max(v[i], -0.99), 0.999);
}

// Bit order for a query: top (largest |z|) or fisher at theta0 (largest Fisher information about the cosine).
std::vector<int> BitOrder(const std::vector<double>& h, const std::string& policy, double theta0) {
  const int M = static_cast<int>(h.size());
  std::vector<int> o(M);
  std::iota(o.begin(), o.end(), 0);
  if (policy == "top" || theta0 <= 0) {
    std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return h[x] > h[y]; });
    return o;
  }
  const double th = std::min(std::max(theta0, -0.999), 0.999), D = 1.0 - th * th;
  std::vector<double> info(M);
  for (int j = 0; j < M; ++j) {
    const double w = th * h[j] / std::sqrt(D);
    const double p = 0.5 * std::erfc(w * M_SQRT1_2);
    const double dd = h[j] * std::exp(-0.5 * w * w) / std::sqrt(2 * M_PI) / std::pow(D, 1.5);
    info[j] = dd * dd / std::max(p * (1 - p), 1e-300);
  }
  std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return info[x] > info[y]; });
  return o;
}

// Pages that hold the given planes, the planes stored back to back in bank order.
long PlanePages(const Index& ix, const std::vector<int>& sel, int t, long page) {
  std::vector<long> j(sel.begin(), sel.begin() + t);
  std::sort(j.begin(), j.end());
  const long B = ix.plane_bytes;
  long total = 0, cs = (j[0] * B) / page, ce = ((j[0] + 1) * B - 1) / page;
  for (size_t i = 1; i < j.size(); ++i) {
    const long s = (j[i] * B) / page, e = ((j[i] + 1) * B - 1) / page;
    if (s > ce) { total += ce - cs + 1; cs = s; ce = e; } else ce = std::max(ce, e);
  }
  return total + ce - cs + 1;
}

// Sparse lists: list number of the s-th chosen direction (the query's side of it).
inline int ListOf(const std::vector<int>& sel, const std::vector<uint8_t>& side, int s) { return 2 * sel[s] + side[sel[s]]; }

// Pages that hold the first t chosen lists (the union of their byte ranges).
long ListPages(const Index& ix, const std::vector<int>& sel, const std::vector<uint8_t>& side, int t, long page) {
  std::vector<std::pair<long, long>> r;
  for (int s = 0; s < t; ++s) {
    const int L = ListOf(sel, side, s);
    const long b0 = static_cast<long>(ix.loff[L]), b1 = static_cast<long>(ix.loff[L + 1]);
    if (b1 > b0) r.push_back({b0 / page, (b1 - 1) / page});
  }
  if (r.empty()) return 0;
  std::sort(r.begin(), r.end());
  long total = 0, cs = r[0].first, ce = r[0].second;
  for (size_t i = 1; i < r.size(); ++i) {
    if (r[i].first > ce) { total += ce - cs + 1; cs = r[i].first; ce = r[i].second; } else ce = std::max(ce, r[i].second);
  }
  return total + ce - cs + 1;
}

// Decodes every list and checks it: positions increasing and inside [0, n), and for sampled points the membership
// against the projection recomputed in double (a disagreement counts as an error unless |y| is within 1e-4 of u).
void CheckLists(const Index& ix, int samples, uint64_t seed) {
  const int n = ix.n, d = ix.TestDim(), M = ix.M, S = std::min(samples, n);
  std::mt19937_64 rng(seed + 23);
  std::vector<int> smp(n, -1), who(S);
  for (int s = 0; s < S; ++s) {
    int p;
    do p = static_cast<int>(rng() % n); while (smp[p] >= 0);
    smp[p] = s;
    who[s] = p;
  }
  std::vector<uint8_t> mem(static_cast<size_t>(S) * 2 * M, 0);
  long entries = 0, bad_order = 0;
  for (int L = 0; L < 2 * M; ++L) {
    long prev = -1, c = 0;
    DecodeList(ix, L, [&](int p) {
      if (p <= prev || p >= n) ++bad_order;
      prev = p;
      ++c;
      if (p >= 0 && p < n && smp[p] >= 0) mem[static_cast<size_t>(smp[p]) * 2 * M + L] = 1;
    });
    entries += c;
  }
  long errors = 0, border = 0;
  std::vector<float> rbuf(ix.d), ybuf(std::max(1, ix.pr)), projected(ix.jl);
  for (int s = 0; s < S; ++s) {
    const float* x = &ix.X[static_cast<size_t>(who[s]) * ix.d];
    if (ix.pr > 0) {  // round 24: the lists hold the residual, recomputed exactly as the build did
      ResidualRow(ix, x, ybuf.data(), rbuf.data());
      x = rbuf.data();
    }
    if (ix.jl) {
      for (int j = 0; j < d; ++j) {
        double sum = 0;
        for (int k = 0; k < ix.d; ++k)
          sum += static_cast<double>(ix.map[static_cast<size_t>(j) * ix.d + k]) * x[k];
        projected[j] = static_cast<float>(sum);
      }
      x = projected.data();
    }
    double nx = 0;
    for (int k = 0; k < d; ++k) nx += static_cast<double>(x[k]) * x[k];
    nx = std::sqrt(nx);
    for (int j = 0; j < M; ++j) {
      double y = 0;
      for (int k = 0; k < d; ++k) y += static_cast<double>(ix.G[static_cast<size_t>(j) * d + k]) * x[k];
      if (nx > 0) y /= nx;
      for (int side = 0; side < 2; ++side) {
        const bool want = side == 0 ? y >= ix.u : y <= -ix.u;
        const bool got = mem[static_cast<size_t>(s) * 2 * M + 2 * j + side] != 0;
        if (want != got) { if (std::fabs(std::fabs(y) - ix.u) < 1e-4) ++border; else ++errors; }
      }
    }
  }
  long lsum = 0;
  for (auto c : ix.lcnt) lsum += c;
  std::fprintf(stderr, "check lists: entries %ld (directory %ld), order errors %ld, sampled %d points: membership errors %ld, "
               "border cases %ld\n", entries, lsum, bad_order, S, errors, border);
  if (entries != lsum || bad_order || errors) std::exit(1);
}

// Round 24: checks the PCA margins on sampled pairs of data points, one used as the query (a quarter of the pairs at
// distance 0): the shaded pi never exceeds the exact squared distance (in double, of the float32 data), and
// |residual(x) - q_perp| <= sqrt(D^2 - pi) + ex, the residual radius the test uses. Also the orthonormality of V.
// Exits with status 1 on a violation.
void CheckPca(const Index& ix, int pairs) {
  const int n = ix.n, d = ix.d, r = ix.pr;
  double orth = 0;
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < r; ++j) {
      double s = 0;
      for (int k = 0; k < d; ++k) s += ix.V[static_cast<size_t>(i) * d + k] * ix.V[static_cast<size_t>(j) * d + k];
      orth = std::max(orth, std::fabs(s - (i == j ? 1.0 : 0.0)));
    }
  std::mt19937_64 rng(0xC4EC24ull);
  long bad1 = 0, bad2 = 0;
  double worst = 0;  // largest (|residual(x) - q_perp| - sqrt(D^2 - pi)) / ex
  std::vector<float> xr(d), yb(std::max(1, r));
  std::vector<double> qc(d), qy, qres;
  for (int s = 0; s < pairs; ++s) {
    const int qi = static_cast<int>(rng() % n);
    const int xi = s % 4 == 0 ? qi : static_cast<int>(rng() % n);
    const float* q = &ix.X[static_cast<size_t>(qi) * d];
    const float* x = &ix.X[static_cast<size_t>(xi) * d];
    double qn = 0, D2 = 0;
    for (int j = 0; j < d; ++j) {
      qc[j] = q[j];
      qn += qc[j] * qc[j];
      const double t = static_cast<double>(x[j]) - q[j];
      D2 += t * t;
    }
    qn = std::sqrt(qn);
    QueryResidual(ix, qc, qy, qres);
    double nqy = 0;
    for (double v : qy) nqy += v * v;
    const double p2 = ShadedPi(ix, xi, qy.data(), std::sqrt(nqy));
    ResidualRow(ix, x, yb.data(), xr.data());
    double e2 = 0;
    for (int j = 0; j < d; ++j) e2 += (xr[j] - qres[j]) * (xr[j] - qres[j]);
    const double ex = 1e-6 * (ix.amax + qn);
    if (p2 > D2) ++bad1;
    const double base = std::sqrt(std::max(0.0, D2 - p2)), lhs = std::sqrt(e2);
    if (lhs > base + ex) ++bad2;
    worst = std::max(worst, (lhs - base) / ex);
  }
  std::fprintf(stderr, "check pca: r=%d, |V V^T - I| max %.3g, %d pairs: pi above D^2 %ld, residual beyond its radius %ld, "
               "worst excess / margin %.3g\n", r, orth, pairs, bad1, bad2, worst);
  if (orth > 1e-9 || bad1 || bad2) std::exit(1);
}

constexpr int kPhases = 12;  // z, sel, ptab, planes, trans, key, warm, visit1, thr, scan, sort, visit2
const char* const kPhaseName[kPhases] = {"z", "sel", "ptab", "planes", "trans", "key", "warm", "visit1", "thr", "scan", "sort", "visit2"};

struct Row {  // one query under one setting
  double io, plane, raw, recall, orat, mrat, ok_c, exact, ms, ms_count, ms_walk;
  double recall_t = 0;  // round 22: share of answers no farther than the k-th true neighbour (ties allowed)
  double ph[kPhases];  // milliseconds per phase (thr is inside visit1, scan and visit2)
  double ndp, nbt;     // threshold dynamic programs, full threshold refreshes
  double nrow, nredo;  // flip-row segments computed so far in the policy group, warm lists redone
  double tu, elig, dens;  // sparse lists: lists read, eligible directions, mean density of the lists read
  double b = 0, rk = 0, U = 0, RL = 0, surv = 0;  // |q - mu|, true k-th distance, warm bound, final radius,
                                                   // distinct pages with a point that passes at the warm bound
  std::vector<int> xtra;  // per cutoff cosine: extra pages of the long route, -1 when the route is short
  std::vector<int> xtra2;  // round 21i: per pair of cutoffs (g1 * |cos2| + g2), extra pages of the longest route, -1
                           // when the route stops earlier
};

struct Work {  // per-thread buffers
  std::vector<uint64_t> sl;      // kNbit x nw bit-sliced counts
  std::vector<uint16_t> cnt;     // nw x 64 (n used)
  std::vector<float> ktab;       // nb x (t + 1): distance estimate per norm band and count
  std::vector<uint8_t> read;     // npages
  std::vector<float> warm_d2;    // distances on warm pages for reuse at a later level
  std::vector<uint8_t> pmark;    // npages, scratch for the rule logging
  std::vector<int> surv, surv2, hist;
  std::vector<uint16_t> scnt;    // survivors' counts (one band)
  std::vector<std::pair<float, int>> sk;  // survivors with their estimates
  std::vector<double> ptab;      // kGrid x tmax flip probabilities of the chosen bits
  std::vector<double> mean;      // kGrid expected counts
  std::vector<double> rho;       // per count value: estimated cosine
  std::vector<double> f, f2;
  std::vector<int> memo;
  std::vector<double> memog;     // kGrid randomization probabilities
  std::vector<int> thr;          // per band, computed when first needed at the current radius (thr_ver == thr_cur)
  std::vector<double> gam;       // per band: reject a count equal to thr with this probability
  std::vector<long> thr_ver;
  long thr_cur = 0;
  // the current thresholds' inputs: radius^2 (= R^2 / c^2), query norm, t, alpha, dead bands, randomized
  const Index* tix = nullptr;
  double t_r2 = 0, t_qn = 0, t_alpha = 0;
  int t_t = 0, t_tmax = 0;
  bool t_dead = false, t_rnd = false;
  uint64_t useed = 0;            // per query: seed of the page uniforms
  std::vector<float> qf;
  double ms_thr = 0;             // time spent in threshold dynamic programs (profiling, inside the walk's phases)
  double last_r2 = -1;           // radius^2 of the thresholds in thr and gam (-1: none yet)
  bool kmono = true;             // ktab is non-decreasing in the count within every band
  long ndp = 0, nbt = 0;         // threshold dynamic programs and full threshold refreshes (profiling)
  // flip rows and expected counts on demand (per policy group): row g holds levels 0..rowdone[g]-1, mean[g] sums
  // levels 0..meanlev[g]-1, each level's segment summed on its own and added in order, as a full pass would
  const double* hs = nullptr;    // |z| in the chosen order
  const std::vector<int>* lev = nullptr;  // the levels t
  int li = 0;                    // current level
  std::vector<int> rowdone, meanlev;
  int rhoC = -1;                 // rho and ktab hold the counts 0..rhoC (ktab is +inf above)
  long nrow = 0, nredo = 0;      // flip-row segments computed, warm lists redone (profiling)
  double u = 0;                  // sparse lists: the list threshold (0: sign planes)
  std::vector<uint16_t> hit;     // sparse lists, chunk 0: chosen lists holding each point
  int chunk = 0;                 // sparse lists: points per tile of the count update (0: whole hit array)
  std::vector<uint16_t> tile;    // chunk > 0: hits of the current tile
  std::vector<RiceCur> rcur;     // chunk > 0: one cursor per list being added
  std::vector<SplitCur> scur;
  std::vector<long> nx;          // each cursor's next position
  // round 24: the radius^2 of the current tests before any margin (pr2 = R^2 / c^2), the test norm squared (|q_perp|^2,
  // or |q - mu|^2 without PCA), and with PCA the shaded pi of every point and the residual radius margin
  double pr2 = kInf, qt2 = 0, ex = 0, scale2 = 1;
  std::vector<double> pp2;
};

// 1 / sqrt(1 - th^2), with th clamped as in Lambda.
inline double InvC(double th) {
  th = std::min(std::max(th, -0.999999), 0.999999);
  return 1.0 / std::sqrt(1.0 - th * th);
}

// Flip row of grid point g, computed up to the current level if needed (level by level, as a full pass would):
// row[j] = Phi(-lam hs[j]) = erfc(lam hs[j] / sqrt 2) / 2, four at a time with the vector erfc. Sparse lists:
// row[j] = Phi((u - th hs[j]) / sqrt(1 - th^2)) = erfc((lam hs[j] - u / sqrt(1 - th^2)) / sqrt 2) / 2.
inline const double* EnsureRow(Work& wk, int g, int tmax) {
  const auto& L = *wk.lev;
  double* row = &wk.ptab[static_cast<size_t>(g) * tmax];
  int& done = wk.rowdone[g];
  if (done <= wk.li) {
    const double lam = Lambda(GridTheta(g));
    const double off = wk.u > 0 ? wk.u * InvC(GridTheta(g)) : 0.0;
    for (; done <= wk.li; ++done) {
      const int j0 = done ? L[done - 1] : 0, j1 = L[done];
      const __m256d lv = _mm256_set1_pd(lam), s2 = _mm256_set1_pd(M_SQRT1_2), half = _mm256_set1_pd(0.5);
      int j = j0;
      if (wk.u > 0) {
        const __m256d ov = _mm256_set1_pd(off);
        for (; j + 4 <= j1; j += 4) {
          const __m256d x = _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(lv, _mm256_loadu_pd(wk.hs + j)), ov), s2);
          _mm256_storeu_pd(row + j, _mm256_mul_pd(half, VEC_ERFC(x)));
        }
        for (; j < j1; ++j) row[j] = 0.5 * std::erfc((lam * wk.hs[j] - off) * M_SQRT1_2);
      } else {
        for (; j + 4 <= j1; j += 4) {
          const __m256d x = _mm256_mul_pd(_mm256_mul_pd(lv, _mm256_loadu_pd(wk.hs + j)), s2);
          _mm256_storeu_pd(row + j, _mm256_mul_pd(half, VEC_ERFC(x)));
        }
        for (; j < j1; ++j) row[j] = FlipP(wk.hs[j], lam);
      }
      ++wk.nrow;
    }
  }
  return row;
}

// Expected count of grid point g at the current level.
inline double MeanAt(Work& wk, int g, int tmax) {
  const auto& L = *wk.lev;
  const double* row = EnsureRow(wk, g, tmax);
  for (int& s = wk.meanlev[g]; s <= wk.li; ++s) {
    const int j0 = s ? L[s - 1] : 0, j1 = L[s];
    double m = 0;
    for (int j = j0; j < j1; ++j) m += row[j];
    wk.mean[g] += m;
  }
  return wk.mean[g];
}

// Estimated cosine of a point with count c: numpy.interp(c, mean[::-1], THETA[::-1]), the expected counts on demand.
inline double RhoAt(Work& wk, int c, int tmax) {
  const double x = c;
  if (x <= MeanAt(wk, kGrid - 1, tmax)) return GridTheta(kGrid - 1);
  if (x >= MeanAt(wk, 0, tmax)) return GridTheta(0);
  int lo = 0, hi = kGrid - 1;  // mean falls in g: find g with mean[g+1] <= x < mean[g]
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (MeanAt(wk, mid, tmax) > x) lo = mid; else hi = mid;
  }
  const double x0 = wk.mean[hi], x1 = wk.mean[lo];
  return x1 > x0 ? GridTheta(hi) + (x - x0) * (GridTheta(lo) - GridTheta(hi)) / (x1 - x0) : GridTheta(hi);
}

// Count threshold at grid point g for the first t chosen bits: smallest c with P(C > c) <= alpha (exact, truncated
// dynamic program; truncating counts above the cap does not change the probabilities of counts at or below it).
// *gam receives the probability with which the randomized test rejects a count equal to c, so that its level is
// exactly alpha: gam = (alpha - P(C > c)) / P(C = c), shaded down by a relative 1e-9 against rounding.
// alpha itself is shaded by a relative 1e-9: the flip probabilities come from a vector erfc that is off by a few
// ulps; that moves a tail probability by at most about 0.05 x 5e-16 x t, far below 1e-9 alpha for alpha >= 1e-4.
// The dynamic program runs on two buffers so that its inner loop vectorizes; it does the same arithmetic as the
// in-place recurrence f[c] = f[c] q_j + f[c-1] p_j.
int ThresholdAt(Work& wk, int g, int t, int tmax, double alpha, double* gam) {
  const double* p = EnsureRow(wk, g, tmax);
  double m = 0, v = 0;
  for (int j = 0; j < t; ++j) { m += p[j]; v += p[j] * (1 - p[j]); }
  int cap = std::min(t, static_cast<int>(m + 12 * std::sqrt(v) + 16));
  const double al = alpha * (1 - 1e-9);
  for (;;) {
    wk.f.assign(cap + 1, 0.0);
    wk.f2.assign(cap + 1, 0.0);
    double* f = wk.f.data();
    double* f2 = wk.f2.data();
    f[0] = 1.0;
    for (int j = 0; j < t; ++j) {
      const double pj = p[j], qj = 1.0 - pj;
      const int lim = std::min(j + 1, cap);
      f2[0] = f[0] * qj;
#pragma omp simd
      for (int c = 1; c <= lim; ++c) f2[c] = f[c] * qj + f[c - 1] * pj;
      std::swap(f, f2);
    }
    if (f != wk.f.data()) std::copy(f, f + cap + 1, wk.f.data());
    const auto& fv = wk.f;
    double cdf = 0;
    for (int c = 0; c <= cap; ++c) {
      cdf += fv[c];
      const double tail = 1.0 - cdf;
      if (tail <= al) {
        *gam = fv[c] > 0 ? std::min(1.0, std::max(0.0, (al - tail) / fv[c])) * (1 - 1e-9) : 0.0;
        return c;
      }
    }
    if (cap >= t) { *gam = 0.0; return t; }
    cap = std::min(t, cap * 2);
  }
}

// Uniform integer V in [0, 2^53) for a raw page, the same for every point on the page and every test of one query.
// (V / 2^53 is the uniform of rounds 19 to 21.)
inline uint64_t PageV(uint64_t seed, int page) {
  return Mix64(seed + 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(page) + 1)) >> 11;
}

// Largest grid point <= th (numpy searchsorted(THETA, th, side="right") - 1), -1 below the grid.
inline int GridFloor(double th) {
  int g = static_cast<int>(std::floor((th + 0.6) / 0.003 + 1e-9));
  if (g >= kGrid) g = kGrid - 1;
  while (g + 1 < kGrid && GridTheta(g + 1) <= th) ++g;
  while (g >= 0 && GridTheta(g) > th) --g;
  return g;
}

// Threshold and randomization at grid point g, memoized per setting (reset by the caller).
inline int ThrAtGrid(Work& wk, int g) {
  if (wk.memo[g] == -2) {
    const auto t0 = Clock::now();
    wk.memo[g] = ThresholdAt(wk, g, wk.t_t, wk.t_tmax, wk.t_alpha, &wk.memog[g]);
    ++wk.ndp;
    wk.ms_thr += 1e3 * Sec(t0, Clock::now());
  }
  return wk.memo[g];
}

// Null cosine of band b at the current radius, clamped to [-2, 2].
inline double BandTh(const Work& wk, int b) {
  return std::min(std::max(BandTheta(*wk.tix, b, wk.t_r2, wk.t_qn), -2.0), 2.0);
}

// Threshold of band b at the current radius: -1 rejects the band, t accepts it.
inline int BandThr(Work& wk, int b) {
  if (wk.thr_ver[b] == wk.thr_cur) return wk.thr[b];
  wk.thr_ver[b] = wk.thr_cur;
  wk.gam[b] = 0.0;
  int& th_b = wk.thr[b];
  if (!std::isfinite(wk.t_r2)) return th_b = wk.t_t;
  const double th = BandTh(wk, b);
  if (wk.t_dead && th > 1.0 + 1e-9) return th_b = -1;  // beyond rounding: no point of the band is within the radius
  if (wk.t_t == 0) return th_b = 0;  // no observation: keep every count (0), with no randomized rejection
  const int g = GridFloor(th);
  if (g < 0) return th_b = wk.t_t;
  th_b = ThrAtGrid(wk, g);
  wk.gam[b] = wk.t_rnd ? wk.memog[g] : 0.0;
  return th_b;
}

// An upper bound on every band's threshold at the current radius, for prefilters. The threshold falls as the null
// cosine rises (each flip probability falls, so the count gets stochastically smaller), so the band with the
// smallest cosine has the largest one. One count is added in case rounding in two dynamic programs that agree to
// about 1e-15 ever ordered two neighbouring grid points the other way.
inline int MaxThr(Work& wk) {
  const Index& ix = *wk.tix;
  if (!std::isfinite(wk.t_r2)) return wk.t_t;
  double lo = 3.0;
  for (int b = 0; b < ix.nb; ++b) {
    const double th = BandTh(wk, b);
    if (wk.t_dead && th > 1.0 + 1e-9) continue;
    lo = std::min(lo, th);
  }
  if (lo > 2.0) return -1;  // every band rejected
  const int g = GridFloor(lo);
  if (g < 0) return wk.t_t;
  return std::min(wk.t_t, ThrAtGrid(wk, g) + 1);
}

// The test: keep a point of band b with count cnt on raw page pg.
inline bool Keep(Work& wk, int cnt, int b, int pg) {
  const int th = BandThr(wk, b);
  if (cnt != th) return cnt < th;
  const double gm = wk.gam[b];
  if (gm <= 0) return true;
  // reject at the threshold when V < floor(2^53 gm): probability floor(2^53 gm) / 2^53 <= gm, and a larger gm rejects a
  // superset of uniforms, so the tests stay nested (eq. 54 of the round 21 audit)
  return PageV(wk.useed, pg) >= static_cast<uint64_t>(gm * 9007199254740992.0);
}

// Thresholds at radius^2 r2eff (= R^2 / c^2), computed band by band when first needed (BandThr). One band: at once.
void BandThresholds(const Index& ix, Work& wk, double r2eff, double qn, int t, int tmax, double alpha, bool dead, bool rnd) {
  if (r2eff == wk.last_r2) return;  // same radius, same thresholds (reset per setting by the caller)
  wk.last_r2 = r2eff;
  ++wk.nbt;
  ++wk.thr_cur;
  wk.tix = &ix;
  wk.pr2 = r2eff;
  wk.t_r2 = r2eff;
  if (ix.pr > 0 && std::isfinite(r2eff)) {  // PCA: the band tests at pi = 0 plus the margin bound every point's test
    const double rb = std::sqrt(r2eff) + wk.ex;
    wk.t_r2 = rb * rb;
  }
  if (ix.jl) {
    wk.scale2 = ix.Scale2(alpha);
    wk.t_r2 *= wk.scale2;
  }
  wk.t_qn = qn;
  wk.t_t = t;
  wk.t_tmax = tmax;
  wk.t_alpha = ix.CountAlpha(alpha);
  wk.t_dead = dead;
  wk.t_rnd = rnd;
  if (static_cast<int>(wk.thr_ver.size()) != ix.nb) {
    wk.thr.assign(ix.nb, t);
    wk.gam.assign(ix.nb, 0.0);
    wk.thr_ver.assign(ix.nb, 0);
  }
  if (ix.nb == 1) BandThr(wk, 0);
}

// Round 24. A point at the origin of the test (zero norm, or zero residual) has exactly the distance
// sqrt(pi(x) + qt^2): kept iff that is within the radius (a relative margin of 1e-3 covers float32 distances), never
// tested on counts. Without outright rejection (--dead 0) it is always kept.
inline bool ZeroKeep(const Index& ix, const Work& wk, int x) {
  if (!std::isfinite(wk.pr2) || !wk.t_dead) return true;
  const double p2 = ix.pr > 0 ? wk.pp2[x] : 0.0;
  if (ix.jl) {
    if (p2 > wk.pr2) return false;
    const double rp = std::sqrt(wk.pr2 - p2) + wk.ex;
    return wk.qt2 * (1.0 - 1e-3) <= wk.scale2 * rp * rp;
  }
  return p2 + wk.qt2 * (1.0 - 1e-3) <= wk.pr2;
}

// Round 24, PCA residual: the threshold of point x at its own residual radius R_perp = sqrt(R^2 - pi(x)) + ex (ex covers
// the float32 rounding of the residual), -1 when pi(x) > R^2 rules x out exactly. *gam as BandThr's gam.
inline int PointThr(const Index& ix, Work& wk, int x, double* gam) {
  *gam = 0.0;
  if (!std::isfinite(wk.pr2)) return wk.t_t;
  const double p2 = wk.pp2[x];
  if (wk.t_dead && p2 > wk.pr2) return -1;
  const double rp = std::sqrt(std::max(0.0, wk.pr2 - p2)) + wk.ex;
  const double th = std::min(std::max(BandTheta(ix, ix.band[x], rp * rp * wk.scale2, wk.t_qn), -2.0), 2.0);
  if (wk.t_dead && th > 1.0 + 1e-9) return -1;
  if (wk.t_t == 0) return 0;
  const int g = GridFloor(th);
  if (g < 0) return wk.t_t;
  const int c = ThrAtGrid(wk, g);
  *gam = wk.t_rnd ? wk.memog[g] : 0.0;
  return c;
}

// The test for the point at position x with count cnt on raw page pg: points at the origin of the test by their exact
// distance, the PCA residual by each point's own threshold, otherwise the band test (Keep, unchanged).
inline bool KeepPt(const Index& ix, Work& wk, int x, int cnt, int pg) {
  if (ix.nzero > 0 && ix.zflag[x]) return ZeroKeep(ix, wk, x);
  if (ix.pr == 0) return Keep(wk, cnt, ix.band[x], pg);
  // the band's threshold at pi = 0 bounds the point's (one count of slack, as in MaxThr)
  if (cnt > BandThr(wk, ix.band[x]) + 1) return false;
  double gm;
  const int th = PointThr(ix, wk, x, &gm);
  if (cnt != th) return cnt < th;
  if (gm <= 0) return true;
  return PageV(wk.useed, pg) >= static_cast<uint64_t>(gm * 9007199254740992.0);
}

// Spread table: byte v -> 8 bytes, byte i holding bit i of v.
struct Spread {
  uint64_t e[256];
  Spread() {
    for (int v = 0; v < 256; ++v) {
      uint64_t x = 0;
      for (int i = 0; i < 8; ++i) x |= static_cast<uint64_t>((v >> i) & 1) << (8 * i);
      e[v] = x;
    }
  }
};
const Spread kSpread;

// Bit-sliced counters of words [w_begin, w_end) -> one 16-bit count per point, 8 points at a time (wk.cnt holds
// nw x 64 entries).
void TransposeRange(const Index& ix, Work& wk, int nbits, long w_begin, long w_end) {
  const uint64_t* E = kSpread.e;
  const int lo_bits = std::min(nbits, 8);
  for (long w = w_begin; w < w_end; ++w) {
    uint64_t x[kNbit];
    for (int b = 0; b < nbits; ++b) x[b] = wk.sl[static_cast<size_t>(b) * ix.nw + w];
    uint16_t* out = &wk.cnt[w * 64];
    for (int j = 0; j < 8; ++j) {
      uint64_t lo = 0, hi = 0;
      const int sh = 8 * j;
      for (int b = 0; b < lo_bits; ++b) lo |= E[(x[b] >> sh) & 0xFF] << b;
      for (int b = 8; b < nbits; ++b) hi |= E[(x[b] >> sh) & 0xFF] << (b - 8);
      const __m128i v = _mm_unpacklo_epi8(_mm_cvtsi64_si128(static_cast<long long>(lo)), _mm_cvtsi64_si128(static_cast<long long>(hi)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 8 * j), v);
    }
  }
}

// Full adder on 64 lanes: a + b + c = s + 2 k.
inline void Fa(uint64_t a, uint64_t b, uint64_t c, uint64_t& s, uint64_t& k) {
  const uint64_t u = a ^ b;
  s = u ^ c;
  k = (a & b) | (u & c);
}

// Adds the planes sel[prev..t) (each XOR the query's bit, so a 1 marks a mismatch) to the bit-sliced counters wk.sl,
// tile by tile so that the counters of a tile stay in cache. Eight planes at a time go through a carry-save tree
// into a 4-bit count, which is then added to the counters: about 7 word operations per plane in place of 2 + 3 nbits.
// nbits counters suffice because no count exceeds t < 2^nbits. Each tile's counters are then turned into per-point
// counts while they are still in cache.
void AddPlanes(const Index& ix, Work& wk, const std::vector<int>& sel, const std::vector<uint64_t>& qmask, int prev,
               int t, int nbits) {
  constexpr long T = kTileWords;
  alignas(64) uint64_t B0[T], B1[T], B2[T], B3[T], K[T];
  for (long w0 = 0; w0 < ix.nw; w0 += T) {
    const long tw = std::min(T, ix.nw - w0);
    uint64_t* C[kNbit];
    for (int b = 0; b < nbits; ++b) C[b] = &wk.sl[static_cast<size_t>(b) * ix.nw + w0];
    int s = prev;
    for (; s + 8 <= t; s += 8) {
      const uint64_t* P[8];
      uint64_t Q[8];
      for (int i = 0; i < 8; ++i) {
        P[i] = &ix.planes[static_cast<size_t>(sel[s + i]) * ix.nw + w0];
        Q[i] = qmask[sel[s + i]];
      }
      const uint64_t *p0 = P[0], *p1 = P[1], *p2 = P[2], *p3 = P[3], *p4 = P[4], *p5 = P[5], *p6 = P[6], *p7 = P[7];
      const uint64_t q0 = Q[0], q1 = Q[1], q2 = Q[2], q3 = Q[3], q4 = Q[4], q5 = Q[5], q6 = Q[6], q7 = Q[7];
      auto tree = [&](long w) {
        uint64_t sa, ca, sb, cb, sc, cc, se, ce;
        Fa(p0[w] ^ q0, p1[w] ^ q1, p2[w] ^ q2, sa, ca);
        Fa(p3[w] ^ q3, p4[w] ^ q4, p5[w] ^ q5, sb, cb);
        Fa(sa, sb, p6[w] ^ q6, sc, cc);
        const uint64_t x7 = p7[w] ^ q7;
        const uint64_t cd = sc & x7;
        B0[w] = sc ^ x7;
        Fa(ca, cb, cc, se, ce);
        const uint64_t cf = se & cd;
        B1[w] = se ^ cd;
        B2[w] = ce ^ cf;
        B3[w] = ce & cf;
      };
      for (long w = 0; w < tw; ++w) tree(w);
      {
        uint64_t* c = C[0];
        for (long w = 0; w < tw; ++w) { const uint64_t v = c[w]; K[w] = v & B0[w]; c[w] = v ^ B0[w]; }
      }
      const uint64_t* Bs[3] = {B1, B2, B3};
      for (int b = 1; b < 4; ++b) {
        uint64_t* c = C[b];
        const uint64_t* x = Bs[b - 1];
        for (long w = 0; w < tw; ++w) {
          uint64_t sm, kk;
          Fa(c[w], x[w], K[w], sm, kk);
          c[w] = sm;
          K[w] = kk;
        }
      }
      for (int b = 4; b < nbits; ++b) {
        uint64_t* c = C[b];
        for (long w = 0; w < tw; ++w) { const uint64_t v = c[w]; c[w] = v ^ K[w]; K[w] = v & K[w]; }
      }
    }
    for (; s < t; ++s) {  // the last planes one at a time (ripple carry)
      const uint64_t* pl = &ix.planes[static_cast<size_t>(sel[s]) * ix.nw + w0];
      const uint64_t m = qmask[sel[s]];
      for (long w = 0; w < tw; ++w) K[w] = pl[w] ^ m;
      for (int b = 0; b < nbits; ++b) {
        uint64_t* c = C[b];
        for (long w = 0; w < tw; ++w) { const uint64_t v = c[w]; c[w] = v ^ K[w]; K[w] = v & K[w]; }
      }
    }
    TransposeRange(ix, wk, nbits, w0, w0 + tw);
  }
}

// Sparse lists: decodes the chosen lists sel[prev..t) (the query's side of each) into the hit counts, then sets each
// point's mismatch count to t - hits.
// With chunk B > 0 the lists are read B points at a time: every list's entries in the tile go to a small buffer of
// hits (it stays in the L1 cache), then the tile's counts move from prev - hits_old to t - hits_old - hits_new.
template <class Cur>
void AddListsTiled(const Index& ix, Work& wk, std::vector<Cur>& cur, const std::vector<int>& sel,
                   const std::vector<uint8_t>& side, int prev, int t) {
  const int nl = t - prev, n = ix.n, B = wk.chunk;
  cur.resize(nl);
  wk.nx.resize(nl);
  for (int s = 0; s < nl; ++s) {
    cur[s].Open(ix, ListOf(sel, side, prev + s));
    wk.nx[s] = cur[s].Next();
  }
  uint16_t* tile = wk.tile.data();
  uint16_t* c = wk.cnt.data();
  const uint16_t tt = static_cast<uint16_t>(t), add = static_cast<uint16_t>(nl);
  for (int base = 0; base < n; base += B) {
    const int len = std::min(B, n - base);
    std::memset(tile, 0, sizeof(uint16_t) * len);
    const long end = static_cast<long>(base) + len;
    uint16_t* tb = tile - base;
    for (int s = 0; s < nl; ++s) {
      if constexpr (std::is_same_v<Cur, SplitCur>) {
        // the next list's bytes for this tile, one list ahead (96 interleaved streams are too many for the hardware
        // prefetcher): two lines of unary bits and four of remainders
        if (s + 1 < nl) {
          const uint8_t* u = cur[s + 1].UnaryAt();
          const uint8_t* r = cur[s + 1].RemAt();
          __builtin_prefetch(u);
          __builtin_prefetch(u + 64);
          __builtin_prefetch(r);
          __builtin_prefetch(r + 64);
          __builtin_prefetch(r + 128);
          __builtin_prefetch(r + 192);
        }
      }
      Cur k = cur[s];
      long p = wk.nx[s];
      while (p < end) {
        ++tb[p];
        p = k.Next();
      }
      cur[s] = k;
      wk.nx[s] = p;
    }
    uint16_t* cb = c + base;
    if (prev == 0) {
#pragma omp simd
      for (int i = 0; i < len; ++i) cb[i] = static_cast<uint16_t>(tt - tile[i]);
    } else {
#pragma omp simd
      for (int i = 0; i < len; ++i) cb[i] = static_cast<uint16_t>(cb[i] + add - tile[i]);
    }
  }
}

void AddLists(const Index& ix, Work& wk, const std::vector<int>& sel, const std::vector<uint8_t>& side, int prev, int t) {
  if (wk.chunk > 0) {
    if (ix.layout == 1) AddListsTiled(ix, wk, wk.scur, sel, side, prev, t);
    else AddListsTiled(ix, wk, wk.rcur, sel, side, prev, t);
    return;
  }
  uint16_t* hit = wk.hit.data();
  for (int s = prev; s < t; ++s) DecodeList(ix, ListOf(sel, side, s), [hit](int p) { ++hit[p]; });
  uint16_t* c = wk.cnt.data();
  const uint16_t tt = static_cast<uint16_t>(t);
#pragma omp simd
  for (int p = 0; p < ix.n; ++p) c[p] = static_cast<uint16_t>(tt - hit[p]);
}

// Estimates for the counts rhoC+1..C (at most t): rho from the expected counts, then one entry per norm band.
void ExtendK(const Index& ix, Work& wk, int C, double qn, int t, int tmax) {
  C = std::min(C, t);
  const int stride = t + 1;
  for (int c = wk.rhoC + 1; c <= C; ++c) {
    wk.rho[c] = RhoAt(wk, c, tmax);
    for (int b = 0; b < ix.nb; ++b) {
      const double am = ix.bmid[b];
      float* kr = &wk.ktab[static_cast<size_t>(b) * stride];
      kr[c] = static_cast<float>(am * am - 2.0 * am * qn * wk.rho[c]);
      if (c > 0 && kr[c] < kr[c - 1]) wk.kmono = false;
    }
  }
  wk.rhoC = std::max(wk.rhoC, C);
}

// First count c with table row kr[c] >= top (kr is non-decreasing), searching [0, hi).
inline int CountCut(const float* kr, int hi, float top) {
  int lo = 0;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (kr[mid] < top) lo = mid + 1; else hi = mid;
  }
  return lo;
}

// The k0 points with the smallest (estimate, position), sorted: one pass with a bounded max-heap. Points come in
// position order, so a point enters only if its estimate is strictly smaller than the heap's largest, top. The
// estimate table is non-decreasing in the count within a band (checked when it is built, wk.kmono), so a point of
// band b can enter only if its count is below cut[b], the first count whose estimate reaches top. The cuts are
// tightened lazily (top only falls, so a stale cut lets more points through to the exact check, never fewer), and
// with one band the check runs on 16 counts at a time.
std::vector<int> WarmList(const Index& ix, Work& wk, int t, int k0) {
  const float* K = wk.ktab.data();
  const int stride = t + 1, n = ix.n;
  std::vector<std::pair<float, int>> heap;
  heap.reserve(k0 + 1);
  if (ix.pr > 0) {  // round 24, PCA: the estimate adds pi(x), so one plain pass (the count cuts assume no such term)
    float top = 0.f;
    for (int p = 0; p < n; ++p) {
      const float k = K[ix.band[p] * stride + wk.cnt[p]] + static_cast<float>(wk.pp2[p]);
      if (static_cast<int>(heap.size()) < k0) {
        heap.push_back({k, p});
        if (static_cast<int>(heap.size()) == k0) { std::make_heap(heap.begin(), heap.end()); top = heap.front().first; }
      } else if (k < top) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = {k, p};
        std::push_heap(heap.begin(), heap.end());
        top = heap.front().first;
      }
    }
    std::sort(heap.begin(), heap.end());
    std::vector<int> warm(heap.size());
    for (size_t i = 0; i < heap.size(); ++i) warm[i] = heap[i].second;
    return warm;
  }
  int p = 0;
  for (; p < n && static_cast<int>(heap.size()) < k0; ++p) heap.push_back({K[ix.band[p] * stride + wk.cnt[p]], p});
  std::make_heap(heap.begin(), heap.end());
  float top = heap.empty() ? 0.f : heap.front().first;
  auto insert = [&](float k, int q) {
    std::pop_heap(heap.begin(), heap.end());
    heap.back() = {k, q};
    std::push_heap(heap.begin(), heap.end());
    top = heap.front().first;
  };
  if (!wk.kmono) {
    for (; p < n; ++p) {
      const float k = K[ix.band[p] * stride + wk.cnt[p]];
      if (k < top) insert(k, p);
    }
  } else if (ix.nb == 1) {
    int cut = CountCut(K, stride, top);
    for (; p < n && (p & 15); ++p) {
      const int c = wk.cnt[p];
      if (c < cut && K[c] < top) { insert(K[c], p); cut = CountCut(K, stride, top); }
    }
    for (; p + 16 <= n; p += 16) {
      unsigned m = Below16(&wk.cnt[p], cut);
      while (m) {
        const int i = __builtin_ctz(m) / 2;
        m &= ~(3u << (2 * i));
        const int c = wk.cnt[p + i];
        if (c < cut && K[c] < top) { insert(K[c], p + i); cut = CountCut(K, stride, top); }
      }
    }
    for (; p < n; ++p) {
      const int c = wk.cnt[p];
      if (c < cut && K[c] < top) { insert(K[c], p); cut = CountCut(K, stride, top); }
    }
  } else {
    // per-band cuts, tightened lazily when a point of the band fails the exact check, and a vector prefilter on
    // their largest, recomputed every 4,096 points (stale cuts only let more points through to the exact check)
    std::vector<uint16_t> cut(ix.nb, static_cast<uint16_t>(stride));
    int cmax = stride;
    auto check = [&](int q) {
      const int c = wk.cnt[q], b = ix.band[q];
      if (c >= cut[b]) return;
      const float* kr = K + b * stride;
      if (kr[c] < top) insert(kr[c], q);
      else cut[b] = static_cast<uint16_t>(CountCut(kr, c, top));
    };
    for (; p < n && (p & 4095); ++p) check(p);
    while (p + 4096 <= n) {
      cmax = *std::max_element(cut.begin(), cut.end());
      for (const int e = p + 4096; p < e; p += 16) {
        unsigned m = Below16(&wk.cnt[p], cmax);
        while (m) {
          const int i = __builtin_ctz(m) / 2;
          m &= ~(3u << (2 * i));
          check(p + i);
        }
      }
    }
    for (; p < n; ++p) check(p);
  }
  std::sort(heap.begin(), heap.end());
  std::vector<int> warm(heap.size());
  for (size_t i = 0; i < heap.size(); ++i) warm[i] = heap[i].second;
  return warm;
}

struct Walk {
  int k;
  int skip = -1;  // a design query skips its own position
  const uint32_t* perm = nullptr;  // position -> original id
  // The k best points under the total order (squared distance, original id), largest on top (round 22: one tie order
  // for the heap, the ground truth and the theorem)
  std::vector<std::pair<float, int>> heap;
  long pages = 0;
  bool Before(const std::pair<float, int>& x, const std::pair<float, int>& y) const {
    return x.first < y.first || (x.first == y.first && perm[x.second] < perm[y.second]);
  }
  double R2() const { return static_cast<int>(heap.size()) < k ? kInf : heap.front().first; }
  void Offer(float d2, int y) {
    auto cmp = [this](const std::pair<float, int>& u, const std::pair<float, int>& v) { return Before(u, v); };
    const std::pair<float, int> e{d2, y};
    if (static_cast<int>(heap.size()) < k) { heap.push_back(e); std::push_heap(heap.begin(), heap.end(), cmp); }
    else if (Before(e, heap.front())) { std::pop_heap(heap.begin(), heap.end(), cmp); heap.back() = e; std::push_heap(heap.begin(), heap.end(), cmp); }
  }

  // A nonzero page tag means the union has read that page. The current tag also marks
  // the pages seen by this level. This preserves the order of each 32 point batch.
  uint8_t tag = 1;
  bool save_warm = false;
  // Round 25 uses the current level's own upper bound. Earlier warm pages can lower
  // the union radius and change that route. Keep just distances for this order
  // statistic, with no ids. Only the union heap ever holds answers.
  std::vector<float> batch;
  double bound = kInf;
  double Bound2() {
    if (tag == 1) return R2();
    if (static_cast<int>(batch.size()) >= k && (static_cast<int>(batch.size()) > k || !std::isfinite(bound))) {
      std::nth_element(batch.begin(), batch.begin() + k - 1, batch.end());
      batch.resize(k);
      bound = batch.back();
    }
    return bound;
  }
};

// All exact reads, including backfill, go through the same bitmap and result heap.
void VerifyPage(const Index& ix, Work& wk, Walk& w, int p, const float* q) {
  const int end = std::min(ix.n, (p + 1) * ix.vpp);
  if (wk.read[p]) {
    if (wk.read[p] == w.tag) return;
    for (int y = p * ix.vpp; y < end; ++y)
      if (wk.warm_d2[y] < w.bound) w.batch.push_back(wk.warm_d2[y]);
  } else {
    ++w.pages;
    for (int y = p * ix.vpp; y < end; ++y) {
      if (y == w.skip) continue;
      const float d2 = Dist2(q, &ix.X[static_cast<size_t>(y) * ix.d], ix.d);
      w.Offer(d2, y);
      if (w.save_warm) wk.warm_d2[y] = d2;
      if (w.tag > 1 && d2 < w.bound) w.batch.push_back(d2);
    }
  }
  wk.read[p] = w.tag;
}

void Visit(const Index& ix, Work& wk, Walk& w, const std::vector<int>& list, const float* q, double qn, double c2,
           int t, int tmax, double alpha, bool dead, bool rnd, std::vector<int>* got = nullptr) {
  const int vpp = ix.vpp;
  for (size_t s = 0; s < list.size(); s += kChunk) {
    BandThresholds(ix, wk, w.Bound2() / c2, qn, t, tmax, alpha, dead, rnd);
    const size_t e = std::min(list.size(), s + kChunk);
    for (size_t i = s; i < e; ++i) {
      const int x = list[i];
      if (x == w.skip) continue;
      const int p = x / vpp;
      if (!KeepPt(ix, wk, x, wk.cnt[x], p)) continue;
      if (wk.read[p] == w.tag) continue;
      if (got) got->push_back(p);
      VerifyPage(ix, wk, w, p, q);
    }
  }
}

// Round 21h: the pages holding a point that passes the current level's test at radius^2 r2eff (thresholds as in
// BandThresholds), appended to pages (deduplicated with wk.pmark, which is left clear). Leaves the threshold cache
// invalid, so the caller's next BandThresholds recomputes.
void PassPages(const Index& ix, Work& wk, double r2eff, double qn, int t, int tmax, double alpha, bool dead, bool rnd,
               std::vector<int>& pages) {
  if (wk.pmark.size() != static_cast<size_t>(ix.npages)) wk.pmark.assign(ix.npages, 0);
  wk.last_r2 = -1;
  BandThresholds(ix, wk, r2eff, qn, t, tmax, alpha, dead, rnd);
  const size_t first = pages.size();
  for (int x = 0; x < ix.n; ++x) {
    const int p = x / ix.vpp;
    if (wk.pmark[p]) continue;
    if (KeepPt(ix, wk, x, wk.cnt[x], p)) { wk.pmark[p] = 1; pages.push_back(p); }
  }
  for (size_t i = first; i < pages.size(); ++i) wk.pmark[pages[i]] = 0;
  wk.last_r2 = -1;
}

Work QueryWork(const Index& ix, const Args& a) {
  const int tmax = a.levels.back();
  Work wk;
  wk.sl.assign(static_cast<size_t>(kNbit) * ix.nw, 0);
  wk.cnt.assign(static_cast<size_t>(ix.nw) * 64, 0);
  wk.read.assign(ix.npages, 0);
  wk.ptab.assign(static_cast<size_t>(kGrid) * tmax, 0.0);
  wk.mean.assign(kGrid, 0.0);
  wk.rowdone.assign(kGrid, 0);
  wk.meanlev.assign(kGrid, 0);
  wk.memo.assign(kGrid, -2);
  wk.memog.assign(kGrid, 0.0);
  wk.qf.assign(ix.d, 0.f);
  wk.u = ix.u;
  wk.chunk = a.chunk;
  if (ix.u > 0) {
    if (a.chunk > 0) wk.tile.assign(static_cast<size_t>(a.chunk) + 16, 0);
    else wk.hit.assign(static_cast<size_t>(ix.n) + 16, 0);
  }
  if (!a.ladder.empty()) wk.warm_d2.resize(ix.n);
  return wk;
}

#ifdef __AVX2__
// The L1 check below bounds the absolute sum, including all partial sums.
inline int ByteDot(const int8_t* g, const int16_t* q, int stride) {
  __m256i sum = _mm256_setzero_si256();
  for (int i = 0; i < stride; i += 16) {
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g + i));
    const auto x = _mm256_cvtepi8_epi16(bytes);
    const auto y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, y));
  }
  auto s = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
  return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

// A negative h is a sentinel. Such rows can never be in a requested prefix.
void ScreenRows(const Index& ix, const Args& a, const std::vector<double>& q, double qt,
                std::vector<double>& h, int& refined, int& exact) {
  const auto& bank = ix.bytes;
  if (!bank.stride || !ScreenArithmetic() || !(qt >= 0x1p-100 && qt <= 0x1p110)) return;
  double peak = 0, q2 = 0, err2 = 0;
  for (double v : q) {
    if (!ScreenInput(v)) return;
    peak = std::max(peak, std::abs(v));
    q2 += v * v;
  }
  if (peak == 0) return;
  const double norm = NormUpper(q2);
  const double scale = static_cast<float>(std::max(peak / 32767, norm / 120000));
  std::vector<int16_t> code(bank.stride);
  int64_t l1 = 0;
  for (int i = 0; i < ix.TestDim(); ++i) {
    code[i] = std::clamp(int(std::nearbyint(q[i] / scale)), -32767, 32767);
    l1 += std::abs(int(code[i]));
    const double diff = q[i] - scale * code[i];
    err2 += diff * diff;
  }
  if (127 * l1 > INT32_MAX) return;
  const double error = NormUpper(err2);
  const int m = a.M;
  std::vector<int> dots(m);
  std::vector<double> lower(m), upper(m, kInf), scratch;
  auto interval = [&](int j, double value, double e) {
    const double g = bank.rows[j].norm;
    const double bound = (1 + kRoom) * ((e + kRoom * g) * norm + (1 + kRoom) * (g + e) * error) / qt;
    lower[j] = std::max(0., std::abs(value) - bound);
    upper[j] = std::abs(value) + bound;
  };
  auto cutoff = [&] {
    if (ix.u > 0) return ix.u;
    scratch = lower;
    auto kth = scratch.end() - a.levels.back();
    std::nth_element(scratch.begin(), kth, scratch.end());
    return *kth;
  };
  for (int j = 0; j < m; ++j) {
    const auto& row = bank.rows[j];
    if (!row.scale) continue;
    dots[j] = ByteDot(&bank.coarse[size_t(j) * bank.stride], code.data(), bank.stride);
    interval(j, dots[j] * row.scale * scale / qt, row.coarse_error);
  }
  const double first = cutoff();
  for (int j = 0; j < m; ++j) {
    const auto& row = bank.rows[j];
    if (!row.scale || upper[j] < first || (ix.u > 0 && lower[j] >= first)) continue;
    ++refined;
    const int tail = ByteDot(&bank.fine[size_t(j) * bank.stride], code.data(), bank.stride);
    const int64_t dot = 256LL * dots[j] + tail;
    // Intersect to keep the first lower bound even if the new interval shifts.
    const double lo = lower[j], hi = upper[j];
    interval(j, dot * (row.scale / 256) * scale / qt, row.fine_error);
    lower[j] = std::max(lo, lower[j]);
    upper[j] = std::min(hi, upper[j]);
  }
  const double last = cutoff();
  for (int j = 0; j < m; ++j) if (upper[j] < last) {
    h[j] = -1;
    --exact;
  }
}
#endif

struct Projection {
  double qn, qt;
  std::vector<double> h;
  std::vector<uint64_t> qmask;
  std::vector<uint8_t> side;
  int refined, exact;
  Clock::time_point bank_start;
};

Projection ProjectQuery(const Index& ix, const Args& a, Work& wk, const float* qraw, int qi) {
  const int n = ix.n, d = ix.d;
  wk.useed = a.legacy_seeds ? a.seed * 0x9E3779B97F4A7C15ull + 0x51ull * static_cast<uint64_t>(qi) + 0x2545F4914F6CDD1Dull
                            : StreamSeed(a.seed, kStreamPageU, static_cast<uint64_t>(qi));
  std::vector<double> qc(d);
  double qn = 0;
  for (int j = 0; j < d; ++j) { qc[j] = static_cast<double>(qraw[j]) - ix.mu[j]; qn += qc[j] * qc[j]; wk.qf[j] = static_cast<float>(qc[j]); }
  qn = std::sqrt(qn);  // no floor (round 22): qn = 0 is handled exactly by BandTheta
  // Project the query residual and compute pi for each point when PCA is active.
  double qt = qn;
  std::vector<double> qy, qres;
  const std::vector<double>* qz = &qc;
  if (ix.pr > 0) {
    qt = QueryResidual(ix, qc, qy, qres);
    qz = &qres;
    double nqy = 0;
    for (double v : qy) nqy += v * v;
    nqy = std::sqrt(nqy);
    wk.pp2.resize(n);
    for (int x = 0; x < n; ++x) wk.pp2[x] = ShadedPi(ix, x, qy.data(), nqy);
    wk.ex = 1e-6 * (ix.amax + qn);
  }
  std::vector<double> mapped;
  if (ix.jl) {
    qt = JLQuery(ix, *qz, mapped, a.proj_threads);
    qz = &mapped;
  }
  wk.qt2 = qt * qt;
  const auto bank_start = a.screen_check ? Clock::now() : Clock::time_point{};
  std::vector<double> h(a.M);
  std::vector<uint64_t> qmask(a.M);
  std::vector<uint8_t> side(a.M);  // sparse lists: the query's side of each direction (1: z < 0)
  const int dim = ix.TestDim();
  int refined = 0, exact = a.M;
#ifdef __AVX2__
  if (a.screen) ScreenRows(ix, a, *qz, qt, h, refined, exact);
#endif
  auto project = [&](int j) {
    if (h[j] < 0) return;
    const double s = QueryDot(&ix.G[static_cast<size_t>(j) * dim], qz->data(), dim);
    const double z = qt > 0 ? s / qt : 0.0;
    h[j] = std::fabs(z);
    qmask[j] = z >= 0 ? ~0ull : 0ull;
    side[j] = z < 0 ? 1 : 0;
  };
  if (a.proj_threads == 1) {
    for (int j = 0; j < a.M; ++j) project(j);
  } else {
#pragma omp parallel for num_threads(a.proj_threads) schedule(static)
    for (int j = 0; j < a.M; ++j) project(j);
  }
  return {qn, qt, std::move(h), std::move(qmask), std::move(side), refined, exact, bank_start};
}

struct Order {
  int elig;
  std::vector<int> sel, levs;
  std::vector<double> hs;
};

Order Select(const Index& ix, const Args& a, const Projection& query, const std::string& pol, double theta) {
  const int tmax = a.levels.back();
  const auto& h = query.h;
  std::vector<int> sel;
  if (a.fast_top || a.screen) {
    for (int j = 0; j < a.M; ++j) if (h[j] >= ix.u) sel.push_back(j);
    std::stable_sort(sel.begin(), sel.end(), [&](int x, int y) { return h[x] > h[y]; });
  } else sel = BitOrder(h, pol, theta);
  // Eligible directions form a prefix of the top order. Clip each request to that prefix.
  int elig = a.M;
  std::vector<int> levs = a.levels;
  if (ix.u > 0) {
    elig = 0;
    while (elig < static_cast<int>(sel.size()) && h[sel[elig]] >= ix.u) ++elig;
    // With no eligible direction every level uses t = 0. Only geometry can exclude a point.
    for (auto& t : levs) t = std::min(t, elig);
  }
  std::vector<double> hs(tmax);  // |z| in the chosen order
  for (int j = 0; j < std::min(tmax, elig); ++j) hs[j] = h[sel[j]];
  return {elig, std::move(sel), std::move(levs), std::move(hs)};
}

void ResetCounts(Work& wk, const Order& order) {
  wk.lev = &order.levs;
  std::fill(wk.sl.begin(), wk.sl.end(), 0ull);
  std::fill(wk.hit.begin(), wk.hit.end(), static_cast<uint16_t>(0));
  std::fill(wk.mean.begin(), wk.mean.end(), 0.0);
  std::fill(wk.rowdone.begin(), wk.rowdone.end(), 0);
  std::fill(wk.meanlev.begin(), wk.meanlev.end(), 0);
  wk.hs = order.hs.data();
  wk.nrow = wk.nredo = 0;
}

void AddCounts(const Index& ix, Work& wk, const Projection& query, const Order& order, int prev, int t) {
  // add the new planes to the bit-sliced counters
  if (ix.u > 0) {
    AddLists(ix, wk, order.sel, query.side, prev, t);
  } else {
    int nbits = 1;
    while ((1 << nbits) <= t) ++nbits;
    AddPlanes(ix, wk, order.sel, query.qmask, prev, t, nbits);  // also turns the counters into per-point counts
  }
}

void StartEstimates(const Index& ix, Work& wk, double qt, int t, int tmax) {
  const int n = ix.n;
  const int stride = t + 1;
  wk.ktab.assign(static_cast<size_t>(ix.nb) * stride, std::numeric_limits<float>::infinity());
  wk.rho.assign(stride, 0.0);
  wk.rhoC = -1;
  wk.kmono = true;
  const int k0 = std::min(n, kK0);
  ExtendK(ix, wk, n <= k0 ? t : std::max(64, t / 4), qt, t, tmax);
}

std::vector<int> WarmOrder(const Index& ix, Work& wk, double qt, int t, int tmax) {
  const int k0 = std::min(ix.n, kK0), stride = t + 1;
  std::vector<int> warm;
  for (;;) {
    if (!wk.kmono) ExtendK(ix, wk, t, qt, t, tmax);
    warm = WarmList(ix, wk, t, k0);
    if (wk.rhoC >= t || warm.empty()) break;
    const int lp = warm.back();
    const float T = wk.ktab[static_cast<size_t>(ix.band[lp]) * stride + wk.cnt[lp]] +
                    (ix.pr > 0 ? static_cast<float>(wk.pp2[lp]) : 0.f);
    const int C = wk.rhoC;
    ExtendK(ix, wk, C + 1, qt, t, tmax);
    bool ok = wk.kmono;
    for (int b = 0; ok && b < ix.nb; ++b) ok = wk.ktab[static_cast<size_t>(b) * stride + C + 1] > T;
    if (ok) break;
    ++wk.nredo;
    ExtendK(ix, wk, 2 * C + 2, qt, t, tmax);
  }
  return warm;
}

void FinishLevel(const Index& ix, Work& wk, Walk& w, double qt, double c2, int t, int tmax, double al,
                 bool dead, bool rnd, Clock::time_point& tw2, Clock::time_point& tw3) {
  const int n = ix.n;
  BandThresholds(ix, wk, w.Bound2() / c2, qt, t, tmax, al, dead, rnd);
  const int tmx = MaxThr(wk);  // survivors need estimates up to the largest threshold
  if (tmx > wk.rhoC) ExtendK(ix, wk, tmx, qt, t, tmax);
  // survivors on unread pages, with their estimates, page by page
  wk.sk.clear();
  wk.surv.clear();
  wk.scnt.clear();
  const bool one = ix.nb == 1 && wk.kmono && ix.pr == 0;  // estimates depend on the count only, and rise with it
  if (one) {  // one threshold: compare 16 counts at a time, look closer only at the passes
    const int th = wk.thr[0];
    auto check = [&](int x) {
      const int pg = x / ix.vpp, cnt = wk.cnt[x];
      if (ix.nzero > 0 && ix.zflag[x]) return;  // points at the origin: after the sort
      if (x != w.skip && wk.read[pg] != w.tag && Keep(wk, cnt, 0, pg)) { wk.surv.push_back(x); wk.scnt.push_back(static_cast<uint16_t>(cnt)); }
    };
    if (th >= 0) {
      int p = 0;
      for (; p + 16 <= n; p += 16) {
        unsigned m = Below16(&wk.cnt[p], th + 1);
        while (m) {
          const int i = __builtin_ctz(m) / 2;
          m &= ~(3u << (2 * i));
          check(p + i);
        }
      }
      for (; p < n; ++p) if (wk.cnt[p] <= th) check(p);
    }
  } else {  // many bands: prefilter 16 counts at a time on the largest threshold
    const float* K = wk.ktab.data();
    const int stride = t + 1;
    auto check = [&](int x) {
      const int cnt = wk.cnt[x], b = ix.band[x];
      if (cnt > BandThr(wk, b) + (ix.pr > 0 ? 1 : 0) || x == w.skip) return;
      if (ix.nzero > 0 && ix.zflag[x]) return;  // points at the origin: after the sort
      const int pg = x / ix.vpp;
      if (wk.read[pg] != w.tag && KeepPt(ix, wk, x, cnt, pg))
        wk.sk.push_back({K[b * stride + cnt] + (ix.pr > 0 ? static_cast<float>(wk.pp2[x]) : 0.f), x});
    };
    if (tmx >= 0) {
      int p = 0;
      for (; p + 16 <= n; p += 16) {
        unsigned m = Below16(&wk.cnt[p], tmx + 1);
        while (m) {
          const int i = __builtin_ctz(m) / 2;
          m &= ~(3u << (2 * i));
          check(p + i);
        }
      }
      for (; p < n; ++p) check(p);
    }
  }
  tw2 = Clock::now();
  if (one) {
    // order by (estimate, position): a stable counting sort by count (the survivors came in position
    // order), then a sort by position inside any run of counts whose estimates are equal
    const float* K = wk.ktab.data();
    const int th = std::max(wk.thr[0], 0);
    wk.hist.assign(th + 2, 0);
    for (uint16_t c : wk.scnt) ++wk.hist[c + 1];
    for (int c = 0; c <= th; ++c) wk.hist[c + 1] += wk.hist[c];
    wk.surv2.resize(wk.surv.size());
    std::vector<int> start(wk.hist.begin(), wk.hist.end());
    for (size_t i = 0; i < wk.surv.size(); ++i) wk.surv2[wk.hist[wk.scnt[i]]++] = wk.surv[i];
    for (int c0 = 0; c0 <= th;) {
      int c1 = c0;
      while (c1 < th && K[c1 + 1] == K[c0]) ++c1;
      if (c1 > c0) std::sort(wk.surv2.begin() + start[c0], wk.surv2.begin() + start[c1 + 1]);
      c0 = c1 + 1;
    }
    std::swap(wk.surv, wk.surv2);
  } else {
    std::sort(wk.sk.begin(), wk.sk.end());
    wk.surv.resize(wk.sk.size());
    for (size_t i = 0; i < wk.sk.size(); ++i) wk.surv[i] = wk.sk[i].second;
  }
  // round 24: points at the origin of the test, by their exact distance, visited last
  for (int x : ix.zpos)
    if (x != w.skip && wk.read[x / ix.vpp] != w.tag && ZeroKeep(ix, wk, x)) wk.surv.push_back(x);
  tw3 = Clock::now();
  Visit(ix, wk, w, wk.surv, wk.qf.data(), qt, c2, t, tmax, al, dead, rnd);
}

struct Config {
  std::string policy;
  int ci, t;
  double alpha;
  int rnd;
};

struct Obligation {
  int li;
  double cutoff2;
  std::vector<uint16_t> counts;
  std::vector<int> memo;
  std::vector<double> memog;
};

struct LadderRow {
  int stop = 0, used = 0, elig = 0;
  long planes = 0, raw = 0, backfill = 0;
  double cutoff2[2] = {}, warm2[3] = {};
  double ms = 0, prepare = 0, count = 0, warm = 0, scan = 0, sort = 0, visit = 0, fill = 0, finish = 0;
  std::vector<std::pair<float, uint32_t>> answer;
  int refined = 0, exact = 0;
  double before_bank = 0, threshold = 0;
  std::vector<int> directions;
  std::vector<uint64_t> magnitudes, masks;
  std::vector<uint8_t> pages;
  int s2 = -1, s4 = -1;
};

bool SameSearch(const LadderRow& x, const LadderRow& y) {
  if (x.elig != y.elig || x.used != y.used || x.stop != y.stop ||
      x.planes != y.planes || x.raw != y.raw || x.backfill != y.backfill ||
      x.directions != y.directions || x.magnitudes != y.magnitudes || x.masks != y.masks ||
      x.pages != y.pages || x.answer.size() != y.answer.size() ||
      std::memcmp(x.cutoff2, y.cutoff2, sizeof(x.cutoff2)) ||
      std::memcmp(x.warm2, y.warm2, sizeof(x.warm2))) return false;
  for (size_t i = 0; i < x.answer.size(); ++i)
    if (x.answer[i].second != y.answer[i].second ||
        std::memcmp(&x.answer[i].first, &y.answer[i].first, sizeof(float))) return false;
  return true;
}

int LevelIndex(const Args& a, int level) {
  return static_cast<int>(std::lower_bound(a.levels.begin(), a.levels.end(), level) - a.levels.begin());
}

void ResetTest(Work& wk, int li) {
  wk.li = li;
  wk.last_r2 = -1;
  std::fill(wk.memo.begin(), wk.memo.end(), -2);
}

// A later read can only tighten the bound. Every page passed over here therefore
// also fails this earlier test at min(D_i, R_F), by nesting within the same level.
void Backfill(const Index& ix, Work& wk, Walk& w, Obligation& ob, double qt, int tmax,
              double alpha, bool dead, bool rnd) {
  wk.li = ob.li;
  wk.last_r2 = -1;
  wk.memo.swap(ob.memo);
  wk.memog.swap(ob.memog);
  const int t = (*wk.lev)[ob.li];
  auto refresh = [&] {
    BandThresholds(ix, wk, std::min(ob.cutoff2, w.R2()), qt, t, tmax, alpha, dead, rnd);
  };
  refresh();
  for (int p = 0; p < ix.npages; ++p) {
    if (wk.read[p]) continue;
    const int end = std::min(ix.n, (p + 1) * ix.vpp);
    for (int x = p * ix.vpp; x < end; ++x) {
      if (!KeepPt(ix, wk, x, ob.counts[x], p)) continue;
      VerifyPage(ix, wk, w, p, wk.qf.data());
      refresh();
      break;
    }
  }
}

// S2 uses a partial sort on (distance, original id) over the bitmap, independent of Offer.
bool CheckAnswer(const Index& ix, const Work& wk, int k, const LadderRow& row) {
  std::vector<std::pair<float, uint32_t>> all;
  long pages = 0;
  for (int p = 0; p < ix.npages; ++p) {
    if (!wk.read[p]) continue;
    ++pages;
    for (int x = p * ix.vpp; x < std::min(ix.n, (p + 1) * ix.vpp); ++x) {
      const float d2 = Dist2(wk.qf.data(), &ix.X[static_cast<size_t>(x) * ix.d], ix.d);
      all.emplace_back(d2, ix.perm[x]);
    }
  }
  if (pages != row.raw || static_cast<int>(all.size()) < k) return false;
  std::partial_sort(all.begin(), all.begin() + k, all.end());
  all.resize(k);
  return all == row.answer;
}

// Independent scalar recurrence for the small fixtures. Sum the upper tail directly
// and check both the quantile and the rejection mass including the randomized tie.
bool CheckThresholds(Work& wk, int t, int tmax, double alpha) {
  if (t == 0) return true;
  const long double level = alpha * (1.0L - 1e-9L);
  std::vector<long double> mass(t + 1);
  for (int g = 0; g < kGrid; ++g) {
    const long double th = GridTheta(g);
    std::fill(mass.begin(), mass.end(), 0);
    mass[0] = 1;
    for (int j = 0; j < t; ++j) {
      const long double p = 0.5L * std::erfc((th * wk.hs[j] - wk.u) / std::sqrt(2 * (1 - th * th)));
      for (int m = j + 1; m > 0; --m) mass[m] = mass[m] * (1 - p) + mass[m - 1] * p;
      mass[0] *= 1 - p;
    }
    double gamma;
    const int c = ThresholdAt(wk, g, t, tmax, alpha, &gamma);
    const long double tail = std::accumulate(mass.begin() + c + 1, mass.end(), 0.0L);
    if (tail > level + 1e-12L || tail + mass[c] < level - 1e-12L ||
        std::abs(tail + gamma * mass[c] - level) > 1e-12L + level * 1e-9L) {
      std::fprintf(stderr, "threshold mismatch t %d grid %d count %d alpha %g\n", t, g, c, alpha);
      return false;
    }
  }
  return true;
}

// Draw two columns of the map for unit residuals at cosine 0.6. Conditional on those
// columns, just two independent normal coordinates per bank row suffice. Use a
// nonzero head distance to exercise the order of subtraction and expansion.
void CheckJL(int m, double alpha) {
  constexpr int trials = 20000, bank = 256, limit = 12;
  Args a;
  a.M = bank;
  a.fast_top = 1;
  a.levels = {limit};
  Index ix;
  ix.jl = m;
  ix.pr = 1;
  ix.u = 2;
  ix.band = {0};
  ix.blo = ix.bhi = {1};
  const double scale = JLScale2(m, alpha);
  ix.scales = {{alpha, scale}};
  Work wk = QueryWork(ix, a);
  wk.pp2 = {0.25};
  std::mt19937_64 rng(0x283105 + m);
  std::normal_distribution<double> normal;
  int expanded = 0, rejected = 0, boundary = 0, observed = 0;
  Projection q;
  q.h.resize(bank);
  for (int trial = 0; trial < trials; ++trial) {
    double xx = 0, qq = 0, xq = 0;
    for (int i = 0; i < m; ++i) {
      const double b = normal(rng), x = 0.6 * b + 0.8 * normal(rng);
      xx += x * x;
      qq += b * b;
      xq += x * b;
    }
    expanded += xx + qq - 2 * xq > m * 0.8 * scale;
    ix.blo[0] = ix.bhi[0] = std::sqrt(xx / m);
    const double rho = std::clamp(xq / std::sqrt(xx * qq), -1.0, 1.0);
    for (auto& value : q.h) value = std::abs(normal(rng));
    const auto order = Select(ix, a, q, "top", 0);
    const int t = order.levs[0];
    ResetCounts(wk, order);
    ResetTest(wk, 0);
    wk.useed = rng();
    BandThresholds(ix, wk, 1.05, std::sqrt(qq / m), t, limit, alpha, true, true);
    auto draw = [&](double cosine) {
      int count = 0;
      const double sd = std::sqrt(1 - cosine * cosine);
      for (int j = 0; j < t; ++j) count += cosine * order.hs[j] + sd * normal(rng) < ix.u;
      return count;
    };
    rejected += !KeepPt(ix, wk, 0, draw(rho), 0);
    if (t) {
      // At a fixed grid cosine the randomized test should spend its count budget.
      const int grid = 400, count = draw(GridTheta(grid));
      const int c = ThrAtGrid(wk, grid);
      boundary += count > c || (count == c && PageV(wk.useed, 0) < uint64_t(wk.memog[grid] * 0x1p53));
      ++observed;
    }
  }
  std::fprintf(stderr, "check jl m %d alpha %g scale2 %.17g trials %d expanded %d rejected %d observed %d boundary %d\n",
               m, alpha, scale, trials, expanded, rejected, observed, boundary);
  auto allowance = [](double p, int n) { return 6 * std::sqrt(n * p * (1 - p)) + 1; };
  const double delta = alpha / 4, beta = ix.CountAlpha(alpha);
  if (std::abs(expanded - trials * delta) > allowance(delta, trials) ||
      std::abs(boundary - observed * beta) > allowance(beta, observed) ||
      rejected > trials * alpha + allowance(alpha, trials)) std::exit(1);
}

// S4 rebuilds the counts directly from the index. Check every unread point, including
// the selected level at R_F, without any of the scan or PCA count prefilters.
bool CheckCoverage(const Index& ix, const Args& a, Work& wk, const Projection& q, const Order& order,
                   double alpha, bool rnd, const LadderRow& row, const std::vector<Obligation>& earlier) {
  const double final2 = row.answer.back().first;
  const int levels[] = {a.route_s, a.route_s2, a.levels.back()};
  std::vector<uint16_t> counts(ix.n);
  int prev = 0;
  for (int i = 0; i < 3; ++i) {
    const int li = LevelIndex(a, levels[i]), t = order.levs[li];
    const bool chosen = levels[i] == row.stop;
    if (i == 2 && !chosen) return false;
    if (!chosen && (i >= static_cast<int>(earlier.size()) || earlier[i].li != li)) return false;
    for (int s = prev; s < t; ++s) {
      const int j = order.sel[s];
      if (ix.u > 0) {
        DecodeList(ix, ListOf(order.sel, q.side, s), [&](int x) { ++counts[x]; });
      } else {
        const auto* plane = ix.planes.data() + static_cast<size_t>(j) * ix.nw;
        for (int x = 0; x < ix.n; ++x) counts[x] += ((plane[x / 64] ^ q.qmask[j]) >> (x % 64)) & 1;
      }
    }
    prev = t;
    const auto& used = chosen ? wk.cnt : earlier[i].counts;
    ResetTest(wk, li);
    if (a.check == 2 && !CheckThresholds(wk, t, a.levels.back(), ix.CountAlpha(alpha))) return false;
    const double r2 = chosen ? final2 : std::min(row.cutoff2[i], final2);
    BandThresholds(ix, wk, r2, q.qt, t, a.levels.back(), alpha, a.dead, rnd);
    for (int x = 0; x < ix.n; ++x) {
      const int p = x / ix.vpp, cnt = ix.u > 0 ? t - counts[x] : counts[x];
      if (cnt != used[x]) return false;
      if (wk.read[p]) continue;
      bool pass;
      if (ix.zflag[x]) pass = ZeroKeep(ix, wk, x);
      else if (!ix.pr) pass = Keep(wk, cnt, ix.band[x], p);
      else {
        double gamma;
        const int threshold = PointThr(ix, wk, x, &gamma);
        pass = cnt < threshold || (cnt == threshold && PageV(wk.useed, p) >= static_cast<uint64_t>(gamma * 0x1p53));
      }
      if (pass) {
        std::fprintf(stderr, "uncovered page %d point %d level %d radius squared %.17g\n", p, x, levels[i], r2);
        return false;
      }
    }
    if (chosen) return i == static_cast<int>(earlier.size());
  }
  return false;
}

LadderRow SearchLadder(const Index& ix, const Args& a, Work& wk, const float* qraw, int qi, double aref,
                       const std::string& policy, double theta, double alpha, bool rnd, int fixed = 0) {
  const auto start = Clock::now();
  LadderRow row;
  wk.ms_thr = 0;
  const auto q = ProjectQuery(ix, a, wk, qraw, qi);
  const auto order = Select(ix, a, q, policy, theta);
  ResetCounts(wk, order);
  std::fill(wk.read.begin(), wk.read.end(), 0);
  Walk w;
  w.k = a.k;
  w.perm = ix.perm.data();
  w.heap.reserve(w.k);
  row.elig = order.elig;
  const int tmax = a.levels.back(), levels[] = {fixed ? fixed : a.route_s, a.route_s2, tmax};
  for (int i = 0; i < 2; ++i)
    row.cutoff2[i] = std::max(0.0, aref * aref + q.qn * q.qn - 2.0 * aref * q.qn * a.ladder[i]);
  std::vector<Obligation> earlier;
  earlier.reserve(2);
  auto phase = start;
  auto elapsed = [&] {
    const auto now = Clock::now();
    const double ms = 1e3 * Sec(phase, now);
    phase = now;
    return ms;
  };
  row.prepare = elapsed();
  int prev = 0;
  for (int i = 0; i < 3; ++i) {
    const int li = LevelIndex(a, levels[i]), t = order.levs[li];
    ResetTest(wk, li);
    if (i == 0 || t > prev) AddCounts(ix, wk, q, order, prev, t);
    row.count += elapsed();
    w.tag = i + 1;
    w.batch.clear();
    w.bound = kInf;
    w.save_warm = !fixed && i < 2;
    StartEstimates(ix, wk, q.qt, t, tmax);
    const auto warm = WarmOrder(ix, wk, q.qt, t, tmax);
    Visit(ix, wk, w, warm, wk.qf.data(), q.qt, 1, t, tmax, alpha, a.dead, rnd);
    w.save_warm = false;
    row.warm2[i] = w.Bound2();
    if (!fixed && i < 2 && row.warm2[i] > row.cutoff2[i]) {
      earlier.push_back({li, row.cutoff2[i], {wk.cnt.begin(), wk.cnt.begin() + ix.n}, wk.memo, wk.memog});
      prev = t;
      row.warm += elapsed();
      continue;
    }
    row.stop = levels[i];
    row.used = t;
    row.warm += elapsed();
    Clock::time_point sorting, visiting;
    FinishLevel(ix, wk, w, q.qt, 1, t, tmax, alpha, a.dead, rnd, sorting, visiting);
    row.scan = 1e3 * Sec(phase, sorting);
    row.sort = 1e3 * Sec(sorting, visiting);
    phase = visiting;
    row.visit = elapsed();
    break;
  }
  const long before = w.pages;
  w.tag = 1;  // only the union radius matters from here on
  for (auto& ob : earlier) Backfill(ix, wk, w, ob, q.qt, tmax, alpha, a.dead, rnd);
  row.backfill = w.pages - before;
  row.fill = elapsed();
  row.raw = w.pages;
  // The last prefix contains every earlier list or plane. Count its page union once.
  row.planes = ix.u > 0 ? ListPages(ix, order.sel, q.side, row.used, a.page)
                        : PlanePages(ix, order.sel, row.used, a.page);
  row.answer.reserve(w.k);
  for (auto [d2, pos] : w.heap) row.answer.emplace_back(d2, ix.perm[pos]);
  std::sort(row.answer.begin(), row.answer.end());
  row.finish = elapsed();
  row.ms = 1e3 * Sec(start, phase);
  row.refined = q.refined;
  row.exact = q.exact;
  if (a.screen_check) {
    // Keep the entire ordered prefix and page bitmap, outside the clock.
    row.before_bank = 1e3 * Sec(start, q.bank_start);
    row.threshold = wk.ms_thr;
    row.pages = wk.read;
    const int size = ix.u > 0 ? order.elig : tmax;
    row.magnitudes.resize(size);
    for (int i = 0; i < size; ++i) {
      const int j = order.sel[i];
      row.directions.push_back(j);
      row.masks.push_back(ix.u > 0 ? q.side[j] : q.qmask[j]);
      std::memcpy(&row.magnitudes[i], &q.h[j], sizeof(double));
    }
  }
  if (a.check) {
    row.s2 = CheckAnswer(ix, wk, a.k, row);
    row.s4 = row.s2 && CheckCoverage(ix, a, wk, q, order, alpha, rnd, row, earlier);
    if (!row.s2 || !row.s4)
      std::fprintf(stderr, "check ladder q %d alpha %g S2 %d S4 %d\n", qi, alpha, row.s2, row.s4);
  }
  return row;
}

void WriteLadder(FILE* out, const Index& ix, const Args& a, const LadderRow& r, const Config& cfg, int qi,
                 const float* qraw, const uint32_t* gt, const Row* const fixed[3], bool single_level = false) {
  std::vector<float> q(ix.d);
  for (int j = 0; j < ix.d; ++j) q[j] = static_cast<float>(static_cast<double>(qraw[j]) - ix.mu[j]);
  std::vector<uint32_t> ids(a.k);
  float rk2 = 0;
  for (int i = 0; i < a.k; ++i) {
    ids[i] = gt[2 * i + 1];
    const auto pos = ix.pos_of[ids[i]];
    rk2 = std::max(rk2, Dist2(q.data(), &ix.X[static_cast<size_t>(pos) * ix.d], ix.d));
  }
  std::sort(ids.begin(), ids.end());
  int hits = 0, ties = 0;
  for (auto [d2, id] : r.answer) {
    hits += std::binary_search(ids.begin(), ids.end(), id);
    ties += d2 <= rk2;
  }
  const long index = r.planes + ix.code_pages;
  std::fprintf(out, "{\"q\":%d,\"policy\":\"%s\",\"alpha\":%g,\"rand\":%d,\"stop\":%d,\"t_used\":%d,\"elig\":%d,"
               "\"io\":%ld,\"index_pages\":%ld,\"plane_pages\":%ld,\"code_pages\":%d,\"pca_pages\":%d,"
               "\"raw_pages\":%ld,\"backfill\":%ld,\"recall\":%.12g,\"recall_t\":%.12g,\"s2\":%d,\"s4\":%d,",
               qi, cfg.policy.c_str(), cfg.alpha, cfg.rnd, r.stop, r.used, r.elig, index + ix.pca_pages + r.raw,
               index, r.planes, ix.code_pages, ix.pca_pages, r.raw, r.backfill, double(hits) / a.k, double(ties) / a.k,
               r.s2, r.s4);
  if (a.screen || a.screen_check)
    std::fprintf(out, "\"refined\":%d,\"exact_rows\":%d,", r.refined, r.exact);
  if (a.screen_check)
    std::fprintf(out, "\"before_bank_ms\":%.6f,\"threshold_ms\":%.6f,", r.before_bank, r.threshold);
  if (a.ladder_ref) {
    // Same two sentinels as summarize_r25.ladder, with one cell in each grid.
    const int x = fixed[1]->xtra.at(0), y = fixed[2]->xtra2.at(0);
    const int selected = x < 0 ? 0 : y < 0 ? 1 : 2;
    const int levels[] = {a.route_s, a.route_s2, a.levels.back()};
    const auto& ref = *fixed[selected];
    const int extra = selected == 0 ? 0 : selected == 1 ? x : y;
    std::fprintf(out, "\"selected_stop\":%d,\"selected_io\":%.0f,\"estimated_io\":%.0f,\"selected_recall\":%.12g,"
                 "\"selected_recall_t\":%.12g,", levels[selected], ref.io, ref.io + extra, ref.recall, ref.recall_t);
  }
  std::fprintf(out, "\"ms\":%.6f,\"phases\":{\"prepare\":%.6f,\"count\":%.6f,\"warm\":%.6f,\"scan\":%.6f,"
               "\"sort\":%.6f,\"visit\":%.6f,\"backfill\":%.6f,\"finish\":%.6f},"
               "\"cutoff2\":[%.17g,%.17g],\"radius2\":%.17g,\"warm2\":[",
               r.ms, r.prepare, r.count, r.warm, r.scan, r.sort, r.visit, r.fill, r.finish,
               r.cutoff2[0], r.cutoff2[1], r.answer.back().first);
  const int last = single_level || r.stop == a.route_s ? 0 : r.stop == a.route_s2 ? 1 : 2;
  for (int i = 0; i <= last; ++i) {
    if (i) std::fputc(',', out);
    if (std::isfinite(r.warm2[i])) std::fprintf(out, "%.17g", r.warm2[i]);
    else std::fprintf(out, "null");
  }
  std::fprintf(out, "],\"ids\":[");
  for (size_t i = 0; i < r.answer.size(); ++i) std::fprintf(out, "%s%u", i ? "," : "", r.answer[i].second);
  std::fprintf(out, "]}\n");
}

// Build the largest bank once. A shorter prefix has identical Gaussian rows,
// encoded lists and byte offsets to a separate build. Every timed search starts
// again from the query, including projection, selection and a fresh walk.
int TimePlan(const Index& ix, const Args& a, const std::vector<float>& queries, int nq, int kgt, double aref) {
  struct Run {
    int m, threads, proj, fast, level, screen;
    double alpha;
    std::vector<LadderRow> rows;
  };
  if (a.ladder.empty() || a.ladder_ref || a.check || a.rands != std::vector<int>{1}) {
    std::fprintf(stderr, "timing needs a ladder with --rand 1 and no --check or reference walks\n");
    return 2;
  }
  std::ifstream plan(a.timing_plan);
  std::vector<Run> runs;
  std::string line;
  while (std::getline(plan, line)) {
    Run run{};
    std::istringstream in(line);
    if (!(in >> run.m >> run.threads >> run.proj >> run.fast >> run.level >> run.alpha) ||
        !(in >> std::ws).eof() || run.m < a.levels.back() || run.m > ix.M ||
        run.threads <= 0 || run.proj <= 0 || (run.proj > 1 && run.threads > 1) ||
        (run.fast != 0 && run.fast != 1) || (run.fast && ix.u <= 0) ||
        run.level < 0 || run.level > run.m || run.level >= (1 << kNbit) ||
        std::find(a.alphas.begin(), a.alphas.end(), run.alpha) == a.alphas.end()) {
      std::fprintf(stderr, "bad timing plan row %s\n", line.c_str());
      return 2;
    }
    run.screen = a.screen;
    if (a.screen_check) {
      // Separate full sweeps so neither path gets the other path's hot query.
      if ((a.seed + runs.size() / 2) % 2) run.screen = 0;
      runs.push_back(run);
      run.screen = a.screen - run.screen;
    }
    runs.push_back(std::move(run));
  }
  if (runs.empty()) { std::fprintf(stderr, "empty or missing timing plan\n"); return 2; }
  omp_set_dynamic(0);
  for (auto& run : runs) {
    Args mode = a;
    mode.M = run.m;
    mode.screen = run.screen;
    mode.fast_top = run.fast;
    mode.proj_threads = run.proj;
    if (run.level) mode.levels = {run.level};
    run.rows.resize(nq);
#pragma omp parallel num_threads(run.threads)
    {
      if (omp_get_num_threads() != run.threads) std::abort();
      Work wk = QueryWork(ix, mode);
#pragma omp for schedule(dynamic)
      for (int qi = 0; qi < nq; ++qi)
        run.rows[qi] = SearchLadder(ix, mode, wk, &queries[static_cast<size_t>(qi) * ix.d], qi, aref,
                                    "top", 0, run.alpha, true, run.level);
    }
  }
  if (a.screen_check) {
    for (size_t i = 0; i < runs.size(); i += 2)
      for (int qi = 0; qi < nq; ++qi)
        if (!SameSearch(runs[i].rows[qi], runs[i + 1].rows[qi])) {
          std::fprintf(stderr, "screen mismatch at M %d plan line %zu query %d\n", runs[i].m, i / 2 + 1, qi);
          return 1;
        }
    std::fprintf(stderr, "screen pairs checked %zu\n", runs.size() / 2 * nq);
  }
  const auto gt = ReadBin<uint32_t>(a.dir + "/ground_truth.bin", queries.size() / ix.d * kgt * 2);
  FILE* out = a.out == "-" ? stdout : std::fopen(a.out.c_str(), "w");
  if (!out) return 1;
  std::fprintf(out, "{\"data\":\"%s\",\"n\":%d,\"d\":%d,\"queries\":%d,\"k\":%d,\"page\":%d,\"seed\":%llu,"
               "\"jl\":%d,\"pca\":%d,\"ladder\":[%g,%g],\"lists_u\":%g,\"certified\":%d}\n",
               a.dir.c_str(), ix.n, ix.d, nq, a.k, a.page, static_cast<unsigned long long>(a.seed), ix.jl,
               ix.pr, a.ladder[0], a.ladder[1], ix.u, ix.certified ? 1 : 0);
  for (const auto& run : runs) {
    std::fprintf(out, "{\"M\":%d,\"threads\":%d,\"proj\":%d,\"fast\":%d,\"fixed\":%d,\"alpha\":%g",
                 run.m, run.threads, run.proj, run.fast, run.level, run.alpha);
    if (a.screen) std::fprintf(out, ",\"screen\":%d,\"checked\":%d", run.screen, a.screen_check);
    std::fprintf(out, "}\n");
    Config cfg{"top", 0, run.level, run.alpha, 1};
    for (int qi = 0; qi < nq; ++qi)
      WriteLadder(out, ix, a, run.rows[qi], cfg, qi, &queries[static_cast<size_t>(qi) * ix.d],
                  &gt[static_cast<size_t>(qi) * kgt * 2], nullptr, run.level != 0);
  }
  return std::fclose(out) == 0 ? 0 : 1;
}

#include "consult/r31/order.h"
#include "order33.h"
}  // namespace

#ifndef STLSH_NO_MAIN
int main(int argc, char** argv) {
  const Args a = ParseArgs(argc, argv);
  if ((a.shift < 0 || a.shift > 4) || (a.shift && (a.order_version != 33 || a.order.empty())) ||
      (a.shift_rank != -1 && a.shift_rank != 0 && a.shift_rank != 1 && a.shift_rank != 2 && a.shift_rank != 4 &&
       a.shift_rank != 8)) {
    std::fprintf(stderr, "--shift takes 0 to 4, and a positive value needs --order-plan and --order-version 33; "
                 "--shift-rank takes -1, 0, 1, 2, 4 or 8\n");
    return 1;
  }
#ifdef SIGN_SEARCH_EIGEN
  Eigen::setNbThreads(1);
#endif
  const auto t_start = Clock::now();
  std::ifstream mf(a.dir + "/metadata.json");
  const std::string meta((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
  const int n = static_cast<int>(JsonInt(meta, "num_points_in_base"));
  const int d = static_cast<int>(JsonInt(meta, "num_dimensions"));
  const int nq_all = static_cast<int>(JsonInt(meta, "num_queries"));
  const int kgt = static_cast<int>(JsonInt(meta, "k"));
  const int nq = a.queries > 0 ? std::min(a.queries, nq_all) : nq_all;
  if (a.k > kgt || a.k > n) { std::fprintf(stderr, "k exceeds ground truth k or base size\n"); return 2; }
  auto base = ReadBin<float>(a.dir + "/base.bin", static_cast<size_t>(n) * d);
  const auto queries = ReadBin<float>(a.dir + "/queries.bin", static_cast<size_t>(nq_all) * d);
  double build_s = 0;
  const int original_threads = omp_get_max_threads();
  if (a.build_threads) omp_set_num_threads(a.build_threads);
  if (!a.order.empty()) {
    if (a.order_version == 33) return order33::Run(a, base, queries, n, d, nq);
    if (a.order_version != 31) { std::fprintf(stderr, "unknown --order-version\n"); return 1; }
    return order31::Run(a, base, queries, n, d, nq);
  }
  const Index ix = Build(a, base, n, d, &build_s);
  if (a.build_threads) omp_set_num_threads(original_threads);
  if (a.check == 2 && ix.jl) for (double alpha : a.alphas) CheckJL(ix.jl, alpha);
  if (a.check && ix.u > 0) CheckLists(ix, 1000, a.seed);
  if (a.pca_check && ix.pr > 0) CheckPca(ix, 4000);
  const auto t_th = Clock::now();
  bool need_sample = false;
  for (auto& p : a.policies) need_sample = need_sample || (a.theta0 == "auto" && (p == "fisher" || p.rfind("fisherq:", 0) == 0));
  const std::vector<std::vector<double>> smp = need_sample ? ThetaSample(ix, a) : std::vector<std::vector<double>>();
  // theta per policy and c
  std::vector<std::vector<double>> pth(a.policies.size(), std::vector<double>(a.cs.size(), 0.0));
  for (size_t pi = 0; pi < a.policies.size(); ++pi)
    for (size_t ci = 0; ci < a.cs.size(); ++ci) pth[pi][ci] = PolicyTheta(a.policies[pi], smp, ci, a);
  const std::vector<double> theta0 = pth[0];
  const double theta_s = Sec(t_th, Clock::now());
  // design queries: data points (positions), drawn apart from the theta0 sample, used to pick settings in advance
  const int nd = std::min(a.design, n);
  std::vector<int> dpos(nd);
  std::vector<float> dq(static_cast<size_t>(nd) * d);
  {
    std::mt19937_64 rng(a.legacy_seeds ? a.seed + 11 : StreamSeed(a.seed, kStreamDesign));
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    for (int i = 0; i < nd; ++i) std::swap(idx[i], idx[i + rng() % (n - i)]);
    for (int i = 0; i < nd; ++i) {
      dpos[i] = idx[i];
      for (int j = 0; j < d; ++j) dq[static_cast<size_t>(i) * d + j] = ix.X[static_cast<size_t>(idx[i]) * d + j] + static_cast<float>(ix.mu[j]);
    }
  }
  const int nall = nq + nd;
  std::fprintf(stderr, "built n=%d d=%d nb=%d center=%d in %.1fs, theta0 in %.1fs:", n, d, ix.nb, ix.center ? 1 : 0, build_s, theta_s);
  if (ix.pr > 0) std::fprintf(stderr, " pca r=%d share %.6f passes %d seconds %.6f pages %d,", ix.pr, ix.pca_share,
                              ix.pca_passes, ix.pca_secs, ix.pca_pages);
  if (ix.nzero > 0) std::fprintf(stderr, " zero points %d,", ix.nzero);
  long lentries = 0;
  for (auto c : ix.lcnt) lentries += c;
  if (ix.u > 0)
    std::fprintf(stderr, " lists u=%g rice=%d layout=%d chunk=%d entries/point %.2f payload %.2f B/point,", ix.u,
                 ix.rice, ix.layout, a.chunk, static_cast<double>(lentries) / n, static_cast<double>(ix.loff.back()) / n);
  for (size_t pi = 0; pi < a.policies.size(); ++pi) {
    std::fprintf(stderr, " %s", a.policies[pi].c_str());
    for (double v : pth[pi]) std::fprintf(stderr, " %.4f", v);
  }
  std::fprintf(stderr, "\n");

  // settings: for each policy and c, every level and alpha
  std::vector<Config> cfg;
  for (const auto& pol : a.policies)
    for (size_t ci = 0; ci < a.cs.size(); ++ci)
      for (int t : a.levels)
        for (double al : a.alphas)
          for (int rd : a.rands) cfg.push_back({pol, static_cast<int>(ci), t, al, rd});
  auto cfg_id = [&](const std::string& pol, int ci, int li, int ai, int ri) {
    const int pi = static_cast<int>(std::find(a.policies.begin(), a.policies.end(), pol) - a.policies.begin());
    return (((pi * static_cast<int>(a.cs.size()) + ci) * static_cast<int>(a.levels.size()) + li) * static_cast<int>(a.alphas.size()) + ai) *
               static_cast<int>(a.rands.size()) + ri;
  };
  const bool run_fixed = a.ladder.empty() || a.ladder_ref;
  std::vector<std::vector<Row>> res(run_fixed ? cfg.size() : 0, std::vector<Row>(run_fixed ? nall : 0));
  const int tmax = a.levels.back();
  // round 21h: the median distance of the data to the origin (exact, all points), the reference norm that turns a
  // cutoff cosine into a cutoff distance D, D^2 = aref^2 + b^2 - 2 aref b cos
  double aref = 0;
  if (a.route_s > 0) {
    std::vector<double> nr(ix.n);
    for (int x = 0; x < ix.n; ++x) {
      double s2 = 0;
      for (int j = 0; j < ix.d; ++j) s2 += static_cast<double>(ix.X[static_cast<size_t>(x) * ix.d + j]) * ix.X[static_cast<size_t>(x) * ix.d + j];
      nr[x] = std::sqrt(s2);
    }
    std::nth_element(nr.begin(), nr.begin() + ix.n / 2, nr.end());
    aref = nr[ix.n / 2];
  }
  const bool dead = a.dead != 0;
  if (!a.timing_plan.empty()) return TimePlan(ix, a, queries, nq, kgt, aref);
  int nthreads = 1;
  const int qthreads = a.qthreads > 0 ? a.qthreads : omp_get_max_threads();

  // Complete all timed searches before even opening the truth file. The optional
  // round 25 comparison below uses fresh work buffers and the same immutable index.
  struct LadderSetting {
    size_t policy;
    int first, middle, last;
  };
  std::vector<LadderSetting> settings;
  std::vector<std::vector<LadderRow>> ladder;
  if (!a.ladder.empty()) {
    for (size_t pi = 0; pi < a.policies.size(); ++pi)
      for (size_t ai = 0; ai < a.alphas.size(); ++ai)
        for (size_t ri = 0; ri < a.rands.size(); ++ri) {
          auto id = [&](int t) { return cfg_id(a.policies[pi], 0, LevelIndex(a, t), ai, ri); };
          settings.push_back({pi, id(a.route_s), id(a.route_s2), id(tmax)});
        }
    ladder.resize(settings.size(), std::vector<LadderRow>(nq));
#pragma omp parallel num_threads(qthreads)
    {
#pragma omp single
      nthreads = omp_get_num_threads();
      Work wk = QueryWork(ix, a);
#pragma omp for schedule(dynamic)
      for (int qi = 0; qi < nq; ++qi) {
        for (size_t i = 0; i < settings.size(); ++i) {
          const auto& c = cfg[settings[i].first];
          ladder[i][qi] = SearchLadder(ix, a, wk, &queries[static_cast<size_t>(qi) * d], qi, aref,
                                       c.policy, pth[settings[i].policy][0], c.alpha, c.rnd);
        }
      }
    }
  }
  const auto gt = ReadBin<uint32_t>(a.dir + "/ground_truth.bin", static_cast<size_t>(nq_all) * kgt * 2);
  if (run_fixed)
#pragma omp parallel num_threads(qthreads)
  {
#pragma omp single
    nthreads = omp_get_num_threads();
    Work wk = QueryWork(ix, a);
#pragma omp for schedule(dynamic)
    for (int qi = 0; qi < nall; ++qi) {
      const auto tq0 = Clock::now();
      const bool des = qi >= nq;
      const float* qraw = des ? &dq[static_cast<size_t>(qi - nq) * d] : &queries[static_cast<size_t>(qi) * d];
      const auto query = ProjectQuery(ix, a, wk, qraw, qi);
      const double qn = query.qn, qt = query.qt;
      const auto& side = query.side;
      const double ms_z = 1e3 * Sec(tq0, Clock::now());
      // true distances of the k nearest (for ratios) and their ids
      std::vector<float> rtrue(a.k);
      std::vector<uint32_t> tid(a.k);
      float rk2 = 0.f;  // round 22: largest squared distance of a true neighbour, as the search computes distances
      for (int i = 0; i < (des ? 0 : a.k); ++i) {
        tid[i] = gt[(static_cast<size_t>(qi) * kgt + i) * 2 + 1];
        const float d2 = Dist2(wk.qf.data(), &ix.X[static_cast<size_t>(ix.pos_of[tid[i]]) * d], d);
        rk2 = std::max(rk2, d2);
        rtrue[i] = std::sqrt(d2);
      }
      std::sort(rtrue.begin(), rtrue.end());
      std::vector<uint32_t> tids = tid;
      std::sort(tids.begin(), tids.end());

      for (size_t pi = 0; pi < a.policies.size(); ++pi) {
        const std::string& pol = a.policies[pi];
        // top and fisher:<x> serve every c; the sampled fisher orders depend on c through the cosine sample
        const bool shared = pol == "top" || pol.rfind("fisher:", 0) == 0;
        const int ngroups = shared ? 1 : static_cast<int>(a.cs.size());
        for (int gi = 0; gi < ngroups; ++gi) {
          const auto ts0 = Clock::now();
          const auto order = Select(ix, a, query, pol, pth[pi][gi]);
          const auto& sel = order.sel;
          const auto& hs = order.hs;
          const auto& levs = order.levs;
          const int elig = order.elig;
          const double ms_sel = 1e3 * Sec(ts0, Clock::now());
          ResetCounts(wk, order);
          double ms_ptab = 0, ms_planes = 0;
          int prev = 0;
          // round 21h: per (c, alpha, rand), the route of each cutoff and the pages its long route must still check
          const size_t nkey = a.cs.size() * a.alphas.size() * a.rands.size();
          std::vector<std::vector<std::vector<int>>> rstate(nkey);
          std::vector<std::vector<char>> rlong(nkey);
          std::vector<std::vector<std::vector<int>>> rstate2(nkey);  // round 21i: the middle rung
          std::vector<std::vector<char>> rlong2(nkey);
          for (size_t li = 0; li < a.levels.size(); ++li) {
            if (a.ladder_ref && a.levels[li] != a.route_s && a.levels[li] != a.route_s2 && a.levels[li] != tmax)
              continue;
            const int t = levs[li];
            wk.li = static_cast<int>(li);
            const auto tp1 = Clock::now();
            AddCounts(ix, wk, query, order, prev, t);
            ms_planes += 1e3 * Sec(tp1, Clock::now());
            // distance estimate per norm band and count, for the counts 0..C0 (flip rows on demand); +inf above,
            // extended when a step needs more counts
            const auto tc0 = Clock::now();
            StartEstimates(ix, wk, qt, t, tmax);
            const auto tc1 = Clock::now();
            const double ms_ptab_lvl = 1e3 * Sec(tc0, tc1);
            const double ms_trans = 0, ms_key = 0;
            const double pp = static_cast<double>(ix.u > 0 ? ListPages(ix, sel, side, t, a.page) : PlanePages(ix, sel, t, a.page));
            double dens = 0;
            if (ix.u > 0) {
              for (int s = 0; s < t; ++s) dens += ix.lcnt[ListOf(sel, side, s)];
              if (t > 0) dens /= static_cast<double>(t) * n;
            }
            // warm list: the kK0 best estimates, ties by storage position. Exact once every count above C has an
            // estimate above the list's largest (estimates rise with the count within a band); otherwise extend.
            const auto tw_0 = Clock::now();
            const auto warm = WarmOrder(ix, wk, qt, t, tmax);
            const double ms_warm = 1e3 * Sec(tw_0, Clock::now());
            ms_ptab += ms_ptab_lvl;
            const int cfirst = shared ? 0 : gi;
            const int clast = shared ? static_cast<int>(a.cs.size()) : gi + 1;
            for (int ci = cfirst; ci < clast; ++ci) {
              const double c2 = a.cs[ci] * a.cs[ci];
              for (size_t ai = 0; ai < a.alphas.size(); ++ai)
              for (size_t ri = 0; ri < a.rands.size(); ++ri) {
                const double al = a.alphas[ai];
                const bool rnd = a.rands[ri] != 0;
                const auto tw0 = Clock::now();
                std::fill(wk.read.begin(), wk.read.end(), 0);
                std::fill(wk.memo.begin(), wk.memo.end(), -2);
                wk.ms_thr = 0;
                wk.last_r2 = -1;
                wk.ndp = wk.nbt = 0;
                Walk w;
                w.k = a.k;
                w.perm = ix.perm.data();
                w.skip = des ? dpos[qi - nq] : -1;
                const bool rlev = a.route_s > 0 && a.levels[li] == a.route_s;  // the short level of the route
                const bool rlev2 = a.route_s2 > 0 && a.levels[li] == a.route_s2;  // round 21i: the middle level
                std::vector<int> wpages;
                Visit(ix, wk, w, warm, wk.qf.data(), qt, c2, t, tmax, al, dead, rnd, (rlev || rlev2) ? &wpages : nullptr);
                const double U2 = w.R2();
                const auto tw1 = Clock::now();
                Clock::time_point tw2, tw3;
                FinishLevel(ix, wk, w, qt, c2, t, tmax, al, dead, rnd, tw2, tw3);
                const auto tw4 = Clock::now();
                const double ms_walk = 1e3 * Sec(tw0, tw4);
                if (!a.dump.empty() && !des && qi < a.dumpn && li + 1 == a.levels.size() && ai == 0 && ri == 0 && ci == cfirst) {
                  // debug dump: the chosen directions, every band's test at the final radius, every point's count
                  BandThresholds(ix, wk, w.R2() / c2, qt, t, tmax, al, dead, rnd);
                  const std::string bn = a.dump + ".q" + std::to_string(qi);
                  FILE* f = std::fopen((bn + ".json").c_str(), "w");
                  std::fprintf(f, "{\"q\": %d, \"policy\": \"%s\", \"t\": %d, \"elig\": %d, \"alpha\": %.17g, \"rand\": %d, "
                               "\"qn\": %.17g, \"qt\": %.17g, \"r2eff\": %.17g, \"raw_pages\": %ld, \"list_pages\": %.0f, \"lists_u\": %g, \"sel\": [",
                               qi, pol.c_str(), t, elig, al, rnd ? 1 : 0, qn, qt, w.R2() / c2, w.pages, pp, ix.u);
                  for (int s = 0; s < t; ++s) std::fprintf(f, "%s%d", s ? ", " : "", sel[s]);
                  std::fprintf(f, "], \"side\": [");
                  for (int s = 0; s < t; ++s) std::fprintf(f, "%s%d", s ? ", " : "", side[sel[s]]);
                  std::fprintf(f, "], \"hs\": [");
                  for (int s = 0; s < t; ++s) std::fprintf(f, "%s%.17g", s ? ", " : "", hs[s]);
                  std::fprintf(f, "], \"bands\": [");
                  for (int b = 0; b < ix.nb; ++b) {
                    const int thr = BandThr(wk, b);
                    const double th = BandTh(wk, b);
                    std::fprintf(f, "%s[%d, %.17g, %d, %d, %.17g]", b ? ", " : "", b, th, th > 1.0 ? -9 : GridFloor(th), thr, wk.gam[b]);
                  }
                  std::fprintf(f, "]}\n");
                  std::fclose(f);
                  FILE* fc = std::fopen((bn + ".cnt").c_str(), "wb");
                  std::fwrite(wk.cnt.data(), sizeof(uint16_t), static_cast<size_t>(n), fc);
                  std::fclose(fc);
                }
                // answer quality
                const double RL2 = w.R2();
                std::vector<std::pair<float, int>> ans;
                ans.swap(w.heap);
                std::sort(ans.begin(), ans.end(), [&w](const std::pair<float, int>& u, const std::pair<float, int>& v) { return w.Before(u, v); });
                int hit = 0, hit_t = 0;
                double osum = 0, omax = 0;
                for (int i = 0; i < (des ? 0 : a.k); ++i) {
                  const uint32_t id = ix.perm[ans[i].second];
                  if (std::binary_search(tids.begin(), tids.end(), id)) ++hit;
                  if (ans[i].first <= rk2) ++hit_t;  // tie-aware: as close as the k-th true neighbour
                  const double rh = std::sqrt(static_cast<double>(ans[i].first)), rt = rtrue[i];
                  const double r = rt > 0 ? rh / rt : (rh > 0 ? 1e9 : 1.0);
                  osum += r;
                  omax = std::max(omax, r);
                }
                Row row;
                row.plane = pp;
                row.raw = static_cast<double>(w.pages);
                row.io = pp + ix.code_pages + ix.pca_pages + w.pages;
                row.recall = des ? 0.0 : static_cast<double>(hit) / a.k;
                row.recall_t = des ? 0.0 : static_cast<double>(hit_t) / a.k;
                row.orat = des ? 0.0 : osum / a.k;
                row.mrat = omax;
                row.ok_c = omax <= a.cs[ci] * (1 + 1e-6) ? 1.0 : 0.0;
                row.exact = hit == a.k ? 1.0 : 0.0;
                const double ph[kPhases] = {ms_z, ms_sel, ms_ptab, ms_planes, ms_trans, ms_key, ms_warm,
                                            1e3 * Sec(tw0, tw1), wk.ms_thr, 1e3 * Sec(tw1, tw2), 1e3 * Sec(tw2, tw3),
                                            1e3 * Sec(tw3, tw4)};
                std::copy(ph, ph + kPhases, row.ph);
                row.ndp = static_cast<double>(wk.ndp);
                row.nrow = static_cast<double>(wk.nrow);
                row.nredo = static_cast<double>(wk.nredo);
                row.tu = t;
                row.elig = elig;
                row.dens = dens;
                // round 21h: inputs of a rule for t, outside the timed phases
                row.b = qn;
                row.rk = des ? 0.0 : rtrue[a.k - 1];
                row.U = std::sqrt(U2);
                row.RL = std::sqrt(RL2);
                if (a.route_s > 0) {
                  const auto ndp0 = wk.ndp, nbt0 = wk.nbt;  // keep the profiling counters of the search itself
                  std::vector<int> pg;
                  if (std::isfinite(U2)) PassPages(ix, wk, U2 / c2, qt, t, tmax, al, dead, rnd, pg);
                  row.surv = std::isfinite(U2) ? static_cast<double>(pg.size()) : -1.0;
                  const int key = (ci * static_cast<int>(a.alphas.size()) + static_cast<int>(ai)) * static_cast<int>(a.rands.size()) + static_cast<int>(ri);
                  auto& st = rstate[key];
                  if (rlev) {  // the short level: per cutoff, the route and the pages the long route must still check
                    st.assign(a.route_cos.size(), std::vector<int>());
                    rlong[key].assign(a.route_cos.size(), 0);
                    for (size_t g = 0; g < a.route_cos.size(); ++g) {
                      const double D2 = std::max(0.0, aref * aref + qn * qn - 2.0 * aref * qn * a.route_cos[g]);
                      if (!(U2 > D2)) continue;  // U <= D: the search may stop here
                      rlong[key][g] = 1;
                      std::vector<int>& v2 = st[g];
                      v2 = wpages;
                      PassPages(ix, wk, D2 / c2, qt, t, tmax, al, dead, rnd, v2);  // radius D >= min(D, R_L): an upper bound
                      std::sort(v2.begin(), v2.end());
                      v2.erase(std::unique(v2.begin(), v2.end()), v2.end());
                    }
                  } else if (!st.empty()) {  // a longer level: extra pages = kept short-test pages it did not read
                    row.xtra.assign(a.route_cos.size(), -1);
                    for (size_t g = 0; g < a.route_cos.size(); ++g) {
                      if (!rlong[key][g]) continue;
                      int x = 0;
                      for (int p : st[g]) x += wk.read[p] ? 0 : 1;
                      row.xtra[g] = x;
                    }
                  }
                  // round 21i: at the middle level, per second cutoff, the route and the pages the longest route must
                  // still check (its own walk and every page with a point that passes the middle test at radius D2).
                  // Above it, per pair of cutoffs, the extra pages = kept pages of both shorter tests it did not read.
                  if (rlev2 && !st.empty()) {
                    auto& sm = rstate2[key];
                    sm.assign(a.route_cos2.size(), std::vector<int>());
                    rlong2[key].assign(a.route_cos2.size(), 0);
                    for (size_t g = 0; g < a.route_cos2.size(); ++g) {
                      const double Dq = std::max(0.0, aref * aref + qn * qn - 2.0 * aref * qn * a.route_cos2[g]);
                      if (!(U2 > Dq)) continue;  // U2 <= D2: the search may stop at the middle level
                      rlong2[key][g] = 1;
                      std::vector<int>& v2 = sm[g];
                      v2 = wpages;
                      PassPages(ix, wk, Dq / c2, qt, t, tmax, al, dead, rnd, v2);
                      std::sort(v2.begin(), v2.end());
                      v2.erase(std::unique(v2.begin(), v2.end()), v2.end());
                    }
                  } else if (a.route_s2 > 0 && a.levels[li] > a.route_s2 && !st.empty() && !rstate2[key].empty()) {
                    const size_t G1 = a.route_cos.size(), G2 = a.route_cos2.size();
                    row.xtra2.assign(G1 * G2, -1);
                    for (size_t g1 = 0; g1 < G1; ++g1) {
                      if (!rlong[key][g1]) continue;
                      const std::vector<int>& s1 = st[g1];
                      int x1 = 0;
                      for (int p : s1) x1 += wk.read[p] ? 0 : 1;
                      for (size_t g2 = 0; g2 < G2; ++g2) {
                        if (!rlong2[key][g2]) continue;
                        int x = x1;
                        for (int p : rstate2[key][g2])
                          if (!wk.read[p] && !std::binary_search(s1.begin(), s1.end(), p)) ++x;
                        row.xtra2[g1 * G2 + g2] = x;
                      }
                    }
                  }
                  wk.ndp = ndp0;
                  wk.nbt = nbt0;
                }
                row.nbt = static_cast<double>(wk.nbt);
                row.ms_count = ms_ptab + ms_planes + ms_trans + ms_key;
                row.ms_walk = ms_warm + ms_walk;
                row.ms = ms_z + ms_sel + row.ms_count + row.ms_walk;
                res[cfg_id(pol, ci, static_cast<int>(li), static_cast<int>(ai), static_cast<int>(ri))][qi] = row;
              }
            }
            prev = t;
          }
        }
      }
    }
  }

  FILE* out = a.out == "-" ? stdout : std::fopen(a.out.c_str(), "w");
  if (!out) { std::fprintf(stderr, "cannot write %s\n", a.out.c_str()); return 1; }
  std::fprintf(out, "{\"data\": \"%s\", \"n\": %d, \"d\": %d, \"queries\": %d, \"k\": %d, \"page\": %d, \"vpp\": %d, \"M\": %d, "
               "\"center\": %s, \"bands\": %d, \"code_pages\": %d, \"plane_bytes\": %ld, \"seed\": %llu, \"dead\": %d, "
               "\"bands_rule\": \"%s\", \"bank\": \"%s\", \"design\": %d, \"theta0\": [",
               a.dir.c_str(), n, d, nq, a.k, a.page, ix.vpp, a.M, ix.center ? "true" : "false", ix.nb, ix.code_pages,
               ix.plane_bytes, static_cast<unsigned long long>(a.seed), a.dead, a.bands.c_str(), a.bank.c_str(), nd);
  for (size_t i = 0; i < theta0.size(); ++i) std::fprintf(out, "%s%.5f", i ? ", " : "", theta0[i]);
  std::fprintf(out, "], \"streams\": \"%s\", \"certified\": %d, \"tie_order\": \"distance,id\"",
               a.legacy_seeds ? "legacy" : "labeled", ix.certified ? 1 : 0);
  if (ix.jl) std::fprintf(out, ", \"jl\": %d, \"jl_fraction\": 0.25", ix.jl);
  if (a.fast_top) std::fprintf(out, ", \"fast_top\": 1");
  if (a.screen) std::fprintf(out, ", \"screen\": %d", a.screen);
  if (a.proj_threads > 1) std::fprintf(out, ", \"qthreads_proj\": %d", a.proj_threads);
  std::fprintf(out, ", \"pca\": %d, \"pca_pages\": %d, \"pca_share\": %.6f, \"pca_passes\": %d, \"pca_secs\": %.6f, \"zero_points\": %d",
               ix.pr, ix.pca_pages, ix.pca_share, ix.pca_passes, ix.pca_secs, ix.nzero);
  std::fprintf(out, ", \"policy_theta\": {");
  for (size_t pi = 0; pi < a.policies.size(); ++pi) {
    std::fprintf(out, "%s\"%s\": [", pi ? ", " : "", a.policies[pi].c_str());
    for (size_t ci = 0; ci < a.cs.size(); ++ci) std::fprintf(out, "%s%.5f", ci ? ", " : "", pth[pi][ci]);
    std::fprintf(out, "]");
  }
  std::fprintf(out, "}");
  if (ix.u > 0)
    std::fprintf(out, ", \"lists_u\": %g, \"rice\": %d, \"layout\": %d, \"chunk\": %d, \"list_entries\": %ld, "
                 "\"payload_bpp\": %.3f, \"dir_bpp\": %.3f, \"bank_bpp\": %.3f", ix.u, ix.rice, ix.layout, a.chunk, lentries,
                 static_cast<double>(ix.loff.back()) / n, 12.0 * 2 * a.M / n, 4.0 * (ix.G.size() + ix.map.size()) / n);
  if (a.route_s > 0) {
    std::fprintf(out, ", \"route_s\": %d, \"aref\": %.9g, \"route_cos\": [", a.route_s, aref);
    for (size_t g = 0; g < a.route_cos.size(); ++g) std::fprintf(out, "%s%g", g ? ", " : "", a.route_cos[g]);
    std::fprintf(out, "]");
    if (a.route_s2 > 0) {
      std::fprintf(out, ", \"route_s2\": %d, \"route_cos2\": [", a.route_s2);
      for (size_t g = 0; g < a.route_cos2.size(); ++g) std::fprintf(out, "%s%g", g ? ", " : "", a.route_cos2[g]);
      std::fprintf(out, "]");
    }
  }
  if (!a.ladder.empty())
    std::fprintf(out, ", \"ladder\": [%.17g, %.17g], \"last\": %d, \"ladder_ref\": %d, \"check\": %d",
                 a.ladder[0], a.ladder[1], tmax, a.ladder_ref, a.check);
  std::fprintf(out, ", \"build_s\": %.1f, \"theta0_s\": %.1f, \"threads\": %d, \"total_s\": %.1f}\n", build_s, theta_s,
               nthreads, Sec(t_start, Clock::now()));
  if (!a.ladder.empty()) {
    bool ok = true;
    for (size_t i = 0; i < settings.size(); ++i) {
      const auto& s = settings[i];
      for (int qi = 0; qi < nq; ++qi) {
        const auto& row = ladder[i][qi];
        if (a.check && (!row.s2 || !row.s4)) ok = false;
        const Row* ref[3] = {};
        if (a.ladder_ref) {
          ref[0] = &res[s.first][qi];
          ref[1] = &res[s.middle][qi];
          ref[2] = &res[s.last][qi];
        }
        WriteLadder(out, ix, a, row, cfg[s.first], qi, &queries[static_cast<size_t>(qi) * d],
                    &gt[static_cast<size_t>(qi) * kgt * 2], ref);
      }
    }
    if (out != stdout) std::fclose(out);
    std::fprintf(stderr, "ladder %s queries %d settings %zu total %.1fs\n", a.out.c_str(), nq, settings.size(),
                 Sec(t_start, Clock::now()));
    return ok ? 0 : 1;
  }
  auto lists_of = [&](const std::vector<Row>& rows, int q0, int q1, std::vector<int> Row::*f) {
    for (int q = q0; q < q1; ++q) {
      const std::vector<int>& x = rows[q].*f;
      std::fprintf(out, "%s[", q > q0 ? ", " : "");
      for (size_t g = 0; g < x.size(); ++g) std::fprintf(out, "%s%d", g ? ", " : "", x[g]);
      std::fprintf(out, "]");
    }
  };
  for (size_t i = 0; i < cfg.size(); ++i) {
    if (nd > 0 && a.perq && a.route_s > 0) {  // round 21i: per design query, the inputs of the ladder
      std::fprintf(out, "{\"perq_design\": %zu, \"io\": [", i);
      for (int q = nq; q < nall; ++q) std::fprintf(out, "%s%.1f", q > nq ? ", " : "", res[i][q].io);
      const char* nm[3] = {"b", "U", "RL"};
      double Row::*fl[3] = {&Row::b, &Row::U, &Row::RL};
      for (int f = 0; f < 3; ++f) {
        std::fprintf(out, "], \"%s\": [", nm[f]);
        for (int q = nq; q < nall; ++q) std::fprintf(out, "%s%.6g", q > nq ? ", " : "", res[i][q].*fl[f]);
      }
      std::fprintf(out, "], \"xtra\": [");
      lists_of(res[i], nq, nall, &Row::xtra);
      if (a.route_s2 > 0) {
        std::fprintf(out, "], \"xtra2\": [");
        lists_of(res[i], nq, nall, &Row::xtra2);
      }
      std::fprintf(out, "]}\n");
    }
    if (nd > 0) {  // design queries: mean pages only, for choosing settings in advance
      double s = 0, sp = 0;
      for (int q = nq; q < nall; ++q) { s += res[i][q].io; sp += res[i][q].plane; }
      std::fprintf(out, "{\"design\": %d, \"policy\": \"%s\", \"c\": %g, \"bits\": %d, \"alpha\": %g, \"rand\": %d, "
                   "\"io\": %.2f, \"plane_pages\": %.2f}\n", nd, cfg[i].policy.c_str(), a.cs[cfg[i].ci], cfg[i].t,
                   cfg[i].alpha, cfg[i].rnd, s / nd, sp / nd);
    }
    std::vector<Row> v(res[i].begin(), res[i].begin() + nq);
    auto mean = [&](double Row::*f) { double s = 0; for (auto& r : v) s += r.*f; return s / v.size(); };
    auto quant = [&](double Row::*f, double q) {
      std::vector<double> x;
      for (auto& r : v) x.push_back(r.*f);
      std::sort(x.begin(), x.end());
      return x[std::min(x.size() - 1, static_cast<size_t>(q * (x.size() - 1) + 0.5))];
    };
    double minrec = 1;
    for (auto& r : v) minrec = std::min(minrec, r.recall);
    std::fprintf(out, "{\"policy\": \"%s\", \"c\": %g, \"bits\": %d, \"alpha\": %g, \"rand\": %d, \"io\": %.2f, \"plane_pages\": %.2f, "
                 "\"raw_pages\": %.2f, \"recall\": %.5f, \"recall_t\": %.5f, \"min_recall\": %.3f, \"overall_ratio\": %.6f, \"max_ratio\": %.6f, "
                 "\"ok_c\": %.3f, \"exact\": %.3f, \"ms\": %.4f, \"ms_p50\": %.4f, \"ms_p90\": %.4f, \"ms_count\": %.4f, "
                 "\"ms_walk\": %.4f, \"prof\": {",
                 cfg[i].policy.c_str(), a.cs[cfg[i].ci], cfg[i].t, cfg[i].alpha, cfg[i].rnd, mean(&Row::io), mean(&Row::plane),
                 mean(&Row::raw), mean(&Row::recall), mean(&Row::recall_t), minrec, mean(&Row::orat), mean(&Row::mrat), mean(&Row::ok_c),
                 mean(&Row::exact), mean(&Row::ms), quant(&Row::ms, 0.5), quant(&Row::ms, 0.9), mean(&Row::ms_count),
                 mean(&Row::ms_walk));
    for (int f = 0; f < kPhases; ++f) {
      double s = 0;
      for (auto& r : v) s += r.ph[f];
      std::fprintf(out, "%s\"%s\": %.4f", f ? ", " : "", kPhaseName[f], s / v.size());
    }
    std::fprintf(out, "}, \"ndp\": %.1f, \"nbt\": %.1f, \"nrow\": %.1f, \"nredo\": %.2f", mean(&Row::ndp),
                 mean(&Row::nbt), mean(&Row::nrow), mean(&Row::nredo));
    if (ix.u > 0)
      std::fprintf(out, ", \"t_used\": %.3f, \"elig\": %.2f, \"density\": %.6f", mean(&Row::tu), mean(&Row::elig), mean(&Row::dens));
    std::fprintf(out, "}\n");
    if (a.perq) {  // per-query pages and recall, as an extra line after the row
      std::fprintf(out, "{\"perq\": %zu, \"io\": [", i);
      for (size_t q = 0; q < v.size(); ++q) std::fprintf(out, "%s%.1f", q ? ", " : "", v[q].io);
      std::fprintf(out, "], \"recall\": [");
      for (size_t q = 0; q < v.size(); ++q) std::fprintf(out, "%s%.3f", q ? ", " : "", v[q].recall);
      std::fprintf(out, "], \"recall_t\": [");
      for (size_t q = 0; q < v.size(); ++q) std::fprintf(out, "%s%.3f", q ? ", " : "", v[q].recall_t);
      if (a.route_s > 0) {
        const char* nm[5] = {"b", "rk", "U", "RL", "surv"};
        double Row::*fl[5] = {&Row::b, &Row::rk, &Row::U, &Row::RL, &Row::surv};
        for (int f = 0; f < 5; ++f) {
          std::fprintf(out, "], \"%s\": [", nm[f]);
          for (size_t q = 0; q < v.size(); ++q) std::fprintf(out, "%s%.6g", q ? ", " : "", v[q].*fl[f]);
        }
        std::fprintf(out, "], \"xtra\": [");
        for (size_t q = 0; q < v.size(); ++q) {
          std::fprintf(out, "%s[", q ? ", " : "");
          for (size_t g = 0; g < v[q].xtra.size(); ++g) std::fprintf(out, "%s%d", g ? ", " : "", v[q].xtra[g]);
          std::fprintf(out, "]");
        }
        if (a.route_s2 > 0) {
          std::fprintf(out, "], \"xtra2\": [");
          lists_of(v, 0, static_cast<int>(v.size()), &Row::xtra2);
        }
      }
      std::fprintf(out, "]}\n");
    }
  }
  if (out != stdout) std::fclose(out);
  std::fprintf(stderr, "done %s queries %d total %.1fs\n", a.out.c_str(), nq, Sec(t_start, Clock::now()));
  return 0;
}
#endif
