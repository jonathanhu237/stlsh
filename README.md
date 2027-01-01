# STLSH: nearest neighbor search with sign tests

STLSH finds the k nearest neighbors of a query under Euclidean distance, in memory and on the CPU. You choose a number alpha, and every true neighbor is
missing from the answer with probability at most alpha, for every data set and every query that do not depend on the random seed. There is nothing to
tune: with alpha = 0.01 the expected recall is at least 0.99. The proof assumes exact arithmetic and independent random numbers. The program works with
floating-point numbers and adds a margin for rounding to every bound that drops a point.

The index holds one bit per point and random direction, the side of the direction on which the point lies. A query picks the directions along which it is
strongest and counts for every point on how many of them the two lie on different sides. Many differences are evidence that the point is far away. STLSH
drops a point when a statistical test on this count says, at the level alpha, that the point is farther than the k-th distance found so far. For the
points that are left, it first checks a lower bound of the distance from a copy of the point with one byte per coordinate, and it computes the exact distance if the bound
allows it.

## Build

You need Linux on an x86-64 processor with AVX2 and FMA, GCC 11 or newer, CMake 3.20 or newer, Eigen 3 and MPFR. The scripts need Python 3 with NumPy.
On Ubuntu:

```sh
sudo apt-get install g++ cmake libeigen3-dev libmpfr-dev python3-numpy
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Try it

```sh
build/bin/make_tables tables     # once, takes a few minutes
build/bin/example tables
```

The first program computes the thresholds of the test for alpha = 0.01, 0.005 and 0.001. They do not depend on the data. The second one is
[examples/example.cc](examples/example.cc). It indexes 100,000 random points, runs 100 queries and prints the recall and the time per query.

## Use the library

```cpp
#include "stlsh/stlsh.h"

const stlsh::Index index(base, n, d);  // std::vector<float> with n * d values, point by point

stlsh::SearchOptions options;
options.k = 50;
options.alpha_ppm = 10000;  // alpha = 0.01, in millionths
options.tables = "tables";
stlsh::Searcher searcher(index, options);  // one per thread

for (const stlsh::Neighbor& hit : searcher.Search(query)) use(hit.id, hit.distance2);
```

To answer many queries at once, use a `BatchSearcher`. It goes through the signs tile by tile for the whole batch, and every query still gets the same guarantee:

```cpp
stlsh::BatchSearcher batch(index, options, threads);
const auto answers = batch.Search(queries, count);  // count queries, one after the other
```

The coordinates must be finite, the dimension at most 8,256, and nonzero distances to the mean of the data should lie between 1e-18 and 1e18. In a CMake project, use `add_subdirectory(stlsh)` and link with `stlsh`. All options are in [include/stlsh/stlsh.h](include/stlsh/stlsh.h).

For data in files, there is a command line. It builds the index in memory, answers all queries and writes the answers. The first command turns two NumPy
arrays, one row per point or query, into a data set with the 100 nearest neighbors of every query, and the last one prints the time per query and the recall. The format of a
data set is described in [experiments](experiments/README.md).

```sh
python3 experiments/make_dataset.py base.npy queries.npy data
build/bin/stlsh data --tables tables --alpha 0.01,0.001 --out answers.jsonl
python3 experiments/score.py data answers.jsonl
```

## What is where

| Folder | Content |
|---|---|
| `include/stlsh` | the interface of the library |
| `src` | the library |
| `tools` | the command line, the generator of the threshold tables and a check of the bound behind the guarantee |
| `examples`, `tests` | an example, and tests that compare the search with a plain loop and check the share of missing neighbors |
| `experiments` | scripts for the experiments of the paper |
| `baselines` | build scripts, patches and drivers for the methods that we compare with |
| `third_party` | hnswlib 0.8.0 |

## License

STLSH is under the [MIT license](LICENSE). `third_party/hnswlib-0.8.0` is a copy of [hnswlib](https://github.com/nmslib/hnswlib) under its own
[license](third_party/hnswlib-0.8.0/LICENSE). The patches in `baselines/patches` change code of other authors, whose licenses apply to it.
