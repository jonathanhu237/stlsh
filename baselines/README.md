# Competitors

`build.sh` fetches the authors' code at the revision that we measured, applies our patch and compiles it with our driver:

```sh
bash baselines/build.sh work/baselines scan hnsw falconnpp pmlsh detlsh dblsh puffinn lccs qalsh srs lshapg roargraph adsampling pqr
```

Besides the packages of the [main README](../README.md#build), this needs `git`, `make`, `patch` and the headers of Boost (`libboost-dev`).

The patches add timers, print the row numbers of the answers, fix portability problems and, where a line below says so, expose or limit a setting.
They also fix errors that can change the answers: SRS wrote its projections with too few digits and lost points with equal projections, and PUFFINN used
wrong ends for some ranges of hash values. Otherwise they do not change how a method searches. The drivers print one line per setting, timed pass and query, which `experiments/score.py` reads.

## LSH methods

All of them run on one thread. A run times each setting once, and so does the exact scan. On MNIST, Trevi and P53 we ran the best settings again,
three times for each of two random seeds where the program has one. Where none of them reached a target again, the table has the first run. On GIST1M, the times of Falconn++ and the exact scan are the medians of three
runs.

| Method | Source and revision | Settings |
|---|---|---|
| Falconn++ | [NinhPham/FalconnPP](https://github.com/NinhPham/FalconnPP) `c6c4cf1` | 200 tables, scale 0.01, 3 indexing probes. 256 projections with buckets of at least 50 and 1,000 to 320,000 probes, or 16 projections with buckets of at least 65,535 and 100 to 25,600 probes. One added coordinate turns the distance into an inner product |
| PM-LSH | [Jacyhust/PM-LSH](https://github.com/Jacyhust/PM-LSH) `7dc54ba` | 15 projections, c from 1.1 to 2, beta from 0.002 to 1, alpha1 from 1/e down to 1e-10 |
| DET-LSH | [WeiJiuQi/DET-LSH](https://github.com/WeiJiuQi/DET-LSH) `f54bcdd` | K = 16, L = 4, leaves of 100 points (the next of 1,000 and 10,000 where that fails to build), beta from 0.005 to 1, no limit on the radius |
| DB-LSH | [Jacyhust/DB-LSH](https://github.com/Jacyhust/DB-LSH) `9e0f446` | c = 1.5, L = 5, K = 10, beta from 0.001 to 1, the authors' first radius where they give one and 1 otherwise |
| PUFFINN | [puffinn/puffinn](https://github.com/puffinn/puffinn) `fd86b0d` | independent SimHash tables, no filter, target recall 0.5 to 0.9999, 4 to 32 GiB. Two added coordinates turn the distance into an angle. The driver asks for 100 neighbors and keeps the nearest 50. The patch replaces 16-bit vectors by floats and limits the number of tables (`BENCH_PUFFINN_TABLES`, 64 by default) |
| LCCS-LSH | [1flei/lccs-lsh](https://github.com/1flei/lccs-lsh) `c903e55` | L = 128, the authors' width where they give one and otherwise the median distance between random points, 1 to 8,192 scan steps |
| QALSH | [HuangQiang/QALSH_Mem](https://github.com/HuangQiang/QALSH_Mem) `c3e92ae` | c from 1.1 to 3, 100 candidates up to all points (`BENCH_CAP`) |
| SRS | [DBAIWangGroup/SRS](https://github.com/DBAIWangGroup/SRS) `0bdf8aa` | 6 projections, c = 4 with the authors' parameters, c = 1 with 0.3% to all points, and early stopping with probability 0.5 to 0.9999 |
| LSH-APG | [Jacyhust/LSH-APG](https://github.com/Jacyhust/LSH-APG) `291d5d7` | L = 2, K = 18, T = 24, efC = 80, pC = 0.95, pQ = 0.9, ef from 50 to 128,000 |
| R2LSH, VHP | sent to us by their authors | We may not pass on the code. Please ask the authors |

`falconnpp` reads the numbers of projections and the smallest bucket from `BENCH_PROJECTIONS` and `BENCH_BUCKET`, `lccs` reads L and the width from `BENCH_L`
and `BENCH_WIDTH`, `qalsh` reads c from `BENCH_C`, and `puffinn` its memory in GiB from `BENCH_PUFFINN_GB`. The patched programs keep the authors' own command lines, but `dblsh` takes one or more values of beta after the radius, and
`lshapg` takes the extra arguments described in its `main.cpp`. For `detlsh`, set `BENCH_CPUS` to the number of the CPU that it runs on.

## Other methods

| Method | Source | Settings |
|---|---|---|
| Exact scan | [scan.cc](drivers/scan.cc) | none |
| PQR-Search | the faster of two: [pqr.cc](drivers/pqr.cc) with [pqr_build.py](pqr_build.py), our version for AVX2 of arXiv 2611.07579, and the authors' code [suanlab/pqr-search](https://github.com/suanlab/pqr-search) `59ea9a9` | beta = 1 - target, first stage of 128, 256 or all bits, 0 or 1 partition searched exactly |
| HNSW | hnswlib 0.8.0 in `third_party`, [hnsw.cc](drivers/hnsw.cc) | M = 32 and 64, efConstruction 500, ef from 50 to 20,480 |
| RaBitQ | rabitqlib 0.10.1, [libraries.py](libraries.py) | 4,096 lists, also 2,048 and 1,024, 1, 5 or 9 bits, 8 to 4,096 lists visited, error bound 1.3 to 3.25 |
| SymphonyQG | rabitqlib 0.10.1, `libraries.py` | degree 32, efConstruction 200, ef from 50 to 20,480 |
| IVF-PQ | faiss-cpu 1.16.1, `libraries.py` | 4,096 lists, 2 bits per dimension, 8 to 4,096 lists visited, exact distances for 100 to 50,000 points, with and without `--one-table` |
| TurboQuant | faiss-cpu 1.16.1, `libraries.py` | 4,096 lists, 2 or 4 bits per dimension, both rotations (`--rotation`), otherwise as IVF-PQ |
| Vamana | scalable-vs 0.5.1, `libraries.py` | degree 64, window 200 for the construction, alpha = 1.2, search window up to 20,480, 32-bit or 16-bit floats |
| IVF++, HNSW++ | [gaoj0017/ADSampling](https://github.com/gaoj0017/ADSampling) `0d05ba4`, [adsampling_prep.py](adsampling_prep.py) for the input, [adsampling_ivf.cc](drivers/adsampling_ivf.cc), [adsampling_hnsw.cc](drivers/adsampling_hnsw.cc) | 4,096 lists, M = 32 with efConstruction 500, error bound 2.1, 3 or 4 |
| RoarGraph | [matchyc/RoarGraph](https://github.com/matchyc/RoarGraph) `7c9ef95`, [roargraph.cc](drivers/roargraph.cc) | the authors' parameters. The training queries are text queries, or the points themselves on the data sets without OOD queries, and [roargraph_knn.py](roargraph_knn.py) finds their neighbors. The patch adds a distance function for AVX2 |

The authors' code of PQR-Search needs AVX-512. To run it with AVX2, compile its kernels with [SIMDe](https://github.com/simd-everywhere/simde) 0.8.2 on the
include path and with `-include baselines/drivers/pqr_simde_shim.h`, which adds the eight instructions that SIMDe lacks.

RaBitQ has a constant 1.9 in its error bound. [rabitq.patch](patches/rabitq.patch) lets the variable `RABITQ_EPS` replace it at query time. Without the variable,
the patched library does the same as the original.

The number of lists in the table is that of the five large data sets. For the small ones it is the power of two next to 4 sqrt(n): 1,024 for MNIST and Trevi and 512
for P53 (`--lists`), because 4,096 lists would hold 8 to 25 points each. RaBitQ also gets half as many
lists there.

SVS, the library of Vamana, maps its memory itself, so the setting for pages of 2 MB in [experiments](../experiments/README.md#protocol) does not reach it. Load
[svs_huge_pages.c](drivers/svs_huge_pages.c) before it, as described at the top of that file.
