# Experiments

## Data sets

A data set is a folder with

| File | Content |
|---|---|
| `metadata.json` | `num_points_in_base`, `num_dimensions`, `num_queries`, and `k`, the number of true neighbors per query |
| `base.bin` | the points, row by row, 32-bit floats |
| `queries.bin` | the queries in the same format |
| `ground_truth.bin` | per query `k` pairs of a Euclidean distance (32-bit float) and a row number from 0 (32-bit integer), nearest first |

The three binary files are little-endian and have no header. `make_dataset.py` writes such a folder from two NumPy arrays and computes the true neighbors. Section 6.1 of the paper names the
source of every data set. For the four data sets with text queries, the paper uses three such folders with the same points: the evaluation queries, 1,000
other texts and 100 images that were taken out of the data. The table on OOD queries has 9,000 more texts as evaluation queries on
T2I, except for IVF-PQ, and RoarGraph has its own training queries. For the LSH methods, a folder holds the first 100 queries.

## Protocol

All times in the paper come from one machine, an AMD Ryzen 9 5900X (12 cores, AVX2) with 121 GB of memory that ran nothing else. A query uses one
thread. The build times in the paper are with 22 threads, and the indexes of the other LSH methods, whose build times it does not report, are built with one or eight. Every query runs once to warm up and then three times, except in the ablation study (`--passes` below) and for the LSH methods and
the exact scan (see [baselines](../baselines/README.md#lsh-methods)). Its time is the median, and we report the mean over the queries, with k = 50. A returned point
counts as correct when its distance is at most the distance of the 50th neighbor. `score.py` computes this from the answer files of all programs.

Every method gets memory pages of 2 MB, except most LSH methods on MNIST, Trevi, P53 and GIST1M, which ran with pages of 4 KB. For programs that use
`malloc`, set this before you start them:

```sh
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=33554432
```

STLSH and PQR-Search use alpha = 1 - target. Every other method uses its fastest setting that reaches the target on the evaluation queries.

## STLSH

After [building](../README.md#build), run these commands from the root of the repository. Every experiment gets a work folder of its own:

```sh
export OMP_NUM_THREADS=22
python3 experiments/stlsh.py build <data set> work/<name>-main main           # query time and recall, on the small sets with 12 seeds: --seeds $(seq -s, 401 412)
python3 experiments/stlsh.py build <data set> work/<name>-curve curve         # the six miss budgets of the figure of time against recall, with 12 seeds on the small sets
python3 experiments/stlsh.py build <data set> work/<name>-ablation ablation --seeds 401,402 --passes 2   # one part changed at a time, --passes 5 on the small sets
python3 experiments/fixed_numbers.py <data set> work/<name>-fixed --passes 2  # fixed numbers halved and doubled, --passes 10 on the small sets
python3 experiments/stlsh.py build <data set> work/<name>-batch batch         # queries per second on batches of 1,000 queries, not in the paper
python3 experiments/score.py <data set> work/<name>-main/*.jsonl              # --tails adds the slowest and the worst queries, --first 100 takes 100 queries
```

Every run adds the threshold tables that it needs to `work/tables`. They do not depend on the data, so all data sets share them.

`score.py` prints one line per seed and setting, and every time in the paper is the mean over the seeds. The ablation table divides the mean time of a change by the one of `stlsh` from the same run. Its row on
random directions takes the fastest of the three numbers of signs that reach the target, and its last row the slowest of the changes in `fixed_numbers.py`.

The bound behind the guarantee, over many draws of the directions (200 on the small data sets and 100 on the large ones):

```sh
build/bin/make_tables work/tables --alpha 0.05,0.01,0.005,0.001
build/bin/calibrate <data set> --tables work/tables --seeds 1-200    # 1-100 on the large data sets
```

## Competitors

See [baselines](../baselines/README.md) for the versions, our patches and the settings of every method. `tune.py` scores settings that were tuned on other
queries. It reads the answers of the same settings on both sets of queries. `triangle.py` computes how many points a search could skip by clusters and the
triangle inequality, and needs `faiss-cpu`:

```sh
python3 experiments/tune.py <images> <evaluation queries> images.jsonl evaluation.jsonl
python3 experiments/tune.py <texts> <evaluation queries> texts.jsonl evaluation.jsonl --sample 100 --clusters 20
python3 experiments/triangle.py <data set> --clusters 4096
```

The search memory in the paper is the largest anonymous memory of the search process, which Linux shows as `RssAnon` in `/proc/<pid>/status`. It leaves out
the files that a program only maps or that stay in the page cache.
