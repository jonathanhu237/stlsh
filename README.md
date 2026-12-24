# STLSH: k-nearest neighbor search with sign tests

STLSH finds the k nearest neighbors of a query under Euclidean distance. It keeps the signs of random projections of every point. For a query, it counts on how many of the strongest directions a point falls on the other side of the query, and an exact binomial test decides whether the point can be skipped. In the guaranteed mode, each true neighbor is missed with probability at most α, a number that you choose. The fast mode gives up this guarantee for speed.

This repository holds the programs, the rivals' drivers and the scripts of the experiments.

## Build

You need Linux on x86-64 with AVX2 and FMA, GCC 11 or newer, Eigen 3 and MPFR. On Ubuntu:

```bash
sudo apt-get install g++ make libeigen3-dev libmpfr-dev python3-numpy python3-scipy
make
```

`make` builds three programs.

| Program | What it is |
|---|---|
| `research/src78/stlsh_r78` | the guaranteed mode |
| `research/fast/fast7` | the fast mode |
| `research/consult/r74/table74` | writes the threshold tables of the sign test |

`make rivals` builds our drivers for HNSW, PQR and the exact scan. Set `EIGEN=<folder>` if Eigen is not in `/usr/include/eigen3`, and `ARCH=x86-64-v3` for a binary that also runs on other CPUs.

## Try it

```bash
make example
```

This runs [research/example.py](research/example.py). It writes 100,000 synthetic points, computes the threshold tables, runs both modes and prints the recall and the time per query. The first run takes a few minutes, most of them for the tables. They depend only on α and the number of signs, so they serve every dataset.

For your own data, run `python3 research/example.py <work folder> <dataset folder>`. The dataset folder holds four files.

| File | Content |
|---|---|
| `base.bin` | n × d float32, row by row |
| `queries.bin` | nq × d float32 |
| `ground_truth.bin` | nq × k pairs of a float32 distance and an int32 row of the base, nearest first |
| `metadata.json` | `num_points_in_base`, `num_dimensions`, `num_queries`, `k` |

The script shows every option that the two programs need. The guaranteed mode has one setting, α. The fast mode has the patience, which is the share of the data that it reads without finding a new neighbor before it stops.

## Experiments

The scripts are in `research/`. They were written for our two machines, so they expect Slurm, Docker and the folders `~/datasets` and `~/code/stlsh`, and you will have to adapt them. Centaurus, with a Ryzen 9 5900X, ran everything that is timed. Aquila, with four Xeon E7-4820 v3, ran the checks that are not. The image is in [research/docker/Dockerfile](research/docker/Dockerfile).

| Experiment | Scripts |
|---|---|
| Main tables on five datasets | `run_r73.sh`, `r73.py`, and `run_r79.sh`, `r79.py` for the final guaranteed mode |
| Ablation of the guaranteed mode | `run_r75.sh`, `r75.py`, `r74_visit.py` |
| Growing number of points | `run_r74.sh`, `r74.py`, `r74_data.py` |
| Build time and memory | `run_r76.sh`, `r76.py` |
| Small datasets and other k | `run_r77.sh`, `r77.py`, `r77_small.py` |
| Calibration of the guarantee | `run_r79_aquila.sh`, `r79_calib.py`, `r55.py` |
| LSH methods | `run_r27.sh`, `run_r62.sh`, and `baselines/`, see [the protocol](research/baselines/R27.md) |
| Data preparation | `r35_data.py`, `r43_data.py`, `r54_data.py`, `r74_data.py` |

The number in a file name is the round of our experiments that it belongs to. Later scripts import earlier ones. `src74` is the program before a query could choose its number of signs, and some runs use it to check that the machine did not drift. RaBitQ, SymphonyQG, TurboQuant and IVF-PQ run through the Python packages `rabitqlib` 0.10.1 and `faiss-cpu` 1.16.1. Some comments cite internal notes, such as a README round, `THEORY.md` or a file in `consult/`, that are not part of this repository.

## License

STLSH is under the [MIT license](LICENSE). The folder `research/third_party/hnswlib-0.8.0` is a copy of [hnswlib](https://github.com/nmslib/hnswlib) under its own [license](research/third_party/hnswlib-0.8.0/LICENSE). The patches in `research/baselines/` apply to the projects that each README there names, and the licenses of those projects hold for them.
