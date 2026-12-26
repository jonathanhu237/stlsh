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
| `research/src81/stlsh_r81` | the guaranteed mode |
| `research/fast/fast7` | the fast mode |
| `research/consult/r74/table74` | writes the threshold tables of the sign test |

`make rivals` builds our drivers for HNSW, PQR and the exact scan. `make earlier` builds two earlier versions of the guaranteed mode, which some experiments run. Set `EIGEN=<folder>` if Eigen is not in `/usr/include/eigen3`, and `ARCH=x86-64-v3` for a binary that also runs on other CPUs.

## Try it

```bash
make example
```

This runs [research/example.py](research/example.py). It writes 100,000 synthetic points, computes the threshold tables, runs both modes and prints the recall and the time per query. The first run takes a few minutes, most of them for the tables. They depend only on α and on the numbers of signs and directions, so they serve every dataset.

For your own data, run `python3 research/example.py <work folder> <dataset folder>`. The dataset folder holds four files.

| File | Content |
|---|---|
| `base.bin` | n × d float32, row by row |
| `queries.bin` | nq × d float32 |
| `ground_truth.bin` | nq × k pairs of a float32 distance and an int32 row of the base, nearest first |
| `metadata.json` | `num_points_in_base`, `num_dimensions`, `num_queries`, `k` |

The script shows every option that the two programs need. The guaranteed mode has one setting, α. The fast mode has the patience, which is the share of the data that it reads without finding a new neighbor before it stops. The fast mode takes at most 1,024 dimensions.

## Experiments

The scripts are in `research/`. They were written for our two machines, so they expect Slurm, Docker and the folders `~/datasets` and `~/code/stlsh`, and you will have to adapt them. They read the threshold tables from folders under `research/out/diag`. `table74` and `r74_depth.py` write such tables, as the function `tables` in `example.py` shows. Centaurus, with a Ryzen 9 5900X, ran everything that is timed. Aquila, with four Xeon E7-4820 v3, ran the checks that are not. The image is in [research/docker/Dockerfile](research/docker/Dockerfile).

| Experiment | Scripts |
|---|---|
| Main tables on five datasets | `run_r82.sh`, `r82.py` for the guaranteed mode, `run_r73.sh`, `r73.py` and `run_r80.sh`, `r80.py` for the fast mode and the rivals |
| Ablation of the guaranteed mode | `run_r83.sh`, `r83.py`, then `run_r84.sh`, `r84.py`, which writes the table, and `run_r75.sh`, `r75.py`, `r74_visit.py` for the small datasets |
| Growing number of points | `run_r74.sh`, `r74.py`, `r74_data.py` |
| Build time and memory | `run_r82.sh` for the guaranteed mode, `run_r76.sh`, `r76.py` for the other methods |
| Small datasets and other k | `run_r77.sh`, `r77.py`, `r77_small.py`, and for the guaranteed mode `run_r79.sh`, `r79.py` (small datasets) and `run_r82.sh` (other k) |
| Calibration of the guarantee | `run_r82_aquila.sh`, `r82_calib.py`, `run_r79_aquila.sh`, `r79_calib.py`, `r55.py` |
| Choice of the number of directions on tuning queries | `run_r81.sh`, `r81.py`, and `r81_check.py` for the check against a scalar reference |
| Points that pass because a group shares its threshold | `r85.py` |
| LSH methods | `run_r27.sh`, `run_r62.sh`, and `baselines/`, see [the protocol](research/baselines/R27.md) |
| Data preparation | `r35_data.py`, `r43_data.py`, `r54_data.py`, `r74_data.py` |

The number in a file name is the round of our experiments that it belongs to. Later scripts import earlier ones. `src81` is the final guaranteed mode, also where an older script calls an earlier program final. In `src74`, every query counts 192 signs. In `src78`, a query picks 192 or 384 signs, both among 2,048 directions. In `src81`, it picks 192 signs among the first 2,048 directions or 384 among 4,096. The small datasets have 512 directions and 192 signs, where the last two versions are the same, so their rows come from `src78`. Some runs also time an earlier version to check that the machine did not drift. RaBitQ, SymphonyQG, TurboQuant and IVF-PQ run through the Python packages `rabitqlib` 0.10.1 and `faiss-cpu` 1.16.1. Some comments cite internal notes, such as a README round, `THEORY.md` or a file in `consult/`, that are not part of this repository.

## License

STLSH is under the [MIT license](LICENSE). The folder `research/third_party/hnswlib-0.8.0` is a copy of [hnswlib](https://github.com/nmslib/hnswlib) under its own [license](research/third_party/hnswlib-0.8.0/LICENSE). The patches in `research/baselines/` apply to the projects that each README there names, and the licenses of those projects hold for them.
