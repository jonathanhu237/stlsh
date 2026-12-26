#!/usr/bin/env python3
"""Both modes of STLSH on synthetic data, from the threshold tables to the recall. Run `make` first (see README.md).

    python3 research/example.py [work folder] [dataset folder]

Without a dataset folder it writes a mixture of Gaussians (100,000 points, 128 dimensions, 100 queries, 100 true neighbours each)
to <work folder>/data. The work folder is example-out by default. A dataset folder holds
    base.bin           n x d float32, row by row
    queries.bin        nq x d float32
    ground_truth.bin   nq x k pairs (float32 Euclidean distance, int32 row of the base), nearest first
    metadata.json      num_points_in_base, num_dimensions, num_queries, k
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STLSH, FAST, TABLES = HERE / "src81/stlsh_r81", HERE / "fast/fast7", HERE / "consult/r74/table74"
K, LEVELS = 50, (10000, 1000)  # neighbours, levels alpha in millionths
CHOICES = {192: 2048, 384: 4096}  # the numbers of signs that a query picks from: the directions that these signs come from
THREADS = len(os.sched_getaffinity(0))
PAIR = np.dtype([("distance", "<f4"), ("row", "<i4")])


def run(*cmd, **more):
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), OPENBLAS_NUM_THREADS="1", **more)
    env.setdefault("GLIBC_TUNABLES", "glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=33554432")  # pages of 2 MB, as in the paper
    done = subprocess.run(list(map(str, cmd)), env=env, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"{' '.join(map(str, cmd))}\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    return done.stdout


def synthetic(folder, n=100_000, d=128, nq=100, kg=100):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    centres = rng.normal(size=(200, d))
    draw = lambda m: (centres[rng.integers(200, size=m)] + .6 * rng.normal(size=(m, d))).astype(np.float32)
    base, queries = draw(n), draw(nq)
    truth = np.empty((nq, kg), PAIR)
    for i, q in enumerate(queries.astype(np.float64)):
        dist = np.sqrt(((base - q) ** 2).sum(1))
        near = np.argsort(dist, kind="stable")[:kg]
        truth[i]["distance"], truth[i]["row"] = dist[near], near
    base.tofile(folder / "base.bin")
    queries.tofile(folder / "queries.bin")
    truth.tofile(folder / "ground_truth.bin")
    meta = dict(num_points_in_base=n, num_dimensions=d, num_queries=nq, k=kg)
    (folder / "metadata.json").write_text(json.dumps(meta) + "\n")


def tables(folder):
    """The cutoffs of the sign test and the selection depths. They depend on the level and the numbers of signs and directions only."""
    depth = {folder / f"depth{t}-{p}.txt": m for t, m in CHOICES.items() for p in LEVELS}
    if all(f.exists() and int(f.read_text().split()[0]) == m for f, m in depth.items()):  # a depth table starts with its largest depth
        return
    folder.mkdir(parents=True, exist_ok=True)
    print("writing the tables, which takes a few minutes", flush=True)
    run(TABLES, folder, *CHOICES)
    for t, m in CHOICES.items():
        run(sys.executable, HERE / "r74_depth.py", folder, t, *LEVELS, MAX_DEPTH=str(m))


def report(name, path, truth, first=0):
    """Mean recall and mean time per query of every plan row in an output file."""
    rows = {}
    for line in path.read_text().splitlines()[first:]:
        r = json.loads(line.replace(":inf", ":Infinity"))  # inf: no radius yet after the first rows
        rows.setdefault(r["plan"], []).append((len(set(r["ids"]) & set(truth[r["q"]].tolist())) / K, r["ms"]))
    for plan, got in rows.items():
        recall, ms = np.mean(got, axis=0)
        print(f"{name:16s} {plan:14s} recall {recall:.4f}   {ms:.3f} ms per query")


def main():
    work = Path(sys.argv[1] if len(sys.argv) > 1 else "example-out").resolve()
    data = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else work / "data"
    if len(sys.argv) <= 2 and not (data / "metadata.json").exists():
        synthetic(data)
    meta = json.loads((data / "metadata.json").read_text())
    truth = np.fromfile(data / "ground_truth.bin", PAIR).reshape(meta["num_queries"], -1)["row"][:, :K]
    tables(work / "tables")

    # Guaranteed mode. 4,096 directions when a query then reads at most as many bytes of directions as of signs, else 512, which
    # allow 192 signs only. 0 signs in a plan: the query picks one of the choices.
    n, d = meta["num_points_in_base"], meta["num_dimensions"]
    m, signs = (4096, 0) if n / d >= 1024 / 3 else (512, 192)
    pick = () if signs else ("--order-ts", ",".join(f"{t}:{most}" for t, most in CHOICES.items()))
    # The rank rule comes first: a head of 16 PCA coordinates when the first 4 hold half of the variance.
    page = max(4096, 2 ** int(np.ceil(np.log2(16 * d))))  # bytes, a power of two with room for 4 points
    common = [STLSH, data, "--rank", "sign", "--page", page, "--center", 1, "--order-basis", work / "pca", "--build-threads", THREADS]
    fits = {r["rank"]: r for r in map(json.loads, run(*common, "--order-plan", "basis", "--order-version", 33).splitlines())}
    rank = 16 if fits[4]["energy"] >= .5 else 0
    kind = "count" if rank else "depth"
    (work / "plan").write_text("".join(f"alpha={p / 1e6:g} {kind} {m} {signs} {p} 0 0 0 0 3 8 3\n" for p in LEVELS))
    run(*common, "--order-plan", work / "plan", "--order-tables", work / "tables", "--M", m, "--pca", rank, "--seed", 401, "--k", K,
        "--check", 0, "--order-passes", 1, "--order-version", 33, "--order-exact", 1, "--q8", 1, "--shift", 0,
        *pick, "--out", work / "stlsh.jsonl")
    report("STLSH", work / "stlsh.jsonl", truth, 1)

    if d > 1024:
        return print("STLSH fast mode: takes at most 1,024 dimensions, so it is left out")
    # Fast mode: signs, level, near units, patience, two widths, largest share of the units (see the top of fast/fast7.cc)
    (work / "plan-fast").write_text("".join(f"patience={w:g} 128 0.001 4 {w:g} 3.09 4 1\n" for w in (.02, .1, .5)))
    run(FAST, data / "base.bin", data / "queries.bin", d, 401, work / "plan-fast", 1, work / "fast")
    report("STLSH fast mode", work / "fast-401.jsonl", truth)


if __name__ == "__main__":
    main()
