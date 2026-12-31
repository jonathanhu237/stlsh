#!/usr/bin/env python3
"""The query times and recalls of STLSH.

    python3 stlsh.py <build folder> <data set> <work folder> main|curve|ablation|batch [--seeds 401,402,403,404] [--passes 3]

main       STLSH at the targets 0.99, 0.995 and 0.999
curve      the six miss budgets 0.05, 0.02, 0.01, 0.005, 0.003 and 0.001 of the figure of time against recall
ablation   one part changed at a time, at 0.99 and 0.999. The last row of the paper's table is in fixed_numbers.py
batch      batches of 1,000 queries on 11 and 22 threads, not in the paper: one query per thread (alone) and one scan per batch (shared). The program
           prints the queries per second, and the time of a query in the answers of a shared scan is the time of its batch divided by its size

The answers go to <work folder>/<arm>-<seed>.jsonl. Every query runs once to warm up and then three times, on one thread except in batch. The
threshold tables go to <work folder>/../tables and are written once, which takes a few minutes. They do not depend on the data set.

The paper uses the seeds 401 to 404 on the large data sets and 401 to 412 on the small ones, and 401 and 402 for the ablation.
The ablation of the paper has two passes (--passes) instead of three on the large data sets and five on the small ones.
"""
import argparse
import os
import subprocess
from pathlib import Path

EVERY_M, EVERY_T = (512, 1024, 2048, 4096, 8192), (128, 192, 256, 384, 512, 768, 1024)


def pairs(*ms):
    return ",".join(f"{m}:{t}" for m in ms for t in EVERY_T if 2 * t <= m)


ARMS = {
    "stlsh": (),
    "random-directions-192": ("--law", "ord", "--directions", 192, "--pairs", "192:192"),
    "random-directions-384": ("--law", "ord", "--directions", 384, "--pairs", "384:384"),
    "random-directions-768": ("--law", "ord", "--directions", 768, "--pairs", "768:768"),
    "chernoff": ("--law", "kl"),
    "hoeffding": ("--law", "hoeff"),
    "not-randomized": ("--randomized", 0),
    "t-192": ("--pairs", "4096:192"),
    "t-384": ("--pairs", "4096:384"),
    "t-768": ("--pairs", "4096:768"),
    "m-4096": ("--pairs", pairs(4096)),
    "directions-2048": ("--directions", 2048, "--pairs", pairs(512, 1024, 2048)),
    "directions-8192": ("--directions", 8192, "--pairs", pairs(*EVERY_M)),
    "no-int8-bound": ("--int8", 0),
    "int8-scan": ("--sign-test", 0),
    "visits-by-bound": ("--by-bound", 1),
}
BATCH = {f"{name}-{threads}": ("--threads", threads, *more) for threads in (11, 22) for name, more in (("alone", ()), ("shared", ("--batch", 1000)))}


def run(*command):
    # Pages of 2 MB for large allocations, as for every method in the paper.
    env = {"GLIBC_TUNABLES": "glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=33554432", "OPENBLAS_NUM_THREADS": "1", **os.environ}
    print(" ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("table", choices=("main", "curve", "ablation", "batch"))
    parser.add_argument("--seeds", default="401,402,403,404")
    parser.add_argument("--passes", type=int, default=3)
    a = parser.parse_args()
    programs = a.build / "bin"
    a.work.mkdir(parents=True, exist_ok=True)

    tables = a.work.parent / "tables"
    laws = [f"count{t}" for t in EVERY_T]
    if a.table == "ablation":
        laws += [f"{law}{t}" for law in ("kl", "hoeff") for t in EVERY_T] + ["ord192", "ord384", "ord768"]
    levels = {"main": "0.01,0.005,0.001", "curve": "0.05,0.02,0.01,0.005,0.003,0.001"}.get(a.table, "0.01,0.001")
    for level in levels.split(","):
        missing = [law for law in laws if not (tables / f"{law}-{round(1e6 * float(level))}.bin").exists()]
        if missing:
            run(programs / "make_tables", tables, "--alpha", level, *missing)
    arms = {"main": {"stlsh": ()}, "curve": {"curve": ()}, "ablation": ARMS, "batch": BATCH}[a.table]
    for arm, options in arms.items():
        for seed in a.seeds.split(","):
            run(programs / "stlsh", a.dataset, "--tables", tables, "--alpha", levels,
                "--seed", seed, "--passes", a.passes, *options, "--out", a.work / f"{arm}-{seed}.jsonl")


if __name__ == "__main__":
    main()
