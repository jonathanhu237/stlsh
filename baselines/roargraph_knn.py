#!/usr/bin/env python3
"""The exact neighbors of the training queries from which RoarGraph builds its graph.

    python3 roargraph_knn.py <data set> <knn.bin> [training queries.npy] [--neighbors 100]

Without training queries, the points of the data set are the training queries, and every point is the first in its own list. The paper does this for
MNIST, Trevi, P53 and GIST1M. The other data sets use text queries that are not among the evaluation queries. Needs faiss-cpu.
The file holds the number of lists and their length, then the lists, all as 32-bit integers.
"""
import argparse
import json
import os
from pathlib import Path

import faiss
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("training", type=Path, nargs="?")
    parser.add_argument("--neighbors", type=int, default=100)
    a = parser.parse_args()
    d = json.loads((a.dataset / "metadata.json").read_text())["num_dimensions"]
    base = np.fromfile(a.dataset / "base.bin", "<f4").reshape(-1, d)
    training = np.load(a.training, mmap_mode="r") if a.training else base
    faiss.omp_set_num_threads(len(os.sched_getaffinity(0)))
    lists = np.concatenate([faiss.knn(np.ascontiguousarray(training[i:i + 50000], "<f4"), base, a.neighbors)[1] for i in range(0, len(training), 50000)])
    if not a.training:  # also when a copy of the point is as close
        rows = np.arange(len(base))
        own = lists == rows[:, None]
        lists[rows, np.where(own.any(1), own.argmax(1), a.neighbors - 1)] = lists[:, 0]
        lists[:, 0] = rows
    with a.out.open("wb") as f:
        np.array(lists.shape, "<u4").tofile(f)
        lists.astype("<u4").tofile(f)


if __name__ == "__main__":
    main()
