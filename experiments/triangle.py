#!/usr/bin/env python3
"""How many points a search could skip by clusters and the triangle inequality and still be exact.

    python3 triangle.py <data set> [--clusters 4096] [--k 50] [--queries 100]

A search may skip a cluster if the distance from the query to its center minus its radius exceeds the distance of the k-th neighbor. The program uses
the true k-th distance, which is the best case for the method, and prints the share of the points in clusters that it skips. Needs faiss-cpu.
"""
import argparse
import json
import os
from pathlib import Path

import faiss
import numpy as np

from score import read_queries, read_truth


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--clusters", type=int, default=4096)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--queries", type=int, default=100)
    a = parser.parse_args()
    faiss.omp_set_num_threads(len(os.sched_getaffinity(0)))
    d = json.loads((a.dataset / "metadata.json").read_text())["num_dimensions"]
    base, queries = np.fromfile(a.dataset / "base.bin", "<f4").reshape(-1, d), read_queries(a.dataset)[:a.queries]
    means = faiss.Kmeans(d, a.clusters, niter=10, seed=0, max_points_per_centroid=len(base))
    means.train(base)
    square, label = means.index.search(base, 1)
    radius, size = np.zeros(a.clusters), np.bincount(label[:, 0], minlength=a.clusters)
    np.maximum.at(radius, label[:, 0], np.sqrt(np.maximum(square[:, 0], 0)))
    kth = np.sqrt(((base[read_truth(a.dataset)["id"][:len(queries), a.k - 1]].astype(np.float64) - queries) ** 2).sum(1))
    skipped = []
    for q, limit in zip(queries.astype(np.float64), kth):
        away = np.sqrt(((means.centroids - q) ** 2).sum(1)) - radius > limit
        skipped.append(size[away].sum() / len(base))
    print(f"{a.clusters} clusters: a search skips {np.mean(skipped):.1%} of the points on average, {np.median(skipped):.1%} in the median query")


if __name__ == "__main__":
    main()
