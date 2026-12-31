#!/usr/bin/env python3
"""Writes a data set from two NumPy files, with the exact nearest neighbors.

    python3 make_dataset.py <base.npy> <queries.npy> <folder> [neighbors per query, 100 by default]
"""
import json
import sys
from pathlib import Path

import numpy as np

PAIR = np.dtype([("distance", "<f4"), ("id", "<u4")])


def main():
    base, queries = (np.load(f, mmap_mode="r").astype("<f4") for f in sys.argv[1:3])
    if base.ndim != 2 or queries.ndim != 2 or not base.shape[1] or base.shape[1] != queries.shape[1] or not len(queries):
        raise SystemExit("the points and the queries must be two matrices with the same number of columns")
    if not np.isfinite(base).all() or not np.isfinite(queries).all():
        raise SystemExit("a coordinate is not finite")
    folder, k = Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 100
    if not 1 <= k <= len(base):
        raise SystemExit(f"cannot find {k} neighbors among {len(base)} points")
    folder.mkdir(parents=True, exist_ok=True)
    norm, truth = (base.astype(np.float64) ** 2).sum(1), np.empty((len(queries), k), PAIR)
    for start in range(0, len(queries), 64):
        block = queries[start:start + 64]
        near = norm - 2. * (block.astype(np.float64) @ base.T)
        for i, row in enumerate(near):  # all points up to the k-th |x|^2 - 2 q.x and a margin for rounding, then their distances from the differences
            q = block[i].astype(np.float64)
            ids = np.flatnonzero(row <= np.partition(row, k - 1)[k - 1] + 1e-11 * (norm.max() + q @ q))
            square = ((base[ids].astype(np.float64) - q) ** 2).sum(1)
            best = np.lexsort((ids, square))[:k]
            truth[start + i]["distance"], truth[start + i]["id"] = np.sqrt(square[best]), ids[best]
    base.tofile(folder / "base.bin")
    queries.tofile(folder / "queries.bin")
    truth.tofile(folder / "ground_truth.bin")
    meta = dict(num_points_in_base=len(base), num_dimensions=base.shape[1], num_queries=len(queries), k=k)
    (folder / "metadata.json").write_text(json.dumps(meta) + "\n")


if __name__ == "__main__":
    main()
