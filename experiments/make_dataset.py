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
    folder, k = Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 100
    folder.mkdir(parents=True, exist_ok=True)
    norm, truth = (base.astype(np.float64) ** 2).sum(1), np.empty((len(queries), k), PAIR)
    for start in range(0, len(queries), 64):
        block = queries[start:start + 64]
        near = norm - 2. * (block.astype(np.float64) @ base.T)
        for i, row in enumerate(near):  # the best 2 k by |x|^2 - 2 q.x in double precision, then their distances from the differences
            q, ids = block[i].astype(np.float64), np.argpartition(row, min(2 * k, len(base) - 1))[:2 * k]
            distance = np.sqrt(((base[ids].astype(np.float64) - q) ** 2).sum(1))
            best = np.lexsort((ids, distance))[:k]
            truth[start + i]["distance"], truth[start + i]["id"] = distance[best], ids[best]
    base.tofile(folder / "base.bin")
    queries.tofile(folder / "queries.bin")
    truth.tofile(folder / "ground_truth.bin")
    meta = dict(num_points_in_base=len(base), num_dimensions=base.shape[1], num_queries=len(queries), k=k)
    (folder / "metadata.json").write_text(json.dumps(meta) + "\n")


if __name__ == "__main__":
    main()
