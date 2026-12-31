#!/usr/bin/env python3
"""The input of drivers/adsampling_ivf.cc and drivers/adsampling_hnsw.cc: rotated points, the rotation, and the lists of an IVF.

    python3 adsampling_prep.py <data set> <folder> [--lists 4096]

As in the authors' scripts, the rotation comes from the QR decomposition of a Gaussian matrix, and Faiss computes the centroids on the original
points. Every rotated point belongs to its nearest rotated centroid. Writes base.f32, rotation.f32, centroids.f32 and lists.u32. Needs faiss-cpu.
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
    parser.add_argument("folder", type=Path)
    parser.add_argument("--lists", type=int, default=4096)
    a = parser.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(len(os.sched_getaffinity(0)))
    d = json.loads((a.dataset / "metadata.json").read_text())["num_dimensions"]
    base = np.fromfile(a.dataset / "base.bin", "<f4").reshape(-1, d)
    np.random.seed(0)
    rotation = np.ascontiguousarray(np.linalg.qr(np.random.randn(d, d).astype("<f4"))[0], "<f4")
    index = faiss.index_factory(d, f"IVF{a.lists},Flat")
    index.train(base)
    centroids = np.ascontiguousarray(index.quantizer.reconstruct_n(0, a.lists) @ rotation, "<f4")
    rotated = np.ascontiguousarray(base @ rotation, "<f4")
    nearest = faiss.IndexFlatL2(d)
    nearest.add(centroids)
    nearest.search(rotated, 1)[1].astype("<u4").tofile(a.folder / "lists.u32")
    rotated.tofile(a.folder / "base.f32")
    rotation.tofile(a.folder / "rotation.f32")
    centroids.tofile(a.folder / "centroids.f32")


if __name__ == "__main__":
    main()
