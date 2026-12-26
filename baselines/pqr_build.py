#!/usr/bin/env python3
"""Builds the index of PQR-Search (Loh and Lee, arXiv 2611.07579) for drivers/pqr.cc.

    python3 pqr_build.py <data set> <index folder> [seed, 7 by default]

IVF with N = round(n / 1000) clusters: k-means on at most 256 N points, then the balanced assignment of Algorithm 1 (points in decreasing order
of the margin between their two nearest centroids, each to the first of its 8 nearest that holds fewer than 1.1 n / N points, centroids reset to
the means). A Haar rotation P. Per point: the distance x to its centroid, the signs of P^T (o - c), and for the first 128, 256 and all D bits the
scalars A = <xbar, xtilde> and B = <xbar, P^T c>. The points are stored partition by partition, by x inside a partition.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

STAGES = (128, 256)  # prefixes for the first stage besides the full code


def load(data):
    meta = json.loads((data / "metadata.json").read_text())
    n, d = meta["num_points_in_base"], meta["num_dimensions"]
    return np.memmap(data / "base.bin", dtype="<f4", mode="r", shape=(n, d))


def sqdist(a, c):  # squared distances of the rows of a to the rows of c
    return np.maximum((a * a).sum(1)[:, None] - 2.0 * (a @ c.T) + (c * c).sum(1)[None, :], 0.0)


def sums_by(X, lab, N):  # per-label row sums (float64) and counts
    o = np.argsort(lab, kind="stable")
    cnt = np.bincount(lab, minlength=N)
    st = np.searchsorted(lab[o], np.arange(N))
    sums = np.zeros((N, X.shape[1]))
    nz = cnt > 0
    sums[nz] = np.add.reduceat(X[o].astype(np.float64), st[nz], axis=0)
    return sums, cnt


def build(data, idx, seed):
    t0 = time.time()
    base = load(data)
    n, d = base.shape
    D = -(-d // 64) * 64
    rng = np.random.default_rng(seed)
    N = max(1, round(n / 1000))
    # k-means (Lloyd) on a sample of at most 256 N points
    ns = min(n, 256 * N)
    sample = np.asarray(base[np.sort(rng.choice(n, ns, replace=False))], dtype=np.float32)
    cent = sample[rng.choice(ns, N, replace=False)].copy()
    for it in range(15):
        lab = np.concatenate([sqdist(sample[s : s + 50000], cent).argmin(1) for s in range(0, ns, 50000)])
        sums, cnt = sums_by(sample, lab, N)
        empty = cnt == 0
        cent = (sums / np.maximum(cnt, 1)[:, None]).astype(np.float32)
        cent[empty] = sample[rng.choice(ns, int(empty.sum()), replace=False)]
    # balanced assignment (Alg. 1, lines 1 to 3)
    near = np.empty((n, 8), dtype=np.int32)
    margin = np.empty(n)
    for s in range(0, n, 50000):
        dd = sqdist(np.asarray(base[s : s + 50000], dtype=np.float32), cent)
        p = np.argpartition(dd, min(7, N - 1), axis=1)[:, :8] if N > 8 else np.tile(np.arange(N), (dd.shape[0], 1))
        dp = np.take_along_axis(dd, p, 1)
        o = np.argsort(dp, axis=1)
        p, dp = np.take_along_axis(p, o, 1), np.take_along_axis(dp, o, 1)
        near[s : s + 50000, : p.shape[1]] = p
        near[s : s + 50000, p.shape[1] :] = p[:, -1:]
        margin[s : s + 50000] = dp[:, 1] - dp[:, 0] if dp.shape[1] > 1 else 0
    cap = math.ceil(1.1 * n / N)
    fill = np.zeros(N, dtype=np.int64)
    part = np.empty(n, dtype=np.int32)
    for i in np.argsort(-margin, kind="stable"):
        for c in near[i]:
            if fill[c] < cap:
                break
        else:
            c = int(np.flatnonzero(fill < cap)[0])
        part[i] = c
        fill[c] += 1
    cent = np.zeros((N, d))
    for s in range(0, n, 100000):
        cent += sums_by(np.asarray(base[s : s + 100000], dtype=np.float32), part[s : s + 100000], N)[0]
    cent = (cent / np.maximum(fill, 1)[:, None]).astype(np.float32)
    # Haar rotation, drawn after clustering
    Gm = rng.standard_normal((D, D))
    Q, R = np.linalg.qr(Gm)
    P = (Q * np.sign(np.diag(R))[None, :]).astype(np.float32)
    centp = np.zeros((N, D), dtype=np.float32)
    centp[:, :d] = cent
    PTc = centp @ P  # row p = (P^T c_p)^T
    # storage order: partition, then x
    x = np.empty(n, dtype=np.float32)
    for s in range(0, n, 100000):
        v = np.asarray(base[s : s + 100000], dtype=np.float32) - cent[part[s : s + 100000]]
        x[s : s + 100000] = np.sqrt((v.astype(np.float64) ** 2).sum(1))
    order = np.lexsort((x, part))
    starts = np.searchsorted(part[order], np.arange(N + 1))
    pref = [m for m in STAGES if m < D] + [D]
    bits = np.empty((n, D // 8), dtype=np.uint8)
    A = np.empty((len(pref), n), dtype=np.float32)
    B = np.empty((len(pref), n), dtype=np.float32)
    sq = math.sqrt(D)
    for s in range(0, n, 50000):
        ids = order[s : s + 50000]
        v = np.zeros((len(ids), D), dtype=np.float32)
        v[:, :d] = np.asarray(base[np.sort(ids)], dtype=np.float32)[np.argsort(np.argsort(ids))] - cent[part[ids]]
        xt = (v @ P).astype(np.float64)
        xs = np.maximum(x[ids].astype(np.float64), 1e-30)[:, None]
        xt /= xs
        sg = np.where(xt >= 0, 1.0, -1.0)
        bits[s : s + 50000] = np.packbits(xt >= 0, axis=1)
        pc = PTc[part[ids]].astype(np.float64)
        for j, m in enumerate(pref):
            A[j, s : s + 50000] = np.abs(xt[:, :m]).sum(1) / sq
            B[j, s : s + 50000] = (sg[:, :m] * pc[:, :m]).sum(1) / sq
    idx.mkdir(parents=True, exist_ok=True)
    np.save(idx / "order.npy", order.astype(np.int64))
    np.save(idx / "starts.npy", starts.astype(np.int64))
    np.save(idx / "x.npy", x[order])
    np.save(idx / "bits.npy", bits)
    np.save(idx / "A.npy", A)
    np.save(idx / "B.npy", B)
    np.save(idx / "P.npy", P)
    np.save(idx / "cent.npy", cent)
    np.save(idx / "PTc.npy", PTc)
    info = dict(n=n, d=d, D=D, N=N, cap=cap, prefixes=pref, seed=seed, build_s=round(time.time() - t0, 1),
                sizes=[int(fill.min()), int(fill.max())])
    (idx / "info.json").write_text(json.dumps(info))
    print(json.dumps(info))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 7)
