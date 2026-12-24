#!/usr/bin/env python3
"""PQR-Search and the RaBitQ sequential scan placed on disk and counted in pages, as baselines
(round 11, 2026-12-09). PQR-Search: Loh and Lee, arXiv 2611.07579v2 (in memory only in the paper). Equation, theorem
and algorithm numbers below refer to it.

Index (build): IVF with N = round(n / 1000) clusters (k-means on at most 256 N points, then the balanced assignment of
Alg. 1: points in decreasing order of the margin d2(2nd) - d2(1st), each to the first cluster among its 8 nearest that
is below 1.1 n / N points, centroids reset to the partition means). A Haar rotation P (QR of a Gaussian matrix, columns
signed by diag R) drawn after clustering. Dimension padded with zeros to D, a multiple of 64. Per point: x = |o - c|,
the 1-bit code sign(P^T (o - c) / x), and for each stage prefix m the scalars A = <xbar, xtilde>, B = <xbar, P^T c> and
kappa (Eq. 7), xbar = sign / sqrt(D) on the first m coordinates.

Storage order (all three files): partition by partition, points sorted by x inside a partition.
  codes   stage 1 records: m1 / 8 bytes of code plus 7 bytes (x and three 8-bit coefficients, as in the paper's 23 bytes
          at m1 = 128), packed without page alignment
  stage2  (m1 < D) the other (D - m1) / 8 bytes plus 3 coefficient bytes, same order
  raw     the float32 vectors, floor(page / 4d) per page 
In memory (not counted): P, the centroids, P^T c, the per-partition offsets and the sorted x (4 bytes per point).

Query (Alg. 2 with Theorem 5): y = P^T q; partitions in increasing Phi = |q - c|; the nprobe nearest are visited (exact
distances of all their points, raw pages read); every other partition: the triangle range |x - Phi| <= r on the sorted x
(binary search, the codes of the range are read), then each point in storage order is tested at every stage with the
current radius r and, if it passes, its exact distance is computed at once and r updated (r = the k-th smallest exact
distance so far, infinite before k). Test (Eq. 9): prune iff rhohat + f kappa eps < theta(r), rhohat = (S - B) / (Phi A),
theta(r) = (x^2 + Phi^2 - r^2) / (2 x Phi), f = min(1, r / Phi) at stage 1 and sqrt(1 - max(theta, 0)^2) after it. eps per
stage from G_D(-eps) = beta / L (Eq. 5: the upper 2 beta / L quantile of Beta(1/2, (D - 2) / 2) times D - 1, square
root), L the number of stages. Points with x = 0 or A <= 0 pass untested; Phi = 0 prunes iff x > r.
Guarantee (Theorem 1, Corollary 3): every true neighbour is missed with probability at most beta, so beta = alpha gives
the same per-neighbour statement as STLSH and E[recall] >= 1 - alpha (Theorem 4).
Mode scan (the paper's RaBitQ-equivalent full scan, Section 6.3): nprobe 0, no triangle range, f = 1, one stage with
the full code. Pages are counted per query as distinct pages per file; --batch Q also counts the union over Q
consecutive queries, divided by Q.

Upper-bound check for two extra parts on top of PQR (round 12, 2026-12-09). Defaults keep PQR as above.
  ext      adds A and B for the prefixes 64, 128, 256, ... below D (A_ext.npy, B_ext.npy, info "ext"), same index.
  --stages m_1,...,D   cumulative prefixes, one stage file each: stage 1 records m_1 / 8 + 7 bytes, stage s records
           (m_s - m_{s-1}) / 8 + 3 bytes, read for the survivors of stage s - 1 (distinct pages). Replaces --m1.
  --calib  bonf: eps from G_D(-eps) = beta' / L at every stage (PQR). joint: one eps for all stages with
           P(some stage error below -eps) = beta' for the Gaussian model of the nested errors, Cov(E_s, E_t) ~ m_s / D -
           A_s A_t (s <= t, A at the data-set mean), Monte Carlo; then eps = eps_for(D, Phi_N(-z)). Not certified: the
           correlation uses mean A, so it is an estimate of what a joint calibration could save.
  --rankj j  step rank budget: test at lambda = the j-th smallest exact distance so far (instead of the k-th) at level
           beta' = 1 - k (1 - beta) / j. Neighbours of true rank i <= j have d_i <= lambda and are missed with
           probability at most beta', so E[recall] >= (j / k)(1 - beta') = 1 - beta. j = k is the per-neighbour mode.

Usage: pqr_disk.py build <data dir> <index dir> [--seed 7]
       pqr_disk.py ext <data dir> <index dir>
       pqr_disk.py query <data dir> <index dir> --page P [--k 50] [--beta 0.1] [--mode pqr|scan] [--m1 128] [--nprobe 0]
                   [--stages 64,128,D] [--calib bonf|joint] [--rankj 50] [--batch 1,10,100] [--procs 8]
m1 = 0 means D (one stage). Output: one JSON line per run on stdout.
"""
import argparse
import heapq
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

STAGES = (128, 256)  # stage-1 prefixes built besides the full code


def load(data):
    meta = json.loads((data / "metadata.json").read_text())
    n, d, nq = meta["num_points_in_base"], meta["num_dimensions"], meta["num_queries"]
    base = np.memmap(data / "base.bin", dtype="<f4", mode="r", shape=(n, d))
    queries = np.fromfile(data / "queries.bin", dtype="<f4").reshape(nq, d)
    gt = np.fromfile(data / "ground_truth.bin", dtype=[("dist", "<f4"), ("id", "<u4")]).reshape(nq, -1)
    return meta, base, queries, gt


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
    meta, base, _, _ = load(data)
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


def ext(data, idx):
    t0 = time.time()
    _, base, _, _ = load(data)
    info = json.loads((idx / "info.json").read_text())
    n, d, D, N = info["n"], info["d"], info["D"], info["N"]
    order, starts = np.load(idx / "order.npy"), np.load(idx / "starts.npy")
    xs_all = np.load(idx / "x.npy").astype(np.float64)
    P, cent, PTc = np.load(idx / "P.npy"), np.load(idx / "cent.npy"), np.load(idx / "PTc.npy")
    bits = np.load(idx / "bits.npy", mmap_mode="r")
    A0 = np.load(idx / "A.npy")
    part = np.empty(n, dtype=np.int64)
    part[order] = np.repeat(np.arange(N), np.diff(starts))
    pe = []
    m = 64
    while m < D:
        pe.append(m)
        m *= 2
    pe.append(D)
    A = np.empty((len(pe), n), dtype=np.float32)
    B = np.empty((len(pe), n), dtype=np.float32)
    sq = math.sqrt(D)
    bad = 0
    ch = max(1024, min(50000, (1 << 26) // D))  # rows per chunk, so one float64 chunk stays near 0.5 GB at large D
    for s in range(0, n, ch):
        ids = order[s : s + ch]
        v = np.zeros((len(ids), D), dtype=np.float32)
        v[:, :d] = np.asarray(base[np.sort(ids)], dtype=np.float32)[np.argsort(np.argsort(ids))] - cent[part[ids]]
        xt = (v @ P).astype(np.float64) / np.maximum(xs_all[s : s + ch], 1e-30)[:, None]
        sg = np.where(xt >= 0, 1.0, -1.0)
        bad += int((np.packbits(xt >= 0, axis=1) != bits[s : s + ch]).any(1).sum())
        pc = PTc[part[ids]].astype(np.float64)
        for j, mm in enumerate(pe):
            A[j, s : s + ch] = np.abs(xt[:, :mm]).sum(1) / sq
            B[j, s : s + ch] = (sg[:, :mm] * pc[:, :mm]).sum(1) / sq
    jd = pe.index(D)
    np.save(idx / "A_ext.npy", A)
    np.save(idx / "B_ext.npy", B)
    info["ext"] = pe
    (idx / "info.json.tmp").write_text(json.dumps(info))
    os.replace(idx / "info.json.tmp", idx / "info.json")  # other jobs may read info.json meanwhile
    print(json.dumps(dict(ext=pe, code_mismatch=bad, max_dA_full=float(np.abs(A[jd] - A0[-1]).max()),
                          mean_A=[round(float(a.mean()), 4) for a in A], seconds=round(time.time() - t0, 1))))


def joint_z(R, beta, rng_seed=12, ns=2_000_000):  # z with P(min_s Z_s < -z) = beta, Z ~ N(0, R)
    L = R.shape[0]
    if L == 1:
        return float(-_ndtri(beta))
    Z = np.random.default_rng(rng_seed).standard_normal((ns, L)) @ np.linalg.cholesky(R).T
    return float(-np.quantile(Z.min(1), beta))


def _ndtri(p):
    from scipy.special import ndtri
    return float(ndtri(p))


def eps_for(D, delta):  # G_D(-eps) = delta (Eq. 5)
    from scipy.special import betainccinv

    return math.sqrt((D - 1) * betainccinv(0.5, (D - 2) / 2.0, 2.0 * delta))


G = {}


def init(data, idx, args):
    meta, base, queries, gt = load(data)
    info = json.loads((idx / "info.json").read_text())
    G.update(meta=meta, base=base, queries=queries, gt=gt, info=info, args=args,
             order=np.load(idx / "order.npy"), starts=np.load(idx / "starts.npy"), x=np.load(idx / "x.npy").astype(np.float64),
             bits=np.load(idx / "bits.npy", mmap_mode="r"), A=np.load(idx / "A.npy"), B=np.load(idx / "B.npy"),
             P=np.load(idx / "P.npy"), cent=np.load(idx / "cent.npy"), PTc=np.load(idx / "PTc.npy").astype(np.float64))
    if "ext" in info:
        G.update(Ae=np.load(idx / "A_ext.npy"), Be=np.load(idx / "B_ext.npy"))
    G.update(plan=plan(info, args))


def plan(info, a):
    """Stages, the prefix rows of A and B, and eps per stage, shared by all queries."""
    D = info["D"]
    scan = a.mode == "scan"
    if a.stages and not scan:
        stages = [D if t in ("D", "0") else int(t) for t in a.stages.split(",")]
        assert stages == sorted(set(stages)) and stages[-1] == D and all(m % 8 == 0 for m in stages), stages
        src = "ext" if any(m not in info["prefixes"] for m in stages) else "base"
    else:
        m1 = D if scan or a.m1 == 0 or a.m1 >= D else a.m1
        stages, src = ([m1] if m1 == D else [m1, D]), "base"
    pref = info["ext"] if src == "ext" else info["prefixes"]
    js = [pref.index(m) for m in stages]
    L = len(stages)
    j = a.rankj or a.k
    bp = a.beta if j == a.k else 1.0 - a.k * (1.0 - a.beta) / j  # level of the step rank budget
    assert 0 < bp < 1, (j, bp)
    if a.calib == "joint" and L > 1:
        Am = np.load(Path(a.idx) / ("A_ext.npy" if src == "ext" else "A.npy"), mmap_mode="r")
        Ab = [float(np.mean(Am[jj])) for jj in js]
        V = np.array([[stages[min(s, t)] / D - Ab[s] * Ab[t] for t in range(L)] for s in range(L)])
        dg = np.sqrt(np.diag(V))
        R = V / dg[:, None] / dg[None, :]
        z = joint_z(R, bp)
        from scipy.stats import norm
        eps = [eps_for(D, float(norm.sf(z)))] * L
    else:
        eps = [eps_for(D, bp / L)] * L
    return dict(stages=stages, js=js, src=src, eps=eps, bp=bp, j=j)


def run_query(qi):
    a, info = G["args"], G["info"]
    n, d, D = info["n"], info["d"], info["D"]
    scan = a.mode == "scan"
    pl = G["plan"]
    stages, js, eps, jr = pl["stages"], pl["js"], pl["eps"], pl["j"]
    Aall, Ball = (G["Ae"], G["Be"]) if pl["src"] == "ext" else (G["A"], G["B"])
    m1 = stages[0]
    L = len(stages)
    page = a.page
    rec1 = m1 // 8 + 7
    recs = [None] + [(stages[s] - stages[s - 1]) // 8 + 3 for s in range(1, L)]
    vpp = max(1, page // (4 * d))
    q = G["queries"][qi].astype(np.float64)
    qp = np.zeros(D)
    qp[:d] = q
    y = qp @ G["P"].astype(np.float64)
    cent = G["cent"].astype(np.float64)
    Phi = np.sqrt(((cent - q) ** 2).sum(1))
    order, starts, x, base = G["order"], G["starts"], G["x"], G["base"]
    sq = math.sqrt(D)
    heap = []  # max-heap (negated) of the k smallest exact distances
    hj = []  # the same for the jr smallest (the test radius of the step rank budget)
    seen = set()
    cpages, spages, rpages = set(), set(), set()
    nexact = 0

    def radius():
        return -hj[0][0] if len(hj) >= jr else math.inf

    def exact(pos):
        nonlocal nexact
        i = int(order[pos])
        if i in seen:
            return
        seen.add(i)
        nexact += 1
        rpages.add(pos // vpp)
        dist = math.sqrt(float(((base[i].astype(np.float64) - q) ** 2).sum()))
        if len(heap) < a.k:
            heapq.heappush(heap, (-dist, i))
        elif dist < -heap[0][0]:
            heapq.heapreplace(heap, (-dist, i))
        if len(hj) < jr:
            heapq.heappush(hj, (-dist, i))
        elif dist < -hj[0][0]:
            heapq.heapreplace(hj, (-dist, i))

    parts = np.argsort(Phi, kind="stable")
    for t, p in enumerate(parts):
        lo, hi = int(starts[p]), int(starts[p + 1])
        if hi == lo:
            continue
        if t < (0 if scan else a.nprobe):
            for pos in range(lo, hi):
                exact(pos)
            continue
        ph = float(Phi[p])
        r = radius()
        if not scan and math.isfinite(r):
            xs = x[lo:hi]
            lo, hi = lo + int(np.searchsorted(xs, ph - r, "left")), lo + int(np.searchsorted(xs, ph + r, "right"))
            if hi <= lo:
                continue
        for b in range(lo * rec1 // page, ((hi - 1) * rec1 + rec1 - 1) // page + 1):
            cpages.add(b)
        # S for every stage (does not depend on r), from the code bits
        y32 = y.astype(np.float32)
        sgn = np.unpackbits(G["bits"][lo:hi, : m1 // 8], axis=1).astype(np.float32) * 2.0 - 1.0
        S = [(sgn @ y32[:m1]).astype(np.float64) / sq]
        for s in range(1, L):
            S.append(np.full(hi - lo, np.nan))  # filled for the points that reach stage s

        def sstage(k_, s):  # cumulative prefix sum up to stages[s], from stages[s - 1]
            if np.isnan(S[s][k_]):
                m0, m = stages[s - 1], stages[s]
                row = np.unpackbits(G["bits"][lo + k_, m0 // 8 : m // 8]).astype(np.float32) * 2.0 - 1.0
                S[s][k_] = S[s - 1][k_] + float(row @ y32[m0:m]) / sq
        xv = x[lo:hi]
        Av = [Aall[j, lo:hi].astype(np.float64) for j in js]
        Bv = [Ball[j, lo:hi].astype(np.float64) for j in js]
        Kv = [np.sqrt(np.maximum(m / D - Av[s] ** 2, 0.0)) / (np.maximum(Av[s], 1e-30) * math.sqrt(D - 1)) for s, m in enumerate(stages)]

        def passes(k_, s, rr):  # stage s test of point k_ (offset in the range) at radius rr
            xx = xv[k_]
            if xx == 0 or Av[s][k_] <= 0 or not math.isfinite(rr):
                return True
            if ph == 0:
                return xx <= rr
            rho = (S[s][k_] - Bv[s][k_]) / (ph * Av[s][k_])
            th = (xx * xx + ph * ph - rr * rr) / (2 * xx * ph)
            f = 1.0 if scan else (min(1.0, rr / ph) if s == 0 else math.sqrt(max(0.0, 1.0 - max(th, 0.0) ** 2)))
            return rho + f * Kv[s][k_] * eps[s] >= th

        # vectorized stage-1 test at the radius of the range start (the radius only shrinks, so a point pruned now is
        # pruned later as well); the survivors are then taken one by one in storage order with the current radius
        if math.isfinite(r) and ph > 0:
            rho = (S[0] - Bv[0]) / (ph * np.maximum(Av[0], 1e-30))
            th = (xv * xv + ph * ph - r * r) / (2 * np.maximum(xv, 1e-30) * ph)
            f = 1.0 if scan else min(1.0, r / ph)
            cand = np.flatnonzero((rho + f * Kv[0] * eps[0] >= th) | (xv == 0) | (Av[0] <= 0))
        else:
            cand = np.arange(hi - lo)
        for k_ in cand:
            rr = radius()
            if not passes(k_, 0, rr):
                continue
            ok = True
            for s in range(1, L):
                rc, pos = recs[s], lo + int(k_)
                spages.add((s, pos * rc // page))
                spages.add((s, (pos * rc + rc - 1) // page))
                sstage(int(k_), s)
                if not passes(k_, s, rr):
                    ok = False
                    break
            if ok:
                exact(lo + int(k_))
    res = sorted((-nd, i) for nd, i in heap)
    kth = float(G["gt"][qi]["dist"][a.k - 1])
    rec = sum(1 for dist, _ in res if dist <= kth * (1 + 1e-6)) / a.k
    by = [0] * L
    for s, _ in spages:
        by[s] += 1
    return dict(q=int(qi), recall=rec, cpages=sorted(cpages), spages=sorted(spages), rpages=sorted(rpages), exact=nexact,
                by=by)


def query(data, idx, args):
    t0 = time.time()
    meta = json.loads((data / "metadata.json").read_text())
    nq = meta["num_queries"]
    with Pool(args.procs, initializer=init, initargs=(data, idx, args)) as pool:
        out = pool.map(run_query, range(nq), chunksize=1)
    info = json.loads((idx / "info.json").read_text())
    D = info["D"]
    pl = plan(info, args)
    m1 = pl["stages"][0]
    rec = [o["recall"] for o in out]
    c = [len(o["cpages"]) for o in out]
    s2 = [len(o["spages"]) for o in out]
    r = [len(o["rpages"]) for o in out]
    batch = {}
    for Q in args.batch:
        tot = []
        for g in range(0, nq - Q + 1, Q):
            grp = out[g : g + Q]
            tot.append(sum(len(set().union(*[o[f] for o in grp])) for f in ("cpages", "spages", "rpages")) / Q)
        batch[Q] = round(float(np.mean(tot)), 1)
    print(json.dumps(dict(dataset=str(data), mode=args.mode, m1=m1, D=D, nprobe=0 if args.mode == "scan" else args.nprobe,
                          beta=args.beta, k=args.k, page=args.page, queries=nq, recall=round(float(np.mean(rec)), 4),
                          min_recall=round(float(np.min(rec)), 2), code_pages=round(float(np.mean(c)), 1),
                          stage2_pages=round(float(np.mean(s2)), 1), raw_pages=round(float(np.mean(r)), 1),
                          io=round(float(np.mean(c) + np.mean(s2) + np.mean(r)), 1),
                          exact=round(float(np.mean([o["exact"] for o in out])), 1), batch=batch,
                          eps=pl["eps"][0], stages=pl["stages"], calib=args.calib, rankj=pl["j"], level=round(pl["bp"], 6),
                          stage_pages=[round(float(np.mean(c)), 1)] + [round(float(np.mean([o["by"][s] for o in out])), 1)
                                                                       for s in range(1, len(pl["stages"]))],
                          io_rule=round(float(np.mean(c) + np.mean(s2) + np.mean([o["exact"] for o in out]) /
                                              max(1, args.page // (4 * info["d"]))), 1),
                          seconds=round(time.time() - t0, 1))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "ext", "query"])
    ap.add_argument("data", type=Path)
    ap.add_argument("idx", type=Path)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--page", type=int, default=4096)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--mode", choices=["pqr", "scan"], default="pqr")
    ap.add_argument("--m1", type=int, default=128)
    ap.add_argument("--nprobe", type=int, default=0)
    ap.add_argument("--stages", default="")
    ap.add_argument("--calib", choices=["bonf", "joint"], default="bonf")
    ap.add_argument("--rankj", type=int, default=0)
    ap.add_argument("--batch", type=lambda s: [int(v) for v in s.split(",")], default=[1, 10, 100])
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.data, a.idx, a.seed)
    elif a.cmd == "ext":
        ext(a.data, a.idx)
    else:
        query(a.data, a.idx, a)


if __name__ == "__main__":
    sys.exit(main())
