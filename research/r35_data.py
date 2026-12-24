"""Round 35 data: the out-of-distribution Text-to-Image set with 1,000 queries, t2i1m-ood-q1000.

Base: next-lsh/t2i1m-ood/base.bin (999,900 unit-length image embeddings, the same rows as t2i1m-id, so
out/rank/rank-t2i1m-id.bin applies), hard-linked into out/data/t2i1m-ood-q1000 on the host.
Queries: text queries of query.public.100K.fbin, rows 0..99 (the old test set, checked bit for bit) and 300..1199,
unit length as make_hidim.py (float64 norm, then float32). Rows 100..299 were the old validation set (t2i1m-oodval)
and are left out. run_r35.sh copies the first 1,200 rows of the fbin to out/data/raw/t2i_query_first1200.fbin.
The in-distribution side, t2i1m-id-q100: the 100 held-out image rows of t2i1m-id as queries over the same base.
Exact truth as r34.prep: the 300 closest IDs with float64 squared distances, ties broken by ID.

  python3 -I r35_data.py t2i|id      (calibration image, all job CPUs)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "out/data"
OUT = ROOT / "out/r35"
DEPTH = 300


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def exact(x, q, depth=DEPTH):
    """The depth closest rows of every query: float32 GEMM candidates, then float64 distances, ties by ID."""
    n, d = x.shape
    nq = len(q)
    qn = (q.astype(np.float64) ** 2).sum(1)
    best_d = np.full((nq, depth), np.inf, np.float32)
    best_i = np.zeros((nq, depth), np.int64)
    step = 65536
    for start in range(0, n, step):
        xb = np.asarray(x[start:start + step])
        xn = (xb.astype(np.float64) ** 2).sum(1).astype(np.float32)
        approx = xn[None, :] - 2 * (q @ xb.T) + qn[:, None].astype(np.float32)
        take = min(depth, approx.shape[1])
        part = np.argpartition(approx, take - 1, axis=1)[:, :take]
        cand_d = np.concatenate([best_d, np.take_along_axis(approx, part, 1)], 1)
        cand_i = np.concatenate([best_i, part + start], 1)
        keep = np.argpartition(cand_d, depth - 1, axis=1)[:, :depth]
        best_d = np.take_along_axis(cand_d, keep, 1)
        best_i = np.take_along_axis(cand_i, keep, 1)
    exact_i = np.zeros((nq, depth), np.int64)
    exact_d = np.zeros((nq, depth), np.float64)
    worst = np.inf
    for i in range(nq):
        ids = np.sort(best_i[i])
        diff = x[ids].astype(np.float64) - q[i].astype(np.float64)
        d2 = (diff * diff).sum(1)
        order = np.lexsort((ids, d2))
        exact_i[i], exact_d[i] = ids[order], d2[order]
        margin = float(best_d[i].max()) - exact_d[i, 99]
        worst = min(worst, margin / max(exact_d[i, 99], 1e-12))
        if not margin > 1e-3 * exact_d[i, 99]:
            raise SystemExit(f"margin too small at query {i}: {margin}")
    return exact_i, exact_d, worst


def make(ds, q, source, old_set):
    """Queries q over the shared T2I base: write queries, truth, metadata and the prep record of set ds."""
    dst = DATA / ds
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / f"{ds}-prep.json").exists() and (dst / "exact.npz").exists():
        return
    n, d = 999900, 200
    nq = len(q)
    if (dst / "base.bin").stat().st_size != n * d * 4:
        raise SystemExit("base link")
    old = np.fromfile(Path("/nl") / old_set / "queries.bin", "<f4").reshape(-1, d)
    if not np.array_equal(q[:len(old)], old):
        raise SystemExit(f"first queries differ from {old_set}")
    q.tofile(dst / "queries.bin")
    x = np.memmap(dst / "base.bin", "<f4", mode="r", shape=(n, d))
    exact_i, exact_d, worst = exact(x, q)
    gt = np.zeros((nq, 100, 2), "<u4")
    gt[:, :, 0] = np.sqrt(exact_d[:, :100]).astype("<f4").view("<u4")
    gt[:, :, 1] = exact_i[:, :100]
    gt.tofile(dst / "ground_truth.bin")
    np.savez(dst / "exact.npz", ids=exact_i.astype("<i4"), d2=exact_d)
    old_gt = np.fromfile(Path("/nl") / old_set / "ground_truth.bin", "<u4").reshape(-1, 100, 2)[:, :50, 1]
    differ = [i for i in range(len(old_gt)) if set(old_gt[i]) != set(exact_i[i, :50])]
    ties = {k: int(sum((exact_d[i] == exact_d[i, k - 1]).sum() > 1 for i in range(nq))) for k in (1, 10, 50, 100)}
    meta = dict(source=source, num_points_in_base=n, num_dimensions=d, num_queries=nq, k=100, metric="euclidean")
    (dst / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    info = dict(first_top50_differs=differ, queries_with_cutoff_ties=ties, worst_relative_margin=worst,
                base_sha256=sha(dst / "base.bin"), id_base_sha256=sha(Path("/nl/t2i1m-id/base.bin")),
                hashes={f: sha(dst / f) for f in ("queries.bin", "ground_truth.bin", "exact.npz", "metadata.json")})
    if info["base_sha256"] != info["id_base_sha256"]:
        raise SystemExit("the base differs from t2i1m-id, the rank file does not apply")
    (OUT / f"{ds}-prep.json").write_text(json.dumps(info, indent=2) + "\n")
    print(ds, "prepared, old top-50 sets differ on", differ, "ties", ties, "margin", worst, flush=True)


def t2i():
    d = 200
    raw = DATA / "raw/t2i_query_first1200.fbin"
    rn, rd = (int(v) for v in np.fromfile(raw, "<i4", count=2))
    if rd != d or rn < 1200:
        raise SystemExit(f"fbin header {rn} {rd}")
    allq = np.fromfile(raw, "<f4", offset=8, count=1200 * d).reshape(1200, d)
    a = allq[np.r_[0:100, 300:1200]].astype(np.float64)
    q = (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)
    make("t2i1m-ood-q1000", q, "t2i1m-ood base.bin, query.public.100K.fbin rows 0..99 and 300..1199, unit length",
         "t2i1m-ood")


def id_():
    q = np.fromfile(Path("/nl/t2i1m-id/queries.bin"), "<f4").reshape(100, 200)
    make("t2i1m-id-q100", q, "t2i1m-id base.bin and its 100 held-out base rows as queries", "t2i1m-id")


if __name__ == "__main__":
    {"t2i": t2i, "id": id_}[sys.argv[1]]()
