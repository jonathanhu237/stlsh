"""Round 54 data: fresh text queries for T2I and LAION, never used in rounds 1 to 53.

LAION and T2I influenced design decisions through their old test queries, so the round 54 comparison uses new
queries from the same files (asked for by the review of the experiment plan).

T2I: rows 1200..12199 of query.public.100K.fbin (rounds 35 to 53 used rows 0..1199). run_r54.sh copies them on the
host to out/data/raw/t2i_query_rows1200_12199.f32 (raw float32, 11,000 x 200).
  t2i1m-test-q10000   rows 1200..11199, the test set (at least 10,000 queries for the decisive T2I result)
  t2i1m-val-q1000     rows 11200..12199, the validation set on which the rivals pick their settings
  t2i1m-anchor-q1000  rows 1200..2199, the first 1,000 test queries: the drift anchors, and the rivals that rounds
                      35 to 46 found slower than STLSH at every target even with settings picked on the test answers
LAION: rows 1000..1999 of the VIBE "learn" text queries (rounds 43 to 53 used the 1,000 "test" rows and learn rows
0..999), copied on the host to out/data/raw/laion_learn_rows1000_1999.f32 (raw float32, 1,000 x 512).
  laion1m-test-q1000  the test set; laion1m-learn-q1000 (learn rows 0..999, round 43) stays the validation set
Queries are made unit length as in rounds 35 and 43 (float64 norm, then float32). The base is hard-linked from the
set of round 35 or 43, so the rank files, PCA bases and rival indexes of those rounds apply. Exact truth as in
r35_data.exact: the 300 closest IDs with float64 squared distances, ties broken by ID.

  python3 -I r54_data.py t2i|laion      (calibration image, all job CPUs)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from r35_data import exact, sha  # noqa: E402

DATA = ROOT / "out/data"
OUT = ROOT / "out/r54"


def unit(a):
    a = a.astype(np.float64)
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)


def fresh(new, old, label):
    """Count new queries equal to an old query or to another new query (both are reported, none is expected)."""
    seen = {r.tobytes() for r in old}
    again = sum(r.tobytes() in seen for r in new)
    inner = len(new) - len({r.tobytes() for r in new})
    print(label, "equal to an old query:", again, "repeated inside:", inner, flush=True)
    return dict(equal_to_old=int(again), repeated=int(inner))


def make(ds, q, source, base_set, n, d, checks):
    dst = DATA / ds
    record = OUT / f"{ds}-prep.json"
    if record.exists() and (dst / "exact.npz").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    base = dst / "base.bin"
    if not base.exists():
        os.link(DATA / base_set / "base.bin", base)
    if base.stat().st_size != n * d * 4 or not os.path.samefile(base, DATA / base_set / "base.bin"):
        raise SystemExit(f"{ds}: base link")
    nq = len(q)
    q.tofile(dst / "queries.bin")
    x = np.memmap(base, "<f4", mode="r", shape=(n, d))
    exact_i, exact_d, worst = exact(x, q)
    gt = np.zeros((nq, 100, 2), "<u4")
    gt[:, :, 0] = np.sqrt(exact_d[:, :100]).astype("<f4").view("<u4")
    gt[:, :, 1] = exact_i[:, :100]
    gt.tofile(dst / "ground_truth.bin")
    np.savez(dst / "exact.npz", ids=exact_i.astype("<i4"), d2=exact_d)
    ties = {k: int(sum((exact_d[i] == exact_d[i, k - 1]).sum() > 1 for i in range(nq))) for k in (1, 10, 50, 100)}
    meta = dict(source=source, num_points_in_base=n, num_dimensions=d, num_queries=nq, k=100, metric="euclidean")
    (dst / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    info = dict(source=source, base_set=base_set, queries_with_cutoff_ties=ties, worst_relative_margin=worst,
                fresh=checks, hashes={f: sha(dst / f) for f in ("queries.bin", "ground_truth.bin", "exact.npz",
                                                                 "metadata.json")})
    OUT.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(info, indent=2) + "\n")
    print(ds, "prepared, ties", ties, "margin", worst, flush=True)


def t2i():
    n, d = 999900, 200
    raw = np.fromfile(DATA / "raw/t2i_query_rows1200_12199.f32", "<f4")
    if raw.size != 11000 * d:
        raise SystemExit(f"t2i raw size {raw.size}")
    q = unit(raw.reshape(11000, d))
    first = DATA / "raw/t2i_query_first1200.fbin"
    rn, rd = (int(v) for v in np.fromfile(first, "<i4", count=2))
    if rd != d or rn < 1200:  # the copy keeps the header of the whole file (100,000 rows)
        raise SystemExit(f"fbin header {rn} {rd}")
    old = unit(np.fromfile(first, "<f4", offset=8, count=1200 * d).reshape(1200, d))
    checks = fresh(q, old, "t2i rows 1200..12199 against rows 0..1199")
    src = "query.public.100K.fbin rows {}, unit length, over the t2i1m-ood base"
    make("t2i1m-test-q10000", q[:10000], src.format("1200..11199"), "t2i1m-ood-q1000", n, d, checks)
    make("t2i1m-val-q1000", q[10000:], src.format("11200..12199"), "t2i1m-ood-q1000", n, d, checks)
    make("t2i1m-anchor-q1000", q[:1000], src.format("1200..2199 (the first 1,000 test queries)"),
         "t2i1m-ood-q1000", n, d, checks)
    test = np.load(DATA / "t2i1m-test-q10000/exact.npz")
    anchor = np.load(DATA / "t2i1m-anchor-q1000/exact.npz")
    if not np.array_equal(test["ids"][:1000], anchor["ids"]):
        raise SystemExit("anchor truth differs from the first 1,000 test queries")


def laion():
    n, d = 1000348, 512
    raw = np.fromfile(DATA / "raw/laion_learn_rows1000_1999.f32", "<f4")
    if raw.size != 1000 * d:
        raise SystemExit(f"laion raw size {raw.size}")
    q = unit(raw.reshape(1000, d))
    old = np.concatenate([np.fromfile(DATA / s / "queries.bin", "<f4").reshape(-1, d)
                          for s in ("laion1m-ood-q1000", "laion1m-learn-q1000")])
    checks = fresh(q, old, "laion learn rows 1000..1999 against test rows and learn rows 0..999")
    make("laion1m-test-q1000", q, "laion-clip-512-normalized.hdf5 learn rows 1000..1999, unit length",
         "laion1m-ood-q1000", n, d, checks)


if __name__ == "__main__":
    {"t2i": t2i, "laion": laion}[sys.argv[1]]()
