"""Round 34: the measurement protocol that both baseline reviews asked for (consult/baselines/plan.md), first on
GIST1M with its 1,000 official queries. The base set is unchanged, so the round 33 rank file, PCA basis, HNSW indexes
and PQR index are reused, and the first 100 queries are the old ones.

Changes against rounds 32 and 33:
  - 1,000 queries instead of 100.
  - Exact float64 truth to depth 300, so that recall can also be scored with ties at the cutoff (tie-aware recall:
    every point strictly closer than the k-th distance must be found, and points at exactly the k-th distance may
    replace each other).
  - The STLSH bank holds exactly the 2,048 directions it uses (round 33 stored 3,072).
  - Frozen operating points: alpha = beta = 1 - target, rounded down to the nearest inverse table, besides the
    usual frontier over the whole grid.

Actions (each runs inside one exclusive job, see run_r34.sh):
  prep <set>                 calibration image: queries, exact truth, ties (numpy)
  stlsh <set> <tag> <seeds>  project image: STLSH timing, one run per bank seed
  hnsw <set> <M>             project image: HNSW search with the kept index
  pqr <set>                  project image: PQR search with the kept index
"""
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r31
import r32
from r31 import check, csv, four, lines, load, parse, save, sha, timed

OUT = ROOT / "out/r34"
TMP = ROOT / "out/diag/r34"
DATA = ROOT / "out/data"
KEEP = ROOT / "out/diag/r33/keep"
r31.OUT, r31.TMP = OUT, TMP
r32.OUT, r32.TMP = OUT, TMP
SETS = {"gist1m-q1000": dict(src="gist1m", n=1000000, d=960, page=16384, nq=1000,
                              raw="out/data/raw/gist_query.fvecs")}
PPM = (50000, 20000, 10000, 3000, 1000, 200)
DEPTH = 300
K = 50


def folder(ds):
    return DATA / ds


def prep(ds):
    """Write queries.bin, ground_truth.bin (100 closest, (distance, id), ties broken by ID), metadata.json and
    exact.npz (the 300 closest IDs with float64 squared distances) next to a hard link of the base set."""
    import numpy as np
    s = SETS[ds]
    n, d, nq = s["n"], s["d"], s["nq"]
    dst = folder(ds)
    if (OUT / f"{ds}-prep.json").exists() and (dst / "exact.npz").exists():
        return
    check((dst / "base.bin").stat().st_size == n * d * 4, "base link")
    raw = np.fromfile(ROOT / s["raw"], "<f4").reshape(-1, d + 1)
    check(np.all(raw[:, 0].view("<i4") == d) and len(raw) >= nq, "fvecs header")
    q = np.ascontiguousarray(raw[:nq, 1:])
    old = np.fromfile(Path("/nl") / s["src"] / "queries.bin", "<f4").reshape(100, d)
    check(np.array_equal(q[:100], old), "first 100 queries differ from the old set")
    q.tofile(dst / "queries.bin")
    x = np.memmap(dst / "base.bin", "<f4", mode="r", shape=(n, d))
    qn = (q.astype(np.float64) ** 2).sum(1)
    best_d = np.full((nq, DEPTH), np.inf, np.float32)
    best_i = np.zeros((nq, DEPTH), np.int64)
    step = 65536
    for start in range(0, n, step):
        xb = np.asarray(x[start:start + step])
        xn = (xb.astype(np.float64) ** 2).sum(1).astype(np.float32)
        approx = xn[None, :] - 2 * (q @ xb.T) + qn[:, None].astype(np.float32)
        take = min(DEPTH, approx.shape[1])
        part = np.argpartition(approx, take - 1, axis=1)[:, :take]
        cand_d = np.concatenate([best_d, np.take_along_axis(approx, part, 1)], 1)
        cand_i = np.concatenate([best_i, part + start], 1)
        keep = np.argpartition(cand_d, DEPTH - 1, axis=1)[:, :DEPTH]
        best_d = np.take_along_axis(cand_d, keep, 1)
        best_i = np.take_along_axis(cand_i, keep, 1)
    exact_i = np.zeros((nq, DEPTH), np.int64)
    exact_d = np.zeros((nq, DEPTH), np.float64)
    worst_margin = np.inf
    for i in range(nq):
        ids = best_i[i]
        diff = x[np.sort(ids)].astype(np.float64) - q[i].astype(np.float64)
        d2 = (diff * diff).sum(1)
        ids = np.sort(ids)
        order = np.lexsort((ids, d2))
        exact_i[i], exact_d[i] = ids[order], d2[order]
        # Points outside the candidates have approximate distance at least the largest candidate's. The float32
        # error is far below this margin, so the exact 100 closest (and all ties at the 100th) are inside.
        margin = float(best_d[i].max()) - exact_d[i, 99]
        worst_margin = min(worst_margin, margin / max(exact_d[i, 99], 1e-12))
        check(margin > 1e-3 * exact_d[i, 99], (ds, i, margin))
    gt = np.zeros((nq, 100, 2), "<u4")
    gt[:, :, 0] = np.sqrt(exact_d[:, :100]).astype("<f4").view("<u4")
    gt[:, :, 1] = exact_i[:, :100]
    gt.tofile(dst / "ground_truth.bin")
    np.savez(dst / "exact.npz", ids=exact_i.astype("<i4"), d2=exact_d)
    old_gt = np.fromfile(Path("/nl") / s["src"] / "ground_truth.bin", "<u4").reshape(100, 100, 2)[:, :K, 1]
    differ = [i for i in range(100) if set(old_gt[i]) != set(exact_i[i, :K])]
    ties = {k: int(sum((exact_d[i] == exact_d[i, k - 1]).sum() > 1 for i in range(nq))) for k in (1, 10, 50, 100)}
    save(dst / "metadata.json", dict(source=f"{s['src']} base.bin, {s['raw']} first {nq}", num_points_in_base=n,
                                     num_dimensions=d, num_queries=nq, k=100, metric="euclidean"))
    save(OUT / f"{ds}-prep.json", dict(first100_top50_differs=differ, queries_with_cutoff_ties=ties,
                                      worst_relative_margin=worst_margin,
                                      hashes={f: sha(dst / f) for f in ("queries.bin", "ground_truth.bin",
                                                                        "exact.npz", "metadata.json")}))
    print(ds, "prepared, old top-50 sets differ on", differ, "ties", ties, flush=True)


def stlsh(ds, tag, seeds):
    s = SETS[ds]
    for seed in map(int, seeds.split(",")):
        name = f"{ds}-stlsh-{tag}-{seed}"
        dst = OUT / "raw" / f"{name}.jsonl"
        if dst.exists():
            continue
        rows = [f"m2048-{p}-v2-f2 count 2048 192 {p} 64 0 0 0 2 2\n" for p in PPM]
        random.Random(seed).shuffle(rows)
        plan = TMP / f"plan-{name}"
        plan.write_text("".join(rows))
        part = TMP / f"{name}.part"
        text, cost = r32.run(name, [ROOT / "stlsh_r33", folder(ds), "--rank", ROOT / f"out/rank/rank-{s['src']}.bin",
                                    "--page", s["page"], "--center", 1, "--order-plan", plan,
                                    "--order-basis", ROOT / f"out/diag/r32/{s['src']}-100.V",
                                    "--order-tables", ROOT / "out/diag/r31/tables", "--savebank", TMP / "bank",
                                    "--build-threads", len(os.sched_getaffinity(0)), "--M", 2048, "--pca", 0,
                                    "--seed", seed, "--k", K, "--check", 10 if seed == 201 else 2,
                                    "--order-passes", 3, "--order-version", 33, "--out", part],
                             len(os.sched_getaffinity(0)))
        err = OUT / "logs" / f"{name}.txt"
        check(not err.exists() or "order test failed" not in err.read_text(), name)
        meta, *body = lines(part)
        check(meta["n"] == s["n"] and len(body) == len(PPM) * 3 * s["nq"], (name, len(body)))
        save(OUT / f"{name}.json", dict(meta=meta, cost=cost, bank_sha256=sha(TMP / "bank")))
        part.replace(dst)


def hnsw(ds, m):
    s = SETS[ds]
    exact = load_exact(ds)
    index = KEEP / f"{s['src']}-100-hnsw-{m}.index"
    check(index.is_file(), index)
    name = f"{ds}-hnsw-{m}"
    dst = OUT / "raw" / f"{name}.jsonl"
    if dst.exists():
        return
    out = []
    for efs in ([50, 80, 100, 128, 160, 200, 256, 320, 400, 512], [640, 800, 1024, 1280, 1600, 2048],
                [2560, 3200, 4000, 5120], [6400, 8000, 12800]):
        text, cost = r32.run(f"{name}-{efs[0]}", [ROOT / "hnsw_time_r31", "search", "--data", folder(ds),
                             "--index", index, "--ef", csv(four(efs)), "--passes", 1, "--answers", 1,
                             "--k", K, "--out", "/dev/null"], 1)
        blocks = timed(parse(text, four(efs)))
        check(all(len(b) == s["nq"] for b in blocks), name)
        for j, b in enumerate(blocks):
            for r in b:
                out.append(dict(plan=f"M{m}-ef{efs[j // 3]}", rep=j % 3, q=r["q"], ms=r["ms"], ids=r["ids"]))
        last = blocks[-3:]
        if min(canonical(exact, last[0])) >= 0.9995:
            break
    with dst.open("w") as f:
        for r in out:
            print(json.dumps(r), file=f)
    save(OUT / f"{name}.json", dict(index=str(index), index_bytes=index.stat().st_size))


def pqr(ds, saved=None):
    """saved: a prefix whose -stdout.txt and -native.jsonl hold an earlier run of the same grid (job 1590 timed
    PQR and then stopped at a grid check that expected a prefix the index does not have)."""
    s = SETS[ds]
    idx = KEEP / f"{s['src']}-100-pqr-7"
    check((idx / "info.json").is_file(), idx)
    name = f"{ds}-pqr"
    dst = OUT / "raw" / f"{name}.jsonl"
    if dst.exists():
        return
    info = load(idx / "info.json")
    dim = info["D"]
    # the stage-1 prefixes the index was built with, then one stage of all D bits
    m1, beta, probes = [m for m in info["prefixes"] if m < dim] + [0], [.01, .003, .001, .0001], [0, 1]
    grid = [(a or dim, b, c) for a in m1 for b in beta for c in probes]
    if saved:
        text, cost = Path(saved + "-stdout.txt").read_text(), dict(recovered_from=saved)
        native = lines(Path(saved + "-native.jsonl"))
    else:
        stats = TMP / "pqr.jsonl"
        stats.write_text("")
        text, cost = r32.run(name, [ROOT / "pqr_time_r31", "--data", folder(ds), "--idx", idx, "--passes", 3,
                                    "--answers", 1, "--beta", csv(beta), "--m1", csv(m1), "--nprobe", csv(probes),
                                    "--page", s["page"], "--scan", 0, "--out", stats, "--warm", 1, "--oracle", 0], 1)
        native = lines(stats)
    check([(r["m1"], r["beta"], r["nprobe"]) for r in native] == grid, name)
    with dst.open("w") as f:
        for line in text.splitlines():
            mark, i, *v = line.split()
            if mark != "R31":
                continue
            m, b, p = grid[int(i)]
            print(json.dumps(dict(plan=f"m{m}-b{b}-p{p}", rep=int(v[0]), q=int(v[1]), ms=float(v[2]),
                                  checked=int(v[3]), ids=list(map(int, v[4:])))), file=f)
    save(OUT / f"{name}.json", dict(cost=cost, native=native))


def load_exact(ds):
    # The project image has no NumPy: read the top K of ground_truth.bin with the array module.
    from array import array
    a = array("I")
    with (folder(ds) / "ground_truth.bin").open("rb") as f:
        a.frombytes(f.read())
    return [set(a[(i * 100 + j) * 2 + 1] for j in range(K)) for i in range(len(a) // 200)]


def canonical(exact, block):
    return [len(exact[r["q"]].intersection(r["ids"])) / K for r in block]


def main(action, *args):
    for part in ("raw", "logs"):
        (OUT / part).mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    r32.JOB = os.environ.get("SLURM_JOB_ID", "local")
    {"prep": prep, "stlsh": stlsh, "hnsw": lambda ds, m: hnsw(ds, int(m)), "pqr": pqr}[action](*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
