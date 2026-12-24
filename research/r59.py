"""Round 59 (timed, Centaurus): GIST1M in one exclusive job (run_r59.sh). The frozen design against its rivals at
k = 50, as round 54 did on T2I and LAION, and the frozen design at k = 10 and k = 100 at the error budget of the
official PQR T1 mode (each neighbour missed with probability at most 0.01 / k), which the same job reruns.

    python3 -I r59.py setup                 the set gist1m-r59: links to the round 34 data and rival indexes
    python3 -I r59.py rule                  the round 31 rank rule on the GIST1M base (r54.rule), timed
    python3 -I r59.py stlsh <seeds>         k = 50, the round 54 plans (50,000 to 1,000 ppm)
    python3 -I r59.py stlshk <k> <seeds>    k = 10 (10,000, 3,000, 1,000 ppm) or k = 100 (10,000, 1,000, 100 ppm)
    python3 -I r59.py pqr                   the PQR port over the round 54 grid
    python3 -I r59.py hnsw <M>              HNSW over its ef grid
    python3 -I r59.py anchor <label>        the drift anchors of round 54 (STLSH, PQR port, HNSW M = 32)
    python3 -I r59.py summary               (calibration image) out/r59/summary.md

The set gist1m-r59 is the 1,000-query GIST1M set of round 34 (out/data/gist1m-q1000) under a new name, so that the
round 34 results of the rivals are not skipped as already done. Its data folder and the saved rival indexes are links
to the round 34 ones. The frozen design is r54's: the rank rule, M = 2048 (the M rule), --q8 1, --order-exact 1,
no shift. Warm rows are 64 ceil((k + 1) / 64): 64 at k = 10 and 50, 128 at k = 100. Tables are the round 53 ones
plus count192-100 (tables59/table59.cc) and depth192-100 (r51_depth.py) in out/diag/r59/tables.
"""
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r32
import r34
import r54
from r34 import OUT, TMP, check, folder, load

SET, BASE = "gist1m-r59", "gist1m-q1000"
R59 = ROOT / "out/r59"
TABLES = ROOT / "out/diag/r59/tables"
RANK_FILE, PAGE, BASIS = ROOT / "out/rank/rank-gist1m.bin", 16384, ROOT / "out/diag/r32/gist1m-100.V"
KLEVELS = {10: (10000, 3000, 1000), 100: (10000, 1000, 100)}
LIB_CASES = ("rabitq-ivf-5", "rabitq-ivf-9", "rabitq-ivf-raw", "rabitq-symqg-raw", "faiss-ivfpqfs")
r34.SETS[SET] = dict(r34.SETS[BASE])


def where(ds):
    """r54.where for GIST1M (r54 knows the small sets and the T2I and VIBE sources only)."""
    check(ds == SET, ds)
    return folder(ds), RANK_FILE, PAGE, BASIS, 2048, OUT


r54.where = where
r54.TABLES = TABLES


def setup():
    """Links: the data folder and the rival indexes of round 34 under the new set name. Idempotent."""
    links = [(folder(SET), BASE)]
    links += [(TMP / f"{SET}-{c}.index", f"{BASE}-{c}.index") for c in LIB_CASES]
    links += [(TMP / "ads" / SET, BASE)]
    for dst, target in links:
        check((dst.parent / target).exists(), (dst, target))
        if dst.is_symlink():
            check(os.readlink(dst) == target, dst)
        else:
            check(not dst.exists(), dst)
            dst.symlink_to(target)
    meta = load(folder(SET) / "metadata.json")
    check(meta["num_queries"] == 1000 and meta["num_points_in_base"] == 1000000, meta)
    for m in (32, 64):
        check((r34.KEEP / f"gist1m-100-hnsw-{m}.index").is_file(), m)
    check((r34.KEEP / "gist1m-100-pqr-7" / "info.json").is_file(), "pqr index")
    for p in (50000, 20000, 10000, 5000, 3000, 1000, 100):
        check((TABLES / f"count192-{p}.bin").exists() and (TABLES / f"depth192-{p}.txt").exists(), p)
    print("setup ok", flush=True)


def stlshk(k, seeds):
    """The frozen design at k = 10 or 100, one run per bank, plans at KLEVELS[k] in a shuffled order per bank."""
    k = int(k)
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    pca = r54.rule(SET)["rank"]
    kind, tag = ("count", "E") if pca else ("depth", "L")
    warm = 64 * ((k + 64) // 64)
    seeds = list(map(int, seeds.split(",")))
    old = r34.K
    r34.K = k  # r54.stlsh_once passes --k r34.K
    try:
        for seed in seeds:
            rows = [f"{tag}2048-{p} {kind} 2048 192 {p} {warm} 0 0 0 2 8 3\n" for p in KLEVELS[k]]
            random.Random(seed).shuffle(rows)
            r54.stlsh_once(SET, seed, seeds[0], rows, f"{SET}-stlsh-k{k}-{seed}", raw)
    finally:
        r34.K = old


# ---------------------------------------------------------------------------------------------------- summary
def summary():
    """k = 50: per target, STLSH (frozen plan at alpha = 1 - target) and each rival's fastest setting on the test
    answers (GIST1M has no separate tuning queries, so this pick favours the rivals). k = 10 and 100: STLSH per level.
    Anchors: start against end. Times are the median of the three passes of a query, then mean, median and p99."""
    import numpy as np
    import summarize_r34 as S
    import summarize_r54 as T
    out = [f"# Round 59: GIST1M ({SET}, 1,000 queries)", ""]
    # anchors
    out += ["## Anchors (mean ms, start -> end)", ""]
    for m in ("stlsh", "pqr", "hnsw"):
        res = []
        for label in ("start", "end"):
            per = {}
            path = r54.R54 / "anchors" / f"{SET}-{label}-{m}.jsonl"
            if not path.exists():
                continue
            for r in S.rows(path):
                if "plan" in r and "ms" in r:
                    per.setdefault(r["plan"], {}).setdefault(r["q"], []).append(r["ms"])
            res.append({p: float(np.mean([np.median(v) for v in qs.values()])) for p, qs in per.items()})
        if len(res) == 2:
            out.append(f"- {m}: " + ", ".join(f"{p} {res[0][p]:.3f} -> {res[1][p]:.3f} ({res[1][p] / res[0][p] - 1:+.1%})"
                                               for p in sorted(res[0])))
    out.append("")
    # k = 50
    score, nq = S.scorer(SET)
    st, nbanks = T.stlsh(SET, score, nq)
    found = T.rivals(SET, score, nq)
    rng = np.random.default_rng(T.SEED)
    for target, ppm in T.TARGETS.items():
        ms, rec = st[target]
        out += [f"## k = 50, target {target} (alpha = {ppm / 1e6:g})", "",
                f"STLSH ({nbanks} banks): recall {rec.mean():.5f}, below {(rec < target).mean():.4f}, all 50 "
                f"{(rec == 1).mean():.4f}, ms mean {ms.mean():.3f}, median {np.median(ms):.3f}, p99 "
                f"{np.percentile(ms, 99):.3f}", "",
                "| method | setting | recall \\| below \\| mean ms \\| median \\| p99 | STLSH / rival [95%] |",
                "|---|---|---|---|"]
        st_q = ms.mean(0)
        for method in sorted(found):
            allowed = set(found[method])
            if method == "PQR":
                allowed = {p for p in allowed if f"-b{ppm / 1e6:g}-" in p}
            p = T.fastest(found[method], target, allowed)
            if p is None:
                best = max(found[method].values(), key=lambda v: v[2].mean())[2].mean()
                out.append(f"| {method} | unmet (best recall {best:.5f}) | | |")
                continue
            v = found[method][p]
            lo, hi = T.interval(st_q, v[0], rng)
            out.append(f"| {method} | {p} | {v[2].mean():.5f} \\| {(v[2] < target).mean():.3f} \\| "
                       f"{v[0].mean():.3f} \\| {np.median(v[0]):.3f} \\| {np.percentile(v[0], 99):.3f} | "
                       f"{st_q.mean() / v[0].mean():.3f} [{lo:.3f}, {hi:.3f}] |")
        out.append("")
    # k = 10 and 100
    z = np.load(folder(SET) / "exact.npz")
    ids, d2 = z["ids"], z["d2"]
    for k in KLEVELS:
        strict = [set(map(int, ids[i][d2[i] < d2[i, k - 1]])) for i in range(len(ids))]
        tied = [set(map(int, ids[i][d2[i] == d2[i, k - 1]])) for i in range(len(ids))]
        files = sorted((OUT / "raw").glob(f"{SET}-stlsh-k{k}-*.jsonl"))
        if not files:
            continue
        out += [f"## k = {k} (STLSH, {len(files)} banks)", "",
                "| level (ppm) | recall | below 1 - alpha | all k | mean ms | median ms | p99 ms |", "|---|---|---|---|---|---|---|"]
        per = {}
        for f in files:
            for r in S.rows(f):
                if "plan" not in r:
                    continue
                a = per.setdefault(r["plan"], {}).setdefault((f.stem, r["q"]), dict(ms=[], ids=None))
                a["ms"].append(r["ms"])
                if a["ids"] is None:
                    a["ids"] = r["ids"]
                check(a["ids"] == r["ids"], (f, r["plan"], r["q"]))
        for plan in sorted(per, key=lambda p: -int(p.split("-")[1])):
            ppm = int(plan.split("-")[1])
            ms = np.array([np.median(v["ms"]) for v in per[plan].values()])
            rec = []
            for (_, q), v in per[plan].items():
                got = set(v["ids"])
                rec.append((len(got & strict[q]) + min(len(got & tied[q]), k - len(strict[q]))) / k)
            rec = np.array(rec)
            out.append(f"| {ppm} | {rec.mean():.5f} | {(rec < 1 - ppm / 1e6).mean():.4f} | {(rec == 1).mean():.4f} | "
                       f"{ms.mean():.3f} | {np.median(ms):.3f} | {np.percentile(ms, 99):.3f} |")
        out.append("")
    text = "\n".join(out) + "\n"
    R59.mkdir(parents=True, exist_ok=True)
    (R59 / "summary.md").write_text(text)
    print(text)


def main(action, *args):
    if action == "summary":
        return summary()
    for part in ("raw", "logs"):
        (OUT / part).mkdir(parents=True, exist_ok=True)
    for d in (TMP, r54.R54, r54.WORK, R59):
        d.mkdir(parents=True, exist_ok=True)
    r32.JOB = os.environ.get("SLURM_JOB_ID", "local")
    r32.THREADS = r54.THREADS
    if action != "setup":
        meta = load(folder(SET) / "metadata.json")
        check(meta["num_queries"] == r34.SETS[SET]["nq"] and meta["num_points_in_base"] == r34.SETS[SET]["n"], meta)
    {"setup": setup, "rule": lambda: r54.rule(SET), "stlsh": lambda seeds: r54.stlsh(SET, seeds),
     "stlshk": stlshk, "pqr": lambda: r54.pqr(SET), "hnsw": lambda m: r34.hnsw(SET, int(m)),
     "anchor": lambda label: r54.anchor(SET, label)}[action](*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
