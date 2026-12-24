"""Round 44: the speed of STLSH on hard text queries, with the same answers as round 43.

    python3 -I r44.py <set> <seeds> <variant> [<variant> ...]

A variant is extra arguments of stlsh_r44 (and environment). Every variant runs the two split plans of round 43 for
the targets 0.99 and 0.999 (rows of r35.NEW), three timed passes after the diagnostic pass, on one bank per seed.
The variants change only prefetching, the heap's page size or how the candidates are sorted, so their answers, checked
rows and tested rows must equal the base variant's, and base must equal round 43 (stlsh_r43 on the same seed).
summarize_r44.py checks both.
Writes out/r44/raw/<set>-<variant>-<seed>.jsonl.
"""
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r32
import r34
import r35
import r43
from r34 import TMP, check, folder, lines, save, sha

EXE = ROOT / "stlsh_r44"
OUT = ROOT / "out/r44"
PLANS = [r for r in r35.NEW if r.split()[0] in ("m2048-5000-v2-f8-k3-s5000-l5", "m2048-500-v2-f8-k3-s500-l5")]
HUGE = dict(GLIBC_TUNABLES="glibc.malloc.hugetlb=1")
VARIANTS = {
    "base": ([], {}),                                   # pf_sig 8, pf_row 0: what stlsh_r43 does
    "s16": (["--pf-sig", 16], {}),
    "r1": (["--pf-row", 1], {}),
    "r1s16": (["--pf-row", 1, "--pf-sig", 16], {}),
    "r1s32": (["--pf-row", 1, "--pf-sig", 32], {}),
    "p6a": (["--p6", 4096], {}),                       # two-part candidate sort, first part at least 4,096 rows
    "p6b": (["--p6", 16384], {}),
    "r1s16p6a": (["--pf-row", 1, "--pf-sig", 16, "--p6", 4096], {}),
    "hp": ([], HUGE),
    "r1s16hp": (["--pf-row", 1, "--pf-sig", 16], HUGE),
    "base2": ([], {}),                                  # base again at the end, for drift
}


def where(src):
    """rank file, page size and basis prefix of a source: T2I as in r35.py, the VIBE sets as in r43.py"""
    if src == "t2i1m":
        return r35.RANK, r35.PAGE, r35.BASIS
    r43.setup(src)
    return r43.RANK, r43.PAGE, r43.BASIS


def run(ds, seed, variant):
    extra, env = VARIANTS[variant]
    rank, page, basis = where(r34.SETS[ds]["src"])
    s = r34.SETS[ds]
    name = f"{ds}-{variant}-{seed}"
    dst = OUT / "raw" / f"{name}.jsonl"
    if dst.exists():
        return
    rows = list(PLANS)
    random.Random(seed).shuffle(rows)
    plan = TMP / f"plan-r44-{name}"
    plan.write_text("".join(rows))
    part = TMP / f"r44-{name}.part"
    text, cost = r32.run(f"r44-{name}", [EXE, folder(ds), "--rank", rank, "--page", page, "--center", 1,
                                         "--order-plan", plan, "--order-basis", basis,
                                         "--order-tables", r43.TABLES, "--savebank", TMP / "bank",
                                         "--build-threads", r43.THREADS, "--M", 2048, "--pca", 0, "--seed", seed,
                                         "--k", r34.K, "--check", 2, "--order-passes", 3, "--order-version", 33,
                                         "--order-exact", 1, *extra, "--out", part], r43.THREADS, **env)
    err = r32.OUT / "logs" / f"r44-{name}.txt"
    check(not err.exists() or "order test failed" not in err.read_text(), name)
    meta, *body = lines(part)
    check(meta["n"] == s["n"] and meta["rank"] == 0 and len(body) == len(rows) * 3 * s["nq"], (name, len(body)))
    save(OUT / f"{name}.json", dict(meta=meta, cost=cost, env=env, extra=extra, bank_sha256=sha(TMP / "bank")))
    part.replace(dst)


if __name__ == "__main__":
    ds, seeds, *variants = sys.argv[1:]
    if ds.startswith(tuple(r43.SOURCES)):
        r43.setup(ds.split("-")[0])
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    r32.JOB = os.environ.get("SLURM_JOB_ID", "local")  # as r43.main: r32.run refuses to run without it
    for seed in map(int, seeds.split(",")):
        for v in variants:
            run(ds, seed, v)
