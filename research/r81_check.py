"""Round 81 on aquila (untimed): a query that picks 192 signs chooses them among the first 2,048 directions, one that picks 384 among 4,096.

    python3 -I r81_check.py <folder> <set> <seed> [queries checked against the scalar reference]

Runs the new program (src81) with the pair choice, with 384 of 4,096 for every query, and the program of round 78 on the same seed, whose
2,048 directions are the first of the 4,096. The scalar reference inside the program repeats the checked queries row by row. Then every
query that picked 192 must have the answer of round 78 with 192 signs, field by field, and every query that picked 384 that of the fixed run.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("STLSH_DATA", "/data/stlsh/datasets"))
SETS = {"laion1m": (DATA / "r79/laion1m-q100", 8192), "gist1m": (DATA / "next-lsh/gist1m", 16384), "deep1m": (DATA / "next-lsh/deep1m", 4096)}
LEVELS = (10000, 5000, 1000)
SAME = ("ids", "checked", "depth", "lmax", "q8", "q8cut", "cut")  # everything a query reports except its times


def tables(folder):
    dst = folder / "tables"
    dst.mkdir(parents=True, exist_ok=True)
    for p in LEVELS:
        for src in (f"out/diag/r74/tables/count192-{p}.bin", f"out/diag/r74/tables/count192-{p}.ref", f"out/diag/r74/tables/count384-{p}.bin",
                    f"out/diag/r74/tables/count384-{p}.ref", f"out/diag/r74/tables/depth192-{p}.txt", f"out/diag/r81/tables/depth384-{p}.txt"):
            (dst / Path(src).name).write_bytes((ROOT / src).read_bytes())
    if (ROOT / "out/diag/r74/tables/enclosures.f64").exists():
        (dst / "enclosures.f64").write_bytes((ROOT / "out/diag/r74/tables/enclosures.f64").read_bytes())
    return dst


def main(folder, name, seed, checks="10"):
    folder, threads = Path(folder), len(os.sched_getaffinity(0))
    data, page = SETS[name]
    new, old = tables(folder), ROOT / "out/diag/r74/tables"
    got = {}
    for arm, exe, m, t, ts, tab, k in (("pairs", "src81/stlsh_r81", 4096, 0, "192:2048,384:4096", new, checks),
                                       ("t384", "src81/stlsh_r81", 4096, 384, "", new, "0"),
                                       ("old192", "src78/stlsh_r78", 2048, 192, "", old, "0"),
                                       ("old", "src78/stlsh_r78", 2048, 0, "192,384", old, "0"),
                                       ("new-as-old", "src81/stlsh_r81", 2048, 0, "192,384", old, "0")):
        plan, out = folder / f"plan-{name}-{arm}", folder / f"{name}-{seed}-{arm}.jsonl"
        plan.write_text("".join(f"{p} depth {m} {t} {p} 0 0 0 0 3 8 3\n" for p in LEVELS))
        cmd = [ROOT / exe, data, "--rank", "sign", "--page", page, "--center", 1, "--order-plan", plan, "--order-basis", folder / f"{name}.V", "--order-tables", tab,
               "--build-threads", threads, "--M", m, "--pca", 0, "--seed", seed, "--k", 50, "--check", k, "--order-passes", 1, "--order-version", 33, "--q8", 1,
               "--order-exact", 1, "--shift", 0, *(("--order-ts", ts) if ts else ()), "--out", out]
        res = subprocess.run([str(c) for c in cmd], cwd=folder, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
        if res.returncode or "order test failed" in res.stderr:
            raise SystemExit((arm, res.returncode, res.stderr[-3000:]))
        got[arm] = {(r["plan"], r["q"]): r for r in map(json.loads, out.read_text().replace(":inf", ":1e300").splitlines()[1:])}
        print(name, seed, arm, f"done, {k} queries per level checked against the scalar reference", flush=True)

    def equal(a, b):
        keys = [f for f in SAME if f in a or f in b]
        return all(a.get(f) == b.get(f) for f in keys)
    bad = 0
    for p in map(str, LEVELS):
        qs = sorted(q for l, q in got["pairs"] if l == p)
        many = [q for q in qs if got["pairs"][p, q]["t"] == 384]
        few = [q for q in qs if q not in set(many)]
        a = sum(equal(got["pairs"][p, q], got["old192"][p, q]) for q in few)
        b = sum(equal(got["pairs"][p, q], got["t384"][p, q]) for q in many)
        c = sum(equal(got["new-as-old"][p, q], got["old"][p, q]) for q in qs)
        was = sum(got["old"][p, q]["t"] == 384 for q in qs)
        mean = {arm: sum(got[arm][p, q].get("q8", 0) for q in qs) / len(qs) for arm in ("old", "pairs")}
        bad += (a != len(few)) + (b != len(many)) + (c != len(qs))
        print(f"{name} {seed} level {p}: {len(many)} of {len(qs)} take 384 (before: {was}); 192: {a} of {len(few)} equal round 78, "
              f"384: {b} of {len(many)} equal the fixed run, without pairs: {c} of {len(qs)} equal round 78; passing points {mean['old']:.0f} -> {mean['pairs']:.0f}", flush=True)
    print("fields compared:", [f for f in SAME if f in next(iter(got["pairs"].values()))])
    raise SystemExit("answers differ" if bad else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
