"""Round 55: calibration of the frozen design on the four small sets (untimed, aquila).

  calib <set> <first seed> <last seed>     one run of the frozen design per direction bank
  summary [sets]                           event rates, per-pair counts and the miss audit

Each run uses the frozen design of the set (the rank rule of round 31: MNIST rank 0 with the landmark depth, Enron,
Trevi and P53 rank 16 without it; M = 512; --q8 1, --order-exact 1, no shift) at four levels, 50,000 (a diagnostic
level with many events), 10,000, 5,000 and 1,000 ppm. With --order-calib 100 the binary reports, for the true first
100 neighbours of every query in its own distance order, whether the bound L exceeds the neighbour's own squared
distance (the event of THEORY.md that the guarantee bounds by alpha), N* (rows whose bound is at most the true r_50,
the power of the test alone) and the search's own answer. One file per bank: out/r55/calib/<set>-<seed>.json.
GIST1M (rank 0 with the depth, M = 2048, 100 banks) checks the large-M path. STLSH_EXE, STLSH_DATA and STLSH_NL give
the binary, the small sets and GIST1M (aquila: src54/stlsh_r54, /data/stlsh/datasets, /data/stlsh/datasets/next-lsh).
"""
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r42  # noqa: E402

OUT = ROOT / "out/r55"
TMP = ROOT / "out/diag/r55"
TABLES = ROOT / "out/diag/r53/tables"
EXE = Path(os.environ.get("STLSH_EXE", ROOT / "src54/stlsh_r54"))
# the rank rule of round 31 (top-4 share 0.28, 0.98, 0.62, 0.60, 0.38) and the M rule (512 small, 2048 GIST1M)
RANK = dict(mnist=0, enron=16, trevi=16, p53=16, gist1m=0)
MS = dict(mnist=512, enron=512, trevi=512, p53=512, gist1m=2048)
LEVELS = (50000, 10000, 5000, 1000)
KC, K = 100, 50
PLAN, STORED, EXTRA = "64 0 0 0 2 8 3", None, ()  # warm rows to kernel; rank file; other options (r74_calib.py changes them)
SIGNS = 192  # directions that a query counts on (0: every query chooses)
check = r42.check


def calib(ds, first, last):
    folder, rank_file, page, basis = r42.where(ds)
    rank, M = RANK[ds], MS[ds]
    kind, tag = ("count", "E") if rank else ("depth", "L")
    rows = [f"{tag}{M}-{p} {kind} {M} {SIGNS} {p} {PLAN}\n" for p in LEVELS]
    dst = OUT / "calib"
    for d in (dst, TMP):
        d.mkdir(parents=True, exist_ok=True)
    threads = len(os.sched_getaffinity(0))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    for seed in range(first, last + 1):
        name = f"{ds}-{seed}"
        if (dst / f"{name}.json").exists():
            continue
        plan = TMP / f"plan-{name}"
        plan.write_text("".join(rows))
        part = TMP / f"{name}.jsonl"
        cmd = [EXE, folder, "--rank", STORED or rank_file, "--page", page, "--center", 1, "--order-plan", plan,
               "--order-basis", basis, "--order-tables", TABLES, "--build-threads", threads, "--M", M, "--pca", rank,
               "--seed", seed, "--k", K, "--check", 0, "--order-passes", 1, "--order-version", 33, "--q8", 1,
               "--order-exact", 1, "--shift", 0, *EXTRA, "--order-calib", KC, "--out", part]
        res = subprocess.run([str(c) for c in cmd], cwd=TMP, env=env, capture_output=True, text=True)
        check(res.returncode == 0 and "order test failed" not in res.stderr, (name, res.stderr[-3000:]))
        lines = part.read_text().splitlines()
        head = json.loads(lines[0])
        check(head["rank"] == rank and head["exact"] == 1 and head.get("q8") == 1 and len(lines) == 1 + len(rows) * 100,
              (name, len(lines)))
        out = dict(set=ds, rank=rank, M=M, seed=seed, kc=KC, fixed_signs=head["fixed_signs"], plans={})
        for line in lines[1:]:
            r = json.loads(line.replace(":inf", ":Infinity"))  # inf: no radius yet after the first rows
            check(len(r["e1"]) == KC and not r["e2"], (name, r["plan"], r["q"]))
            p = out["plans"].setdefault(r["plan"], dict(e1=[None] * 100, nstar=[None] * 100, rstar=[None] * 100,
                                                        depth=[None] * 100, ids=[None] * 100, t=[None] * 100))
            q = r["q"]
            p["e1"][q], p["nstar"][q], p["rstar"][q] = r["e1"], r["nstar"], r["rstar"]
            p["depth"][q], p["ids"][q], p["t"][q] = r.get("depth", -1), r["ids"], r.get("t") or SIGNS
        (dst / f"{name}.json").write_text(json.dumps(out, separators=(",", ":")))
        part.unlink()
        plan.unlink()
        tot = {k: sum(s.count("1") for s in v["e1"]) for k, v in out["plans"].items()}
        print(name, "fixed", head["fixed_signs"], tot, flush=True)


def truth(ds):
    """Per query: (strictly closer than the 50th distance, at exactly the 50th distance), from ground_truth.bin."""
    folder = r42.where(ds)[0]
    meta = json.loads((folder / "metadata.json").read_text())
    nq, kg = meta["num_queries"], meta["k"]
    raw = (folder / "ground_truth.bin").read_bytes()
    check(len(raw) == nq * kg * 8, ds)
    out = []
    for q in range(nq):
        rec = [struct.unpack_from("<fI", raw, 8 * (q * kg + j)) for j in range(kg)]
        d50 = rec[K - 1][0]
        out.append(({i for d, i in rec if d < d50}, {i for d, i in rec if d == d50}))
    return out


def binom_upper(n, p, level):
    """Smallest c with P(Binomial(n, p) > c) <= level."""
    c, cdf, pmf = 0, 0.0, (1 - p) ** n
    while True:
        cdf += pmf
        if 1 - cdf <= level:
            return c
        pmf *= (n - c) / (c + 1) * p / (1 - p)
        c += 1


def summary(sets):
    saved = {}  # set -> alpha -> the numbers of its row
    print("| set | rank | level | banks | event rate / alpha | +- (by bank) | ranks 1-10 | 11-50 | 51-100 | "
          "pairs above the 99.9% binomial bound (expected 0.001) | max pair rate / alpha | misses | misses without "
          "an event | mean N* | mean depth |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ds in sets:
        files = sorted((OUT / "calib").glob(f"{ds}-*.json"))
        if not files:
            continue
        gt = truth(ds)
        runs = [json.loads(f.read_text()) for f in files]
        for plan in runs[0]["plans"]:
            alpha = int(plan.split("-")[1]) / 1e6
            nb = len(runs)
            rates, groups = [], [0, 0, 0]
            pair = [[0] * KC for _ in range(100)]
            misses = unexplained = 0
            nstar, depth = [], []
            for run in runs:
                p = run["plans"][plan]
                ev = 0
                for q in range(100):
                    s = p["e1"][q]
                    for i, c in enumerate(s):
                        if c == "1":
                            ev += 1
                            pair[q][i] += 1
                            groups[0 if i < 10 else 1 if i < 50 else 2] += 1
                    got = set(p["ids"][q])
                    strict, tied = gt[q]
                    found = len(got & strict) + min(len(got & tied), K - len(strict))
                    miss = K - found
                    misses += miss
                    # every miss needs an event among the true first 50 (ties at the 50th distance may sit just
                    # past position 50 in the code's own order, so positions up to the end of the tie block count)
                    allowed = s[:K + len(tied)].count("1")
                    unexplained += max(0, miss - allowed)
                    nstar.append(p["nstar"][q])
                    depth.append(p["depth"][q])
                rates.append(ev / (100 * KC))
            mean = sum(rates) / nb
            sd = math.sqrt(sum((r - mean) ** 2 for r in rates) / (nb - 1)) if nb > 1 else float("nan")
            sizes = (100 * 10 * nb, 100 * 40 * nb, 100 * 50 * nb)
            bound = binom_upper(nb, alpha, 0.001)
            above = sum(c > bound for row in pair for c in row) / (100 * KC)
            top = max(c for row in pair for c in row) / nb
            print(f"| {ds} | {RANK[ds]} | {plan} | {nb} | {mean / alpha:.3f} | {sd / math.sqrt(nb) / alpha:.3f} | "
                  + " | ".join(f"{g / n / alpha:.3f}" for g, n in zip(groups, sizes))
                  + f" | {above:.4f} | {top / alpha:.2f} | {misses} | {unexplained} | "
                  f"{sum(nstar) / len(nstar):.0f} | {sum(depth) / len(depth):.0f} |")
            saved.setdefault(ds, {})[f"{alpha:g}"] = dict(banks=nb, rate=mean, se=sd / math.sqrt(nb), miss=misses / (100 * K * nb), misses=misses,
                                                          unexplained=unexplained, above=above, top=top, nstar=sum(nstar) / len(nstar))
    return saved


if __name__ == "__main__":
    if sys.argv[1:2] == ["calib"]:
        a = sys.argv[2:]
        check(len(a) == 3, a)
        calib(a[0], int(a[1]), int(a[2]))
    elif sys.argv[1:2] == ["summary"]:
        summary(sys.argv[2:] or list(RANK))
    else:
        raise SystemExit(__doc__)
