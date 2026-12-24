"""Round 77 (timed, Centaurus): the rows of the guaranteed mode in the tables that round 73 does not cover, with the final program,
in one exclusive job (run_r77.sh). Only our rows run. The program of round 54 runs again at the anchor settings of rounds 54 and
62: if its times agree with theirs within 3%, their rivals may stand beside the new rows.

    python3 -I r77.py small <set> <seeds>    MNIST, Enron, Trevi, P53, 100 queries, the levels and banks of round 54 (no huge pages, as there)
    python3 -I r77.py first <seeds>          GIST1M for the LSH table, which takes the first 100 queries (no huge pages, as in round 62)
    python3 -I r77.py k <k> <seeds>          GIST1M, 1,000 queries, k neighbours, budgets 0.01, 0.001 and 0.0001 (huge pages, as in round 65)
    python3 -I r77.py old <set>|gist1m       the program of round 54, bank 400, budgets 0.01 and 0.001
    python3 -I r77.py table                  calibration image, out/r77/summary.md
"""
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
R77, GIST = ROOT / "out/r77", "gist1m-r59"
SMALL, KS = ("mnist", "enron", "trevi", "p53"), (1, 10, 20, 50, 100)
BUDGETS = {0.99: 10000, 0.995: 5000, 0.999: 1000}


def begin(new=True):
    import r32
    import r34
    import r42
    import r54
    import r59
    r73 = None
    if new:
        import r73  # sets the program, its tables and its plans in r54
    else:
        r54.EXE, r54.TABLES = ROOT / "src54/stlsh_r54", ROOT / "out/diag/r53/tables"

    def where(ds):  # data folder, rank file, page size, basis, M, record folder
        data, rank_file, page, basis = r42.where(ds) if ds in SMALL else r59.where(ds)[:4]
        return data, "sign" if new else rank_file, page, basis, 512 if ds in SMALL else 2048, R77
    r54.where = where
    for d in (R77 / "raw", r34.OUT / "logs", r34.TMP, r54.WORK):
        d.mkdir(parents=True, exist_ok=True)
    r32.JOB, r32.THREADS = os.environ.get("SLURM_JOB_ID", "local"), r54.THREADS
    return r73, r54, r34


def runs(r54, ds, seeds, rows, name):
    seeds = list(map(int, seeds.split(",")))
    for seed in seeds:
        random.Random(seed).shuffle(rows)
        r54.stlsh_once(ds, seed, seeds[0], rows, f"{name}-{seed}", R77 / "raw")


def small(ds, seeds):
    r73, r54, _ = begin()
    runs(r54, ds, seeds, r73.guaranteed(r54.rule(ds)["rank"], 512), ds)


def first(seeds):
    r73, r54, _ = begin()
    runs(r54, GIST, seeds, r73.guaranteed(r54.rule(GIST)["rank"], 2048, tuple(BUDGETS.values())), "gist1m-first")


def neighbours(k, seeds):
    r73, r54, r34 = begin()
    r54.TABLES, r34.K = ROOT / "out/diag/r59/tables", int(k)  # they hold the budget 0.0001 as well
    runs(r54, GIST, seeds, r73.guaranteed(r54.rule(GIST)["rank"], 2048, (10000, 1000, 100)), f"gist1m-k{k}")


def old(ds):
    _, r54, _ = begin(new=False)
    name, ds = f"old-{ds}", GIST if ds == "gist1m" else ds
    rank, m = r54.rule(ds)["rank"], r54.where(ds)[4]
    runs(r54, ds, "400", r54.plans(rank, m, (10000, 1000)), name)


def times(path):
    """setting -> (median ms per query, answers per query)"""
    ms, ids = {}, {}
    for line in path.open():
        r = json.loads(line.replace(":inf", ":1e300"))
        if "plan" in r:
            ms.setdefault(r["plan"], {}).setdefault(r["q"], []).append(r["ms"])
            assert ids.setdefault(r["plan"], {}).setdefault(r["q"], r["ids"]) == r["ids"], (path, r["plan"], r["q"])
    import numpy as np
    return {p: (np.array([np.median(v[q]) for q in sorted(v)]), [ids[p][q] for q in sorted(v)]) for p, v in ms.items()}


def recall(got, ids, d2, k):
    """Tie-aware: a returned point counts when it is as close as the k-th true neighbour."""
    near = {int(i) for i, d in zip(ids, d2) if d <= d2[k - 1]}
    return min(len(near & set(got)), k) / k


def table():
    import numpy as np
    import summarize_r54 as T
    out = ["# Round 77: the other tables, final program", ""]

    def ratio(name, files):
        new, was = times(R77 / f"raw/old-{name}-400.jsonl"), [times(ROOT / f) for f in files]
        parts = [f"{p} {np.mean([w[p][0].mean() for w in was]):.3f} -> {v[0].mean():.3f} ({v[0].mean() / np.mean([w[p][0].mean() for w in was]) - 1:+.1%})"
                 for p, v in sorted(new.items())]
        out.append(f"- {name}: " + ", ".join(parts))
    out += ["## The program of round 54, then and now (mean ms, bank 400)", ""]
    for ds in SMALL:
        ratio(ds, [f"out/r54/anchors/{ds}-{label}-stlsh.jsonl" for label in ("start", "end")])
    ratio("gist1m", [f"out/r62/stlsh/gist1m-r62-{label}-stlsh.jsonl" for label in ("start", "end")])
    out += ["", "## Small sets (12 banks)", "", "| set | target | recall | mean ms | build s |", "|---|---|---|---|---|"]
    for ds in SMALL:
        truth, files = T.small_truth(ds), sorted((R77 / "raw").glob(f"{ds}-*.jsonl"))
        got = [times(f) for f in files]
        built = np.mean([json.loads(f.with_suffix(".json").read_text())["meta"]["build_s"] for f in files])
        for target, ppm in BUDGETS.items():
            v = [g[p] for g in got for p in g if p.endswith(f"-{ppm}")]
            rec = np.mean([[T.tie(ids, truth[q]) for q, ids in enumerate(x[1])] for x in v])
            out.append(f"| {ds} | {target} | {rec:.5f} | {np.mean([x[0].mean() for x in v]):.4f} | {built:.2f} |")
    z = np.load(ROOT / "out/data" / GIST / "exact.npz")
    ids, d2 = z["ids"], z["d2"]
    out += ["", "## GIST1M, the first 100 queries, k = 50 (4 banks, no huge pages)", "", "| target | recall | mean ms |", "|---|---|---|"]
    got = [times(f) for f in sorted((R77 / "raw").glob("gist1m-first-*.jsonl"))]
    for target, ppm in BUDGETS.items():
        v = [g[p] for g in got for p in g if p.endswith(f"-{ppm}")]
        rec = np.mean([[recall(x[1][q], ids[q], d2[q], 50) for q in range(100)] for x in v])
        out.append(f"| {target} | {rec:.5f} | {np.mean([x[0][:100].mean() for x in v]):.3f} |")
    out += ["", "## GIST1M, other k (1,000 queries, 4 banks, huge pages)", "", "| k | budget | recall | mean ms | median ms | p99 ms |", "|---|---|---|---|---|---|"]
    for k in KS:
        got = [times(f) for f in sorted((R77 / "raw").glob(f"gist1m-k{k}-*.jsonl"))]
        for ppm in (10000, 1000, 100):
            v = [g[p] for g in got for p in g if p.endswith(f"-{ppm}")]
            if not v:
                continue
            rec = np.mean([[recall(x[1][q], ids[q], d2[q], k) for q in range(len(ids))] for x in v])
            ms = np.concatenate([x[0] for x in v])
            out.append(f"| {k} | {ppm / 1e6:g} | {rec:.5f} | {ms.mean():.3f} | {np.median(ms):.3f} | {np.percentile(ms, 99):.3f} |")
    text = "\n".join(out) + "\n"
    (R77 / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    dict(small=small, first=first, k=neighbours, old=old, table=table)[sys.argv[1]](*sys.argv[2:])
