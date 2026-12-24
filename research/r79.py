"""Round 79 (timed, Centaurus): our rows of every table again with the final guaranteed mode (README, round 79; run_r79.sh).

The program is src78/stlsh_r78. Every query picks 192 or 384 signs before it reads a sign (--order-ts), which needs twice as many
directions, so the sets with 512 directions keep 192. Nothing else changed, and the index is the same. The rivals and the fast
mode keep their rows of rounds 70, 73 and 77. HNSW and PQR run again at the anchor settings of those rounds, and the program of
round 74 runs again at one bank: if they agree with their earlier times within 3%, the old rows may stand beside the new ones.

    python3 -I r79.py setup|rule|old <src>[@id]          project image (<src>@id: the 100 image queries)
    python3 -I r79.py anchor <src> start|end
    python3 -I r79.py stlsh <src>[@id] <seeds>
    python3 -I r79.py rank <src> <seeds>                 the alternative that ranks by the estimate, which uses the same counting code
    python3 -I r79.py summary <src>[@id]                 calibration image, out/r79/summary-<src>[i].md, the format of round 73
    python3 -I r79.py recall <seeds> | recall-table      all 10,000 T2I test queries
    python3 -I r79.py k <k> <seeds> | first <seeds>      GIST1M, other k, and the first 100 queries for the LSH table
    python3 -I r79.py small|small-old <set> <seeds>      the four small sets, new program and program of round 74
    python3 -I r79.py table                              calibration image, out/r79/summary.md for the last two groups
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r54  # noqa: E402
import r70  # noqa: E402
import r73  # noqa: E402  (sets the tables, the storage order and the fast mode's names)

R79, RAW, ANCHORS = ROOT / "out/r79", ROOT / "out/r34/raw", ROOT / "out/r54/anchors"
NEW, OLD, TABLES = ROOT / "src78/stlsh_r78", ROOT / "src74/stlsh_r74", ROOT / "out/diag/r74/tables"
CHOICE = (192, 384)
RIVALS = {"gist1m": "r70", "t2i1m": "r70", "laion1m": "r70", "coco": "r73", "imagenet1m": "r73"}  # where the rivals were timed
SMALL, BUDGETS = ("mnist", "enron", "trevi", "p53"), {0.99: 10000, 0.995: 5000, 0.999: 1000}
fixed, once = r73.guaranteed, r54.stlsh_once


def guaranteed(rank, m, levels=r54.LEVELS):
    """The plan rows of the final design. 0 signs: every query picks from CHOICE."""
    t = 0 if m >= 2 * max(CHOICE) else 192
    return [" ".join([*row.split()[:3], str(t), *row.split()[4:]]) + "\n" for row in fixed(rank, m, levels)]


def run(ds, seed, first, rows, name, raw, options=(), checks=None):
    pick = ("--order-ts", ",".join(map(str, CHOICE))) if any(row.split()[3] == "0" for row in rows) else ()
    r54.TABLES = TABLES  # r59.py, which knows GIST1M's folders, sets another folder that has no tables for 384 signs
    once(ds, seed, first, rows, name, raw, (*options, *pick), checks)


def final():
    r54.EXE, r54.stlsh_once, r54.plans, r73.guaranteed = NEW, run, guaranteed, guaranteed


final()
r70.TAG, r70.R70 = "r79", R79


def link(dst, target):
    if not dst.is_symlink():
        dst.symlink_to(target)
    if not dst.exists():
        raise SystemExit((dst, target))


def setup(src):
    """The data folder under the new name, and the fast mode's records of round 73 beside ours."""
    from r34 import folder, load
    ds, was = r70.name_of(src), "r73" + r70.TAG[3:]
    link(folder(ds), r70.BASE[src])
    old = sorted((ROOT / "out/r73/raw").glob(f"{src}-{was}-fast7-*.jsonl"))
    for f in old:
        link(R79 / "raw" / f.name.replace(f"-{was}-", f"-{r70.TAG}-"), f"../../r73/raw/{f.name}")
    if not old or load(folder(ds) / "metadata.json")["num_queries"] != (100 if r70.TAG == "r79i" else 1000):
        raise SystemExit((ds, len(old)))
    print("setup ok", ds, len(old), flush=True)


def old(src):
    """The program of round 74 at the anchor bank and levels of round 73."""
    ds = r70.name_of(src)
    r54.EXE, r54.TABLES = OLD, TABLES
    once(ds, 400, 400, fixed(r54.rule(ds)["rank"], 2048, r54.ANCHOR_LEVELS), f"{ds}-old-stlsh", ANCHORS, checks=0)


def mean_ms(path, queries=None):
    """setting -> mean over the queries of the median pass (the project image has no numpy)"""
    from statistics import fmean, median
    per = {}
    for line in path.open() if path.exists() else []:
        r = json.loads(line.replace(":inf", ":1e300"))
        if "plan" in r and "ms" in r and (queries is None or r["q"] < queries):
            per.setdefault(r["plan"], {}).setdefault(r["q"], []).append(r["ms"])
    return {p: fmean(median(v) for v in qs.values()) for p, qs in per.items()}


def summary(src):
    """The summary of round 70 with our new rows and the rivals of the earlier job, then what is new in this round."""
    import numpy as np
    import summarize_r34 as S
    tail = r70.TAG[3:]
    r70.RIVALS[src] = "r73i" if tail else RIVALS[src]
    r70.EXTRA = {"int8 scan": (RAW, f"{src}-r73{tail}-scan8.jsonl"), "ranked by estimate": (RAW, "{ds}-rank-*.jsonl")}
    rows = S.rows
    S.rows = lambda path: rows(path) if Path(path).exists() else []  # the image queries have no anchors
    r70.summary(src)
    ds, out = r70.name_of(src), ["", "## This round", ""]
    was = [mean_ms(ANCHORS / f"{src}-r73-{x}-stlsh.jsonl") for x in ("start", "end")]
    now, new = mean_ms(ANCHORS / f"{ds}-old-stlsh.jsonl"), [mean_ms(ANCHORS / f"{ds}-{x}-stlsh.jsonl") for x in ("start", "end")]
    if now:
        out += ["Bank 400, mean ms: " + ", ".join(
            f"{p}: program of round 74 in round 73 {(was[0][p] + was[1][p]) / 2:.3f}, now {now[p]:.3f} ({2 * now[p] / (was[0][p] + was[1][p]) - 1:+.1%}), "
            f"final program {(new[0][p] + new[1][p]) / 2:.3f} ({(new[0][p] + new[1][p]) / 2 / now[p] - 1:+.1%})" for p in sorted(now)), ""]
    out += ["| setting | mean ms | round 73 | change | queries with 384 signs |", "|---|---|---|---|---|"]
    files = sorted(RAW.glob(f"{ds}-stlsh-f-*.jsonl"))
    mine, earlier = [mean_ms(f) for f in files], [mean_ms(RAW / f.name.replace("-r79", "-r73")) for f in files]
    many = {}
    for f in files:
        for r in rows(f):
            if r.get("rep") == 0 and "plan" in r:
                many.setdefault(r["plan"], []).append(r.get("t", 192) == 384)
    for p in sorted(mine[0], key=lambda p: -int(p.split("-")[1])):
        a, b = np.mean([m[p] for m in mine]), np.mean([m[p] for m in earlier])
        out.append(f"| {p} | {a:.3f} | {b:.3f} | {a / b - 1:+.1%} | {np.mean(many[p]):.1%} |")
    path = R79 / f"summary-{src}{tail}.md"
    path.write_text(path.read_text() + "\n".join(out) + "\n")
    print("\n".join(out))


def recall(seeds):
    """The guaranteed mode on all 10,000 T2I test queries, budgets 0.01 and 0.001. Its times are not used."""
    ds = "t2i1m-test-q10000"
    r54.where = r73.PLAIN
    r54.register(ds)
    data, _, *rest = r54.where(ds)
    r54.where = lambda name: (data, "sign", *rest)
    for seed in map(int, seeds.split(",")):
        run(ds, seed, seed, guaranteed(0, 2048, (10000, 1000)), f"{ds}-r79-{seed}", RAW, checks=2)


def recall_table():
    import numpy as np
    import summarize_r34 as S
    ds = "t2i1m-test-q10000"
    score, nq = S.scorer(ds)
    got = [S.table([r for r in S.rows(f) if "plan" in r], score, nq) for f in sorted(RAW.glob(f"{ds}-r79-*.jsonl"))]
    for plan in sorted(got[0]):
        each = [g[plan][2].mean() for g in got]
        print(f"{ds} {plan}: recall {np.mean(each):.5f}, by bank {', '.join(f'{x:.5f}' for x in each)}, {nq} queries")


def r77_with(folder):
    import r77
    r77.R77 = folder
    return r77, r77.begin()[1]


def neighbours(k, seeds):
    import r34
    r77, _ = r77_with(R79)
    r34.K = int(k)
    r77.runs(r54, r77.GIST, seeds, guaranteed(r54.rule(r77.GIST)["rank"], 2048, (10000, 1000)), f"gist1m-k{k}")


def first(seeds):
    r77, _ = r77_with(R79)
    r77.runs(r54, r77.GIST, seeds, guaranteed(r54.rule(r77.GIST)["rank"], 2048, tuple(BUDGETS.values())), "gist1m-first")


def small(ds, seeds, was=False):
    r77, _ = r77_with(R79 / "small")
    if was:
        r54.EXE = OLD
    r77.runs(r54, ds, seeds, guaranteed(r54.rule(ds)["rank"], 512), f"{ds}-old" if was else f"{ds}-stlsh-f")


def table():
    """GIST1M with other k and its first 100 queries, and the small sets: new, round 77, change."""
    import numpy as np
    import r77
    import summarize_r54 as T
    R77, out = ROOT / "out/r77", ["# Round 79: the other tables, final program", ""]
    z = np.load(ROOT / "out/data" / r77.GIST / "exact.npz")

    def line(label, now, was, hits):
        a, b = np.mean(now), np.mean(was)
        return f"| {label} | {np.mean(hits):.5f} | {a:.4f} | {b:.4f} | {a / b - 1:+.1%} |"
    head = ["| {} | recall | mean ms | round 77 | change |", "|---|---|---|---|---|"]
    for title, name, ks in (("GIST1M, k neighbours (1,000 queries)", "k", (1, 10, 20, 50, 100)), ("GIST1M, first 100 queries, no huge pages", "first", (50,))):
        out += ["", f"## {title}", "", head[0].format("k, budget"), head[1]]
        for k in ks:
            stem = f"gist1m-k{k}" if name == "k" else "gist1m-first"
            nq = 1000 if name == "k" else 100
            new, was = ([r77.times(f) for f in sorted((d / "raw").glob(f"{stem}-4*.jsonl"))] for d in (R79, R77))
            for ppm in (10000, 1000) if name == "k" else tuple(BUDGETS.values()):
                a, b = ([v for g in x for p, v in g.items() if p.endswith(f"-{ppm}")] for x in (new, was))
                hits = [[r77.recall(v[1][q], z["ids"][q], z["d2"][q], k) for q in range(nq)] for v in a]
                out.append(line(f"{k}, {ppm / 1e6:g}", [v[0][:nq].mean() for v in a], [v[0][:nq].mean() for v in b], hits))
    out += ["", "## Small sets (12 banks)", "", head[0].format("set, target"), head[1]]
    for ds in SMALL:
        truth = T.small_truth(ds)
        new, was = ([r77.times(f) for f in sorted((d / "small/raw").glob(f"{ds}-stlsh-f-*.jsonl"))] for d in (R79, R77))
        for target, ppm in BUDGETS.items():
            a, b = ([v for g in x for p, v in g.items() if p.endswith(f"-{ppm}")] for x in (new, was))
            hits = [[T.tie(ids, truth[q]) for q, ids in enumerate(v[1])] for v in a]
            out.append(line(f"{ds}, {target}", [v[0].mean() for v in a], [v[0].mean() for v in b], hits))
    out += ["", "The program of round 74 again (the machine is as in round 77 when these are within 3%):", ""]
    for ds in SMALL:
        for f in sorted((R79 / "small/raw").glob(f"{ds}-old-*.jsonl")):
            a, b = mean_ms(f), mean_ms(R77 / "small/raw" / f.name.replace("-old-", "-stlsh-f-"))
            out.append(f"- {f.stem}: " + ", ".join(f"{p} {b[p]:.4f} -> {a[p]:.4f} ({a[p] / b[p] - 1:+.1%})" for p in sorted(a)))
    text = "\n".join(out) + "\n"
    (R79 / "summary.md").write_text(text)
    print(text)


def main(action, *args):
    (R79 / "raw").mkdir(parents=True, exist_ok=True)
    plain = {"recall": recall, "recall-table": recall_table, "k": neighbours, "first": first, "table": table,
             "small": small, "small-old": lambda ds, seeds: small(ds, seeds, True)}
    if action in plain:
        import os
        import r32
        r32.JOB, r32.THREADS = os.environ.get("SLURM_JOB_ID", "local"), r54.THREADS
        return plain[action](*args)
    src, *args = args
    if src.endswith("@id"):  # the held-out image queries of rounds 35 and 43, over the same base
        src = src[:-3]
        r54.NEW[f"{src}-id-q100"], r70.BASE[src], r70.TAG = 100, f"{src}-id-q100", "r79i"
    if action in ("setup", "summary"):
        return dict(setup=setup, summary=summary)[action](src)
    r70.STEPS.update(old=old, rank=r73.rank)
    r70.main(action, src, *args)


if __name__ == "__main__":
    main(*sys.argv[1:])
