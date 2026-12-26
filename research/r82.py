"""Round 82 (timed, Centaurus): our rows of the large sets again, after round 81 (README, round 82; run_r82.sh).

The program is src81/stlsh_r81. A query picks 192 signs among the first 2,048 directions or 384 among all 4,096. The sets with 512
directions, the rivals and the fast mode keep their rows of rounds 70, 73, 77, 79 and 80. HNSW and PQR run again at the anchor settings,
and the program of round 78 runs again at one bank, to see whether the machine is as before (within 3%).

    python3 -I r82.py setup|rule|old <src>[@id]          project image (<src>@id: the 100 image queries)
    python3 -I r82.py anchor <src> start|end
    python3 -I r82.py stlsh <src>[@id] <seeds>
    python3 -I r82.py build <src>                        one bank, one level: the build time for the table of round 76
    python3 -I r82.py rank <src> <seeds>                 the alternative that ranks by the estimate, with 192 and with 384 signs
    python3 -I r82.py summary <src>[@id]                 calibration image, out/r82/summary-<src>[i].md
    python3 -I r82.py recall <seeds> | recall-table      all 10,000 T2I test queries
    python3 -I r82.py k <k> <seeds> | first <seeds>      GIST1M, other k, and the first 100 queries for the LSH table
    python3 -I r82.py table                              calibration image, out/r82/summary.md: the last group, build time and index size
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r54  # noqa: E402
import r70  # noqa: E402
import r73  # noqa: E402
import r79  # noqa: E402

R82, RAW, ANCHORS = ROOT / "out/r82", r79.RAW, r79.ANCHORS
NEW, OLD, TABLES = ROOT / "src81/stlsh_r81", ROOT / "src78/stlsh_r78", ROOT / "out/diag/r81/tables"
M, CHOICE = 4096, "192:2048,384:4096"
RIVALS = {**r79.RIVALS, "laion1m": "r80"}
LARGE = ("gist1m", "t2i1m", "laion1m", "coco", "imagenet1m")
OLD_RUN, OLD_PLAN = r79.run, r79.guaranteed


def guaranteed(rank, m, levels=r54.LEVELS):
    if rank:
        raise SystemExit("a large set with a PCA head")
    return [f"L{M}-{p} depth {M} 0 {p} 0 0 0 0 3 8 3\n" for p in levels]


def run(ds, seed, first, rows, name, raw, options=(), checks=None):
    """r54.stlsh_once with a bank of 4,096 directions."""
    where, r54.TABLES = r54.where, TABLES
    r54.where = lambda name: (lambda data, order, page, basis, _, rec: (data, order, page, basis, M, rec))(*where(name))
    pick = ("--order-ts", CHOICE) if any(row.split()[3] == "0" for row in rows) else ()
    try:
        r79.once(ds, seed, first, rows, name, raw, (*options, *pick), checks)
    finally:
        r54.where = where


r54.EXE, r54.stlsh_once, r54.plans, r73.guaranteed = NEW, run, guaranteed, guaranteed
r79.run, r79.guaranteed, r79.R79 = run, guaranteed, R82
r70.TAG, r70.R70 = "r82", R82


def old(src):
    """The program of round 78 at the anchor bank and levels."""
    ds, r54.EXE = r70.name_of(src), OLD
    OLD_RUN(ds, 400, 400, OLD_PLAN(0, 2048, r54.ANCHOR_LEVELS), f"{ds}-old-stlsh", ANCHORS, checks=0)


def setup(src):
    """The data folder under the new name, and the fast mode's records of round 73 beside ours."""
    from r34 import folder, load
    ds, was = r70.name_of(src), "r73" + r70.TAG[3:]
    r79.link(folder(ds), r70.BASE[src])
    files = sorted((ROOT / "out/r73/raw").glob(f"{src}-{was}-fast7-*.jsonl"))
    for f in files:
        r79.link(R82 / "raw" / f.name.replace(f"-{was}-", f"-{r70.TAG}-"), f"../../r73/raw/{f.name}")
    if not files or load(folder(ds) / "metadata.json")["num_queries"] != (100 if r70.TAG.endswith("i") else 1000):
        raise SystemExit((ds, len(files)))
    print("setup ok", ds, len(files), flush=True)


def build(src):
    run(r70.name_of(src), 401, 401, guaranteed(0, M, (10000,)), f"{src}-build", R82 / "build", checks=0)


def rank(src, seeds):
    ds = r70.name_of(src)
    rows = [f"rank{k}-t{t} rank {m} {t} 10000 {k} 0 0 0 3 8 3\n" for t, m in ((192, 2048), (384, M)) for k in r73.RANKS]
    for seed in map(int, seeds.split(",")):
        run(ds, seed, seed, rows, f"{ds}-rank-{seed}", RAW, checks=0)


def summary(src):
    """The summary of round 70 with our new rows and the rivals of the earlier jobs, then the change against round 79."""
    import numpy as np
    import summarize_r34 as S
    tail = r70.TAG[3:]
    r70.RIVALS[src] = "r73i" if tail else RIVALS[src]
    r70.EXTRA = {"int8 scan": (RAW, f"{src}-r73{tail}-scan8.jsonl"), "ranked by estimate": (RAW, "{ds}-rank-*.jsonl")}
    rows = S.rows
    S.rows = lambda path: rows(path) if Path(path).exists() else []  # the image queries have no anchors
    r70.summary(src)
    ds, out = r70.name_of(src), ["", "## This round", ""]
    was = [r79.mean_ms(ANCHORS / f"{src}-r79-{x}-stlsh.jsonl") for x in ("start", "end")]
    now, new = r79.mean_ms(ANCHORS / f"{ds}-old-stlsh.jsonl"), [r79.mean_ms(ANCHORS / f"{ds}-{x}-stlsh.jsonl") for x in ("start", "end")]
    if now:
        cut = lambda p: "-" + p.split("-")[1]  # noqa: E731  the budget: the two programs name their plans L2048-... and L4096-...
        half = lambda two, p: sum(next(v for k, v in g.items() if cut(k) == cut(p)) for g in two) / 2  # noqa: E731
        out += ["Bank 400, mean ms: " + ", ".join(
            f"{p}: program of round 78 in round 79 {half(was, p):.3f}, now {now[p]:.3f} ({now[p] / half(was, p) - 1:+.1%}), "
            f"new program {half(new, p):.3f} ({half(new, p) / now[p] - 1:+.1%})" for p in sorted(now)), ""]
    out += ["| level | mean ms | round 79 | change | queries with 384 signs |", "|---|---|---|---|---|"]
    files = sorted(RAW.glob(f"{ds}-stlsh-f-*.jsonl"))
    level = lambda g: {int(p.split("-")[1]): v for p, v in g.items()}  # noqa: E731
    mine, earlier = [level(r79.mean_ms(f)) for f in files], [level(r79.mean_ms(RAW / f.name.replace("-r82", "-r79"))) for f in files]
    many = {}
    for f in files:
        for r in rows(f):
            if r.get("rep") == 0 and "plan" in r:
                many.setdefault(int(r["plan"].split("-")[1]), []).append(r["t"] == 384)
    for p in sorted(mine[0], reverse=True):
        a, b = np.mean([m[p] for m in mine]), np.mean([m[p] for m in earlier])
        out.append(f"| {p / 1e6:g} | {a:.3f} | {b:.3f} | {a / b - 1:+.1%} | {np.mean(many[p]):.1%} |")
    path = R82 / f"summary-{src}{tail}.md"
    path.write_text(path.read_text() + "\n".join(out) + "\n")
    print("\n".join(out))


def recall(seeds):
    ds = "t2i1m-test-q10000"
    r54.where = r73.PLAIN
    r54.register(ds)
    data, _, *rest = r54.where(ds)
    r54.where = lambda name: (data, "sign", *rest)
    for seed in map(int, seeds.split(",")):
        run(ds, seed, seed, guaranteed(0, M, (10000, 1000)), f"{ds}-r82-{seed}", RAW, checks=2)


def recall_table():
    import numpy as np
    import summarize_r34 as S
    ds = "t2i1m-test-q10000"
    score, nq = S.scorer(ds)
    got = [S.table([r for r in S.rows(f) if "plan" in r], score, nq) for f in sorted(RAW.glob(f"{ds}-r82-*.jsonl"))]
    for plan in sorted(got[0]):
        each = [g[plan][2].mean() for g in got]
        print(f"{ds} {plan}: recall {np.mean(each):.5f}, by bank {', '.join(f'{x:.5f}' for x in each)}, {nq} queries")


def table():
    """GIST1M with other k and its first 100 queries against round 79, then build time and index size of the five large sets."""
    import numpy as np
    import r77
    out = ["# Round 82: the other tables", ""]
    z = np.load(ROOT / "out/data" / r77.GIST / "exact.npz")
    for title, name, ks in (("GIST1M, k neighbours (1,000 queries)", "k", (1, 10, 20, 50, 100)), ("GIST1M, first 100 queries, no huge pages", "first", (50,))):
        out += ["", f"## {title}", "", "| k, budget | recall | mean ms | round 79 | change |", "|---|---|---|---|---|"]
        for k in ks:
            stem, nq = (f"gist1m-k{k}", 1000) if name == "k" else ("gist1m-first", 100)
            new, was = ([r77.times(f) for f in sorted((d / "raw").glob(f"{stem}-4*.jsonl"))] for d in (R82, ROOT / "out/r79"))
            for ppm in (10000, 1000) if name == "k" else tuple(r79.BUDGETS.values()):
                a, b = ([v for g in x for p, v in g.items() if p.endswith(f"-{ppm}")] for x in (new, was))
                hits = [r77.recall(v[1][q], z["ids"][q], z["d2"][q], k) for v in a for q in range(nq)]
                now, then = (np.mean([v[0][:nq].mean() for v in x]) for x in (a, b))
                out.append(f"| {k}, {ppm / 1e6:g} | {np.mean(hits):.5f} | {now:.4f} | {then:.4f} | {now / then - 1:+.1%} |")
    out += ["", "## Build (22 threads) and index size, without the vectors", "", "| set | build s, one bank | the four banks of the query runs | rule s, round 76 | total s | index GB | peak GiB |", "|---|---|---|---|---|---|---|"]
    load = lambda p: json.loads(p.read_text())  # noqa: E731
    for src in LARGE:
        rec, rule = load(R82 / f"build/{src}-build.json"), load(ROOT / f"out/r76/{src}-rankrule.json")
        four = [load(f)["meta"]["build_s"] for f in sorted(RAW.glob(f"{src}-r82-stlsh-f-*.json"))]
        m = rec["meta"]
        size = m["n"] * (M / 8 + 64 * math.ceil((m["d"] + 16) / 64) + 6) + 4 * m["d"] * M
        mem = sorted((ROOT / "out/diag").glob(f"diag-r82-*-{src}-build.mem"))
        peak = max((int(re.search(r"anon_max_mib (\d+)", f.read_text())[1]) for f in mem), default=0)
        out.append(f"| {src} | {m['build_s']:.2f} | {', '.join(f'{x:.2f}' for x in four)} | {rule['rule_s']:.2f} | {m['build_s'] + rule['rule_s']:.2f} | {size / 1e9:.2f} | {peak / 1024:.1f} |")
    text = "\n".join(out) + "\n"
    (R82 / "summary.md").write_text(text)
    print(text)


def main(action, *args):
    for d in (R82 / "raw", R82 / "build"):
        d.mkdir(parents=True, exist_ok=True)
    plain = {"recall": recall, "recall-table": recall_table, "k": r79.neighbours, "first": r79.first, "table": table}
    if action in plain:
        import os
        import r32
        r32.JOB, r32.THREADS = os.environ.get("SLURM_JOB_ID", "local"), r54.THREADS
        return plain[action](*args)
    src, *args = args
    if src.endswith("@id"):  # the held-out image queries of rounds 35 and 43, over the same base
        src = src[:-3]
        r54.NEW[f"{src}-id-q100"], r70.BASE[src], r70.TAG = 100, f"{src}-id-q100", "r82i"
    if action == "summary":
        return summary(src)
    if action == "setup":
        return setup(src)
    r70.STEPS.update(old=old, rank=rank, build=build)
    r70.main(action, src, *args)


if __name__ == "__main__":
    main(*sys.argv[1:])
