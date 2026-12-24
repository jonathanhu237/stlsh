"""Round 70 (timed, Centaurus): the final main tables. Five sources, one exclusive job each (run_r70.sh), k = 50, one
thread per query, huge pages for every method, 1,000 queries per source: GIST1M, and text queries on T2I-1M, LAION-1M,
COCO and ImageNet. The guaranteed mode (the frozen design, r54.py) and the fast mode (fast/fast3.cc, frozen after round
68) against RaBitQ, TurboQuant, Faiss PQ, SymphonyQG, HNSW, PQR and ADSampling, all in the same job.

    python3 -I r70.py setup|rule|pqr <src>              project image
    python3 -I r70.py stlsh|fast <src> <seeds>          project image
    python3 -I r70.py hnsw <src> <M>                    project image
    python3 -I r70.py anchor <src> start|end            project image
    python3 -I r70.py lib <src> <case>                  calibration image, the grids below
    python3 -I r70.py summary <src>                     calibration image, out/r70/summary-<src>.md

The set <src>-r70 is the 1,000-query set of earlier rounds under a new name, so that no earlier result is taken for a new
one. <src>@trial runs the same code on the set <src>-r70t with two settings per method, to test it before the timing jobs.
Every method except the guaranteed mode takes its fastest setting that reaches the target on the test queries. The
guaranteed mode always uses alpha = 1 - target. PQR is shown with beta = 1 - target (its guarantee) and with any beta.
"""
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

R70 = ROOT / "out/r70"
BASE = {"gist1m": "gist1m-q1000", "t2i1m": "t2i1m-anchor-q1000", "laion1m": "laion1m-test-q1000", "coco": "coco-ood-q1000",
        "imagenet1m": "imagenet1m-ood-q1000"}
INDEXES = ("rabitq-ivf-5", "rabitq-ivf-9", "rabitq-ivf-raw", "rabitq-symqg-raw", "faiss-ivfpqfs")
EF = (50, 64, 100, 160, 256, 400, 512, 640, 800, 1000, 1150, 1280, 1450, 1600, 1800, 2048, 2300, 2600, 2900, 3200, 3700, 4300,
      5000, 5800, 6400, 7200, 8192, 10240, 12800, 16384, 20480)
NPROBE = (32, 64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 2048, 3072, 4096)
GRIDS = {"rabitq-ivf-5": NPROBE, "rabitq-ivf-9": NPROBE, "rabitq-ivf-raw": NPROBE, "rabitq-symqg-raw": EF,
         "faiss-ivfpqfs": tuple((p, f) for p in (64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096) for f in (5, 10, 20, 50, 100))}
# fast mode: (t, alpha): share of the 512-row units that are scanned
SHARES = {"gist1m": (.12, .16, .18, .19, .20, .21, .22, .23, .24, .25, .27, .29, .31, .33, .35, .37, .42, .50),
          "t2i1m": (.12, .18, .24, .28, .30, .33, .36, .38, .40, .42, .46, .50, .55, .60, .66, .72, .78, .88),
          "laion1m": (.30, .40, .48, .55, .60, .62, .66, .68, .70, .72, .74, .76, .80, .84, .88, .92, .96, 1.),
          "coco": (.24, .30, .35, .38, .40, .42, .44, .47, .50, .53, .56, .60, .64, .68, .72, .76, .84, 1.),
          "imagenet1m": (.24, .30, .35, .38, .40, .42, .44, .47, .50, .53, .56, .60, .64, .68, .72, .76, .84, 1.)}
TAG, TRIAL = "r70", False
FAST, FAST_OPTIONS = "fast3", ()  # the fast-mode program and its build options; the raw files are named after the program
RIVALS = {}  # of a later round: source -> tag of the earlier job whose rivals the summary takes, when only our rows were timed again
FAST_LEVEL = None  # of a later round: target -> ending of the names of the fast mode's settings, when a rule fixes its level
EXTRA, STEPS = {}, {}  # of a later round: more methods for the summary, name -> (folder, file pattern with {ds}), and more actions
TARGETS = {0.95: 50000, 0.98: 20000, 0.99: 10000, 0.995: 5000, 0.998: None, 0.999: 1000}


def name_of(src):
    return f"{src}-{TAG}"


def register(src):
    """Project image: the round 54 tables, page sizes and rank files, for the new set name."""
    import r34
    import r54
    if src == "gist1m":
        import r59  # sets r54.where for GIST1M, for the set r59.SET
        r59.SET = name_of(src)
    else:
        r54.NEW.setdefault(BASE[src], 1000)
        r54.register(BASE[src])
    r34.SETS[name_of(src)] = dict(r34.SETS[BASE[src]])
    return name_of(src)


def setup(src):
    from r34 import KEEP, TMP, check, folder, load
    ds, base = name_of(src), BASE[src]
    links = [(folder(ds), base), (TMP / "ads" / ds, base)] + [(TMP / f"{ds}-{c}.index", f"{base}-{c}.index") for c in INDEXES]
    if TAG != "r70":  # the TurboQuant indexes were built in round 70
        links += [(TMP / f"{ds}-tq-{b}.index", f"{src}-r70-tq-{b}.index") for b in (2, 4)]
    check(all((TMP / f"{src}-r70-tq-{b}.index").is_file() for b in (2, 4)), "TurboQuant index")
    for dst, target in links:
        check((dst.parent / target).exists(), (dst, target))
        if dst.is_symlink():
            check(os.readlink(dst) == target, dst)
        else:
            check(not dst.exists(), dst)
            dst.symlink_to(target)
    check(load(folder(ds) / "metadata.json")["num_queries"] == 1000 and (folder(ds) / "exact.npz").is_file(), ds)
    for m in (32, 64):
        check((KEEP / f"{src}-100-hnsw-{m}.index").is_file(), m)
    check((KEEP / f"{src}-100-pqr-7" / "info.json").is_file(), "pqr index")
    print("setup ok", src, flush=True)


def fast_plans(src):
    return [f"t{t}-a{a}-s{h} {t} {a} 2 {h} 16\n" for t in (128, 192) for a in (0.01, 0.03) for h in SHARES[src]]


def fast(src, seeds, name=None, rows=None):
    import r32
    import r54
    from r34 import check, folder, load, save
    ds, raw = name_of(src), R70 / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    meta, name = load(folder(ds) / "metadata.json"), name or f"{ds}-{FAST}"
    if (raw / f"{name}.json").exists():
        return
    rows = rows or fast_plans(src)
    random.Random(70).shuffle(rows)
    plan, part = r54.WORK / f"plan-{name}", r54.WORK / name
    plan.write_text("".join(rows))
    text, cost = r32.run(name, [ROOT / "fast" / FAST, folder(ds) / "base.bin", folder(ds) / "queries.bin", meta["num_dimensions"], seeds, plan, 3, part, *FAST_OPTIONS], r54.THREADS)
    for seed in seeds.split(","):
        f = Path(f"{part}-{seed}.jsonl")
        with f.open() as g:
            check(sum(1 for _ in g) == len(rows) * 3 * meta["num_queries"], f)
        f.replace(raw / f"{name}-{seed}.jsonl")
    save(raw / f"{name}.json", dict(cost=cost, plans=rows))


def lib(src, case):
    if case.startswith("tq-"):
        import r70_tq
        return r70_tq.search(name_of(src), case[3:], grid=[(64, 20), (1024, 20)] if TRIAL else None)
    import r34_lib
    r34_lib.CASES[case] = dict(r34_lib.CASES[case], grid=list(GRIDS[case]))
    r34_lib.search(name_of(src), case)


def summary(src):
    import numpy as np
    import summarize_r34 as S
    import summarize_r54 as T
    ds = name_of(src)
    score, nq = S.scorer(ds)
    S.LIBS = S.LIBS + (("TurboQuant 2-bit", "tq-2"), ("TurboQuant 4-bit", "tq-4"))
    out = [f"# Round {R70.name[1:]}: {src} (k = 50, {nq} queries, huge pages for every method, tie-aware recall)", "", "## Drift (mean ms, start -> end)", ""]
    for m in ("stlsh", "pqr", "hnsw"):
        res = []
        for label in ("start", "end"):
            path, per = ROOT / f"out/r54/anchors/{ds}-{label}-{m}.jsonl", {}
            for r in S.rows(path) if path.exists() else []:
                if "plan" in r and "ms" in r:
                    per.setdefault(r["plan"], {}).setdefault(r["q"], []).append(r["ms"])
            res.append({p: float(np.mean([np.median(v) for v in qs.values()])) for p, qs in per.items()})
        out.append(f"- {m}: " + ", ".join(f"{p} {res[0][p]:.3f} -> {res[1][p]:.3f} ({res[1][p] / res[0][p] - 1:+.1%})" for p in sorted(res[0]) if p in res[1]))
        if src in RIVALS and m != "stlsh":  # the same fixed settings in the job that timed the rivals
            old = []
            for label in ("start", "end"):
                per = {}
                for r in S.rows(ROOT / f"out/r54/anchors/{src}-{RIVALS[src]}-{label}-{m}.jsonl"):
                    if "plan" in r and "ms" in r:
                        per.setdefault(r["plan"], {}).setdefault(r["q"], []).append(r["ms"])
                old.append({p: float(np.mean([np.median(v) for v in qs.values()])) for p, qs in per.items()})
            out.append(f"- {m}, against the job of round {RIVALS[src][1:]} (more than 3%: time the rivals again): " + ", ".join(f"{p} {(old[0][p] + old[1][p]) / 2:.3f} -> {(res[0][p] + res[1][p]) / 2:.3f} ({(res[0][p] + res[1][p]) / (old[0][p] + old[1][p]) - 1:+.1%})" for p in sorted(old[0]) if p in res[0]))
    # every method: setting -> per-query (ms, canonical recall, tie-aware recall), averaged over banks
    def banks(files):
        got = [S.table([r for r in S.rows(f) if "plan" in r], score, nq) for f in files]
        return {p: tuple(np.mean([g[p][j] for g in got], 0) for j in (0, 1, 2)) for p in got[0]} if got else {}
    guard = banks(sorted((ROOT / "out/r34/raw").glob(f"{ds}-stlsh-f-*.jsonl")))
    methods = {"STLSH guaranteed": guard, "STLSH fast": banks(sorted((R70 / "raw").glob(f"{ds}-{FAST}-*.jsonl")))}
    methods.update({m: banks(sorted(d.glob(pattern.format(ds=ds)))) for m, (d, pattern) in EXTRA.items()})
    found = T.rivals(f"{src}-{RIVALS[src]}" if src in RIVALS else ds, score, nq)
    methods.update({m: found[m] for m in sorted(found)})
    if "PQR" in methods:
        methods["PQR, any beta"] = methods["PQR"]
    if FAST_LEVEL:
        methods["STLSH fast, any level"] = methods["STLSH fast"]
    rng = np.random.default_rng(70)
    out += ["", "Cells: mean ms (setting, recall).", "", "| method | " + " | ".join(map(str, TARGETS)) + " |", "|---|" + "---|" * len(TARGETS)]
    picks = {}
    for m, g in methods.items():
        cells = []
        for t, ppm in TARGETS.items():
            ok = [p for p, v in g.items() if v[2].mean() >= t]
            if m == "STLSH guaranteed":  # alpha is set by the target, not by the recall
                ok = [p for p in g if ppm and p.endswith(f"-{ppm}")]
            if m == "PQR":
                ok = [p for p in ok if ppm and f"-b{ppm / 1e6:g}-" in p]
            if m == "STLSH fast" and FAST_LEVEL:
                ok = [p for p in ok if p.endswith(FAST_LEVEL(t))]
            if not ok:
                best = max((v[2].mean() for v in g.values()), default=0)
                cells.append("not set" if m in ("STLSH guaranteed", "PQR") else f"unmet, best {best:.5f}")
                continue
            p = min(ok, key=lambda p: g[p][0].mean())
            picks[m, t] = g[p]
            cells.append(f"{g[p][0].mean():.3f} ({p}, {g[p][2].mean():.5f})")
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    for mode in ("STLSH guaranteed", "STLSH fast"):
        out += ["", f"## {mode}: its time over each rival's, paired 95% interval over the queries", "", "| rival | " + " | ".join(map(str, TARGETS)) + " |", "|---|" + "---|" * len(TARGETS)]
        for m in methods:
            if m.startswith("STLSH"):
                continue
            cells = []
            for t in TARGETS:
                if (mode, t) in picks and (m, t) in picks:
                    a, b = picks[mode, t][0], picks[m, t][0]
                    lo, hi = T.interval(a, b, rng)
                    cells.append(f"{a.mean() / b.mean():.3f} [{lo:.3f}, {hi:.3f}]")
                else:
                    cells.append("")
            out.append(f"| {m} | " + " | ".join(cells) + " |")
    out += ["", "## Tails and hard queries at each pick", "", "| method | target | median ms | p99 ms | queries below the target |", "|---|---|---|---|---|"]
    for (m, t), v in picks.items():
        out.append(f"| {m} | {t} | {np.median(v[0]):.3f} | {np.percentile(v[0], 99):.3f} | {(v[2] < t - 1e-9).mean():.3f} |")
    kept = {}  # every point that passes the test gets an int8 bound
    for f in sorted((ROOT / "out/r34/raw").glob(f"{ds}-stlsh-f-*.jsonl")):
        for r in S.rows(f):
            if r.get("rep") == 0 and "q8" in r:
                kept.setdefault(r["plan"], []).append((r["q8"], r["checked"]))
    if kept:
        n = json.loads((S.DATA / ds / "metadata.json").read_text())["num_points_in_base"]
        out += ["", "## STLSH guaranteed: points per query, means over queries and banks", "", "| setting | pass the test | share of all points | full vectors read |", "|---|---|---|---|"]
        out += [f"| {p} | {a:,.0f} | {a / n:.2%} | {b:,.0f} |" for p, (a, b) in ((p, np.mean(kept[p], 0)) for p in sorted(kept))]
    out += ["", "## All settings (recall, mean ms)", ""]
    for m, g in methods.items():
        if m not in ("PQR, any beta", "STLSH fast, any level"):
            out += [f"{m}: " + ", ".join(f"{p} {v[2].mean():.5f} {v[0].mean():.3f}" for p, v in sorted(g.items(), key=lambda x: x[1][0].mean())), ""]
    cover = []
    for f in sorted((ROOT / "out/diag").glob(f"diag-{TAG}-*-{src}-*.mem")):
        got = re.search(r"anon_max_mib (\d+) thp_max_mib (\d+)", f.read_text())
        if got:
            a, h = map(int, got.groups())
            cover.append(f"| {f.stem.split(f'-{src}-')[-1]} | {a / 1024:.2f} | {h / max(a, 1):.0%} |")
    out += ["## Huge pages granted", "", "| run | memory GiB | on 2 MB pages |", "|---|---|---|"] + cover
    R70.mkdir(parents=True, exist_ok=True)
    (R70 / f"summary-{src}{TAG[3:]}.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[:60]))


def main(action, src, *args):
    global TAG, TRIAL
    if src.endswith("@trial"):
        src, TAG, TRIAL = src.removesuffix("@trial"), TAG + "t", True
        SHARES[src] = SHARES[src][3::8]
        GRIDS.update({case: (g[4], g[-4]) for case, g in GRIDS.items()})
    if action == "summary":
        return summary(src)
    if action == "lib":
        return lib(src, *args)
    import r32
    import r34
    import r54
    for d in (R70, r54.R54, r54.WORK, r34.OUT / "raw", r34.OUT / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    r32.JOB, r32.THREADS = os.environ.get("SLURM_JOB_ID", "local"), r54.THREADS
    if action == "setup":
        return setup(src)
    ds = register(src)
    if action in STEPS:
        return STEPS[action](src, *args)
    {"rule": lambda: print(ds, r54.rule(ds)["rank"], *r54.where(ds), flush=True), "stlsh": lambda s: r54.stlsh(ds, s), "fast": lambda s: fast(src, s), "pqr": lambda: r54.pqr(ds),
     "hnsw": lambda m: r34.hnsw(ds, int(m)), "anchor": lambda label: r54.anchor(ds, label)}[action](*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
