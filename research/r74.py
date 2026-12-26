"""Round 74, part B (timed, Centaurus): query time and build time against the number of points n, on the nested random
subsets of DEEP of r74_data.py (96 dimensions, 1,000 queries, k = 50). Two exclusive jobs (run_r74.sh trial and scale). Every method
builds its index inside the job with all job threads, answers the queries with one thread, and its index file is deleted.

    python3 -I r74.py rule|stlsh|hnsw|pqr|fast|scan8 <set>        project image
    python3 -I r74.py pqr-build <set>                             calibration image
    python3 -I r74.py lib <set> <case>                            calibration image
    python3 -I r74.py summary                                     calibration image, out/r74/summary-scale.md

Settings that depend on n follow each method's own rule: PQR n / 1000 lists (its paper), RaBitQ the power of two next to
4 sqrt(n) lists (4,096 at a million points, as in its library's benchmark), STLSH 4,096 directions when n / d >= 341.3, as here.
HNSW has 32 links and a construction width of 500, SymphonyQG degree 32, both as in the main tables. All other settings
are those of r70.py. Every rival takes its fastest setting that reaches the target on the test queries. The guaranteed
mode of STLSH always uses alpha = 1 - target, and PQR beta = 1 - target.
"""
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r73  # noqa: E402  (the final program and plans of the fast mode)
import r79  # noqa: E402
import r82  # noqa: E402  (the final guaranteed mode)
import r70  # noqa: E402

R74 = ROOT / "out/r74"
SIZES = {"deep100k-r74": 100000, "deep300k-r74": 300000, "deep1m-r74": 1000000, "deep3m-r74": 3000000,
         "deep10m-r74": 9990000}
SHOWN = {ds: SIZES[ds] for ds in ("deep100k-r74", "deep1m-r74", "deep10m-r74")}  # the sizes of the paper (README, round 74, D3)
LISTS = {100000: 1024, 300000: 2048, 1000000: 4096, 3000000: 8192, 9990000: 16384}
SHARE = (1 / 256, 1 / 128, 3 / 256, 1 / 64, 3 / 128, 1 / 32, 3 / 64, 1 / 16, 3 / 32, 1 / 8, 3 / 16, 1 / 4, 3 / 8, 1 / 2, 3 / 4, 1)
CASES = ("rabitq-ivf-9", "rabitq-ivf-raw", "rabitq-symqg-raw")
LEVELS, BANKS, FAST_BANKS = (10000, 5000, 1000), "401,402,403,404", "401,402"
PAGE, D = 4096, 96
r70.TAG, r70.R70, r70.FAST, r70.FAST_OPTIONS = "r74", R74, "fast7", ()


def register(ds):
    import r32
    import r34
    import r54
    r34.SETS[ds] = dict(src=ds, n=SIZES[ds], d=D, page=PAGE, nq=1000)
    r54.where = lambda name: (r34.folder(name), "sign", PAGE, ROOT / "out/diag/r74/unused.V", 2048, r34.OUT)
    for d in (R74, R74 / "raw", r34.OUT / "raw", r34.OUT / "logs", r34.TMP, r34.KEEP, r54.R54, r54.WORK):
        d.mkdir(parents=True, exist_ok=True)
    r32.JOB, r32.THREADS = os.environ.get("SLURM_JOB_ID", "local"), r54.THREADS
    meta = r34.load(r34.folder(ds) / "metadata.json")
    r34.check(meta["num_points_in_base"] == SIZES[ds] and meta["num_queries"] == 1000, meta)
    return r34, r54


def stlsh(ds):
    import r34
    import r54
    pca, seeds = r54.rule(ds)["rank"], [int(s) for s in BANKS.split(",")]
    for seed in seeds:
        r54.stlsh_once(ds, seed, seeds[0], r54.plans(pca, 2048, LEVELS), f"{ds}-stlsh-f-{seed}", r34.OUT / "raw")


def stlsh_again(ds):
    """The rows of a set whose rivals were timed with the program of round 74: first that program at one bank, to compare the
    machine, then the final program. The old records move to out/r74/before-r79."""
    import r34
    import r54
    aside, raw = R74 / "before-r79", r34.OUT / "raw"
    aside.mkdir(exist_ok=True)
    for f in raw.glob(f"{ds}-stlsh-f-*"):
        if not (aside / f.name).exists():
            f.rename(aside / f.name)
    r54.EXE, r54.TABLES = r79.OLD, r79.TABLES
    r79.once(ds, 401, 401, r79.fixed(r54.rule(ds)["rank"], 2048, LEVELS), f"{ds}-old-401", aside, checks=0)
    r54.EXE = r82.NEW
    was, now = (r79.mean_ms(aside / f"{ds}-{x}-401.jsonl") for x in ("stlsh-f", "old"))
    print("program of round 74, bank 401: " + ", ".join(f"{p} {was[p]:.4f} -> {now[p]:.4f} ({now[p] / was[p] - 1:+.1%})" for p in sorted(was)), flush=True)
    stlsh(ds)


def hnsw(ds, m=32):
    import r32
    import r34
    tag = f"{ds}-100-hnsw-{m}"
    path = r34.KEEP / f"{tag}.index"
    build = r32.graph_build(tag, path, [ROOT / "hnsw_time_r31", "build", "--data", r34.folder(ds), "--index", path,
                                        "--seed", 7, "--M", m, "--efc", 500])
    r34.check(build is not None, f"{tag} hit the 3 hour limit")
    r34.hnsw(ds, m)
    path.unlink()


def pqr_build(ds):
    import r32
    import r34
    final, work = r34.KEEP / f"{ds}-100-pqr-7", r34.TMP / f"{ds}-pqr-7"
    r34.check(not final.exists() and not work.exists(), final)
    _, cost = r32.run(f"{ds}-build-pqr-7", [sys.executable, "-I", ROOT / "pqr_disk.py", "build", r34.folder(ds), work,
                                            "--seed", 7], r32.THREADS)
    cost["sizes"] = {p.name: p.stat().st_size for p in work.iterdir()}
    work.replace(final)
    r34.save(r34.OUT / f"{ds}-build-pqr-7.json", cost)


def pqr(ds):
    import shutil
    import r34
    import r54
    r54.pqr_grid(ds, [.01, .005, .001], [0, 1], name=f"{ds}-pqr54")
    shutil.rmtree(r34.KEEP / f"{ds}-100-pqr-7")


def fast(ds):
    r70.fast(ds[:-4], FAST_BANKS, None, r73.plans(ds))


def scan8(ds):
    import r34
    import r54
    r54.stlsh_once(ds, 401, 401, ["scan8 scan8 2048 192 10000 64 0 0 0\n"], f"{ds}-scan8", r34.OUT / "raw", ("--terms", 0))


def lib(ds, case):
    import r34_lib  # puts out/pylib on the path
    import rabitqlib
    lists, real = LISTS[SIZES[ds]], rabitqlib.IvfIndex
    grid = list(r70.EF) if "symqg" in case else sorted({max(1, round(s * lists)) for s in SHARE})
    r34_lib.CASES[case] = dict(r34_lib.CASES[case], grid=grid)
    rabitqlib.IvfIndex = lambda dim, _, **kw: real(dim, lists, **kw)  # r34_lib.build asks for 4,096 lists
    r34_lib.build(ds, case)
    rabitqlib.IvfIndex = real
    r34_lib.search(ds, case)
    r34_lib.path(ds, case).unlink()


def summary():
    import numpy as np
    import summarize_r34 as S
    out34, targets = ROOT / "out/r34", {0.99: 10000, 0.995: 5000, 0.999: 1000}
    files = {"STLSH guaranteed": (out34 / "raw", "{ds}-stlsh-f-*.jsonl"), "PQR": (out34 / "raw", "{ds}-pqr54.jsonl"),
             "int8 scan": (out34 / "raw", "{ds}-scan8.jsonl"), "STLSH fast": (R74 / "raw", "{ds}-fast7-*.jsonl"),
             "HNSW": (out34 / "raw", "{ds}-hnsw-32.jsonl"), "SymphonyQG": (out34 / "raw", "{ds}-rabitq-symqg-raw.jsonl"),
             "RaBitQ 9-bit": (out34 / "raw", "{ds}-rabitq-ivf-9.jsonl"), "RaBitQ raw": (out34 / "raw", "{ds}-rabitq-ivf-raw.jsonl")}
    cost = {}

    def load(path):
        return json.loads(path.read_text()) if path.exists() else {}
    lines = ["# Round 74: number of points (DEEP, 96 dimensions, k = 50, 1,000 queries, 22 build threads)", "",
             "Cells: mean ms (setting, tie-aware recall).", ""]
    table = {}
    for ds, n in SHOWN.items():
        if not list((out34 / "raw").glob(f"{ds}-stlsh-f-*.jsonl")):
            continue
        score, nq = S.scorer(ds)
        for method, (folder, pattern) in files.items():
            got = [S.table([r for r in S.rows(f) if "plan" in r], score, nq) for f in sorted(folder.glob(pattern.format(ds=ds)))]
            if not got:
                continue
            g = {p: tuple(np.mean([x[p][j] for x in got], 0) for j in (0, 1, 2)) for p in got[0]}
            for t, ppm in targets.items():
                ok = [p for p, v in g.items() if v[2].mean() >= t]
                if method == "STLSH guaranteed":
                    ok = [p for p in g if p.endswith(f"-{ppm}")]
                if method == "PQR":
                    ok = [p for p in ok if f"-b{ppm / 1e6:g}-" in p]
                if ok:
                    p = min(ok, key=lambda p: g[p][0].mean())
                    table[method, n, t] = (g[p][0].mean(), p, g[p][2].mean())
                else:
                    table[method, n, t] = (None, "", max(v[2].mean() for v in g.values()))
        rule = load(ROOT / f"out/r54/{ds}-rankrule.json")
        banks = [load(f)["meta"]["build_s"] for f in sorted((out34 / "raw").glob(f"{ds}-stlsh-f-*.json"))]
        if banks:
            r = load(out34 / f"raw/{ds}-stlsh-f-401.json")["meta"]  # signs, int8 row with its 16 bytes of terms, length, group, uniform
            cost["STLSH guaranteed", n] = (float(np.mean(banks)) + rule["rule_s"], r["n"] * (r82.M // 8 + 64 * math.ceil((D + 16) / 64) + 6))
        said = out34 / f"logs/{ds}-fast7.txt"  # "... build 38.0 s, index 1.465 GB ..." for every bank
        got = re.findall(r" build ([0-9.]+) s, index ([0-9.]+) GB", said.read_text()) if said.exists() else []
        if got:
            cost["STLSH fast", n] = (float(np.mean([float(b) for b, _ in got])), float(got[0][1]) * 1e9)
        for method, name, key in (("HNSW", f"{ds}-100-hnsw-32-build", "seconds"), ("PQR", f"{ds}-build-pqr-7", "wall_s"),
                                  ("SymphonyQG", f"{ds}-rabitq-symqg-raw-build", "build_s"),
                                  ("RaBitQ 9-bit", f"{ds}-rabitq-ivf-9-build", "build_s"),
                                  ("RaBitQ raw", f"{ds}-rabitq-ivf-raw-build", "build_s")):
            c = load(out34 / f"{name}.json")
            if c:
                cost[method, n] = (c[key], c.get("bytes") or c.get("index_bytes") or sum(c.get("sizes", {}).values()))
    head = "| method | " + " | ".join(f"{n:,}" for n in SHOWN.values()) + " |"
    rule_ = "|---|" + "---|" * len(SHOWN)
    for t in targets:
        lines += [f"## Recall {t}", "", head, rule_]
        for method in files:
            cells = []
            for n in SHOWN.values():
                v = table.get((method, n, t))
                cells.append("" if v is None else f"unmet, best {v[2]:.5f}" if v[0] is None else f"{v[0]:.3f} ({v[1]}, {v[2]:.5f})")
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Build time (s), index size (GB, with the vectors where the file holds them)", "", head, rule_]
    for method in files:
        cells = [cost.get((method, n)) for n in SHOWN.values()]
        if any(cells):
            lines.append(f"| {method} | " + " | ".join("" if c is None else f"{c[0]:.1f}, {(c[1] or 0) / 1e9:.2f}" for c in cells) + " |")
    text = "\n".join(lines) + "\n"
    (R74 / "summary-scale.md").write_text(text)
    print(text)


def main(action, *args):
    if action == "summary":
        return summary()
    if action != "lib":
        register(args[0])
    {"rule": lambda ds: __import__("r54").rule(ds), "stlsh": stlsh, "stlsh-again": stlsh_again, "hnsw": hnsw, "pqr-build": pqr_build,
     "pqr": pqr, "fast": fast, "scan8": scan8, "lib": lib}[action](*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
