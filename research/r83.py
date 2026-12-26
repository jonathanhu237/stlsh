"""Round 83 (timed, Centaurus): the ablation of round 75 again with the design of round 81 (README, round 83; run_r83.sh).

    python3 -I r83.py run <set> <data> <page> <basis> <rank file> <folder with the random orders>
    python3 -I r83.py table [sets]     out/r83/summary.md

In the full design a query picks 192 signs among the first 2,048 directions or 384 among all 4,096. An arm changes one part. The two small
sets have 512 directions and 192 signs, as before, so their rows are those of round 75. One process per arm and bank, two timed passes, two
queries per level against the scalar reference. The order of the arms is shuffled per set and bank.
The time of a query is the median of its passes. A ratio is the mean time of the arm over that of the full design.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT, EXE = Path(os.environ.get("R83_OUT", ROOT / "out/r83")), Path(os.environ.get("STLSH_EXE", ROOT / "src81/stlsh_r81"))
TABLES = Path(os.environ.get("R83_TABLES", ROOT / "out/diag/r83"))
LEVELS, BANKS, PASSES, CHECKS = (10000, 1000), (401, 402), 2, 2
LARGE, SMALL = ("gist1m", "t2i1m", "laion1m", "coco", "imagenet1m"), ("mnist", "enron")
WAY, PAIRS = "v3-1024-w0-s1", "192:2048,384:4096"
# key: (row of the table, way of r74_visit.py, directions of the bank, signs of a query, folder of the tables, order of the rows)
ARMS = {
    "full": ("full design", f"{WAY}-t0", 4096, PAIRS, "tables", "key"),
    "ord": ("random directions", f"{WAY}-t0-ord", 4096, PAIRS, "tables", "key"),
    "ord384": ("random directions, 384 signs", f"{WAY}-t384-ord", 4096, "", "tables", "key"),
    "kl": ("Chernoff bound", f"{WAY}-t0-kl", 4096, PAIRS, "tables", "key"),
    "hoeff": ("Hoeffding bound", f"{WAY}-t0-hoeff", 4096, PAIRS, "tables", "key"),
    "norand": ("no randomization", f"{WAY}-t0-u", 4096, PAIRS, "tables", "key"),
    "few": ("192 signs of 2,048 for every query", WAY, 2048, "", "tables", "key"),
    "many": ("384 signs of 4,096 for every query", f"{WAY}-t384", 4096, "", "tables", "key"),
    "both2048": ("2,048 directions for both", f"{WAY}-t0", 2048, "192,384", "tables-b2048", "key"),
    "both4096": ("4,096 directions for both", f"{WAY}-t0", 4096, "192,384", "tables-b4096", "key"),
    "depth": ("fixed depth m = M", f"{WAY}-t0-n", 4096, PAIRS, "tables", "key"),
    "half": ("M / 2 directions", f"{WAY}-t0", 2048, "192:1024,384:2048", "tables-half", "key"),
    "twice": ("2 M directions", f"{WAY}-t0", 8192, "192:4096,384:8192", "tables-twice", "key"),
    "head": ("opposite head choice", f"{WAY}-t0-h16", 4096, PAIRS, "tables", "key"),
    "noint8": ("no int8 lower bound", f"{WAY}-t0-o", 4096, PAIRS, "tables", "key"),
    "id": ("rows in input order", f"{WAY}-t0", 4096, PAIRS, "tables", "id"),
    "sorted": ("visit sorted by bound", "v2-t0", 4096, PAIRS, "tables", "rp"),
}


def tables():
    """The folders of threshold and depth tables, copies so that the container sees them."""
    diag = ROOT / "out/diag"
    count = [f"r74/tables/count{t}-{p}.{x}" for t in (192, 384) for p in LEVELS for x in ("bin", "ref")]
    other = [f"r50/tables/{k}192-{p}" for k in ("ord", "kl", "hoeff") for p in LEVELS] + [f"r79/tables/{k}384-{p}" for k in ("ord", "kl", "hoeff") for p in LEVELS]
    at = {1024: "r83/depth-m1024", 2048: "r74/tables", 8192: "r83/depth-m8192"}
    deep = {(192, 4096): "r75/depth-m4096", (384, 4096): "r81/tables"}
    for name, few, many in (("tables", 2048, 4096), ("tables-b2048", 2048, 2048), ("tables-b4096", 4096, 4096), ("tables-half", 1024, 2048), ("tables-twice", 4096, 8192)):
        dst = TABLES / name
        dst.mkdir(parents=True, exist_ok=True)
        files = [diag / f for f in count] + [f for x in other for f in sorted(diag.glob(x + ".*"))] + [diag / "r74/tables/enclosures.f64"]
        files += [diag / deep.get((t, m), at.get(m)) / f"depth{t}-{p}.txt" for t, m in ((192, few), (384, many)) for p in LEVELS]
        for f in files:
            (dst / f.name).write_bytes(f.read_bytes())
        print(name, len(files), flush=True)


def run(name, data, page, basis, rank, orders, arms=""):
    import r74_visit
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    data = Path(data)
    meta, threads = json.loads((data / "metadata.json").read_text()), len(os.sched_getaffinity(0))
    n, nq = meta["num_points_in_base"], meta["num_queries"]
    for seed in BANKS:
        order = arms.split(",") if arms else list(ARMS)
        random.Random(f"r83-{name}-{seed}").shuffle(order)
        for arm in order:
            dst = OUT / f"raw/{name}-{seed}-{arm}.jsonl"
            if dst.exists():
                continue
            _, way, m, ts, table, stored = ARMS[arm]
            visit, first, ahead, warm, t, lines, dense, small, direct, fproj, rho, terms, _, head, blocks, block = r74_visit.options(way)
            head = head or 0
            test = next((r74_visit.KINDS[x] for x in way.split("-") if x in r74_visit.KINDS), "count" if head else "depth")
            rows = {"key": "sign", "id": f"{orders}/rank-id-{n}.bin", "rp": rank}[stored]
            plan, part = TABLES / f"plan-{name}-{arm}", TABLES / f"{name}-{arm}.part"
            plan.write_text("".join(f"{p} {test} {m} {t} {p} {warm} 0 0 0 {visit} 8 3\n" for p in LEVELS))
            cmd = [EXE, data, "--rank", rows, "--page", page, "--center", 1, "--order-plan", plan, "--order-basis", basis, "--order-tables", TABLES / table,
                   "--build-threads", threads, "--M", m, "--pca", head, "--seed", seed, "--k", 50, "--check", CHECKS, "--order-passes", PASSES, "--order-version", 33,
                   "--order-exact", 1, "--q8", 1, "--shift", 0, "--first", first, "--pf-sig", ahead, "--pf-lines", lines, "--dense", dense / 100, "--bytes", small,
                   "--direct", direct, "--fproj", fproj, "--terms", terms, "--blocks", blocks, "--block", block, "--out", part]
            if arm in ("both4096", "twice"):  # the cut may pass 2, the end of the tables
                cmd += ["--wide", 1]
            if arm == "noint8":
                cmd += ["--look8", 0]
            if arm == "norand":
                cmd += ["--uniforms", 0]
            if t == 0:
                cmd += ["--order-ts", ts, "--order-rho", rho]
            res = subprocess.run([str(c) for c in cmd], cwd=TABLES, env=dict(os.environ, OMP_NUM_THREADS=str(threads)), capture_output=True, text=True)
            if res.returncode or "order test failed" in res.stderr:
                raise SystemExit((name, arm, res.returncode, res.stderr[-2000:]))
            body = part.read_text().splitlines()
            if len(body) != 1 + len(LEVELS) * PASSES * nq:
                raise SystemExit((name, arm, len(body)))
            dst.write_bytes(part.read_bytes())
            part.unlink()
            print(name, seed, arm, "build", json.loads(body[0])["build_s"], flush=True)


def table(*names):
    import r75
    names = [n for n in names or SMALL + LARGE if n in SMALL or any((OUT / "raw").glob(f"{n}-*.jsonl"))]
    r75.OUT = ROOT / "out/r75"
    data = {n: {row: r75.read(n, arm) for row, arm in r75.rows(n)} for n in names if n in SMALL}
    r75.OUT = OUT
    data.update({n: {a[0]: r75.read(n, key) for key, a in ARMS.items()} for n in names if n in LARGE})
    mean = lambda v, i=0, s=None: sum(x[i] for k, x in v.items() if s in (None, k[0])) / sum(s in (None, k[0]) for k in v)  # noqa: E731
    out = ["# Round 83: one part of the guaranteed mode changed at a time", "", "First row: mean ms of the full design. Other rows: time over the full design (each bank alone).",
           "MNIST and Enron: the records of round 75, whose design is the same with 512 directions."]
    for lv in LEVELS:
        for title, cell in (("time", lambda g, b: f"{mean(g) / mean(b):.2f} ({', '.join(f'{mean(g, 0, s) / mean(b, 0, s):.2f}' for s in sorted({k[0] for k in g}))})"),
                            ("rows that reach the int8 bound (without it: the exact distance), and answers shared with the full design",
                             lambda g, b: f"{sum(x[1] or x[2] for x in g.values()) / sum(x[1] or x[2] for x in b.values()):.2f}, "
                                          f"{sum(len(g[k][3] & b[k][3]) for k in g) / sum(len(b[k][3]) for k in g):.4f}")):
            out += ["", f"## alpha = {lv / 1e6:g}, {title}", "", "| change | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
            for row in dict.fromkeys(row for n in names for row in data[n]):
                cells = []
                for n in names:
                    g, base = data[n].get(row, {}).get(lv), data[n]["full design"].get(lv)
                    if g and set(g) != set(base):
                        raise SystemExit(("queries differ", n, row, len(g), len(base)))
                    cells.append("" if not g else (f"{mean(g):.3f}" if title == "time" else f"{mean(g, 1):.0f}") if row == "full design" else cell(g, base))
                out.append(f"| {row} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    dict(tables=tables, run=run, table=table)[sys.argv[1]](*sys.argv[2:])
