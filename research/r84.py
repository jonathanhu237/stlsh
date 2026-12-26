"""Round 84 (timed, Centaurus): three rows of the ablation again, each with only one part changed (README, round 84; run_r84.sh).

    python3 -I r84.py run <set> <data> <page> <basis> [arms]
    python3 -I r84.py table [sets]     out/r84/summary.md, the whole ablation with the rows below in place of those of round 83

In round 83 three rows changed more than their name says.
  visit sorted by bound: the arm was the search of round 54, which projects the query on every direction of the bank in double precision
      and counts in 16 bits. Here it shares the projections, the counts, the fetches and the order of the rows with the full design.
  random directions: the arm projected the query on all directions of the bank although it uses t. Here the bank holds t directions.
      A query cannot choose t by the estimate for strong directions, so all queries take 192 or all take 384, and the faster of the two counts.
  Chernoff and Hoeffding bounds: these arms have no depth table. On sets without a head they are compared with the fixed depth m = M.
The full design runs again in the same job, and an arm here is compared with it. One process per arm and bank.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT, EXE = Path(os.environ.get("R84_OUT", ROOT / "out/r84")), Path(os.environ.get("STLSH_EXE", ROOT / "src81/stlsh_r81"))
TABLES = Path(os.environ.get("R84_TABLES", ROOT / "out/diag/r83/tables"))
WORK, OLD = Path(os.environ.get("R84_WORK", ROOT / "out/diag/r84")), Path(os.environ.get("R83_OUT", ROOT / "out/r83"))
LEVELS, CHECKS, PAIRS = (10000, 1000), 2, "192:2048,384:4096"
LARGE, SMALL = ("gist1m", "t2i1m", "laion1m", "coco", "imagenet1m"), {"mnist": 0, "enron": 16}  # the small sets with the rank of their head
SORTED, SWEEPS = (2, 64, 0), (3, 0, 1)  # visit, rows the search opens with, --direct
# key: (row of the table, test, directions of the bank, signs of a query or 0 for its own choice, way of visiting)
BIG = {"full": ("full design", "", 4096, 0, SWEEPS), "sorted": ("visit sorted by bound", "", 4096, 0, SORTED),
       "ord192": ("random directions, 192 signs", "ord", 192, 192, SWEEPS), "ord384": ("random directions, 384 signs", "ord", 384, 384, SWEEPS)}
FEW = {"full": ("full design", "", 512, 192, SWEEPS), "sorted": ("visit sorted by bound", "", 512, 192, SORTED),
       "ord192": ("random directions, 192 signs", "ord", 192, 192, SWEEPS)}


def run(name, data, page, basis, arms=""):
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    data, small, head = Path(data), name in SMALL, SMALL.get(name, 0)
    meta, threads = json.loads((data / "metadata.json").read_text()), len(os.sched_getaffinity(0))
    nq, passes = meta["num_queries"], 10 if small else 2
    for seed in (401, 402, 403, 404) if small else (401, 402):
        order = arms.split(",") if arms else list(FEW if small else BIG)
        random.Random(f"r84-{name}-{seed}").shuffle(order)
        for arm in order:
            dst = OUT / f"raw/{name}-{seed}-{arm}.jsonl"
            if dst.exists():
                continue
            _, test, m, t, (visit, warm, direct) = (FEW if small else BIG)[arm]
            test = test or ("count" if head else "depth")
            plan, part = WORK / f"plan-{name}-{arm}", WORK / f"{name}-{arm}.part"
            plan.write_text("".join(f"{p} {test} {m} {t} {p} {warm} 0 0 0 {visit} 8 3\n" for p in LEVELS))
            cmd = [EXE, data, "--rank", "sign", "--page", page, "--center", 1, "--order-plan", plan, "--order-basis", basis, "--order-tables", TABLES,
                   "--build-threads", threads, "--M", m, "--pca", head, "--seed", seed, "--k", 50, "--check", CHECKS, "--order-passes", passes,
                   "--order-version", 33, "--order-exact", 1, "--q8", 1, "--shift", 0, "--first", 1024, "--pf-sig", 8, "--pf-lines", 99, "--dense", 0,
                   "--bytes", 1, "--direct", direct, "--fproj", 1, "--terms", 1, "--blocks", 0, "--block", 1024, "--out", part]
            if m < 512:  # the program checks its default levels against the bank, although this search does not use them
                cmd += ["--levels", ",".join(str(x) for x in (32, 48, 64, 96, 128, 192, 256) if x <= m)]
            if t == 0:
                cmd += ["--order-ts", PAIRS, "--order-rho", 3]
            res = subprocess.run([str(c) for c in cmd], cwd=WORK, env=dict(os.environ, OMP_NUM_THREADS=str(threads)), capture_output=True, text=True)
            if res.returncode or "order test failed" in res.stderr:
                raise SystemExit((name, arm, res.returncode, res.stderr[-2000:]))
            body = part.read_text().splitlines()
            if len(body) != 1 + len(LEVELS) * passes * nq:
                raise SystemExit((name, arm, len(body)))
            dst.write_bytes(part.read_bytes())
            part.unlink()
            print(name, seed, arm, "build", json.loads(body[0])["build_s"], flush=True)


def table(*names):
    import r75
    import r83
    read = lambda out, name, key: (setattr(r75, "OUT", out), r75.read(name, key))[1]  # noqa: E731
    mean = lambda v, i=0, s=None: sum(x[i] for k, x in v.items() if s in (None, k[0])) / sum(s in (None, k[0]) for k in v)  # noqa: E731
    names = [n for n in names or (*SMALL, *LARGE) if any((OUT / "raw").glob(f"{n}-*.jsonl"))]
    data = {}  # {set: {row: (arm, what it is compared with)}}
    for n in names:
        small = n in SMALL
        old = ({row: read(ROOT / "out/r75", n, arm) for row, arm in r75.rows(n)} if small else {a[0]: read(OLD, n, key) for key, a in r83.ARMS.items()})
        new = {a[0]: read(OUT, n, key) for key, a in (FEW if small else BIG).items()}
        base, fixed = old["full design"], old.get("fixed depth m = M") or old["full design"]
        rows = {row: (g, fixed if row in ("Chernoff bound", "Hoeffding bound") else base) for row, g in old.items() if g and not row.startswith("random")}
        rows |= {row: (g, new["full design"]) for row, g in new.items() if g and row != "full design"}
        rows["full design, again"] = (new["full design"], base)
        data[n] = rows
    first = ["full design", "full design, again", "random directions, 192 signs", "random directions, 384 signs"]
    order = list(dict.fromkeys(first + [row for n in reversed(names) for row in data[n]]))
    out = ["# Round 84: one part of the guaranteed mode changed at a time (rounds 75, 83 and 84)", "",
           "First row: mean ms of the full design. Other rows: time over the full design of the same job (each bank alone).",
           "Chernoff and Hoeffding bounds: over the fixed depth m = M, except with a head (Enron)."]
    for lv in LEVELS:
        for title, cell in (("time", lambda g, b: f"{mean(g) / mean(b):.2f} ({', '.join(f'{mean(g, 0, s) / mean(b, 0, s):.2f}' for s in sorted({k[0] for k in g}))})"),
                            ("rows that reach the int8 bound (without it: the exact distance), and answers shared with the full design",
                             lambda g, b: f"{sum(x[1] or x[2] for x in g.values()) / sum(x[1] or x[2] for x in b.values()):.2f}, "
                                          f"{sum(len(g[k][3] & b[k][3]) for k in g) / sum(len(b[k][3]) for k in g):.4f}")):
            out += ["", f"## alpha = {lv / 1e6:g}, {title}", "", "| change | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
            for row in order:
                cells = []
                for n in names:
                    if row not in data[n]:
                        cells.append("")
                        continue
                    g, b = (x[lv] for x in data[n][row])
                    if set(g) != set(b):
                        raise SystemExit(("queries differ", n, row, len(g), len(b)))
                    cells.append((f"{mean(g):.3f}" if title == "time" else f"{mean(g, 1):.0f}") if row == "full design" else cell(g, b))
                out.append(f"| {row} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    dict(run=run, table=table)[sys.argv[1]](*sys.argv[2:])
