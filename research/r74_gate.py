"""Round 74, part D: the gate before the freeze (README, round 74, parts I and K). Timed on Centaurus (run_r74.sh gate).

    python3 -I r74_gate.py run <set> <data> <page> <tables> <folder> [banks]
    python3 -I r74_gate.py score [set ...]        applies the written rules
    python3 -I r74_gate.py order [set ...]        applies the written rules of part K to the arms of run_r74.sh trees
    python3 -I r74_gate.py confirm <set> <data> <page> <tables> <folder>    part M: the base after the gate and four arms, on two fresh banks
    python3 -I r74_gate.py settle                 applies the written rules of part M, exit code 3 when one of them asks for a change

One run of the program holds the design at t = 192, 128, 384 and at the t that every query chooses for itself, in an order shuffled
per bank, at both levels, two passes. The side arms change one thing each and run on the first bank. The first run also checks two
queries of every setting against the scalar reference. BASE is the design: which options it has is decided before the job starts.
The gate led to the base of CONFIRM: the opening by bound comes back and no block is read whole.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT, EXE = ROOT / "out/r74/gate", Path(os.environ.get("STLSH_EXE", ROOT / "stlsh_r74"))
STORED = os.environ.get("STORED", "key")  # the storage order of the design, and its blocks: order() writes the three to out/r74/order.env
BLOCK = os.environ.get("ORDER", "-c1") + os.environ.get("BLOCK", "")  # -c1: most passing rows first, -k256: 256 rows instead of 1,024
SIZE = os.environ.get("BLOCK", "")
BASE = "v3-1024-w0-d33-s2" + BLOCK
LEVELS, BANKS = (10000, 1000), (421, 422)
SIDE = {"whole blocks above 20%": "v3-1024-w0-d20-s2" + BLOCK, "whole blocks above 50%": "v3-1024-w0-d50-s2" + BLOCK, "no whole blocks": "v3-1024-w0-s2" + BLOCK,
        "blocks in storage order": "v3-1024-w0-d33-s2" + SIZE, "that, and a bound per row": "v3-1024-w0-d33" + SIZE,
        "that, 16-bit counts, double projections": "v3-1024-w0-d33-b0-j0" + SIZE, "opening by bound": "v3-1024-w0-d33-s1" + BLOCK,
        "opening of n / 256": "v3-256-w0-d33-s2" + BLOCK, "opening of n / 4096": "v3-4096-w0-d33-s2" + BLOCK}
SETS = ("gist1m", "t2i1m", "laion1m", "coco", "imagenet1m")
CONFIRM = {"base": "v3-1024-w0-s1", "old": "v3-1024-w0-b0-j0", "n256": "v3-256-w0-s1", "n4096": "v3-4096-w0-s1", "whole": "v3-1024-w0-s1-d33"}
FRESH = (423, 424)


def call(name, seed, arm, way, rows, data, page, tables, folder, check=0, stored=STORED):
    import r74_visit
    dst = OUT / f"{name}-{seed}-{arm}.jsonl"
    if dst.exists():
        return
    visit, first, ahead, warm, _, lines, dense, small, direct, fproj, rho, terms, _, _, blocks, block = r74_visit.options(way)
    data, folder = Path(data), Path(folder)
    meta = json.loads((data / "metadata.json").read_text())
    n, nq = meta["num_points_in_base"], meta["num_queries"]
    plan, part = folder / f"plan-gate-{name}", folder / f"gate-{name}.part"
    plan.write_text("".join(f"{p}-t{t} depth 2048 {t} {p} {warm} 0 0 0 {visit} 8 3\n" if t != "scan" else f"{p}-scan scan8 2048 192 {p} 64 0 0 0\n" for t, p in rows))
    threads = len(os.sched_getaffinity(0))
    cmd = [EXE, data, "--rank", "sign" if stored == "key" else folder / f"rank-{stored}-{n}.bin", "--page", page, "--center", 1, "--order-plan", plan, "--order-basis", folder / "unused.V",
           "--order-tables", tables, "--build-threads", threads, "--M", 2048, "--pca", 0, "--seed", seed, "--k", 50, "--check", check, "--order-passes", 2,
           "--order-version", 33, "--order-exact", 1, "--q8", 1, "--shift", 0, "--first", first, "--pf-sig", ahead, "--pf-lines", lines, "--dense", 1 / 3 if dense == 33 else dense / 100, "--bytes", small,
           "--direct", direct, "--fproj", fproj, "--terms", terms, "--blocks", blocks, "--block", block, "--order-ts", "128,384", "--order-rho", rho, "--out", part]
    res = subprocess.run([str(c) for c in cmd], cwd=folder, env=dict(os.environ, OMP_NUM_THREADS=str(threads)), capture_output=True, text=True)
    if res.returncode or "order test failed" in res.stderr:
        raise SystemExit((name, arm, res.returncode, res.stderr[-2000:]))
    body = part.read_text().splitlines()
    if len(body) != 1 + len(rows) * 2 * nq:
        raise SystemExit((name, arm, len(body)))
    dst.write_bytes(part.read_bytes())
    part.unlink()
    print(name, seed, arm, "build", round(json.loads(body[0])["build_s"], 2), flush=True)


def run(name, data, page, tables, folder, banks=None):
    OUT.mkdir(parents=True, exist_ok=True)
    banks = [int(x) for x in banks.split(",")] if banks else BANKS
    at = (data, page, tables, folder)
    for seed in banks:
        rows = [(t, p) for t in (192, 128, 384, 0) for p in LEVELS]
        random.Random(seed).shuffle(rows)
        call(name, seed, "design", BASE, rows, *at, check=2 if seed == banks[0] else 0)
    for i, way in enumerate(SIDE.values()):
        call(name, banks[0], f"side{i}", way, [(192, p) for p in LEVELS], *at)
    call(name, banks[0], "scan", BASE, [("scan", LEVELS[0])], *at)


def confirm(name, data, page, tables, folder):
    for seed in FRESH:
        arms = list(CONFIRM)
        random.Random(f"{name}-{seed}").shuffle(arms)
        for arm in arms:
            call(name, seed, arm, CONFIRM[arm], [(192, p) for p in LEVELS], data, page, tables, folder)


def settle():
    flat = lambda rows: [x for row in rows for x in row]  # noqa: E731
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    cells, by = {}, {}
    for name in SETS:
        got = {(arm, s): read(name, s, arm) for arm in CONFIRM for s in FRESH}
        for p in LEVELS:
            ms = {k: mean(flat(v[f"{p}-t192"])) for k, v in got.items()}
            cells[name, p] = {arm: mean([ms[arm, s] for s in FRESH]) for arm in CONFIRM}
            by[name, p] = {arm: [ms[arm, s] / ms["base", s] - 1 for s in FRESH] for arm in CONFIRM}
    text = {"old": "bound per row, 16-bit counts, double projections", "n256": "opening of n / 256", "n4096": "opening of n / 4096", "whole": "whole blocks above a third"}
    print("| set | alpha | base, ms | " + " | ".join(text.values()) + " |\n|---|---|---|" + "---|" * len(text))
    for (name, p), c in cells.items():
        print(f"| {name} | {p / 1e6:g} | {c['base']:.3f} | " + " | ".join(f"{c[a] / c['base'] - 1:+.1%} ({', '.join(f'{v:+.1%}' for v in by[name, p][a])})" for a in text) + " |")
    change = []
    worst = max(c["base"] / c["old"] - 1 for c in cells.values())
    print(f"\n1. The base against the old path, slowest cell {worst:+.1%} (at most +3%): {'stays' if worst <= .03 else 'does not pass'}")
    if worst > .03:
        change.append(1)
    for arm in ("n256", "n4096"):
        m = mean([c[arm] / c["base"] - 1 for c in cells.values()])
        print(f"2. {text[arm]}: mean {m:+.1%} (changes the opening at -3% or less)")
        if m <= -.03:
            change.append(2)
    print(f"3. {text['whole']}, for one sentence of the paper: mean {mean([c['whole'] / c['base'] - 1 for c in cells.values()]):+.1%}")
    print("the design stays" if not change else f"rules {sorted(set(change))} ask for a change")
    sys.exit(3 if change else 0)


def read(name, seed, arm):
    """setting -> times, queries x passes"""
    f, out = OUT / f"{name}-{seed}-{arm}.jsonl", {}
    if f.exists():
        for line in f.read_text().splitlines()[1:]:
            r = json.loads(line.replace(":inf", ":1e300"))
            out.setdefault(r["plan"], {}).setdefault(r["q"], [0, 0])[r["rep"]] = r["ms"]
    return {p: [v for _, v in sorted(g.items())] for p, g in out.items()}


def score(*sets):
    import numpy as np
    mean = lambda v: float(np.mean(v))
    cells, side, slow3 = {}, {}, {}
    for name in sets or SETS:
        runs = {s: read(name, s, "design") for s in BANKS}
        if not all(runs.values()):
            continue
        for p in LEVELS:
            ms = {t: np.concatenate([np.array(runs[s][f"{p}-t{t}"]) for s in BANKS]) for t in (192, 128, 384, 0)}
            base = mean(ms[192])
            pick = np.stack([ms[t][:, 0] for t in (128, 384)]).argmin(0)  # chosen by the first pass, timed by the second
            best = mean(np.where(pick, ms[384][:, 1], ms[128][:, 1])) / mean(ms[192][:, 1]) - 1
            rel = {t: mean(v) / base - 1 for t, v in ms.items()}
            cells[name, p] = rel
            one = mean(runs[BANKS[0]][f"{p}-t192"])
            print(f"\n{name}, alpha {p / 1e6:g}: t 192 {base:.3f} ms, t 128 {rel[128]:+.1%}, t 384 {rel[384]:+.1%}, chosen per query {rel[0]:+.1%}, "
                  f"the better of 128 and 384 in hindsight {best:+.1%}")
            scan = read(name, BANKS[0], "scan")
            if scan:
                v = mean(next(iter(scan.values())))
                print(f"  int8 scan without a test {v:.3f} ({v / base - 1:+.1%})")
            for i, text in enumerate(SIDE):
                g = read(name, BANKS[0], f"side{i}")
                if g:
                    v = mean(g[f"{p}-t192"])
                    side[text, name, p] = v / one - 1
                    print(f"  bank {BANKS[0]}, {text}: {v:.3f} ({v / one - 1:+.1%} against {one:.3f})")
    if not cells:
        return
    n = len(cells)
    print(f"\n## Rules ({n} cells)")
    good, bad = [c for c, r in cells.items() if r[0] <= -.1], [c for c, r in cells.items() if r[0] > .03]
    print(f"2. t per query saves 10% or more in {len(good)} cells (needs 6 of 10), more than 3% slower in {len(bad)}: {'passes' if len(good) >= 6 and not bad else 'stays at 192'}")
    get = lambda text: {c: side[text, *c] for c in cells if (text, *c) in side}
    no = get("no whole blocks")
    print(f"4. leaving out whole blocks: COCO {[f'{v:+.1%}' for c, v in no.items() if c[0] == 'coco']}, smallest {min(no.values(), default=0):+.1%} (they stay if COCO loses 25% or more without them and no cell gains over 3%)")
    for text in SIDE:
        g = get(text)
        if g:
            print(f"   {text}: mean {mean(list(g.values())):+.1%}, from {min(g.values()):+.1%} to {max(g.values()):+.1%}, faster by over 3% in {sum(v < -.03 for v in g.values())} cells")


def order(*sets):
    """Part K, on the arms of r74_visit.py: the order of the blocks, then their size, then the storage order, each on the base that the step before leaves."""
    import numpy as np
    base, hard = "v3-1024-w0-d33-s2", ("laion1m", "coco", "imagenet1m")
    names = {"blocks in storage order": base + "@key", "most passing rows first": base + "-c1@key", "that, blocks of 256": base + "-c1-k256@key",
             "that, stored by the main directions": base + "-c1@kd16", "both": base + "-c1-k256@kd16"}
    ms, rows = {}, {}
    for name in sets or SETS:
        for text, arm in names.items():
            for seed in BANKS:
                f = ROOT / "out/r74/visit" / f"{name}-{seed}-{arm}.jsonl"
                for line in f.read_text().splitlines()[1:] if f.exists() else ():
                    r = json.loads(line.replace(":inf", ":1e300"))
                    ms.setdefault((name, int(r["plan"]), text), []).append(r["ms"])
                    if r["rep"] == 0:
                        rows.setdefault((name, int(r["plan"]), text), []).append((r["heads"], r["q8"], r["checked"]))
    cells = sorted({k[:2] for k in ms}, key=lambda c: (SETS.index(c[0]), -c[1]))
    print("| set | alpha |" + "".join(f" {t} |" for t in names) + "\n|---|---|" + "---|" * len(names))
    for c in cells:
        print(f"| {c[0]} | {c[1] / 1e6:g} |" + "".join(f" {np.mean(ms[*c, t]):.3f} ({np.mean([r[0] for r in rows[*c, t]]):,.0f} pass, {np.mean([r[1] for r in rows[*c, t]]):,.0f} bounded) |" if (*c, t) in ms else " |" for t in names))
    rel = lambda new, old: {c: float(np.mean(ms[*c, new]) / np.mean(ms[*c, old]) - 1) for c in cells if (*c, new) in ms and (*c, old) in ms}
    tell = lambda g: ", ".join(f"{c[0]} {c[1] / 1e6:g} {v:+.1%}" for c, v in g.items())
    one = rel("most passing rows first", "blocks in storage order")
    sets5 = [s for s in hard if (s, LEVELS[0]) in one and np.mean([one[s, p] for p in LEVELS]) <= -.05]
    first = len(sets5) >= 2 and max(one.values()) <= .03
    print(f"\n1. Blocks with most passing rows first: {tell(one)}. 5% or more on {len(sets5)} hard sets (needs 2), slowest cell {max(one.values()):+.1%} (at most +3%): {'stays' if first else 'dropped'}")
    two = rel("that, blocks of 256", "most passing rows first")
    small = np.mean(list(two.values())) <= -.03 and max(two.values()) < .03
    print(f"2. Blocks of 256 rows: {tell(two)}. Mean {np.mean(list(two.values())):+.1%} (needs -3%), slowest cell {max(two.values()):+.1%} (under +3%): {'adopted' if small else 'no, 1,024 stays'}")
    three = rel("both", "that, blocks of 256") if small else rel("that, stored by the main directions", "most passing rows first")
    sets10 = [s for s in hard if (s, LEVELS[0]) in three and max(three[s, p] for p in LEVELS) <= -.1]
    kd = len(sets10) >= 2 and max(three.values()) <= .03
    print(f"3. Stored by the main directions: {tell(three)}. 10% or more at both levels on {len(sets10)} hard sets (needs 2), slowest cell {max(three.values()):+.1%} (at most +3%): "
          f"{'adopted' if kd else 'no, the signs stay'}")
    if {c[0] for c in cells} == set(SETS):
        (ROOT / "out/r74/order.env").write_text(f"export ORDER={'-c1' if first else ''} BLOCK={'-k256' if small else ''} STORED={'kd16' if kd else 'key'}\n")


if __name__ == "__main__":
    {"run": run, "score": score, "order": order, "confirm": confirm, "settle": settle}[sys.argv[1]](*sys.argv[2:])
