"""Round 75: the timed ablation of the guaranteed mode (README, rounds 74 part J and 75).

    python3 -I r75.py arms <set>       the arms of a data set, for r74_visit.py
    python3 -I r75.py table [sets]     out/r75/summary.md: the time of every arm over the full design, per level

Every arm runs the final program (src78) with the same directions, uniforms and queries as the full design and changes one part.
In the full design every query picks 192 or 384 signs. The sets with 512 directions have 192 (README, round 78).
The time of a query is the median of its passes. A ratio is the mean time of the arm over that of the full design, over all
queries and banks. The spread is the ratio of each bank alone.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/r75"
RANK = dict(mnist=0, enron=16, gist1m=0, t2i1m=0, laion1m=0, coco=0, imagenet1m=0)
BANK = dict(mnist=512, enron=512)  # directions, 2,048 elsewhere
FIXED = "v3-1024-w0-s1"  # the program's defaults (README, round 74, part M), 192 signs


def rows(name):
    """(row of the table, arm) of a data set."""
    m, head = BANK.get(name, 2048), RANK[name]
    pick = m == 2048
    base = f"{FIXED}-t0" if pick else FIXED
    out = [("full design", f"{base}@key"), ("random directions", f"{base}-ord@key"), ("Chernoff bound", f"{base}-kl@key"), ("Hoeffding bound", f"{base}-hoeff@key"),
           ("no randomization", f"{base}-u@key")]
    if pick:
        out += [("192 signs for every query", f"{FIXED}@key"), ("384 signs for every query", f"{FIXED}-t384@key")]
        # The choice of a query assumes the strongest directions, so random ones also run with 384 signs for every query.
        out.append(("random directions, 384 signs", f"{FIXED}-t384-ord@key"))
    if not head:
        out.append(("fixed depth m = M", f"{base}-n@key"))
    return out + [("M / 2 directions", f"{base}-m{m // 2}@key"), ("2 M directions", f"{base}-m{2 * m}@key"), ("opposite head choice", f"{base}-h{0 if head else 16}@key"),
                  ("no int8 lower bound", f"{base}-o@key"), ("rows in input order", f"{base}@id"), ("visit sorted by bound", "v2-t0@rp" if pick else "v2@rp")]


def read(name, arm):
    """{level: {(bank, query): (median ms, rows with an int8 bound, exact distances, answers)}}"""
    got = {}
    for f in sorted((OUT / "raw").glob(f"{name}-[0-9]*-{arm}.jsonl")):
        seed, rest = f.stem[len(name) + 1:].split("-", 1)
        if rest != arm:
            continue
        for line in f.read_text().splitlines()[1:]:
            r = json.loads(line.replace(":inf", ":1e300"))
            got.setdefault(int(r["plan"]), {}).setdefault((seed, r["q"]), []).append(r)
    return {lv: {k: (sorted(x["ms"] for x in v)[len(v) // 2], v[0]["q8"], v[0]["checked"], set(v[0]["ids"])) for k, v in g.items()} for lv, g in got.items()}


def table(*names):
    names = [n for n in names or RANK if any((OUT / "raw").glob(f"{n}-[0-9]*.jsonl"))]
    data = {n: {row: read(n, arm) for row, arm in rows(n)} for n in names}
    order = list(dict.fromkeys(row for n in names for row in data[n]))
    levels = sorted({lv for n in names for g in data[n].values() for lv in g}, reverse=True)
    out = ["# Round 75: one part of the guaranteed mode changed at a time", "", "First row: mean ms of the full design. Other rows: time over the full design (each bank alone)."]
    for lv in levels:
        out += ["", f"## alpha = {lv / 1e6:g}", "", "| change | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for row in order:
            cells = []
            for n in names:
                g, base = data[n].get(row, {}).get(lv), data[n]["full design"].get(lv)
                if not g or not base:
                    cells.append("")
                    continue
                if set(g) != set(base):
                    raise SystemExit(("queries differ", n, row, len(g), len(base)))
                mean = lambda v, s=None: sum(x[0] for k, x in v.items() if s in (None, k[0])) / sum(s in (None, k[0]) for k in v)  # noqa: E731
                if row == "full design":
                    cells.append(f"{mean(g):.3f}")
                else:
                    cells.append(f"{mean(g) / mean(base):.2f} ({', '.join(f'{mean(g, s) / mean(base, s):.2f}' for s in sorted({k[0] for k in g}))})")
            out.append(f"| {row} | " + " | ".join(cells) + " |")
        out += ["", "Rows that reach the int8 bound (without it: the exact distance), over the full design, and answers shared with it:", "",
                "| change | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for row in order:
            cells = []
            for n in names:
                g, base = data[n].get(row, {}).get(lv), data[n]["full design"].get(lv)
                if not g or not base:
                    cells.append("")
                    continue
                work = lambda v: sum(x[1] or x[2] for x in v.values())  # noqa: E731
                same = sum(len(g[k][3] & base[k][3]) for k in g) / sum(len(base[k][3]) for k in g)
                cells.append(f"{work(g) / len(g):.0f}" if row == "full design" else f"{work(g) / work(base):.2f}, {same:.4f}")
            out.append(f"| {row} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1] == "arms":
        print(",".join(arm for _, arm in rows(sys.argv[2])))
    else:
        table(*sys.argv[2:])
