"""Round 74 E: which changes of the fast mode (fast/fast7.cc) are worth keeping. One change at a time is taken out of the full version, and
every version gets its own sweep of settings on the tuning queries.
    python3 -I r74_fast.py plans <set> <prefix>            writes the plan files <prefix>-{full,centre,nohead,gauss}.txt
    python3 -I r74_fast.py table <data folder> <prefix>    reads <prefix>-{...}-401.jsonl
Versions: full; centre (units by the distance of their centres, not by the z-score); nohead (no PCA coordinates apart); nolook (no second look at
1,024 signs); nofinish (exact distances for all rows that the int8 error bound cannot decide); bounds (neither second look nor finish, as in the
guaranteed mode); gauss (independent Gaussian directions instead of random signs with Hadamard transforms).
The time at a recall is read from the lower convex hull of (recall, mean ms) over the settings of a version: a mix of two settings over the
queries reaches every point between them. Recall counts a returned row when its distance is at most the 50th smallest one."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

WAIT = {"gist1m": (.01, .02, .03, .045, .07, .1, .15), "t2i1m": (.01, .02, .035, .06, .1, .16, .25), "laion1m": (.03, .06, .1, .16, .25, .35, .5),
        "coco": (.02, .04, .07, .12, .2, .3, .45), "imagenet1m": (.015, .03, .06, .1, .16, .25, .4)}
LEVEL = ((.01, 2.33), (.003, 2.75), (.001, 3.09), (.0003, 3.43))  # one level for both looks
RECALL = (.95, .98, .99, .995, .999)
VERSIONS = ("full", "centre", "nohead", "nolook", "nofinish", "bounds", "gauss")


def grid(src, version, ts, look=True, z3=4):
    out = []
    for i, w in enumerate(WAIT[src]):
        for j, (a, z) in enumerate(LEVEL):
            if abs(i - 2 * j) <= 1 or (i, j) in ((6, 2), (5, 1)):
                out += [f"{version}|t{t}|w{w:g}|a{a:g} {t} {a:g} 4 {w:g} {z if look else 0:g} {z3} 1" for t in ts]
    return out


def plans(ds, prefix):
    src = ds.split("-")[0]
    head = (64, 96, 128)
    files = {"full": grid(src, "full", head) + grid(src, "nolook", head, look=False) + grid(src, "nofinish", (64, 96), z3=0) + grid(src, "bounds", head, look=False, z3=0),
             "centre": grid(src, "centre", head), "nohead": grid(src, "nohead", (96, 128, 192)), "gauss": grid(src, "gauss", head)}
    for k, v in files.items():
        Path(f"{prefix}-{k}.txt").write_text("\n".join(v) + "\n")
    print({k: len(v) for k, v in files.items()})


def hull(points):
    """Lower convex hull of (recall, ms), from the fastest point to the one with the highest recall."""
    best = {}
    for r, m, *_ in points:
        best[r] = min(best.get(r, np.inf), m)
    pts, out = sorted(best.items()), []
    top = min(range(len(pts)), key=lambda i: (pts[i][1], -pts[i][0]))
    for p in pts[top:]:
        while len(out) > 1 and (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) >= (p[1] - out[-2][1]) * (out[-1][0] - out[-2][0]):
            out.pop()
        out.append(p)
    return out


def at(h, r):
    if r > h[-1][0]:
        return None
    if r <= h[0][0]:
        return h[0][1]
    return float(np.interp(r, [x for x, _ in h], [y for _, y in h]))


def table(folder, prefix):
    folder = Path(folder)
    kg = json.loads((folder / "metadata.json").read_text())["k"]
    gt = np.fromfile(folder / "ground_truth.bin", np.dtype([("d", "<f4"), ("i", "<u4")])).reshape(-1, kg)
    ok = [set(r["i"][r["d"] <= r["d"][49] * (1 + 1e-6)].tolist()) for r in gt]
    res = defaultdict(list)
    print("| version, t, patience, level | recall | mean ms | units | passing | after the second look | int8 | exact |\n|" + "---|" * 8)
    for f in ("full", "centre", "nohead", "gauss"):
        path = Path(f"{prefix}-{f}-401.jsonl")
        if not path.exists():
            continue
        rows = defaultdict(lambda: defaultdict(list))
        for line in path.open():
            r = json.loads(line)
            rows[r["plan"]][r["q"]].append(r)
        for plan, qs in rows.items():
            rec = np.mean([min(1, len(ok[q] & set(v[0]["ids"])) / 50) for q, v in qs.items()])
            ms = np.mean([np.median([x["ms"] for x in v]) for v in qs.values()])
            avg = lambda k: np.mean([v[0][k] for v in qs.values()])  # noqa: E731, B023
            res[plan.split("|")[0]].append((rec, ms, plan))
            print(f"| {plan.replace('|', ' ')} | {rec:.5f} | {ms:.3f} | " + " | ".join(f"{avg(k):.0f}" for k in ("units", "pass", "half", "q8", "exact")) + " |")
    hulls = {v: hull(res[v]) for v in VERSIONS if v in res}
    print("\n| version | " + " | ".join(f"{r}" for r in RECALL) + " | highest recall |\n|" + "---|" * (len(RECALL) + 2))
    for v, h in hulls.items():
        cell = []
        for r in RECALL:
            x, y = at(h, r), at(hulls["full"], r)
            cell.append("unmet" if x is None else f"{x:.3f}" + (f" ({y / x - 1:+.0%})" if v != "full" and y else ""))
        print(f"| {v} | " + " | ".join(cell) + f" | {h[-1][0]:.4f} |")
    print("\nIn brackets: what the full version saves against the version without that change. Best settings of the full version:")
    for r in RECALL:
        good = sorted((m, p, x) for x, m, p in res["full"] if x >= r)[:3]
        print(f"- {r}: " + "; ".join(f"{p} {m:.3f} ({x:.4f})" for m, p, x in good))


if __name__ == "__main__":
    {"plans": plans, "table": table}[sys.argv[1]](*sys.argv[2:])
