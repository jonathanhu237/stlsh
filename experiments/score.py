#!/usr/bin/env python3
"""Mean query time and recall of answer files.

    python3 score.py <data set> <answers ...> [--k 50] [--target 0.99]

Reads the lines of the stlsh program and of baselines/libraries.py (JSON) and those of the drivers in baselines/drivers
("RESULT setting query ms ids ...", and for ADSampling "IDS setting query ms coordinates ids ...", where the setting is its position in the list of
settings). The time of a query is the median over the passes. A returned point counts as correct when its exact
distance is at most the k-th smallest one, up to k points in total, so points at equal distance are worth the same. The k-th distances come
from ground_truth.bin and the distances of the answers are computed here. With --target only the fastest setting of each file that reaches
the target is printed.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PAIR = np.dtype([("distance", "<f4"), ("id", "<u4")])


def rows(path):
    for line in path.open():
        if line.startswith("RESULT "):
            _, setting, q, ms, *ids = line.split()
            yield setting, int(q), float(ms), list(map(int, ids))
        elif line.startswith("IDS "):
            _, setting, q, ms, _, *ids = line.split()
            yield setting, int(q), float(ms), list(map(int, ids))
        elif line.startswith("{"):
            r = json.loads(line)
            setting = r.get("setting", r.get("plan", r.get("alpha")))
            yield str(setting), r.get("query", r.get("q")), r["ms"], r["ids"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("answers", nargs="+", type=Path)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--target", type=float)
    a = parser.parse_args()
    meta = json.loads((a.dataset / "metadata.json").read_text())
    n, d, nq = meta["num_points_in_base"], meta["num_dimensions"], meta["num_queries"]
    base = np.memmap(a.dataset / "base.bin", "<f4", mode="r", shape=(n, d))
    queries = np.fromfile(a.dataset / "queries.bin", "<f4").reshape(nq, d).astype(np.float64)
    truth = np.fromfile(a.dataset / "ground_truth.bin", PAIR).reshape(nq, -1)["id"][:, :a.k]
    distance = lambda q, ids: ((base[ids].astype(np.float64) - queries[q]) ** 2).sum(1)
    limit = [distance(q, truth[q]).max() for q in range(nq)]

    print(f"{'file':32s} {'setting':>16s} {'ms':>9s} {'recall':>8s}")
    for path in a.answers:
        times, recall = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
        for setting, q, ms, ids in rows(path):
            times[setting][q].append(ms)
            if q not in recall[setting]:
                ids = [i for i in dict.fromkeys(ids) if 0 <= i < n]
                recall[setting][q] = min(int((distance(q, ids) <= limit[q]).sum()), a.k) / a.k if ids else 0.
        table = [(float(np.mean([np.median(t) for t in per.values()])), float(np.mean(list(recall[s].values()))), s) for s, per in times.items()]
        if a.target:
            table = sorted(row for row in table if row[1] >= a.target)[:1]
        for ms, r, s in table:
            print(f"{path.name:32s} {s:>16s} {ms:9.3f} {r:8.4f}")
        if not table:
            print(f"{path.name:32s} no setting reaches {a.target}")


if __name__ == "__main__":
    main()
