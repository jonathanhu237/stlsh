#!/usr/bin/env python3
"""Mean query time and recall of answer files.

    python3 score.py <data set> <answers ...> [--k 50] [--target 0.99] [--first 100] [--tails]

Reads the lines of the stlsh program and of baselines/libraries.py (JSON) and those of the drivers in baselines/drivers
("RESULT setting query ms ids ...", and for ADSampling "IDS setting query ms coordinates ids ..."). The time of a query is the median over the passes. A returned point counts as correct when its exact
distance is at most the k-th smallest one, up to k points in total, so points at equal distance are worth the same. The k-th distances come
from ground_truth.bin and the distances of the answers are computed here. With --target only the fastest setting of each file that reaches
the target is printed. --first scores the first queries only. --tails adds the 99th percentile of the time, the mean recall of the worst 1% of the
queries and the share of the queries with a recall below 0.99.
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


def read_meta(dataset):
    meta = json.loads((dataset / "metadata.json").read_text())
    return meta["num_points_in_base"], meta["num_dimensions"], meta["num_queries"]


def read_queries(dataset):
    return np.fromfile(dataset / "queries.bin", "<f4").reshape(read_meta(dataset)[2], -1)


def read_truth(dataset):
    return np.fromfile(dataset / "ground_truth.bin", PAIR).reshape(read_meta(dataset)[2], -1)


def scored(dataset, path, k, first=None):
    """{setting: (ms, recall)} with one entry per query in both arrays."""
    n, d, nq = read_meta(dataset)
    base = np.memmap(dataset / "base.bin", "<f4", mode="r", shape=(n, d))
    queries, truth = read_queries(dataset).astype(np.float64), read_truth(dataset)["id"]
    if not 1 <= k <= truth.shape[1]:
        raise SystemExit(f"{dataset} has {truth.shape[1]} true neighbors per query, not {k}")
    truth, expected = truth[:, :k], min(nq, first or nq)
    distance = lambda q, ids: ((base[ids].astype(np.float64) - queries[q]) ** 2).sum(1)
    limit, times, recall = {}, defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for setting, q, ms, ids in rows(path):
        if not 0 <= q < nq:
            raise SystemExit(f"{path}: the data set has no query {q}")
        if q >= expected:
            continue
        times[setting][q].append(ms)
        if q not in limit:
            limit[q] = distance(q, truth[q]).max()
        ids = [i for i in dict.fromkeys(ids[:k]) if 0 <= i < n]
        found = min(int((distance(q, ids) <= limit[q]).sum()), k) / k if ids else 0.
        recall[setting][q] = min(found, recall[setting].get(q, 1.))  # the lowest of the passes, should they differ
    for setting, per in times.items():
        if len(per) != expected or len({len(ms) for ms in per.values()}) != 1:
            raise SystemExit(f"{path}: answers of setting {setting} are missing")
    return {s: (np.array([np.median(per[q]) for q in sorted(per)]), np.array([recall[s][q] for q in sorted(per)])) for s, per in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("answers", nargs="+", type=Path)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--target", type=float)
    parser.add_argument("--first", type=int)
    parser.add_argument("--tails", action="store_true")
    a = parser.parse_args()
    print(f"{'file':32s} {'setting':>16s} {'ms':>9s} {'recall':>8s}" + (f" {'p99 ms':>9s} {'worst 1%':>9s} {'< 0.99':>7s}" if a.tails else ""))
    for path in a.answers:
        table = [(ms.mean(), recall.mean(), setting, ms, recall) for setting, (ms, recall) in scored(a.dataset, path, a.k, a.first).items()]
        if a.target:
            table = sorted((row for row in table if row[1] >= a.target - 1e-9), key=lambda row: row[0])[:1]
        for mean, average, setting, ms, recall in table:
            line = f"{path.name:32s} {setting:>16s} {mean:9.3f} {average:8.4f}"
            if a.tails:
                worst = np.sort(recall)[:max(1, len(recall) // 100)].mean()
                line += f" {np.percentile(ms, 99):9.3f} {worst:9.3f} {np.mean(recall < 0.99 - 1e-9):7.1%}"
            print(line)
        if not table:
            print(f"{path.name:32s} " + (f"no setting reaches {a.target}" if a.target else "no answers"))


if __name__ == "__main__":
    main()
