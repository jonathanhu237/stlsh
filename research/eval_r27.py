#!/usr/bin/env python3
"""Validate Round 27 outputs and score against the original 100 query records.

Without input paths, convert out/r27/raw and write results plus metrics.jsonl.
With paths, check the published JSONL files from scratch and print their scores.
With --verify, reread the whole publication and compare with metrics.jsonl.
"""
import argparse
import ctypes
import json
import math
from pathlib import Path
import re
import statistics

import numpy as np

K = 50
NQ = 100
SETS = ("mnist", "enron", "trevi", "p53")


def atomic_lines(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as out:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)
    temp.replace(path)


def read(path):
    with path.open() as f:
        header = json.loads(next(f))
        answers = [json.loads(line) for line in f]
    return header, answers


def validate(h, rows, n):
    for key in ("method", "source_commit", "setting", "threads", "dataset", "build_s",
                "index_bytes", "peak_rss_bytes", "index_storage"):
        if key not in h:
            raise ValueError(f"missing {key}")
    if (h.get("k") != K or not h["setting"] or not math.isfinite(h["build_s"]) or h["build_s"] < 0
            or h["index_bytes"] < 0 or h["peak_rss_bytes"] <= 0):
        raise ValueError("invalid header")
    if h["threads"] != (8 if h["method"] == "pdetlsh" else 1):
        raise ValueError("unexpected query thread count")
    if (len(set(h["physical_cpus"])) != 8 or h["smt_siblings_used"]
            or h["cpus"] != h["physical_cpus"][:h["threads"]]):
        raise ValueError("invalid core allocation")
    if [r["qid"] for r in rows] != list(range(NQ)):
        raise ValueError("expected queries 0 through 99 in order")
    for r in rows:
        ids = r["ids"]
        if len(ids) != K:
            raise ValueError(f"query {r['qid']} returned {len(ids)} IDs")
        if any(type(i) is not int or not 0 <= i < n for i in ids):
            raise ValueError(f"query {r['qid']} returned an invalid ID")
        if len(set(ids)) != K:
            raise ValueError(f"query {r['qid']} returned {len(set(ids))} distinct IDs")
        if not math.isfinite(r["ms"]) or r["ms"] <= 0:
            raise ValueError(f"query {r['qid']} has invalid latency")


class Truth:
    def __init__(self, folder, lib):
        meta = json.loads((folder / "metadata.json").read_text())
        self.n, self.d = meta["num_points_in_base"], meta["num_dimensions"]
        if meta["num_queries"] != NQ or meta["k"] < K:
            raise ValueError(meta)
        self.x = np.memmap(folder / "base.bin", dtype="<f4", mode="r").reshape(self.n, self.d)
        self.q = np.fromfile(folder / "queries.bin", dtype="<f4").reshape(NQ, self.d)
        self.gt = np.fromfile(folder / "ground_truth.bin", dtype=[("dist", "<f4"), ("id", "<u4")])
        self.gt = self.gt.reshape(NQ, meta["k"])[:, :K]
        self.ids = self.gt["id"].copy()
        if self.ids.max() >= self.n or any(len(set(r)) != K for r in self.ids):
            raise ValueError("invalid ground truth")
        self.score = ctypes.CDLL(str(lib.resolve())).score
        self.score.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*2 + [ctypes.c_void_p]*2
        self.score.restype = None
        self.mean = np.zeros(self.d, dtype=np.float64)
        for row in self.x:
            self.mean += row
        self.mean /= self.n
        self.cut = []
        for i in range(NQ):
            distances, squared = self.distances(i, self.ids[i])
            if not np.allclose(distances, self.gt["dist"][i], rtol=2e-4, atol=1e-5):
                raise ValueError(f"truth and vectors disagree at query {i}")
            self.cut.append(squared.max())

    def distances(self, i, ids):
        ids = np.ascontiguousarray(ids, dtype=np.uint32)
        distances = np.empty(len(ids), np.float64)
        squared = np.empty(len(ids), np.float32)
        self.score(self.x.ctypes.data, self.q[i].ctypes.data, self.mean.ctypes.data,
                   ids.ctypes.data, self.d, len(ids), distances.ctypes.data, squared.ctypes.data)
        return distances, squared


def metrics(rows):
    stats = {}
    for key in ("recall", "recall_t"):
        values = [r[key] for r in rows]
        suffix = "_t" if key.endswith("_t") else ""
        stats[key] = sum(round(K*r) for r in values)/(len(rows)*K)
        stats["min_" + key] = min(values)
        stats["exact" + suffix] = sum(r == 1 for r in values)/len(rows)
        stats["below_099" + suffix] = sum(r < .99 for r in values)/len(rows)
    times = sorted(r["ms"] for r in rows)
    stats["ms"] = statistics.fmean(times)
    stats["median_ms"] = statistics.median(times)
    for p in (95, 99):
        stats[f"p{p}_ms"] = times[math.ceil(len(times)*p/100) - 1]
    return stats


def evaluate(batch, truth, publish=False):
    # Score the union once per query. The same IDs recur in many settings.
    for i, gt in enumerate(truth.ids):
        union, inverse = np.unique(np.array([rows[i]["ids"] for _, _, rows in batch], dtype=np.uint32),
                                   return_inverse=True)
        dist, squared = truth.distances(i, union)
        good = np.isin(union, gt)
        tied = squared <= truth.cut[i]
        for (_, _, rows), order in zip(batch, inverse.reshape(-1, K)):
            r = rows[i]
            scores = dict(recall=int(good[order].sum())/K, recall_t=int(tied[order].sum())/K)
            if not publish:
                if len(r["distances"]) != K or not np.allclose(r["distances"], dist[order], rtol=1e-6, atol=1e-7):
                    raise ValueError(f"distances disagree at query {i}")
                if any(r.get(k) != v for k, v in scores.items()):
                    raise ValueError(f"stored recall disagrees at query {i}")
            r.update(scores, distances=dist[order].tolist())


def check_native(logs, results):
    """Compare the common metrics to the two original C++ timing programs."""
    jobs = {}
    for r in results:
        if r["method"] in ("pqr", "hnsw"):
            jobs.setdefault(r["job"], []).append(r)
    count = 0
    for job, rows in jobs.items():
        path, = logs.glob(f"stlsh-r27-*-{job}.log")
        rows_by_key = {}
        for line in path.read_text(errors="replace").splitlines():
            build = re.match(r"built .* M=(\d+) efc=(\d+) ", line)
            if build:
                M, efc = map(int, build.groups())
            if line.startswith("ef "):
                key = (M, efc, int(line.split()[1]))
            elif line.startswith("beta "):
                fields = line.split()
                key = (float(fields[1]), int(fields[3]), int(fields[5]))
            else:
                continue
            ms, recall = re.search(r" ms ([0-9.]+) recall ([0-9.]+)", line).groups()
            rows_by_key[key] = float(ms), float(recall)
        for r in rows:
            s = r["setting"]
            keys = ("M", "efc", "ef") if r["method"] == "hnsw" else ("beta", "m1", "nprobe")
            ms, recall = rows_by_key[tuple(s[k] for k in keys)]
            if abs(ms - r["ms"]) > .000501 or recall != r["recall"]:
                raise ValueError(f"native timing or ID recall disagrees for {r['file']}")
            count += 1
    print(f"PASS {count} native HNSW and PQR timing and recall comparisons")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--root", type=Path, default=Path("out/r27"))
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.verify and args.files:
        parser.error("--verify checks the whole publication and takes no file names")
    publish = not (args.files or args.verify)
    if args.verify:
        files = sorted((root/"results").glob("*.jsonl"))
        records = [json.loads(s) for s in (root/"metrics.jsonl").read_text().splitlines()]
        expected = {r["file"]: r for r in records}
        if len(expected) != len(records) or set(expected) != {f.name for f in files}:
            raise ValueError("published file list disagrees with metrics")
        sources = json.loads((Path(__file__).parent/"baselines/r27/sources.json").read_text())
        seen = set()
    else:
        files = args.files or sorted((root/"raw").glob("*/*.raw"))
    if not files:
        raise SystemExit("no input files")
    results, errors = [], []
    groups = {s: [] for s in (*SETS, "gist1m")}  # round 62 runs GIST1M
    for path in files:
        with path.open() as f:
            groups[json.loads(next(f))["dataset"]].append(path)
    for ds, paths in groups.items():
        if not paths:
            continue
        truth = Truth(args.data/ds, root/"bin/score.so")
        batch = []
        for path in paths:
            h, rows = read(path)
            try:
                validate(h, rows, truth.n)
            except ValueError as exc:
                if not publish:
                    raise
                errors.append(dict(path=str(path), error=str(exc), **h))
                continue
            batch.append((path, h, rows))
        if not batch:
            continue
        evaluate(batch, truth, publish)
        for path, h, rows in batch:
            if publish:
                path = root/"results"/(path.parent.name+"-"+path.stem+".jsonl")
                atomic_lines(path, [h, *rows])
            info = dict(file=path.name, **h, **metrics(rows))
            if publish:
                results.append(info)
            elif args.verify:
                if expected[path.name] != info:
                    raise ValueError(f"metrics disagree for {path}")
                if sources[h["method"]] != [h["source"], h["source_commit"]]:
                    raise ValueError(f"source differs from manifest for {path}")
                key = (h["method"], ds, json.dumps(h["setting"], sort_keys=True))
                if key in seen:
                    raise ValueError(f"duplicate setting for {path}")
                seen.add(key)
                if h["method"] == "scan" and info["min_recall"] != 1:
                    raise ValueError(f"scan and reference disagree for {path}")
            else:
                print(json.dumps(info))
        if publish or args.verify:
            print(ds, len(batch), "validated", flush=True)
    if publish:
        atomic_lines(root/"metrics.jsonl", results)
        atomic_lines(root/"rejected.jsonl", errors)
        print(len(errors), "invalid files excluded")
    if args.verify:
        if (root/"logs").is_dir():
            check_native(root/"logs", records)
        print(f"PASS {len(files)} files and {len(files)*NQ} queries")


if __name__ == "__main__":
    main()
