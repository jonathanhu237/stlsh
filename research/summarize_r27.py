#!/usr/bin/env python3
"""Make Round 27 tables from validated metrics and frozen earlier logs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

SETS = dict(mnist="MNIST", enron="Enron", trevi="Trevi", p53="P53")
NAMES = dict(scan="Exact scan", hnsw="HNSW", lshapg="LSH-APG", pqr="PQR-Search",
             detlsh="DET-LSH", pdetlsh="PDET-LSH", dblsh="DB-LSH", pmlsh="PM-LSH",
             srs="SRS", qalsh="QALSH", lccs="LCCS-LSH", puffinn="PUFFINN",
             falconnpp="Falconn++", **{"disk-r2lsh": "R2LSH", "disk-vhp": "VHP"})
TARGETS = ((.99, 0), (.995, 0), (.999, 0), (.99, .95))
TITLES = ["0.99", "0.995", "0.999", "0.99 and 95% exact"]
CHANGES = {
    "scan": "New AVX2 and FMA scan with a top 50 heap.",
    "hnsw": "Export timed IDs from hnswlib 0.8.0 at M 32 and 64.",
    "lshapg": "Use the saved graph and export one timed pass after warmup.",
    "pqr": "Export original IDs from the local AVX2 port. Defer the Python query import.",
    "detlsh": "Time one query at a time with the existing tree and serial distance loop.",
    "pdetlsh": "Use four queues, bind eight workers, fix shared flags and use AVX with a scalar tail.",
    "dblsh": "Supply missing headers, time each query and export IDs.",
    "pmlsh": "Reuse the seeded projection, timer and ID patch.",
    "srs": "Reuse the duplicate fix and report IDs. Check all visits at full budget.",
    "qalsh": "Use the memory version and expose the candidate cap at query time.",
    "disk-r2lsh": "Reuse the disk index fixes and warm cache trace.",
    "disk-vhp": "Reuse the width and ID fixes and warm cache trace.",
    "puffinn": "Lift to unit vectors. Use unfiltered independent SimHash, double precision on Enron, and rerank 100 points.",
    "lccs": "Call the Euclidean index directly. Set two widths from base points only.",
    "falconnpp": "Lift Euclidean data to inner products and call the static two layer search.",
}


def load(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s]


def fastest(rows, mean, exact, ties=False):
    suffix = "_t" if ties else ""
    return min((r for r in rows if r["recall"+suffix] >= mean and r["exact"+suffix] >= exact),
               key=lambda r: (r["ms"], r["file"]), default=None)


def table(lines, cols, body):
    lines += ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"]*len(cols)) + "|"]
    for row in body:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def frozen(old):
    results = []
    for ds in SETS:
        for path in sorted((old/"r20").glob(f"sign-{ds}-a*.jsonl")):
            header, *rows = load(path)
            for r in rows:
                if "ms" in r and "bits" in r:
                    results.append(dict(dataset=ds, run="R20 dense", M=header["M"], policy=r["policy"],
                                        **{k: r[k] for k in ("alpha", "bits", "recall", "exact", "ms")}))
        variants = [("R23 lists", old/"r23", "lists8k")]
        choice = old/"r24"/f"choice-{ds}.json"
        if choice.exists():
            rank = json.loads(choice.read_text())["r"]
            if rank:
                variants.append((f"R24 PCA {rank}", old/"r24", f"lists8k-pca{rank}"))
        for name, folder, prefix in variants:
            groups = {}
            for seed in range(39, 51):
                path = folder/f"{prefix}-{ds}-s{seed}.jsonl"
                if not path.is_file():
                    continue
                for r in load(path)[1:]:
                    if "ms" in r and "bits" in r and r.get("policy") == "top" and r.get("c") == 1:
                        groups.setdefault((r["alpha"], r["bits"]), []).append(r)
            for (alpha, bits), runs in groups.items():
                results.append(dict(dataset=ds, run=f"{name} ({len(runs)} banks)", M=8192,
                                    policy="top", alpha=alpha, bits=bits,
                                    **{k: statistics.fmean(r[k] for r in runs) for k in ("recall", "exact", "ms")}))
    return results


def label(s, keys=None):
    return " ".join(f"{k}={v}" for k, v in s.items() if keys is None or k in keys)


def report(root, metrics, excluded, compact):
    sources = json.loads((Path(__file__).parent/"baselines/r27/sources.json").read_text())
    lines = ["# Round 27 run report", "",
             f"{len(metrics)} settings passed the output checks on {len(metrics)*100:,} query results. "
             f"{len(excluded)} settings failed. Each dataset cell gives the number of passing settings "
             "and the best mean ID recall observed. The checks cover 100 queries, 50 distinct valid IDs, "
             "positive times, distances and recall against the original files. "
             "A pass does not certify an approximation guarantee.", "",
             "Method names link to the exact patches and grids. The local revision is the starting commit "
             "for the uncommitted scan and PQR work. Each result also identifies the measured executable by SHA256. "
             "See the [full tables](summary.md), [source search](../../baselines/AVAILABILITY.md) "
             "and [protocol](../../baselines/R27.md).", ""]
    highlights = []
    for ds, title in SETS.items():
        cells = [title]
        for mean, exact in TARGETS:
            r = fastest([v for v in metrics if v["dataset"] == ds], mean, exact)
            cells.append(f"[{NAMES[r['method']]} {r['ms']:.3f}](results/{r['file']})" if r else "None")
        highlights.append(cells)
    lines += ["## Fastest observed mean times in ms", ""]
    table(lines, ["Dataset", *TITLES], highlights)
    lines += ["## Sources and checks", ""]
    body = []
    for m, name in NAMES.items():
        src, sha = sources[m]
        source = (f"[{src.split('github.com/')[-1]}]({src}/tree/{sha})" if src.startswith("https")
                  else f"`{src.split('/')[-1]}`")
        row = [f"[{name}](../../baselines/{m}/README.md)", f"{source} `{sha[:10]}`", CHANGES[m]]
        for ds in SETS:
            good = [r for r in metrics if r["method"] == m and r["dataset"] == ds]
            bad = sum(r["method"] == m and r["dataset"] == ds for r in excluded)
            cell = f"{len(good)} at {max(r['recall'] for r in good):.4f}" if good else "Missing"
            if bad:
                cell += f" ({bad} failed)"
            row.append(cell)
        body.append(row)
    table(lines, ["Method", "Source and commit", "Changes", *SETS.values()], body)
    lines += ["## Reading the times", "",
              "The targets use original ID recall. Timings use one pass on the same queries used to select the fastest "
              "setting. Small time differences can reflect noise. PDET-LSH uses eight physical cores for one query. "
              "Other searches use one. R2LSH and VHP use a warm page cache. "
              "PUFFINN and Falconn++ preserve the Euclidean ranking in real arithmetic. "
              "PQR uses the requested local AVX2 implementation. The old STLSH rows appear only in the full tables.", "",
              "## Limits and missing results", "",
              "Enron has ties at the cutoff. Some methods reach full tie recall while missing the ID target. "
              "The [tie rankings](fastest_ties.md) show the effect. PUFFINN uses double precision on Enron "
              "because the float lift collapsed distinct scores on this dataset. "
              "QALSH can stop early even with a full candidate budget. DET-LSH and PDET-LSH use a large "
              "radius because the upstream examples give no radius for these datasets.", "",
              "The [source search](../../baselines/AVAILABILITY.md) found no public author code for E2LSHoS, "
              "DF-LSH or DASH. The tables cover the settings tested and do not bound the best possible recall.", ""]
    if excluded:
        lines.append("The output checks excluded these settings. No other method filled missing IDs.")
        lines.append("")
        table(lines, ["Dataset", "Method", "Setting", "First failure"],
              [[SETS[r["dataset"]], NAMES[r["method"]], label(r["setting"]), r["error"]] for r in excluded])
    lines += compact[compact.index("## Fastest settings"):]
    (root/"report.md").write_text("\n".join(lines))


def rank(root, metrics, lines, ties=False):
    winners = []
    for ds, title in SETS.items():
        lines += ["### "+title, ""]
        body = []
        for m, name in NAMES.items():
            subset = [r for r in metrics if r["dataset"] == ds and r["method"] == m]
            variants = [(name, subset)]
            if m == "hnsw":
                variants += [(f"HNSW {v}", [r for r in subset if r["setting"]["M"] == v]) for v in (32, 64)]
            for display, runs in variants:
                keys = {k for r in runs for k in r["setting"]
                        if len({t["setting"].get(k) for t in runs}) > 1}
                row = [display]
                for goal, (mean, exact) in zip(TITLES, TARGETS):
                    r = fastest(runs, mean, exact, ties)
                    if r:
                        cell = f"[{r['ms']:.3f}](results/{r['file']}) " + label(r["setting"], keys)
                        winners.append(dict(target=goal, display=display, **r))
                    else:
                        cell = "None" if runs else "Missing"
                    row.append(cell)
                body.append(row)
        table(lines, ["Method", *TITLES], body)
    path = "winners_ties.jsonl" if ties else "winners.jsonl"
    (root/path).write_text("".join(json.dumps(w)+"\n" for w in winners))


def summarize(root, old):
    metrics = load(root/"metrics.jsonl")
    excluded = load(root/"rejected.jsonl")
    history = root/"frozen.jsonl"
    if old.is_dir():
        rows = frozen(old)
        if rows:
            history.write_text("".join(json.dumps(r)+"\n" for r in rows))
    old_rows = load(history) if history.exists() else []
    lines = ["# Round 27 baseline timings", "",
             f"{len(metrics)} settings passed the output checks. {len(excluded)} settings were excluded. "
             "Each setting uses the same 100 Euclidean queries at k = 50. "
             "The tables rank settings by mean wall time in ms using original ID recall. "
             "The fastest settings are retrospective choices on these queries.", "",
             "A miss lowers recall to 0.98 or less. The share below 0.99 therefore equals one minus the exact share. "
             "Tie recall counts returned points no farther than the farthest true neighbor under STLSH's centered float calculation.", "",
             "PDET-LSH uses eight physical cores on one query. Other searches use one. "
             "The two disk drivers use a warm page cache. All rows use one timed pass. "
             "Index size is in MiB. Each table identifies the storage counted. "
             "Peak RSS is the largest process high water mark across preparation, build and search. "
             "Timings include input conversion in build costs. See [protocol](../../baselines/R27.md).", "",
             "## Fastest settings", "",
             "Each cell gives mean ms and the setting. None means no valid setting reached the target. "
             "Missing means there was no valid run. HNSW also has separate rows for each M. "
             "The [tie tables](fastest_ties.md) apply the same targets to tie recall and tie exact shares.", ""]
    rank(root, metrics, lines)
    ties = ["# Round 27 fastest settings using tie recall", "",
            "Both mean recall and exact share use STLSH's tie rule. The [main tables](fastest.md) "
            "use ID recall. Each cell gives mean ms and the setting. None means no qualifying setting. "
            "Missing means there was no valid run.", ""]
    rank(root, metrics, ties, ties=True)
    (root/"fastest_ties.md").write_text("\n".join(ties))
    compact = lines.copy()
    lines += ["## Old STLSH family timings", "",
              "These are earlier runs with an older program. They do not enter the rankings. "
              "R20 uses the sign runs at seed 15. R23 and R24 average fixed levels across the available "
              "test banks 39 to 50. R24 uses the PCA rank from the frozen validation choice. "
              "For MNIST that rank is zero, which reuses R23. These rows time fixed levels only. "
              "The earlier jobs used different settings for timing and CPU allocation.", ""]
    if old_rows:
        table(lines, ["Data", "Old run", "Policy", "M", "Bits", "Alpha", "Recall", "Exact", "Mean ms"],
              [[SETS[r["dataset"]], r["run"], r["policy"], r["M"], r["bits"], r["alpha"],
                f"{r['recall']:.5f}", f"{r['exact']:.3f}", f"{r['ms']:.4f}"] for r in old_rows])
    else:
        lines += ["Frozen logs unavailable.", ""]
    if excluded:
        lines += ["## Excluded settings", ""]
        table(lines, ["Data", "Method", "Setting", "Reason"],
              [[SETS[r["dataset"]], NAMES[r["method"]], label(r["setting"]), r["error"]] for r in excluded])
    for ds, title in SETS.items():
        lines += [f"## All {title} settings", ""]
        for m, name in NAMES.items():
            runs = [r for r in metrics if r["dataset"] == ds and r["method"] == m]
            if not runs:
                continue
            lines += ["### "+name, ""]
            storage = ", ".join(sorted(set(r["index_storage"] for r in runs)))
            lines += [f"Index measurement uses {storage}. RSS and index sizes are in MiB. "
                      "The last four latency columns use milliseconds.", ""]
            body = []
            for r in runs:
                link = f"[{label(r['setting'])}](results/{r['file']})"
                body.append([link, *[f"{r[k]:.4f}" for k in (
                    "recall", "min_recall", "exact", "below_099", "recall_t", "min_recall_t",
                    "exact_t", "below_099_t", "ms", "median_ms", "p95_ms", "p99_ms")],
                    f"{r['build_s']:.3f}", f"{r['index_bytes']/2**20:.2f}", f"{r['peak_rss_bytes']/2**20:.2f}"])
            table(lines, ["Setting", "ID", "Min", "Exact", "Below .99", "Tie", "Tie min",
                          "Tie exact", "Tie below .99", "Mean", "Median", "p95", "p99", "Build s",
                          "Index", "RSS"], body)
    (root/"summary.md").write_text("\n".join(lines))
    (root/"fastest.md").write_text("\n".join(compact))
    report(root, metrics, excluded, compact)
    files = [*root.glob("*.md"), *root.glob("*.jsonl")]
    files.extend(root/"results"/r["file"] for r in metrics)
    with (root/"SHA256SUMS").open("w") as out:
        for file in sorted(files):
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            print(digest, file.relative_to(root), sep="  ", file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("out/r27"))
    parser.add_argument("--old", type=Path, default=Path(os.getenv("OLD_RUNS", "/old")))
    args = parser.parse_args()
    summarize(args.root, args.old)
