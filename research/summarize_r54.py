"""Round 54 summary (run_r54.sh). Runs in the calibration image (NumPy):

    bash slurm_py.sh summarize_r54.py drift                 anchors: start against end, per set and setting
    bash slurm_py.sh summarize_r54.py large t2i1m|laion1m   the comparison on the fresh text test queries
    bash slurm_py.sh summarize_r54.py small [sets]          the four small sets (out/r54/small)

Recall is tie-aware (summarize_r34.scorer: every strictly closer point counts, points at exactly the 50th distance
fill only the slots that are left). STLSH is judged per bank and query before any averaging: "below" is the share of
(bank, query) pairs under the target, "all 50" the share with every neighbour found. A time is the median of the
three passes of one query; means, medians and p99 are taken over those medians (over banks and queries for STLSH).

Rivals pick their setting per target in four ways (README, round 54): on the image queries ("ID"), the ID setting
with its search width doubled to the next grid value ("2x ID", fixed before the text results), on the text
validation queries ("val"), and on the text test answers ("test", an upper bound that looked at the answers). A pick
is the fastest setting whose mean recall reaches the target on its tuning set. PQR keeps beta = alpha and picks m and
the probes. Each pick is reported on the test queries as mean recall | share below the target | mean ms, and the
ratio of STLSH's mean time to the rival's comes with a paired 95% interval from 5,000 resamples of the queries.
"""
import gzip
import json
import os
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import summarize_r34 as S  # noqa: E402

OUT = ROOT / "out/r34"
R54 = ROOT / "out/r54"
TARGETS = {0.99: 10000, 0.995: 5000, 0.999: 1000}  # target -> alpha in ppm
DRAWS, SEED = 5000, 20261220
SETS = {"t2i1m": dict(test="t2i1m-test-q10000", anchor="t2i1m-anchor-q1000", val="t2i1m-val-q1000",
                      id="t2i1m-id-q100"),
        "laion1m": dict(test="laion1m-test-q1000", anchor="laion1m-test-q1000", val="laion1m-learn-q1000",
                        id="laion1m-id-q100")}


def per_query(path):
    """plan -> {q: [ms of the passes]} and plan -> {q: ids} from one run (meta lines without a plan are skipped)."""
    times, ids = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for r in S.rows(path):
        if "plan" not in r:
            continue
        times[r["plan"]][r["q"]].append(r["ms"])
        if r["q"] in ids[r["plan"]]:
            assert ids[r["plan"]][r["q"]] == r["ids"], ("answers differ between passes", path, r["plan"], r["q"])
        ids[r["plan"]][r["q"]] = r["ids"]
    return times, ids


def drift():
    print("| set | method | setting | start ms | end ms | change |")
    print("|---|---|---|---|---|---|")
    for start in sorted((R54 / "anchors").glob("*-start-*.jsonl")):
        end = start.with_name(start.name.replace("-start-", "-end-"))
        if not end.exists():
            continue
        ds, method = start.stem.split("-start-")
        a, b = per_query(start)[0], per_query(end)[0]
        for plan in a:
            ma = np.mean([np.median(t) for t in a[plan].values()])
            mb = np.mean([np.median(t) for t in b[plan].values()])
            change = mb / ma - 1
            flag = " **over 5%**" if abs(change) > .05 else (" **over 3%**" if abs(change) > .03 else "")
            print(f"| {ds} | {method} | {plan} | {ma:.3f} | {mb:.3f} | {change:+.1%}{flag} |")


def stlsh(ds, score, nq):
    """target -> (ms per bank and query, tie recall per bank and query) for the frozen plan of each target."""
    banks = [S.table([r for r in S.rows(p) if "plan" in r], score, nq)
             for p in sorted(OUT.glob(f"raw/{ds}-stlsh-f-*.jsonl"))]
    if not banks:
        return {}, 0
    out = {}
    for target, ppm in TARGETS.items():
        (plan,) = [p for p in banks[0] if re.fullmatch(rf"[LE]2048-{ppm}", p)]
        out[target] = (np.array([b[plan][0] for b in banks]), np.array([b[plan][2] for b in banks]))
    return out, len(banks)


def rivals(ds, score, nq):
    found = {}
    for m in (32, 64):
        path = OUT / f"raw/{ds}-hnsw-{m}.jsonl"
        if path.exists():
            found.setdefault("HNSW", {}).update(S.table(S.rows(path), score, nq))
    path = OUT / f"raw/{ds}-pqr54.jsonl"
    if path.exists():
        found["PQR"] = S.table(S.rows(path), score, nq)
    for name, stem in S.LIBS:
        path = OUT / f"raw/{ds}-{stem}.jsonl"
        if path.exists():
            found.setdefault(name, {}).update(S.table(S.rows(path), score, nq))
    for name, case in (("ADSampling IVF++", "ivf"), ("HNSW++", "hnsw-ads")):
        for path in sorted(OUT.glob(f"raw/{ds}-ads-{case}-e*.jsonl")):
            eps = path.stem.split("-e")[-1]
            found.setdefault(name, {}).update({f"e{eps}-{k}": v for k, v in S.table(S.rows(path), score, nq).items()})
    return found


def fastest(settings, target, allowed):
    ok = [p for p, v in settings.items() if p in allowed and v[2].mean() >= target]
    return min(ok, key=lambda p: settings[p][0].mean()) if ok else None


def widen(pick, allowed):
    """The ID setting with its search width (ef or nprobe) doubled: the smallest grid value at least twice as large,
    same other knobs. PQR has no width, so its pick stays."""
    m = re.search(r"(ef|nprobe)(\d+)", pick)
    if not m:
        return pick
    width = int(m.group(2))
    same = [(int(re.search(r"(ef|nprobe)(\d+)", p).group(2)), p) for p in allowed
            if re.sub(r"(ef|nprobe)\d+", "", p) == re.sub(r"(ef|nprobe)\d+", "", pick)]
    up = sorted(w for w in same if w[0] >= 2 * width)
    return up[0][1] if up else None


def interval(a, b, rng):
    """Paired 95% interval of mean(a) / mean(b) over resamples of the queries (a, b: per-query times)."""
    idx = rng.integers(0, len(a), size=(DRAWS, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    return np.percentile(r, 2.5), np.percentile(r, 97.5)


def large(src):
    sets = SETS[src]
    data = {}
    for key, ds in sets.items():
        score, nq = S.scorer(ds)
        data[key] = (ds, score, nq)
    test_ds, score, nq = data["test"]
    st, nbanks = stlsh(test_ds, score, nq)
    st_id, nb_id = stlsh(data["id"][0], data["id"][1], data["id"][2])
    found = {k: rivals(ds, sc, n) for k, (ds, sc, n) in data.items()}
    rng = np.random.default_rng(SEED)
    out = [f"# Round 54: {src}", "",
           f"Test set {test_ds} ({nq} queries), STLSH {nbanks} banks. Rivals marked (anchor) ran only on "
           f"{sets['anchor']}, the first queries of the test set, and are compared with STLSH on those queries.", ""]
    for target, ppm in TARGETS.items():
        ms, rec = st[target]
        out += [f"## Target {target} (alpha = {ppm / 1e6:g})", "",
                f"STLSH: recall {rec.mean():.5f}, below {(rec < target).mean():.4f}, all 50 {(rec == 1).mean():.4f}, "
                f"ms mean {ms.mean():.3f}, median {np.median(ms):.3f}, p99 {np.percentile(ms, 99):.3f}"
                + (f"; on the images recall {st_id[target][1].mean():.5f}, below "
                   f"{(st_id[target][1] < target).mean():.3f}, ms {st_id[target][0].mean():.3f}" if st_id else ""),
                "", "| method | pick | setting | on test: recall \\| below \\| ms | STLSH / rival [95%] |",
                "|---|---|---|---|---|"]
        st_q = ms.mean(0)  # per query, mean over banks
        for method in sorted(set(found["test"]) | set(found["anchor"])):
            on_test = found["test"].get(method)
            where = "test"
            if on_test is None:
                on_test, where = found["anchor"][method], "anchor"
            allowed = set(on_test)
            if method == "PQR":
                allowed = {p for p in allowed if f"-b{ppm / 1e6:g}-" in p}
            picks = {}
            for cond, key in (("ID", "id"), ("val", "val")):
                tune = found[key].get(method)
                picks[cond] = fastest(tune, target, allowed) if tune else "no run"
            picks["2x ID"] = widen(picks["ID"], allowed) if picks["ID"] not in (None, "no run") else picks["ID"]
            picks["test"] = fastest(on_test, target, allowed)
            for cond in ("ID", "2x ID", "val", "test"):
                p = picks[cond]
                if p in (None, "no run"):
                    out.append(f"| {method}{' (anchor)' if where == 'anchor' else ''} | {cond} | "
                               f"{'unmet' if p is None else p} | | |")
                    continue
                v = on_test[p]
                a = st_q[:len(v[0])]
                lo, hi = interval(a, v[0], rng)
                out.append(f"| {method}{' (anchor)' if where == 'anchor' else ''} | {cond} | {p} | "
                           f"{v[2].mean():.5f} \\| {(v[2] < target).mean():.3f} \\| {v[0].mean():.3f} | "
                           f"{a.mean() / v[0].mean():.3f} [{lo:.3f}, {hi:.3f}] |")
        out.append("")
    text = "\n".join(out)
    (R54 / f"summary-{src}.md").write_text(text + "\n")
    print(text)


SMALL = ("mnist", "enron", "trevi", "p53")


def records(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return [json.loads(line.replace(":inf", ":Infinity")) for line in f]


def small_truth(ds):
    """Per query: (strictly closer than the 50th distance, at exactly the 50th distance), from ground_truth.bin."""
    folder = Path(os.environ.get("STLSH_DATA", "/data")) / ds
    meta = json.loads((folder / "metadata.json").read_text())
    nq, kg = meta["num_queries"], meta["k"]
    raw = (folder / "ground_truth.bin").read_bytes()
    assert len(raw) == nq * kg * 8, ds
    out = []
    for q in range(nq):
        rec = [struct.unpack_from("<fI", raw, 8 * (q * kg + j)) for j in range(kg)]
        d50 = rec[S.K - 1][0]
        out.append(({i for d, i in rec if d < d50}, {i for d, i in rec if d == d50}))
    return out


def tie(ids, g):
    got = set(ids)
    return (len(got & g[0]) + min(len(got & g[1]), S.K - len(g[0]))) / S.K


def runs(path, gt):
    """setting -> (per-query median ms, per-query tie recall) of one run; checks that the passes agree."""
    rows = records(path)
    head = rows[0] if "plan" not in rows[0] else {}
    names = {k: "-".join(f"{a}{b}" for a, b in v.items()) for k, v in head.get("plans", {}).items()}
    times, ids = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for r in rows:
        if "plan" not in r:
            continue
        name = names.get(str(r["plan"]), str(r["plan"]))
        times[name][r["q"]].append(r["ms"])
        if r["q"] in ids[name]:
            assert ids[name][r["q"]] == r["ids"], ("answers differ between passes", path, name, r["q"])
        ids[name][r["q"]] = r["ids"]
    nq = len(gt)
    out = {}
    for name in times:
        assert sorted(times[name]) == list(range(nq)), (path, name)
        out[name] = (np.array([np.median(times[name][q]) for q in range(nq)]),
                     np.array([tie(ids[name][q], gt[q]) for q in range(nq)]))
    return head.get("method"), out


def small(sets):
    raw = R54 / "small/raw"
    rng = np.random.default_rng(SEED)
    out = ["# Round 54: the four small sets", "",
           "Each cell: mean recall | share of (bank or build, query) below the target | mean ms. Rivals pick the "
           "fastest setting whose mean recall reaches the target on these same queries (no other queries exist). "
           "STLSH / rival is the ratio of mean times with a paired 95% interval over resamples of the queries.", ""]
    for ds in sets:
        gt = small_truth(ds)
        banks = [runs(p, gt)[1] for p in sorted(raw.glob(f"{ds}-stlsh-f-*.jsonl"))]
        rivals = defaultdict(lambda: defaultdict(list))  # method -> setting -> [(ms, recall) per build]
        for p in sorted(raw.glob(f"{ds}-*.gz")):
            method, got = runs(p, gt)
            if method == "hnsw":
                method = "HNSW"
            for name, v in got.items():
                rivals[method][name].append(v)
        out += [f"## {ds}", "", f"STLSH: {len(banks)} banks.", "",
                "| target | method | setting | recall \\| below \\| ms | STLSH / rival [95%] |", "|---|---|---|---|---|"]
        for target, ppm in TARGETS.items():
            (plan,) = [p for p in banks[0] if re.fullmatch(rf"[LE]\d+-{ppm}", p)]
            ms = np.array([b[plan][0] for b in banks])
            rec = np.array([b[plan][1] for b in banks])
            st_q = ms.mean(0)
            out.append(f"| {target} | STLSH | {plan} | {rec.mean():.5f} \\| {(rec < target).mean():.3f} \\| "
                       f"{ms.mean():.3f} | |")
            for method in sorted(rivals):
                groups = [("", rivals[method])]
                if method == "pqr":
                    groups = [(" (beta = alpha)", {k: v for k, v in rivals[method].items()
                                                   if re.search(rf"beta{ppm / 1e6:g}(-|$)", k)}),
                              (" (any beta)", rivals[method])]
                for suffix, settings in groups:
                    ok = {k: v for k, v in settings.items()
                          if np.mean([b[1] for b in v]) >= target}
                    if not ok:
                        out.append(f"| {target} | {method}{suffix} | unmet | | |")
                        continue
                    best = min(ok, key=lambda k: np.mean([b[0] for b in ok[k]]))
                    bms = np.array([b[0] for b in ok[best]])
                    brec = np.array([b[1] for b in ok[best]])
                    lo, hi = interval(st_q, bms.mean(0), rng)
                    out.append(f"| {target} | {method}{suffix} | {best} ({len(bms)} builds) | {brec.mean():.5f} \\| "
                               f"{(brec < target).mean():.3f} \\| {bms.mean():.3f} | "
                               f"{st_q.mean() / bms.mean():.3f} [{lo:.3f}, {hi:.3f}] |")
        out.append("")
    text = "\n".join(out)
    (R54 / "summary-small.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    if sys.argv[1] == "drift":
        drift()
    elif sys.argv[1] == "large":
        large(sys.argv[2])
    elif sys.argv[1] == "small":
        small(sys.argv[2:] or SMALL)
    else:
        raise SystemExit(__doc__)
