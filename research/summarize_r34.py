"""Summary of round 34 (r34.py). Runs in the calibration image (NumPy): bash slurm_py.sh summarize_r34.py <set>.

Per query and setting: time is the median of the three timed passes, recall is scored two ways.
  canonical: share of the 50 true IDs (ties broken by ID) that were returned.
  tie: every point strictly closer than the 50th distance counts, and points at exactly the 50th distance may
       replace each other, so hits = |R and strict| + min(|R and tied|, 50 - |strict|).
STLSH values are averaged over the four banks of run a. Ratio intervals resample queries (5,000 paired draws, the
same draws for every method) and pick the fastest eligible setting again in every draw.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/r34"
DATA = ROOT / "out/data"
K = 50
TARGETS = (0.9, 0.95, 0.99, 0.995, 0.999)
FROZEN = {0.99: 10000, 0.995: 3000, 0.999: 1000}  # largest table level alpha <= 1 - target, in ppm
DRAWS = 5000
SEED = 20261218
LIBS = (("RaBitQ IVF 5-bit", "rabitq-ivf-5"), ("RaBitQ IVF 9-bit", "rabitq-ivf-9"), ("RaBitQ IVF raw", "rabitq-ivf-raw"),
        ("SymphonyQG", "rabitq-symqg-raw"), ("SymphonyQG", "rabitq-symqg-raw-wide"), ("Faiss IVF-PQfs+refine", "faiss-ivfpqfs"),
        ("Faiss IVF-PQfs+refine", "faiss-ivfpqfs-fine"))


def rows(path):
    with path.open() as f:
        return [json.loads(line.replace(":inf", ":Infinity")) for line in f]


def scorer(ds):
    z = np.load(DATA / ds / "exact.npz")
    ids, d2 = z["ids"], z["d2"]
    truth = [set(map(int, ids[i, :K])) for i in range(len(ids))]
    strict = [set(map(int, ids[i][d2[i] < d2[i, K - 1]])) for i in range(len(ids))]
    tied = [set(map(int, ids[i][d2[i] == d2[i, K - 1]])) for i in range(len(ids))]

    def score(q, got):
        got = set(got)
        tie = len(got & strict[q]) + min(len(got & tied[q]), K - len(strict[q]))
        return len(got & truth[q]) / K, tie / K
    return score, len(ids)


def table(raw, score, nq):
    """plan -> arrays (time, canonical, tie) over queries, from rows of one run."""
    acc = defaultdict(lambda: [[[] for _ in range(nq)], [None] * nq])
    for r in raw:
        a = acc[r["plan"]]
        a[0][r["q"]].append(r["ms"])
        if a[1][r["q"]] is None:
            a[1][r["q"]] = score(r["q"], r["ids"])
        else:
            assert a[1][r["q"]] == score(r["q"], r["ids"]), ("answers differ between passes", r["plan"], r["q"])
    out = {}
    for plan, (times, recalls) in acc.items():
        assert all(len(t) == 3 for t in times), plan
        out[plan] = (np.array([np.median(t) for t in times]), np.array([r[0] for r in recalls]),
                     np.array([r[1] for r in recalls]))
    return out


def methods(ds, score, nq):
    found = {}
    banks = sorted(OUT.glob(f"raw/{ds}-stlsh-a-*.jsonl"))
    per_bank = [table(rows(p)[1:], score, nq) for p in banks]
    plans = sorted(per_bank[0], key=lambda p: -int(p.split("-")[1]))
    found["STLSH"] = {p: tuple(np.mean([b[p][j] for b in per_bank], 0) for j in range(3)) for p in plans}
    for path in sorted(OUT.glob(f"raw/{ds}-hnsw-*.jsonl")):
        found.setdefault("HNSW", {}).update(table(rows(path), score, nq))
    path = OUT / f"raw/{ds}-pqr.jsonl"
    if path.exists():
        found["PQR"] = table(rows(path), score, nq)
    # Baselines of job r34-lib (r34_lib.py, r34_ads.py). ADSampling settings are epsilon0 and nprobe or ef together.
    for name, stem in LIBS:
        path = OUT / f"raw/{ds}-{stem}.jsonl"
        if path.exists():
            found.setdefault(name, {}).update(table(rows(path), score, nq))
    for name, case in (("ADSampling IVF++", "ivf"), ("HNSW++", "hnsw-ads")):
        for path in sorted(OUT.glob(f"raw/{ds}-ads-{case}-e*.jsonl")):
            eps = path.stem.split("-e")[-1]
            got = table(rows(path), score, nq)
            found.setdefault(name, {}).update({f"e{eps}-{k}": v for k, v in got.items()})
    return found, per_bank, plans


def winner(settings, idx, target, metric):
    best = None
    for name, values in settings.items():
        if values[metric][idx].mean() >= target:
            t = values[0][idx].mean()
            if best is None or t < best[1]:
                best = (name, t)
    return best


def main(ds):
    score, nq = scorer(ds)
    found, per_bank, plans = methods(ds, score, nq)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, nq, size=(DRAWS, nq))
    every = np.arange(nq)
    out = [f"# Round 34 summary: {ds}", "",
           f"{nq} queries, k = {K}. Times in ms (mean over queries of the per-query median of three passes).", ""]

    out += ["## STLSH by test level (mean over banks 201 to 204)", "",
            "| alpha | ms | p95 ms | p99 ms | canonical recall | tie recall | all 50 correct | all 50 (tie) | worst bank recall |",
            "|---|---|---|---|---|---|---|---|---|"]
    for p in plans:
        t, c, w = found["STLSH"][p]
        banks_c = [b[p][1] for b in per_bank]
        allc = np.mean([np.mean(b == 1) for b in banks_c])
        allt = np.mean([np.mean(b[p][2] == 1) for b in per_bank])
        alpha = int(p.split("-")[1]) / 1e6
        out.append(f"| {alpha:g} | {t.mean():.3f} | {np.percentile(t, 95):.3f} | {np.percentile(t, 99):.3f} | "
                   f"{c.mean():.5f} | {w.mean():.5f} | {allc:.4f} | {allt:.4f} | {min(b.mean() for b in banks_c):.5f} |")

    out += ["", "## Frozen operating points (alpha = beta = largest table level at most 1 - target)", "",
            "PQR uses beta = alpha. Its other knobs (m, probes) do not change the guarantee, so the fastest of them is shown.", "",
            "| target | alpha | STLSH ms | STLSH canonical | STLSH tie | PQR setting | PQR ms | PQR canonical | PQR tie | PQR / STLSH [95%] |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for target, ppm in FROZEN.items():
        name = next(p for p in plans if int(p.split("-")[1]) == ppm)
        s = found["STLSH"][name]
        cells = [f"| {target} | {ppm / 1e6:g} | {s[0].mean():.3f} | {s[1].mean():.5f} | {s[2].mean():.5f} |"]
        if "PQR" in found:
            beta = ppm / 1e6
            mine = {p: v for p, v in found["PQR"].items() if abs(float(p.split("-b")[1].split("-")[0]) - beta) < 1e-12}
            if mine:
                p, v = min(mine.items(), key=lambda kv: kv[1][0].mean())
                ratio = v[0].mean() / s[0].mean()
                boot = [v[0][d].mean() / s[0][d].mean() for d in draws[:2000]]
                lo, hi = np.percentile(boot, [2.5, 97.5])
                cells.append(f" {p} | {v[0].mean():.3f} | {v[1].mean():.5f} | {v[2].mean():.5f} | "
                             f"{ratio:.2f} [{lo:.2f}, {hi:.2f}] |")
            else:
                cells.append(" none | | | | |")
        out.append("".join(cells))

    weights = np.stack([np.bincount(d, minlength=nq) for d in draws]).T / nq  # nq x DRAWS
    stacked = {m: (list(v), *(np.stack([x[j] for x in v.values()]) for j in range(3))) for m, v in found.items()}

    def boot_best(m, metric, target):
        names, t, *rec = stacked[m]
        mt, mr = t @ weights, rec[metric - 1] @ weights
        return np.where(mr >= target, mt, np.inf).min(0)

    for metric, label in ((1, "canonical"), (2, "tie")):
        out += ["", f"## Fastest setting reaching each target, {label} recall", "",
                "Ratio is method / STLSH. Intervals pick the winners again in every resampled draw.", ""]
        for target in TARGETS:
            win = {m: winner(v, every, target, metric) for m, v in found.items()}
            out += [f"Target {target}:", "", "| method | setting | ms | median ms | p99 ms | ratio to STLSH [95%] |",
                    "|---|---|---|---|---|---|"]
            base = boot_best("STLSH", metric, target) if win["STLSH"] else None
            order = sorted(found, key=lambda m: win[m][1] if win[m] else np.inf)
            for m in order:
                if not win[m]:
                    best = max(v[metric].mean() for v in found[m].values())
                    out.append(f"| {m} | unmet (best recall {best:.5f}) | | | | |")
                    continue
                cell = ""
                if m != "STLSH" and base is not None:
                    ratios = boot_best(m, metric, target) / base
                    lo, hi = np.percentile(np.nan_to_num(ratios, nan=np.inf, posinf=1e9), [2.5, 97.5])
                    cell = f"{win[m][1] / win['STLSH'][1]:.2f} [{lo:.2f}, {hi:.2f}]"
                tq = found[m][win[m][0]][0]
                out.append(f"| {m} | {win[m][0]} | {win[m][1]:.3f} | {np.median(tq):.3f} | {np.percentile(tq, 99):.3f} | "
                           f"{cell} |")
            out.append("")

    # Drift between run a and run b of STLSH, and identity of the answers.
    drift = []
    for path in sorted(OUT.glob(f"raw/{ds}-stlsh-b-*.jsonl")):
        seed = path.stem.split("-")[-1]
        a = table(rows(OUT / f"raw/{ds}-stlsh-a-{seed}.jsonl")[1:], score, nq)
        b = table(rows(path)[1:], score, nq)
        for p in plans:
            assert np.array_equal(a[p][1], b[p][1]), ("recall differs between runs", seed, p)
            drift.append(b[p][0].mean() / a[p][0].mean())
    for path in sorted(OUT.glob(f"raw/{ds}-stlsh-c-*.jsonl")):
        seed = path.stem.split("-")[-1]
        a = table(rows(OUT / f"raw/{ds}-stlsh-a-{seed}.jsonl")[1:], score, nq)
        c = table(rows(path)[1:], score, nq)
        ratios = []
        for p in plans:
            assert np.array_equal(a[p][1], c[p][1]), ("recall differs between jobs", seed, p)
            ratios.append(c[p][0].mean() / a[p][0].mean())
        out += ["", f"STLSH run c (job of the library baselines) / run a, bank {seed}: {min(ratios):.3f} to "
                f"{max(ratios):.3f}. Answers identical. Baselines of that job are compared with run a."]
    if drift:
        out += ["", f"STLSH run b / run a time, over banks and levels: {min(drift):.3f} to {max(drift):.3f} "
                f"(mean {np.mean(drift):.3f}). Answers identical."]
    # The bank now holds exactly 2,048 directions (round 33 stored 3,072). On the first 100 queries the answers and
    # the verified counts must equal round 33 step 3b, which used the same seeds and base set.
    same = total = 0
    for seed in (201, 202, 203, 204):
        old = ROOT / f"out/r33/step3b/gist1m-{seed}.jsonl"
        if not (ds == "gist1m-q1000" and old.exists()):
            continue
        before = {(r["plan"], r["q"]): (r["ids"], r["checked"]) for r in rows(old)[1:] if r["rep"] == 0}
        for r in rows(OUT / f"raw/{ds}-stlsh-a-{seed}.jsonl")[1:]:
            key = (r["plan"], r["q"])
            if r["rep"] == 0 and key in before:
                total += 1
                same += before[key] == (r["ids"], r["checked"])
    if total:
        out += ["", f"Identity with round 33 step 3b on the first 100 queries: {same} of {total} rows equal."]
    # Step b: verification kernels (r34_fuse.py). Ratios are fuse f / fuse 2 of the same bank and level, same run.
    fuse = sorted(OUT.glob(f"raw/{ds}-fuse-*.jsonl"))
    if fuse:
        per = [table(rows(p)[1:], score, nq) for p in fuse]
        out += ["", "## Step b: verification kernels (one run per bank, all plans shuffled together)", "",
                "| alpha | fuse | ms (mean over banks) | / fuse 2, per bank | canonical | tie | queries with recall equal to fuse 2 | "
                "share of verified rows cut early |", "|---|---|---|---|---|---|---|---|"]
        kinds = [str(f) for f in (2, 4, 5, 6, 7, 8)] + ["2-k3", "8-k1", "8-k2", "8-k3"]
        for ppm in (10000, 3000, 1000):
            for f in kinds:
                name, ref = f"m2048-{ppm}-v2-f{f}", f"m2048-{ppm}-v2-f2"
                if any(name not in b for b in per):
                    continue
                t = np.mean([b[name][0].mean() for b in per])
                ratio = [b[name][0].mean() / b[ref][0].mean() for b in per]
                c = np.mean([b[name][1].mean() for b in per])
                w = np.mean([b[name][2].mean() for b in per])
                same = np.mean([np.mean(b[name][1] == b[ref][1]) for b in per])
                cut = [r["cut"] / r["checked"] for p in fuse for r in rows(p)[1:] if r["plan"] == name and "cut" in r]
                out.append(f"| {ppm / 1e6:g} | {f} | {t:.3f} | {min(ratio):.3f} to {max(ratio):.3f} | {c:.5f} | "
                           f"{w:.5f} | {same:.4f} | {np.mean(cut) if cut else 0:.3f} |")
    if fuse:
        # The screen must not change anything: fuse 7 against fuse 4 and fuse 8 against fuse 6, every row of rep 0.
        out += ["", "Screen identity (rep 0, every query of every bank): "]
        raw = [rows(p)[1:] for p in fuse]
        for a, b in ((4, 7), (6, 8), (2, "2-k3"), (8, "8-k1"), (8, "8-k2"), (8, "8-k3")):
            for ppm in (10000, 3000, 1000):
                key = lambda f: {(i, r["q"]): (r["ids"], r["checked"], r["warm2"]) for i, rs in enumerate(raw)
                                 for r in rs if r["plan"] == f"m2048-{ppm}-v2-f{f}" and r["rep"] == 0}
                x, y = key(a), key(b)
                if not y:
                    continue
                out.append(f"- fuse {b} vs {a}, alpha {ppm / 1e6:g}: {sum(x[k] == y.get(k) for k in x)} of {len(x)} equal")
        # Survivors of the pruning variants at the warm radius (diagnostic pass of fuse 2): mean rows per query.
        out += ["", "| alpha | candidates (own U) | per-row norm, U = 15 | 32 norm bands | 8 norm bands | no norm |",
                "|---|---|---|---|---|---|"]
        for ppm in (10000, 3000, 1000):
            got = [(r["cand"], r["surv"]) for rs in raw for r in rs
                   if r["plan"] == f"m2048-{ppm}-v2-f2" and r["rep"] == 0 and "surv" in r]
            if got:
                c = np.mean([g[0] for g in got])
                v = np.mean([g[1] for g in got], 0)
                out.append(f"| {ppm / 1e6:g} | {c:.0f} | {v[3]:.0f} | {v[2]:.0f} | {v[1]:.0f} | {v[0]:.0f} |")
    if fuse:
        # Ablations from the rep 0 records: the Hamming ranking of the same counts, and the first 192 directions.
        def hamming(recs):
            """Expected share of the answer rows among the first L rows sorted by count (ties in random order)."""
            n_rows = sum(recs[0]["hist"])
            ls = np.unique(np.round(np.logspace(1, np.log10(n_rows), 600)).astype(int))
            got = np.zeros(len(ls))
            for r in recs:
                h = np.array(r["hist"], float)
                below = np.concatenate([[0], np.cumsum(h)[:-1]])
                for c in r["tc"]:
                    got += np.clip((ls - below[c]) / h[c], 0, 1)
            return ls, got / (len(recs) * K)

        out += ["", "## Ablations", "",
                "Hamming ranking verifies the L rows with the fewest mismatches among the same selected signs, with no "
                "norm and no test, and L fixed for all queries (a heuristic cannot pick L per query). Its recall is "
                "measured against the answers of the same plan at alpha 0.001. STLSH rows are the same bank runs.", "",
                "| directions | target recall | Hamming ranking: rows to verify | STLSH alpha | STLSH checked rows | "
                "STLSH canonical recall |", "|---|---|---|---|---|---|"]
        for label, plan, banks in (("strongest 192 of 2048", "m2048-1000-v2-f2", raw),
                                   ("first 192, no selection", "r192-1000-v2-f2", raw)):
            recs = [r for rs in banks for r in rs if r["plan"] == plan and r["rep"] == 0 and "hist" in r]
            if not recs:
                continue
            ls, rec = hamming(recs)
            used = [i for i, rs in enumerate(banks) if any(r["plan"] == plan for r in rs)]
            for tau, ppm in ((0.99, 10000), (0.995, 3000), (0.999, 1000)):
                need = ls[np.argmax(rec >= tau)] if (rec >= tau).any() else None
                name = plan.replace("-1000-", f"-{ppm}-")
                chk = [r["checked"] for i in used for r in banks[i] if r["plan"] == name and r["rep"] == 0]
                rc = [per[i][name][1].mean() for i in used if name in per[i]]
                out.append(f"| {label} | {tau} | {need if need is not None else 'more than n'} | {ppm / 1e6:g} | "
                           f"{np.mean(chk) if chk else float('nan'):.0f} | {np.mean(rc) if rc else float('nan'):.5f} |")
    if fuse:
        # More signs for the slow queries: t = 384 against t = 192, same bank, same level, rep 0 checked rows.
        out += ["", "## 384 signs against 192 on the slow queries", "",
                "Slow: more than 10,000 rows checked at t = 192. Times are means of the per-query medians.", "",
                "| alpha | queries | t = 192 checked | t = 384 checked | t = 192 ms | t = 384 ms |", "|---|---|---|---|---|---|"]
        for ppm in (10000, 1000):
            a_, b_ = f"m2048-{ppm}-v2-f2", f"m2048-{ppm}-v2-t384"
            pairs = []
            for i, rs in enumerate(raw):
                x = {r["q"]: r["checked"] for r in rs if r["plan"] == a_ and r["rep"] == 0}
                y = {r["q"]: r["checked"] for r in rs if r["plan"] == b_ and r["rep"] == 0}
                if not y:
                    continue
                ta, tb = per[i][a_][0], per[i][b_][0]
                pairs += [(x[q], y[q], ta[q], tb[q]) for q in x]
            if not pairs:
                continue
            v = np.array(pairs, float)
            for label, sel in (("slow", v[:, 0] > 10000), ("other", v[:, 0] <= 10000), ("all", v[:, 0] >= 0)):
                w = v[sel]
                out.append(f"| {ppm / 1e6:g} | {label} ({sel.mean():.3f}) | {w[:, 0].mean():.0f} | {w[:, 1].mean():.0f} | "
                           f"{w[:, 2].mean():.3f} | {w[:, 3].mean():.3f} |")
    if fuse:
        # Second test (plain count of all 2,048 signs at level alpha / 10) against the same plan without it.
        out += ["", "## Second test on the rows about to be verified", "",
                "Total level alpha + alpha / 10. s: plain count of all 2,048 signs, l5: count of the directions with "
                "h >= 5/16, p1024: warm pool of 1,024 rows ordered by both bounds, t2048: two-bit test (sign and "
                "|projection| >= .75 of 2,048 directions). Slow: more than 10,000 rows checked "
                "without the second test. "
                "Times are means of the per-query medians, recall is canonical.", "",
                "| alpha | plan | queries | checked | with test | tests | ms | with test | recall | with test |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for ppm in (10000, 3000, 1000):
            for a_, b_ in ((f"m2048-{ppm}-v2-f2", f"m2048-{ppm}-v2-f2-s{ppm // 10}"),
                           (f"m2048-{ppm}-v2-f2", f"m2048-{ppm}-v2-f2-s{ppm // 10}-l5"),
                           (f"m2048-{ppm}-v2-f8-k3", f"m2048-{ppm}-v2-f8-k3-s{ppm // 10}-l5"),
                           (f"m2048-{ppm}-v2-f2", f"m2048-{ppm}-v2-f2-s{ppm // 10}-l5-p1024"),
                           (f"m2048-{ppm}-v2-f8-k3", f"m2048-{ppm}-v2-f8-k3-s{ppm // 10}-l5-p1024"),
                           (f"m2048-{ppm}-v2-f8-k3", f"m2048-{ppm}-v2-f8-k3-s{ppm // 10}-t2048-p1024")):
                pairs = []
                for i, rs in enumerate(raw):
                    x = {r["q"]: r for r in rs if r["plan"] == a_ and r["rep"] == 0}
                    y = {r["q"]: r for r in rs if r["plan"] == b_ and r["rep"] == 0}
                    if not y or b_ not in per[i]:
                        continue
                    ta, tb = per[i][a_], per[i][b_]
                    pairs += [(x[q]["checked"], y[q]["checked"], y[q]["second"], ta[0][q], tb[0][q], ta[1][q], tb[1][q])
                              for q in x]
                if not pairs:
                    continue
                v = np.array(pairs, float)
                for label, sel in (("slow", v[:, 0] > 10000), ("other", v[:, 0] <= 10000), ("all", v[:, 0] >= 0)):
                    w = v[sel]
                    out.append(f"| {ppm / 1e6:g} | {b_.split('-v2-')[1]} | {label} ({sel.mean():.3f}) | {w[:, 0].mean():.0f} | "
                               f"{w[:, 1].mean():.0f} | {w[:, 2].mean():.0f} | {w[:, 3].mean():.3f} | {w[:, 4].mean():.3f} | "
                               f"{w[:, 5].mean():.5f} | {w[:, 6].mean():.5f} |")
                out.append(f"| {ppm / 1e6:g} | {b_.split('-v2-')[1]} | p99 ms | | | | {np.percentile(v[:, 3], 99):.2f} | "
                           f"{np.percentile(v[:, 4], 99):.2f} | | |")
    if fuse:
        # Splitting the level: stage 1 at its table level, stage 2 at the rest of the total.
        out += ["", "## Splitting alpha between the two tests", "",
                "fuse 8, kernel 3, h >= 5/16, warm pool 1,024. Means over banks of the per-query medians.", "",
                "| total alpha | stage 1 | stage 2 | ms | p99 ms | checked | canonical recall |", "|---|---|---|---|---|---|---|"]
        for p1, p2 in ((10000, 0), (10000, 1000), (3000, 7000), (3000, 0), (3000, 300), (1000, 2000),
                       (1000, 0), (1000, 100), (200, 800)):
            name = f"m2048-{p1}-v2-f8-k3" + (f"-s{p2}-l5-p1024" if p2 else "")
            used = [i for i in range(len(per)) if name in per[i]]
            if not used:
                continue
            t = np.concatenate([per[i][name][0] for i in used])
            ck = np.mean([r["checked"] for i in used for r in raw[i] if r["plan"] == name and r["rep"] == 0])
            out.append(f"| {(p1 + p2) / 1e6:g} | {p1 / 1e6:g} | {p2 / 1e6:g} | {t.mean():.3f} | {np.percentile(t, 99):.2f} | "
                       f"{ck:.0f} | {np.mean([per[i][name][1].mean() for i in used]):.5f} |")
    # Transparent huge pages (r34_fuse.py thp): runs off0, on1, off2, on3 of the same binaries and plans.
    thp = {m: sorted(OUT.glob(f"raw/{ds}-thp-{m}-*.jsonl")) for m in ("stlsh", "hnsw")}
    if thp["stlsh"] or thp["hnsw"]:
        out += ["", "## Transparent huge pages through glibc.malloc.hugetlb=1 (runs off, on, off, on)", "",
                "| method | setting | ms off (two runs) | ms on (two runs) | on / off | canonical off | canonical on |",
                "|---|---|---|---|---|---|---|"]
        for m, paths in thp.items():
            got = {p.stem.split("-")[-1]: table(rows(p)[1:] if m == "stlsh" else rows(p), score, nq) for p in paths}
            off = [v for k, v in got.items() if k.startswith("off")]
            on = [v for k, v in got.items() if k.startswith("on")]
            if not off or not on:
                continue
            for name in sorted(off[0], key=lambda x: (len(x), x)):
                a = [v[name][0].mean() for v in off]
                b = [v[name][0].mean() for v in on]
                out.append(f"| {m} | {name} | {' / '.join(f'{x:.3f}' for x in a)} | {' / '.join(f'{x:.3f}' for x in b)} | "
                           f"{np.mean(b) / np.mean(a):.3f} | {np.mean([v[name][1].mean() for v in off]):.5f} | "
                           f"{np.mean([v[name][1].mean() for v in on]):.5f} |")
        peaks = {p.stem: json.loads(p.read_text()).get("anon_huge_kb_peak") for p in sorted(OUT.glob(f"{ds}-thp-*.json"))}
        out += ["", "Peak AnonHugePages (kB) during each run: " + ", ".join(f"{k}: {v}" for k, v in peaks.items())]
    text = "\n".join(out) + "\n"
    (OUT / f"{ds}-summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
