"""Round 42: fuse 9 (screen with a PCA head, read the head of the passing rows only) against fuse 8.

  same <set> <rank> <M> <k> <seed> <check>

runs, in one process, the plans single T = 0.01, 0.001 and split (T/2, T/2) at both T, each with fuse 8 and fuse 9,
and requires every query to give the same answer, verified rows, second tests, candidates, early cuts and warm
radius under both. <check> queries also go through the built-in comparison with the scalar reference. The summary
goes to out/r42/same-<set>-r<rank>-M<M>-k<k>-<seed>.json with, per plan, the means of verified rows, second tests,
candidates and the rows whose bound the screened pass computed ("heads": with a head, the rows that read it).
Untimed: run it on aquila. STLSH_EXE, STLSH_DATA (small sets) and STLSH_NL (GIST1M) give the binary and data.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/r42"
TMP = ROOT / "out/diag/r42"
TABLES = ROOT / "out/diag/r36/tables"
EXE = Path(os.environ.get("STLSH_EXE", ROOT / "out/diag/r42/stlsh_r42a"))
DATA = Path(os.environ.get("STLSH_DATA", "/data"))
NL = Path(os.environ.get("STLSH_NL", "/nl"))
SMALL = dict(mnist=8192, enron=32768, trevi=65536, p53=65536)


def check(ok, what):
    if not ok:
        raise SystemExit(f"check failed: {what}")


def where(ds):
    if ds in SMALL:
        return DATA / ds, ROOT / f"out/rank/rank-{ds}.bin", SMALL[ds], ROOT / f"out/diag/r31/{ds}.V"
    check(ds == "gist1m", ds)
    return NL / "gist1m", ROOT / "out/rank/rank-gist1m.bin", 16384, ROOT / "out/diag/r32/gist1m-100.V"


def warm(k):
    """Warm phase of the adopted design: 64 * ceil((k + 1) / 64) rows (the binary requires warm >= k)."""
    return 64 * ((k + 64) // 64)


def plans(M, k):
    w = warm(k)
    rows = []
    for total in (10000, 1000):
        half = total // 2
        for f in (8, 9):
            rows.append(f"m{M}-{total}-f{f} count {M} 192 {total} {w} 0 0 0 2 {f} 3\n")
            rows.append(f"m{M}-{half}-s{half}-f{f} count {M} 192 {half} {w} 0 0 0 2 {f} 3 {half} 5\n")
    return rows


def same(ds, rank, M, k, seed, ncheck):
    folder, rank_file, page, basis = where(ds)
    name = f"same-{ds}-r{rank}-M{M}-k{k}-{seed}"
    for d in (OUT, TMP):
        d.mkdir(parents=True, exist_ok=True)
    plan = TMP / f"plan-{name}"
    rows = plans(M, k)
    plan.write_text("".join(rows))
    part = TMP / f"{name}.jsonl"
    threads = len(os.sched_getaffinity(0))
    cmd = [EXE, folder, "--rank", rank_file, "--page", page, "--center", 1, "--order-plan", plan,
           "--order-basis", basis, "--order-tables", TABLES, "--build-threads", threads, "--M", M, "--pca", rank,
           "--seed", seed, "--k", k, "--check", ncheck, "--order-passes", 1, "--order-version", 33, "--out", part]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    res = subprocess.run([str(c) for c in cmd], cwd=TMP, env=env, capture_output=True, text=True)
    check(res.returncode == 0 and "order test failed" not in res.stderr, (name, res.returncode, res.stderr[-3000:]))
    lines = part.read_text().splitlines()
    head = json.loads(lines[0])
    check(head["rank"] == rank and len(lines) == 1 + len(rows) * 100, (name, head, len(lines)))
    got = {}
    for line in lines[1:]:
        r = json.loads(line)
        got.setdefault(r["plan"], {})[r["q"]] = r
    keys = ("ids", "checked", "second", "cand", "cut", "warm2")
    summary = dict(set=ds, rank=rank, M=M, k=k, seed=seed, check=ncheck, plans={})
    for p in sorted(got):
        if "-f8" not in p:
            continue
        q = p.replace("-f8", "-f9")
        a, b = got[p], got[q]
        diff = [i for i in range(100) if any(a[i][x] != b[i][x] for x in keys)]
        check(not diff, (name, p, diff[:5], [(a[i]["checked"], b[i]["checked"]) for i in diff[:5]]))
        mean = lambda r, x: sum(r[i][x] for i in range(100)) / 100
        summary["plans"][p.replace("-f8", "")] = dict(
            checked=mean(a, "checked"), second=mean(a, "second"), cand=mean(a, "cand"),
            heads8=mean(a, "heads"), heads9=mean(b, "heads"), heads9_share=mean(b, "heads") / head["n"])
    (OUT / f"{name}.json").write_text(json.dumps(summary, indent=1))
    plan.unlink()
    print(name, "identical on", len(summary["plans"]), "plan pairs")
    for p, v in summary["plans"].items():
        print(f"  {p:24s} checked {v['checked']:9.1f} second {v['second']:9.1f} heads9 {v['heads9']:10.1f}"
              f" ({100 * v['heads9_share']:.2f}% of n)")


def exact(ds, rank, M, k, seed):
    """The same bank with --order-exact 0 and 1 (float or exact data signs, float or double query norm, second-table
    margin 1e-6 or 1e-4). Records the signs that changed and every query whose answer or counts differ."""
    folder, rank_file, page, basis = where(ds)
    name = f"exact-{ds}-r{rank}-M{M}-k{k}-{seed}"
    for d in (OUT, TMP):
        d.mkdir(parents=True, exist_ok=True)
    plan = TMP / f"plan-{name}"
    w = warm(k)
    plan.write_text(f"m{M}-1000 count {M} 192 1000 {w} 0 0 0 2 8 3\n"
                    f"m{M}-500-s500 count {M} 192 500 {w} 0 0 0 2 8 3 500 5\n"
                    f"m{M}-20-s80 count {M} 192 20 {w} 0 0 0 2 8 3 80 5\n")
    threads = len(os.sched_getaffinity(0))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    got = {}
    for e in (0, 1):
        part = TMP / f"{name}-e{e}.jsonl"
        cmd = [EXE, folder, "--rank", rank_file, "--page", page, "--center", 1, "--order-plan", plan,
               "--order-basis", basis, "--order-tables", TABLES, "--build-threads", threads, "--M", M, "--pca", rank,
               "--seed", seed, "--k", k, "--check", 2, "--order-passes", 1, "--order-version", 33,
               "--order-exact", e, "--out", part]
        res = subprocess.run([str(c) for c in cmd], cwd=TMP, env=env, capture_output=True, text=True)
        check(res.returncode == 0 and "order test failed" not in res.stderr, (name, e, res.stderr[-3000:]))
        lines = part.read_text().splitlines()
        head = json.loads(lines[0])
        check(head["exact"] == e and len(lines) == 1 + 3 * 100, (name, head, len(lines)))
        got[e] = dict(head=head, rows={(r["plan"], r["q"]): r for r in map(json.loads, lines[1:])})
        part.unlink()
    plan.unlink()
    out = dict(set=ds, rank=rank, M=M, k=k, seed=seed, n=got[1]["head"]["n"],
               fixed_signs=got[1]["head"]["fixed_signs"], signs=got[1]["head"]["n"] * M, plans={})
    for key in sorted(got[0]["rows"]):
        p, q = key
        a, b = got[0]["rows"][key], got[1]["rows"][key]
        d = out["plans"].setdefault(p, dict(ids=0, checked=0, second=0))
        d["ids"] += a["ids"] != b["ids"]
        d["checked"] += a["checked"] != b["checked"]
        d["second"] += a["second"] != b["second"]
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(name, "changed signs", out["fixed_signs"], "of", out["signs"], "| queries differing:", out["plans"])


CALIB = ((100000, 0), (50000, 50000), (5000, 5000), (500, 500))  # (alpha1, alpha2) in ppm


def calib(ds, rank, M, first, last, kc=100):
    """Own-radius events (THEORY.md inclusion (7)) on banks first..last: for the true first kc neighbours of every
    query, whether the first and the second bound exceed the neighbour's own squared distance. One summary per bank
    in out/r42/calib/<set>-r<rank>-M<M>-<seed>.json with, per plan, the events by neighbour rank."""
    folder, rank_file, page, basis = where(ds)
    f = 9 if rank else 8
    rows = [f"c{a1}-s{a2} count {M} 192 {a1} 64 0 0 0 2 {f} 3" + (f" {a2} 5" if a2 else "") + "\n"
            for a1, a2 in CALIB]
    dst = OUT / "calib"
    for d in (dst, TMP):
        d.mkdir(parents=True, exist_ok=True)
    threads = len(os.sched_getaffinity(0))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    for seed in range(first, last + 1):
        name = f"{ds}-r{rank}-M{M}-{seed}"
        if (dst / f"{name}.json").exists():
            continue
        plan = TMP / f"plan-calib-{name}"
        plan.write_text("".join(rows))
        part = TMP / f"calib-{name}.jsonl"
        cmd = [EXE, folder, "--rank", rank_file, "--page", page, "--center", 1, "--order-plan", plan,
               "--order-basis", basis, "--order-tables", TABLES, "--build-threads", threads, "--M", M, "--pca", rank,
               "--seed", seed, "--k", 10, "--check", 0, "--order-passes", 1, "--order-version", 33,
               "--order-exact", 1, "--order-calib", kc, "--out", part]
        res = subprocess.run([str(c) for c in cmd], cwd=TMP, env=env, capture_output=True, text=True)
        check(res.returncode == 0 and "order test failed" not in res.stderr, (name, res.stderr[-3000:]))
        lines = part.read_text().splitlines()
        head = json.loads(lines[0])
        check(head["rank"] == rank and head["exact"] == 1 and len(lines) == 1 + len(rows) * 100, (name, len(lines)))
        out = dict(set=ds, rank=rank, M=M, seed=seed, kc=kc, fixed_signs=head["fixed_signs"], plans={})
        for line in lines[1:]:
            r = json.loads(line)
            check(len(r["e1"]) == kc, (name, r["plan"], r["q"]))
            d = out["plans"].setdefault(r["plan"], dict(queries=0, e1=[0] * kc, e2=[0] * kc, either=[0] * kc))
            d["queries"] += 1
            for i in range(kc):
                a = r["e1"][i] == "1"
                b = bool(r["e2"]) and r["e2"][i] == "1"
                d["e1"][i] += a
                d["e2"][i] += b
                d["either"][i] += a or b
        (dst / f"{name}.json").write_text(json.dumps(out))
        part.unlink()
        plan.unlink()
        tot = {p: (sum(v["e1"]), sum(v["e2"])) for p, v in out["plans"].items()}
        print(name, "fixed", head["fixed_signs"], tot, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["calib"]:
        a = sys.argv[2:]
        check(len(a) == 5, a)
        calib(a[0], int(a[1]), int(a[2]), int(a[3]), int(a[4]))
        raise SystemExit(0)
    a = sys.argv[1:]
    if a and a[0] == "exact":
        check(len(a) == 6, a)
        exact(a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]))
    else:
        check(len(a) == 7 and a[0] == "same", a)
        same(a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]))
