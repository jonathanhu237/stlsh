"""Round 79: the calibration with the final program (src78), where a query picks 192 or 384 signs (untimed, aquila, run_r79_aquila.sh).

    laion1m    the first 100 text queries of LAION-1M, the program as it ships: both numbers of signs occur and many points pass
    gist384    GIST1M with 384 signs for every query

  data                                     writes the 100-query set of LAION
  check <folder>                           LAION: the choice, 192 and 384 signs against the scalar reference, and against each other
  calib <set> <first seed> <last seed>     as in r55.py
  summary                                  the table of r55.py, then the event rate by the number of signs, and out/r79/calib.json

STLSH_EXE, STLSH_DATA and STLSH_NL as in r55.py.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r42  # noqa: E402
import r55  # noqa: E402

FULL = r42.DATA / "r79/laion1m-test-q1000"
SETS = {"laion1m": (r42.DATA / "r79/laion1m-q100", 8192, 0), "gist384": (r42.NL / "gist1m", 16384, 384)}  # folder, page, signs (0: chosen)
TABLES = ROOT / "out/diag/r74/tables"
r42.where = lambda ds: (SETS[ds][0], "sign", SETS[ds][1], "unused.V")
r55.OUT, r55.TMP, r55.TABLES = ROOT / "out/r79", ROOT / "out/diag/r79/calib", TABLES
r55.PLAN, r55.STORED = "0 0 0 0 3 8 3", "sign"
r55.RANK.update(dict.fromkeys(SETS, 0))
r55.MS.update(dict.fromkeys(SETS, 2048))


def data():
    dst = SETS["laion1m"][0]
    dst.mkdir(exist_ok=True)
    if not (dst / "base.bin").exists():
        (dst / "base.bin").symlink_to("../laion1m-test-q1000/base.bin")
    meta = json.loads((FULL / "metadata.json").read_text())
    meta["num_queries"] = 100
    (dst / "queries.bin").write_bytes((FULL / "queries.bin").read_bytes()[:100 * 4 * meta["num_dimensions"]])
    (dst / "ground_truth.bin").write_bytes((FULL / "ground_truth.bin").read_bytes()[:100 * 8 * meta["k"]])
    (dst / "metadata.json").write_text(json.dumps(meta, indent=1) + "\n")


def compare(folder):
    folder, threads = Path(folder), len(os.sched_getaffinity(0))
    folder.mkdir(parents=True, exist_ok=True)
    got = {}
    for arm, t in (("pick", 0), ("t192", 192), ("t384", 384)):
        plan, out = folder / f"plan-{arm}", folder / f"{arm}.jsonl"
        plan.write_text("".join(f"{p} depth 2048 {t} {p} 0 0 0 0 3 8 3\n" for p in (10000, 1000)))
        cmd = [r55.EXE, SETS["laion1m"][0], "--rank", "sign", "--page", 8192, "--center", 1, "--order-plan", plan, "--order-basis", folder / "unused.V", "--order-tables", TABLES,
               "--build-threads", threads, "--M", 2048, "--pca", 0, "--seed", 7431, "--k", 50, "--check", 20, "--order-passes", 1, "--order-version", 33, "--q8", 1,
               "--order-exact", 1, "--shift", 0, *(() if t else ("--order-ts", "192,384")), "--out", out]
        res = subprocess.run([str(c) for c in cmd], cwd=folder, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
        if res.returncode or "order test failed" in res.stderr:
            raise SystemExit((arm, res.returncode, res.stderr[-3000:]))
        print(arm, "agrees with the scalar reference on 20 queries per level", flush=True)
        got[arm] = {(r["plan"], r["q"]): r for r in map(json.loads, out.read_text().replace(":inf", ":1e300").splitlines()[1:])}
    for level in ("10000", "1000"):
        many = [q for q in range(100) if got["pick"][level, q]["t"] == 384]
        same = sum(sorted(got["pick"][level, q]["ids"]) == sorted(got["t384" if q in many else "t192"][level, q]["ids"]) for q in range(100))
        print(f"level {level}: {len(many)} of 100 queries take 384 signs, {same} of 100 answers equal those of the fixed number")


def summary():
    saved = r55.summary([ds for ds in SETS if any((r55.OUT / "calib").glob(f"{ds}-*.json"))])
    print("\n| set | level | signs | (query, bank) pairs | event rate / alpha | misses of the first 50 / alpha |\n|---|---|---|---|---|---|")
    for ds in saved:
        gt, by = r55.truth(ds), {}
        for f in sorted((r55.OUT / "calib").glob(f"{ds}-*.json")):
            for plan, p in json.loads(f.read_text())["plans"].items():
                for q in range(100):
                    near, tied = gt[q]
                    got = set(p["ids"][q])
                    miss = r55.K - len(got & near) - min(len(got & tied), r55.K - len(near))
                    v = by.setdefault((plan, p["t"][q]), [0, 0, 0])
                    v[0] += 1; v[1] += p["e1"][q].count("1"); v[2] += miss  # noqa: E702
        for (plan, t), (n, events, miss) in sorted(by.items(), key=lambda x: (-int(x[0][0].split("-")[1]), x[0][1])):
            a = int(plan.split("-")[1]) / 1e6
            print(f"| {ds} | {a:g} | {t} | {n} | {events / (n * r55.KC) / a:.3f} | {miss / (n * r55.K) / a:.3f} |")
            saved[ds][f"{a:g}"].setdefault("by_signs", {})[t] = dict(pairs=n, rate=events / (n * r55.KC), miss=miss / (n * r55.K))
    (r55.OUT / "calib.json").write_text(json.dumps(saved, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["calib"]:
        ds = sys.argv[2]
        r55.SIGNS = SETS[ds][2]
        r55.EXTRA = () if r55.SIGNS else ("--order-ts", "192,384")
        r55.calib(ds, int(sys.argv[3]), int(sys.argv[4]))
    else:
        dict(data=data, check=compare, summary=summary)[sys.argv[1]](*sys.argv[2:])
