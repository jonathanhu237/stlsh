"""Round 81: twice the directions for the queries that count 384 signs (src81), against the design of round 78. Timed on Centaurus (run_r81.sh).

    python3 -I r81.py run <set> <data> <page> <tables of the old design> <tables of the new one> <folder>
    python3 -I r81.py check <set> <data> <page> <tables of the new design> <folder>     10 queries per level against the scalar reference
    python3 -I r81.py score        applies the rules written in README before the job

One process per arm and bank, both levels in one process, two timed passes, the order of the arms shuffled per set and bank. The queries are the
tuning queries, not those of the main tables.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get("R81_OUT", ROOT / "out/r81/raw"))
WAY = "v3-1024-w0-s1"  # the final design in the words of r74_visit.py
LEVELS, BANKS = (10000, 1000), (443, 444)
SETS = ("gist1m", "t2i1m", "laion1m", "coco", "imagenet1m")
HARD = ("laion1m", "coco", "imagenet1m")
OLD, NEW = "src78/stlsh_r78", "src81/stlsh_r81"
# name: (program, directions of the bank, choices of a query, what it is)
ARMS = {
    "old": (OLD, 2048, "192,384", "round 78: 192 or 384 of 2,048"),
    "again": (OLD, 2048, "192,384", "the same once more, for the noise"),
    "pairs": (NEW, 4096, "192:2048,384:4096", "192 of 2,048 or 384 of 4,096"),
    "few": (NEW, 4096, "192:2048", "192 of 2,048 for every query"),
    "many": (NEW, 4096, "384:4096", "384 of 4,096 for every query"),
}


def call(name, seed, arm, data, page, tables, folder, check=0, passes=2, part=""):
    import r74_visit
    dst = OUT / f"{name}-{seed}-{arm}{part}.jsonl"
    if dst.exists():
        return
    exe, m, ts, _ = ARMS[arm]
    visit, first, ahead, warm, _, lines, dense, small, direct, fproj, rho, terms, _, _, blocks, block = r74_visit.options(WAY)
    data, folder = Path(data), Path(folder)
    nq = json.loads((data / "metadata.json").read_text())["num_queries"]
    plan, tmp = folder / f"plan-r81-{name}-{arm}", folder / f"r81-{name}-{arm}.part"
    plan.write_text("".join(f"{p}-{arm} depth {m} 0 {p} {warm} 0 0 0 {visit} 8 3\n" for p in LEVELS))
    threads = len(os.sched_getaffinity(0))
    cmd = [ROOT / exe, data, "--rank", "sign", "--page", page, "--center", 1, "--order-plan", plan, "--order-basis", folder / "unused.V", "--order-tables", tables,
           "--build-threads", threads, "--M", m, "--pca", 0, "--seed", seed, "--k", 50, "--check", check, "--order-passes", passes, "--order-version", 33,
           "--order-exact", 1, "--q8", 1, "--shift", 0, "--first", first, "--pf-sig", ahead, "--pf-lines", lines, "--dense", dense / 100, "--bytes", small,
           "--direct", direct, "--fproj", fproj, "--terms", terms, "--blocks", blocks, "--block", block, "--order-rho", rho, "--order-ts", ts, "--out", tmp]
    res = subprocess.run([str(c) for c in cmd], cwd=folder, env=dict(os.environ, OMP_NUM_THREADS=str(threads)), capture_output=True, text=True)
    if res.returncode or "order test failed" in res.stderr:
        raise SystemExit((name, arm, res.returncode, res.stderr[-2000:]))
    body = tmp.read_text().splitlines()
    if len(body) != 1 + len(LEVELS) * passes * nq:
        raise SystemExit((name, arm, len(body)))
    dst.write_bytes(tmp.read_bytes())
    tmp.unlink()
    print(name, seed, arm, "build", round(json.loads(body[0])["build_s"], 2), flush=True)


def run(name, data, page, old, new, folder):
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in BANKS:
        order = list(ARMS)
        random.Random(f"r81-{name}-{seed}").shuffle(order)
        for arm in order:
            call(name, seed, arm, data, page, old if ARMS[arm][0] == OLD else new, folder)


def check(name, data, page, new, folder):
    call(name, BANKS[0], "pairs", data, page, new, folder, check=10, passes=1, part="-check")
    print(name, "agrees with the scalar reference on 10 queries per level", flush=True)


def read(name, seed, arm):
    out = {}
    head, *body = (OUT / f"{name}-{seed}-{arm}.jsonl").read_text().splitlines()
    for line in body:
        r = json.loads(line.replace(":inf", ":1e300").replace(":nan", ":NaN"))
        q = out.setdefault(int(r["plan"].split("-")[0]), {}).setdefault(r["q"], {"ms": []})
        q["ms"].append(r["ms"])
        if r["rep"] == 0:
            q.update(ids=r["ids"], checked=r["checked"], q8=r["q8"], t=r.get("t", 0), depth=r.get("depth", 0))
    return json.loads(head)["build_s"], out


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def score():
    print("| set | alpha | old, ms | the same again | pairs | by bank | 192 of 2,048 | 384 of 4,096 | pairs over the better of the two | queries with 384, old and pairs | "
          "passing points, old and pairs | build, s, old and pairs |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    rel, noise, regret, wrong = {}, {}, {}, 0
    for name in SETS:
        got = {(arm, s): read(name, s, arm) for arm in ARMS for s in BANKS}
        for p in LEVELS:
            ms = {(arm, s): mean(mean(q["ms"]) for q in got[arm, s][1][p].values()) for arm in ARMS for s in BANKS}
            avg = {arm: mean(ms[arm, s] for s in BANKS) for arm in ARMS}
            for s in BANKS:
                a, b = got["old", s][1][p], got["pairs", s][1][p]
                for q in b:  # the same bank: a query that takes 192 signs in both programs has the same answer
                    if a[q]["t"] == b[q]["t"] == 192:
                        wrong += any(a[q][f] != b[q][f] for f in ("ids", "checked", "q8", "depth"))
            rel[name, p] = avg["pairs"] / avg["old"] - 1
            noise[name, p] = avg["again"] / avg["old"] - 1
            regret[name, p] = avg["pairs"] / min(avg["few"], avg["many"]) - 1
            many = [mean(q["t"] == 384 for s in BANKS for q in got[arm, s][1][p].values()) for arm in ("old", "pairs")]
            rows = [mean(q["q8"] for s in BANKS for q in got[arm, s][1][p].values()) for arm in ("old", "pairs")]
            built = [mean(got[arm, s][0] for s in BANKS) for arm in ("old", "pairs")]
            banks = ", ".join(f"{ms['pairs', s] / ms['old', s] - 1:+.1%}" for s in BANKS)
            print(f"| {name} | {p / 1e6:g} | {avg['old']:.3f} | {noise[name, p]:+.1%} | {avg['pairs']:.3f} ({rel[name, p]:+.1%}) | {banks} | {avg['few']:.3f} | {avg['many']:.3f} | "
                  f"{regret[name, p]:+.1%} | {many[0]:.0%}, {many[1]:.0%} | {rows[0]:.0f}, {rows[1]:.0f} | {built[0]:.1f}, {built[1]:.1f} |")
    text = lambda g, bad: ", ".join(f"{n} {p / 1e6:g} {v:+.1%}" for (n, p), v in g.items() if bad(v)) or "none"  # noqa: E731
    good = [n for n in HARD if all(rel[n, p] <= -.10 for p in LEVELS)]
    slow = [c for c, v in rel.items() if v > .03]
    print(f"\n## Rules\n0. Queries that take 192 signs in both programs and differ: {wrong} (must be 0). Cells where the old program differs from itself by more than 3%: {text(noise, lambda v: abs(v) > .03)}")
    print(f"1. Saves 10% or more at both levels on {good or 'no hard set'} (needs two of three). Cells more than 3% slower: {text(rel, lambda v: v > .03)}.")
    print(f"2. Cells where the choice costs more than 3% over the better fixed option: {text(regret, lambda v: v > .03)}")
    print("Result:", "adopt" if len(good) >= 2 and not slow and not wrong else "keep the design of round 78")


if __name__ == "__main__":
    dict(run=run, check=check, score=score)[sys.argv[1]](*sys.argv[2:])
