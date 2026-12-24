"""Round 77: the end anchor of Trevi in job 1853 took three times as long as the start anchor, with equal answers. Only the projection and the
opening were slow (their matrices are below 32 MB, so malloc keeps them on the heap) and the build. This runs the same command many times to
see how often a process is slow (run_r77.sh check-trevi).

    python3 -I r77_trevi.py runs <n>     n runs of the anchor (program of round 54), then n/2 of the final program (round 27 container)
    python3 -I r77_trevi.py table
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT, TMP = ROOT / "out/r77/check-trevi", ROOT / "out/diag/r77/check-trevi"


def heap(pid):
    """MiB on the heap and in all anonymous memory, and the parts of them on 2 MB pages"""
    got, name = {"heap": [0, 0], "all": [0, 0]}, ""
    for line in Path(f"/proc/{pid}/smaps").read_text().splitlines():
        w = line.split()
        if "-" in w[0] and not w[0].endswith(":"):
            name = w[-1]
        elif w[0] in ("Anonymous:", "AnonHugePages:"):
            for k in ("all", "heap") if name == "[heap]" else ("all",):
                got[k][w[0] == "AnonHugePages:"] += int(w[1]) / 1024
    return got


def vmstat():
    want = ("thp_fault_alloc", "thp_fault_fallback", "compact_stall", "compact_fail")
    return {k: int(v) for k, v in (line.split() for line in Path("/proc/vmstat").read_text().splitlines()) if k in want}


def once(name, args, threads):
    import os
    import r31
    cpus = r31.cores()[:threads]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="false", OMP_WAIT_POLICY="passive", OMP_PROC_BIND="true",
               OMP_PLACES=",".join("{%d}" % i for i in cpus), OPENBLAS_NUM_THREADS=str(threads))
    before, start, seen = vmstat(), time.monotonic(), {}
    with (TMP / "log").open("w") as log:
        p = subprocess.Popen(["taskset", "-c", ",".join(map(str, cpus)), *map(str, args)], cwd=TMP, env=env, stdout=log, stderr=log)
        while p.poll() is None:
            try:
                seen = heap(p.pid)
            except (OSError, IndexError):
                pass
            time.sleep(.5)
    assert p.returncode == 0, (TMP / "log").read_text()[-2000:]
    row = dict(name=name, wall=time.monotonic() - start, memory=seen, vmstat={k: v - before[k] for k, v in vmstat().items()})
    with (OUT / "runs.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print(name, json.dumps(row), flush=True)


def runs(n):
    import r31
    import r54_small as S
    import r73
    import r54
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    rule = r31.load(ROOT / "out/r54/trevi-rankrule.json")
    old = [f"E512-{p} count 512 192 {p} 64 0 0 0 2 8 3\n" for p in (10000, 1000)]
    new = r73.guaranteed(rule["rank"], 512, (10000, 1000))
    for i in range(int(n)):
        for kind in ("old", "new") if i % 2 == 0 else ("old",):
            plan = TMP / f"plan-{kind}"
            plan.write_text("".join(old if kind == "old" else new))
            args = [S.EXE if kind == "old" else r54.EXE, r31.DATA / "trevi", "--rank", r31.rankfile("trevi") if kind == "old" else "sign",
                    "--page", r31.spec("trevi")["page"], "--center", 1, "--order-plan", plan, "--order-basis", rule["basis"],
                    "--order-tables", S.TABLES if kind == "old" else r54.TABLES, "--savebank", TMP / "bank", "--build-threads", 8,
                    "--M", 512, "--pca", rule["rank"], "--seed", 400, "--k", 50, "--check", 2, "--order-passes", 3, "--order-version", 33,
                    "--order-exact", 1, "--q8", 1, "--shift", 0, "--out", OUT / f"{kind}-{i}.jsonl"]
            once(f"{kind}-{i}", args, 8)


def table():
    import statistics as st
    print("| run | build s | ms at .01 | ms at .001 | phases 0, 1, 2 at .01 | heap MiB, on 2 MB pages | all anonymous MiB, on 2 MB pages | faults that fell back | compaction stalls |\n|---|---|---|---|---|---|---|---|---|")
    for line in (OUT / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        head, *body = [json.loads(x.replace(":nan", ":NaN").replace(":inf", ":1e300")) for x in (OUT / f"{r['name']}.jsonl").read_text().splitlines()]
        levels = sorted({b["plan"] for b in body}, key=lambda p: -int(p.split("-")[1]))
        ms = [st.mean(b["ms"] for b in body if b["plan"] == p) for p in levels]
        ph = [b["phase"] for b in body if b["plan"] == levels[0] and b["rep"] == 0]
        m = r["memory"]
        print(f"| {r['name']} | {head['build_s']:.1f} | {ms[0]:.3f} | {ms[-1]:.3f} | {', '.join('%.3f' % st.mean(x[i] for x in ph) for i in (0, 1, 2))} | "
              f"{m['heap'][0]:.0f}, {m['heap'][1]:.0f} | {m['all'][0]:.0f}, {m['all'][1]:.0f} | {r['vmstat'].get('thp_fault_fallback', 0)} | {r['vmstat'].get('compact_stall', 0)} |")


if __name__ == "__main__":
    dict(runs=runs, table=table)[sys.argv[1]](*sys.argv[2:])
