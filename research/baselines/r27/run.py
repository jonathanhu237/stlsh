"""Run one method on one dataset under the Slurm cpuset."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

root = Path(os.getenv("R27_ROOT") or "/s/out/r27")  # round 62 uses its own folder
bin_dir = root / "bin"
method, ds = sys.argv[1:]
source, commit = json.loads(Path("baselines/r27/sources.json").read_text())[method]
job = os.environ["R27_JOB"]
cpus = list(map(int, os.environ["R27_CPUS"].split(",")))[:8]
if len(cpus) != 8 or not set(cpus) <= os.sched_getaffinity(0):
    raise RuntimeError("Need eight distinct physical cores")
work = root / "work" / job
work.mkdir(exist_ok=True)
prep = work / "prep.json"
conversion = json.loads(prep.read_text()) if prep.exists() else dict(peak=0, seconds=0)
data = Path(os.getenv("R27_DATA") or "/data") / ds
meta = json.loads((data / "metadata.json").read_text())
n, d = meta["num_points_in_base"], meta["num_dimensions"]
if meta["num_queries"] != 100 or meta["k"] < 50:
    raise ValueError(meta)
query_threads = 8 if method == "pdetlsh" else 1
exe = bin_dir / (method + "_time_r27" if method in ("hnsw", "pqr", "scan") else method)
if method == "puffinn" and ds == "enron":
    exe = bin_dir / "puffinn64"
binary_sha = hashlib.sha256(exe.read_bytes()).hexdigest()
base = [data, n, d]
out = root / "raw" / f"{method}-{ds}"
out.mkdir(exist_ok=True, parents=True)
sequence = 0


def run(args, threads=None, cwd=work, **env):
    global sequence
    chosen = cpus[:threads or query_threads]
    sequence += 1
    log = root / "logs" / f"{job}-{sequence}.txt"
    env.update(OMP_NUM_THREADS=str(len(chosen)), OMP_PROC_BIND="true",
               OMP_PLACES=",".join("{%d}" % i for i in chosen))
    cmd = ["taskset", "-c", ",".join(map(str, chosen)), *map(str, args)]
    print(log, *cmd, flush=True)
    with log.open("w") as f:
        start = time.monotonic()
        p = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, **env},
                             stdout=f)
        _, status, usage = os.wait4(p.pid, 0)
        wall = time.monotonic() - start
        p.returncode = os.waitstatus_to_exitcode(status)
    text = log.read_text(errors="replace")
    if p.returncode:
        print(text[-1500:])
        raise subprocess.CalledProcessError(p.returncode, cmd)
    return text, wall, usage.ru_maxrss * 1024


def write(settings, rows, seconds, size, peak, storage="disk", build_threads=1, suffix=""):
    grouped = [[] for _ in settings]
    for s, q, ms, ids in rows:
        if not 0 <= s < len(settings):
            raise ValueError(s)
        grouped[s].append(dict(qid=q, ms=ms, ids=ids))
    for j, (params, answers) in enumerate(zip(settings, grouped)):
        if len(answers) != 100:
            raise ValueError((params, len(answers)))
        h = dict(method=method, dataset=ds, source=source, source_commit=commit, binary_sha256=binary_sha,
                 setting=params, threads=query_threads, build_threads=build_threads, k=50,
                 build_s=seconds + conversion["seconds"], preparation_s=conversion["seconds"],
                 index_bytes=size, index_storage=storage, peak_rss_bytes=max(peak, conversion["peak"]),
                 job=job, cpus=cpus[:query_threads], physical_cpus=cpus, slurm_mask=os.environ["R27_MASK"],
                 smt_active=int(os.environ["R27_SMT"]), smt_siblings_used=False)
        path = out / f"{suffix}{j:03}.raw"
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in [h, *answers]))
        tmp.replace(path)
        print(params, "build", round(h["build_s"], 3), "ms", sum(r["ms"] for r in answers)/100, flush=True)


def parse(text):
    for line in text.splitlines():
        if "R27 " in line:
            s, q, ms, *ids = line.split("R27 ")[-1].split()
            yield int(s), int(q), float(ms), list(map(int, ids))


def native(settings, args, suffix="", storage="resident delta", **kwargs):
    builders = 8 if method in ("falconnpp", "puffinn") else query_threads
    text, _, peak = run(args, threads=builders, **kwargs)
    seconds, size = re.search(r"R27BUILD ([0-9.]+) (\d+)", text).groups()
    write(settings, parse(text), float(seconds), int(size), peak, storage, builders, suffix)


def hnsw():
    only = os.getenv("R27_HNSW_EFC")
    if only and only not in ("200", "500"):
        raise ValueError("efConstruction must be 200 or 500")
    for M, efc in [(32, 200), (64, 200), (64, 500)]:
        if only and int(only) != efc:
            continue
        idx = work / "graph"
        _, wall, rss = run([exe, "build", "--data", data, "--index", idx, "--M", M,
                            "--efc", efc], threads=8)
        efs = [50, 64, 80, 100, 128, 160, 200, 256, 320, 400, 512, 640, 800, 1024,
               1280, 1600, 2048, 3200, 6400, 12800]
        text, _, peak = run([exe, "search", "--data", data, "--index", idx,
                             "--ef", ",".join(map(str, efs)), "--passes", 1,
                             "--answers", 1, "--out", work / "stats"])
        prefix = f"M{M}-" if efc == 200 else f"M{M}-efc{efc}-"
        write([dict(M=M, efc=efc, ef=e) for e in efs], parse(text), wall, idx.stat().st_size,
              max(peak, rss), "disk with vectors", 8, prefix)
        idx.unlink()


def pqr():
    idx = work / "idx"
    stats = work / "stats"
    text, _, peak = run([exe, "--data", data, "--idx", idx, "--passes", 1, "--answers", 1,
                         "--beta", "0.1,0.01,0.001,0.0001", "--m1", "128,256,0",
                         "--nprobe", "0,1,2", "--out", stats])
    records = [json.loads(line) for line in stats.read_text().splitlines()]
    size = sum(p.stat().st_size for p in idx.iterdir())
    rows = list(parse(text))
    for j, r in enumerate(records):
        params = {k: r[k] for k in ("beta", "m1", "nprobe")}
        one = [(0, q, ms, ids) for s, q, ms, ids in rows if s == j]
        write([params], one, r["prep_s"] + r["load_s"], size, peak,
              "disk without vectors", 8, f"{j:02}-")


if method == "hnsw":
    hnsw()
elif method == "scan":
    native([dict(kernel="avx2-fma")], [exe, *base, 0], storage="no index")
elif method == "pqr":
    pqr()
else:
    script = Path("baselines") / method / "sweep.py"
    exec(compile(script.read_text(), str(script), "exec"))
shutil.rmtree(work)
