"""Round 43: round 35 (r35.py) on the VIBE text-to-image sets of r43_data.py, one source per exclusive job.

For a source <src> the sets are <src>-ood-q1000 (text queries), <src>-id-q100 (held-out image rows) and
<src>-learn-q1000 (VIBE's text tuning queries). Every index is built once on the shared base and searched with all
three sets. STLSH runs the adopted design of round 35 tag n (the same 16 plans, M = 2048, PCA rank 0, round 36 tables)
with stlsh_r43, built from the round 42 source with --order-exact 1. Only the source, its page size and its rank file
differ from r35.py, which hard-codes T2I. Outputs go where r34 and r35 put theirs (out/r34), named by set.

  python3 -I r43.py <src> basis|stlsh <set> <seeds>|hnsw-build <M>|pqr-build|hnsw <set> <M>|pqr <set>
"""
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r31
import r32
import r34
import r35
from r34 import KEEP, OUT, TMP, check, folder, lines, load, save, sha

# page: the smallest power of two holding at least 4 vectors, the rule T2I (4 KB, 5 vectors) and GIST1M (16 KB, 4)
# follow; n and d as r43_data.py writes them
SOURCES = {"laion1m": dict(n=1000348, d=512, page=8192), "imagenet1m": dict(n=1281067, d=640, page=16384),
           "coco": dict(n=282260, d=768, page=16384)}
THREADS = len(os.sched_getaffinity(0))
EXE = ROOT / "stlsh_r43"
TABLES = ROOT / "out/diag/r36/tables"
SRC = RANK = PAGE = BASIS = None


def setup(src):
    global SRC, RANK, PAGE, BASIS
    s = SOURCES[src]
    SRC, PAGE = src, s["page"]
    RANK = ROOT / f"out/rank/rank-{src}.bin"
    BASIS = TMP / f"{src}.V"
    for t, nq in (("ood-q1000", 1000), ("id-q100", 100), ("learn-q1000", 1000)):
        r34.SETS[f"{src}-{t}"] = dict(src=src, n=s["n"], d=s["d"], page=PAGE, nq=nq)
    r35.SRC = src  # r35.pqr names the index by r35.SRC


def ood():
    return folder(f"{SRC}-ood-q1000")


def basis():
    path = OUT / f"{SRC}-basis.json"
    if path.exists():
        return load(path)
    text, cost = r32.run(f"{SRC}-basis", [EXE, ood(), "--rank", RANK, "--page", PAGE, "--center", 1,
                                          "--order-plan", "basis", "--order-basis", BASIS,
                                          "--build-threads", THREADS], THREADS)
    fits = {str(r["rank"]): r for r in map(json.loads, text.splitlines())}
    check(set(fits) == {"4", "8", "16"} and 0 <= fits["4"]["energy"] <= 1, fits)
    rank = 16 if fits["4"]["energy"] >= .5 else 0
    save(path, dict(**cost, rank=rank, fits=fits, hashes={k: sha(Path(f"{BASIS}{k}")) for k in fits}))
    return load(path)


def stlsh(ds, seeds):
    """r35.stlsh tag n: the 16 plans of r35.NEW in a shuffled order per seed, rank 0, three passes."""
    s = r34.SETS[ds]
    for seed in map(int, seeds.split(",")):
        name = f"{ds}-stlsh-n-{seed}"
        dst = OUT / "raw" / f"{name}.jsonl"
        if dst.exists():
            continue
        rows = list(r35.NEW)
        random.Random(seed).shuffle(rows)
        plan = TMP / f"plan-{name}"
        plan.write_text("".join(rows))
        part = TMP / f"{name}.part"
        text, cost = r32.run(name, [EXE, folder(ds), "--rank", RANK, "--page", PAGE, "--center", 1,
                                    "--order-plan", plan, "--order-basis", BASIS, "--order-tables", TABLES,
                                    "--savebank", TMP / "bank", "--build-threads", THREADS, "--M", 2048, "--pca", 0,
                                    "--seed", seed, "--k", r34.K, "--check", 10 if seed == 201 else 2,
                                    "--order-passes", 3, "--order-version", 33, "--order-exact", 1,
                                    "--out", part], THREADS)
        err = OUT / "logs" / f"{name}.txt"
        check(not err.exists() or "order test failed" not in err.read_text(), name)
        meta, *body = lines(part)
        check(meta["n"] == s["n"] and meta["rank"] == 0 and len(body) == len(rows) * 3 * s["nq"], (name, len(body)))
        save(OUT / f"{name}.json", dict(meta=meta, cost=cost, bank_sha256=sha(TMP / "bank")))
        part.replace(dst)


def hnsw_build(m):
    tag = f"{SRC}-100-hnsw-{m}"
    path = KEEP / f"{tag}.index"
    if path.exists() and (OUT / f"{tag}-build.json").exists():
        return
    KEEP.mkdir(parents=True, exist_ok=True)
    r32.THREADS = THREADS
    build = r32.graph_build(tag, path, [ROOT / "hnsw_time_r31", "build", "--data", ood(), "--index", path,
                                        "--seed", 7, "--M", m, "--efc", 500])
    check(build is not None, f"{tag} hit the 3 hour limit")


def pqr_build():
    final = KEEP / f"{SRC}-100-pqr-7"
    record = OUT / f"{SRC}-build-pqr-7.json"
    if (final / "info.json").exists() and record.exists():
        return
    work = TMP / f"{SRC}-pqr-7"
    check(not work.exists(), f"{work} is left from an interrupted build, remove it first")
    text, cost = r32.run(f"{SRC}-build-pqr-7", [sys.executable, "-I", ROOT / "pqr_disk.py", "build", ood(), work,
                                                "--seed", 7], THREADS)
    check(load(work / "info.json")["seed"] == 7, text)
    cost["sizes"] = {p.name: p.stat().st_size for p in work.iterdir()}
    cost["hashes"] = {p.name: sha(p) for p in work.iterdir()}
    KEEP.mkdir(parents=True, exist_ok=True)
    work.replace(final)
    save(record, cost)


def main(src, action, *args):
    setup(src)
    for part in ("raw", "logs"):
        (OUT / part).mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    r32.JOB = os.environ.get("SLURM_JOB_ID", "local")
    {"basis": basis, "stlsh": stlsh, "hnsw-build": lambda m: hnsw_build(int(m)), "pqr-build": pqr_build,
     "hnsw": lambda ds, m: r34.hnsw(ds, int(m)), "pqr": r35.pqr}[action](*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
