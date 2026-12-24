"""Round 35: the Text-to-Image sets under the round 34 protocol. t2i1m-ood-q1000 has 1,000 text queries over 999,900
image embeddings (out of distribution), t2i1m-id-q100 the 100 held-out image rows over the same base (in
distribution). Both sets are made by r35_data.py. The second set is for the question the graph comparison needs: a
rival whose knob (ef, nprobe) is tuned until in-distribution queries reach a recall target, how far does it fall on
the text queries, and does STLSH, whose level comes from the test and not from queries, keep its recall on both.

Outputs follow round 34 (out/r34, file names carry the set). Indexes built here are kept in out/diag/r33/keep under
the prefix t2i1m-100, as the round 33 indexes of GIST1M and DBpedia-3L, so r34.hnsw and r34.pqr search them as is.

Actions (each inside an exclusive job, see run_r35.sh):
  basis                       project image: the round 31 head rule on the T2I base (rank 16 if the first four
                              components hold at least half of the energy, else 0)
  stlsh <set> <tag> <seeds>   project image: STLSH timing with the adopted plan, rank from the basis rule
  hnsw-build <M>              project image: HNSW on the T2I base (seed 7, efConstruction 500, all job CPUs)
  pqr-build                   calibration image: PQR on the T2I base (seed 7, all job CPUs)
  hnsw <set> <M>              as in r34.py
  pqr <set>                   as in r34.py, with first-stage sizes below the rotated dimension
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
from r34 import DATA, K, KEEP, OUT, PPM, TMP, check, folder, lines, load, save, sha

SRC = "t2i1m"
RANK = ROOT / "out/rank/rank-t2i1m-id.bin"
PAGE = 4096
r34.SETS.update({"t2i1m-ood-q1000": dict(src=SRC, n=999900, d=200, page=PAGE, nq=1000),
                 "t2i1m-id-q100": dict(src=SRC, n=999900, d=200, page=PAGE, nq=100)})
BASIS = TMP / f"{SRC}.V"
THREADS = len(os.sched_getaffinity(0))


def basis():
    path = OUT / f"{SRC}-basis.json"
    if path.exists():
        return load(path)
    text, cost = r32.run(f"{SRC}-basis", [ROOT / "stlsh_r33", folder("t2i1m-ood-q1000"), "--rank", RANK,
                                          "--page", PAGE, "--center", 1, "--order-plan", "basis",
                                          "--order-basis", BASIS, "--build-threads", THREADS], THREADS)
    fits = {str(r["rank"]): r for r in map(json.loads, text.splitlines())}
    check(set(fits) == {"4", "8", "16"} and 0 <= fits["4"]["energy"] <= 1, fits)
    rank = 16 if fits["4"]["energy"] >= .5 else 0
    save(path, dict(**cost, rank=rank, fits=fits, hashes={k: sha(Path(f"{BASIS}{k}")) for k in fits}))
    return load(path)


# Tag n (added 2026-12-18 before the job started): the setting adopted after job 1594 (fuse 8, counting kernel 3,
# second test on the directions with h >= 5/16) at exact total levels, single test and the splits of round 38. The
# second test needs PCA rank 0, so tag n runs at rank 0 whatever the basis rule picks, with the tables of round 36.
NEW = [f"m2048-{t}-v2-f8-k3 count 2048 192 {t} 64 0 0 0 2 8 3\n" for t in (50000, 20000, 10000, 3000, 1000)]
NEW += [f"m2048-{p1}-v2-f8-k3-s{p2}-l5 count 2048 192 {p1} 64 0 0 0 2 8 3 {p2} 5\n"
        for p1, p2 in ((20000, 30000), (10000, 10000), (9000, 1000), (5000, 5000), (3000, 7000), (2700, 300),
                       (1500, 1500), (1000, 2000), (900, 100), (500, 500), (200, 800))]


def stlsh(ds, tag, seeds, exe="stlsh_r33", fuse="2"):
    s = r34.SETS[ds]
    rank = load(OUT / f"{SRC}-basis.json")["rank"]
    tables = ROOT / "out/diag/r31/tables"
    if tag == "n":
        exe, rank, tables = "stlsh_r34", 0, ROOT / "out/diag/r36/tables"
    for seed in map(int, seeds.split(",")):
        name = f"{ds}-stlsh-{tag}-{seed}"
        dst = OUT / "raw" / f"{name}.jsonl"
        if dst.exists():
            continue
        rows = list(NEW) if tag == "n" else [f"m2048-{p}-v2-f{fuse} count 2048 192 {p} 64 0 0 0 2 {fuse}\n" for p in PPM]
        random.Random(seed).shuffle(rows)
        plan = TMP / f"plan-{name}"
        plan.write_text("".join(rows))
        part = TMP / f"{name}.part"
        text, cost = r32.run(name, [ROOT / exe, folder(ds), "--rank", RANK, "--page", PAGE, "--center", 1,
                                    "--order-plan", plan, "--order-basis", BASIS,
                                    "--order-tables", tables, "--savebank", TMP / "bank",
                                    "--build-threads", THREADS, "--M", 2048, "--pca", rank, "--seed", seed,
                                    "--k", K, "--check", 10 if seed == 201 else 2, "--order-passes", 3,
                                    "--order-version", 33, "--out", part], THREADS)
        err = OUT / "logs" / f"{name}.txt"
        check(not err.exists() or "order test failed" not in err.read_text(), name)
        meta, *body = lines(part)
        check(meta["n"] == s["n"] and meta["rank"] == rank and len(body) == len(rows) * 3 * s["nq"],
              (name, len(body)))
        save(OUT / f"{name}.json", dict(meta=meta, cost=cost, bank_sha256=sha(TMP / "bank")))
        part.replace(dst)


def hnsw_build(m):
    tag = f"{SRC}-100-hnsw-{m}"
    path = KEEP / f"{tag}.index"
    if path.exists() and (OUT / f"{tag}-build.json").exists():
        return
    KEEP.mkdir(parents=True, exist_ok=True)
    r32.THREADS = THREADS
    build = r32.graph_build(tag, path, [ROOT / "hnsw_time_r31", "build", "--data", folder("t2i1m-ood-q1000"),
                                        "--index", path, "--seed", 7, "--M", m, "--efc", 500])
    check(build is not None, f"{tag} hit the 3 hour limit")


def pqr_build():
    final = KEEP / f"{SRC}-100-pqr-7"
    record = OUT / f"{SRC}-build-pqr-7.json"
    if (final / "info.json").exists() and record.exists():
        return
    work = TMP / f"{SRC}-pqr-7"
    check(not work.exists(), f"{work} is left from an interrupted build, remove it first")
    text, cost = r32.run(f"{SRC}-build-pqr-7", [sys.executable, "-I", ROOT / "pqr_disk.py", "build",
                                                folder("t2i1m-ood-q1000"), work, "--seed", 7], THREADS)
    check(load(work / "info.json")["seed"] == 7, text)
    cost["sizes"] = {p.name: p.stat().st_size for p in work.iterdir()}
    cost["hashes"] = {p.name: sha(p) for p in work.iterdir()}
    KEEP.mkdir(parents=True, exist_ok=True)
    work.replace(final)
    save(record, cost)


def pqr(ds):
    """r34.pqr on the T2I sets: the first-stage prefixes the index was built with, then all D bits."""
    s = r34.SETS[ds]
    idx = KEEP / f"{SRC}-100-pqr-7"
    check((idx / "info.json").is_file(), idx)
    name = f"{ds}-pqr"
    dst = OUT / "raw" / f"{name}.jsonl"
    if dst.exists():
        return
    dim = load(idx / "info.json")["D"]
    # the stage-1 prefixes the index was built with (pqr_disk.py builds 128 and 256 below D), then all D bits
    m1 = [m for m in load(idx / "info.json")["prefixes"] if m < dim] + [0]
    beta, probes = [.01, .003, .001, .0001], [0, 1]
    grid = [(a or dim, b, c) for a in m1 for b in beta for c in probes]
    stats = TMP / "pqr.jsonl"
    stats.write_text("")
    text, cost = r32.run(name, [ROOT / "pqr_time_r31", "--data", folder(ds), "--idx", idx, "--passes", 3,
                                "--answers", 1, "--beta", r31.csv(beta), "--m1", r31.csv(m1), "--nprobe",
                                r31.csv(probes), "--page", s["page"], "--scan", 0, "--out", stats, "--warm", 1,
                                "--oracle", 0], 1)
    native = lines(stats)
    check([(r["m1"], r["beta"], r["nprobe"]) for r in native] == grid, name)
    with dst.open("w") as f:
        for line in text.splitlines():
            mark, i, *v = line.split()
            if mark != "R31":
                continue
            m, b, p = grid[int(i)]
            print(json.dumps(dict(plan=f"m{m}-b{b}-p{p}", rep=int(v[0]), q=int(v[1]), ms=float(v[2]),
                                  checked=int(v[3]), ids=list(map(int, v[4:])))), file=f)
    save(OUT / f"{name}.json", dict(cost=cost, native=native))


def main(action, *args):
    for part in ("raw", "logs"):
        (OUT / part).mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    r32.JOB = os.environ.get("SLURM_JOB_ID", "local")
    {"basis": basis, "stlsh": stlsh, "hnsw-build": lambda m: hnsw_build(int(m)), "pqr-build": pqr_build,
     "hnsw": lambda ds, m: r34.hnsw(ds, int(m)), "pqr": pqr}[action](*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
