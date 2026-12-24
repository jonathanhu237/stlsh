"""Round 34 library baselines on the 1,000-query GIST1M set: the official RaBitQ library (IVF-RaBitQ with 5-bit,
9-bit and raw vectors, SymphonyQG with raw vectors) and Faiss IVF-PQ FastScan with exact refinement. The settings
follow the library's own benchmark (benchmarks/run.py and build_indexes.py of RaBitQ-Library 0.10.1): 4,096 lists,
k-means with 10 iterations and seed 42, SymphonyQG degree 32 with efConstruction 200 and PiPNN initialization.

Runs in the calibration image with the packages in out/pylib (rabitqlib 0.10.1, faiss-cpu 1.16.1, NumPy 2):
  python3 -I r34_lib.py build <set> <case>    all job CPUs
  python3 -I r34_lib.py search <set> <case>   one CPU, one query per call, one warm pass then three timed passes
Search rows go to out/r34/raw/<set>-<case>.jsonl in the format of r34.py (plan, rep, q, ms, ids). Timing includes the
Python call into the library (tens of microseconds), as in the library's own single-query benchmark.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "out/pylib"))
import numpy as np  # noqa: E402

OUT = ROOT / "out/r34"
TMP = ROOT / "out/diag/r34"
DATA = ROOT / "out/data"
K = 50
CASES = {
    "rabitq-ivf-5": dict(kind="ivf", bits=5, grid=[32, 64, 128, 256, 512, 1024, 2048]),
    "rabitq-ivf-9": dict(kind="ivf", bits=9, grid=[32, 64, 128, 256, 512, 1024, 2048]),
    "rabitq-ivf-raw": dict(kind="ivf", bits=32, grid=[32, 64, 128, 256, 512, 1024, 2048]),
    "rabitq-symqg-raw": dict(kind="symqg", bits=32, grid=[50, 64, 80, 100, 128, 160, 200, 256, 320, 400, 512, 640,
                                                          800, 1024, 1280, 1600, 2048, 3200]),
    "faiss-ivfpqfs": dict(kind="faiss", grid=[(p, f) for p in (64, 128, 256, 512, 1024) for f in (5, 10, 20, 50)]),
    # round 36: larger ef on the saved SymphonyQG index, to see whether it reaches recall 0.999
    "rabitq-symqg-raw-wide": dict(kind="symqg", bits=32, index="rabitq-symqg-raw",
                                  grid=[4096, 5120, 6400, 8192, 10240, 12800]),
    # round 36: a finer Faiss grid near recall 0.999 on the saved index, with no point already in "faiss-ivfpqfs"
    "faiss-ivfpqfs-fine": dict(kind="faiss", index="faiss-ivfpqfs",
                               grid=[(p, f) for p in (768, 1024, 1536, 2048) for f in (30, 40, 75, 100)]
                               + [(p, f) for p in (768, 1536, 2048) for f in (20, 50)]),
}


def data(ds):
    meta = json.loads((DATA / ds / "metadata.json").read_text())
    n, d, nq = meta["num_points_in_base"], meta["num_dimensions"], meta["num_queries"]
    base = np.memmap(DATA / ds / "base.bin", "<f4", mode="r", shape=(n, d))
    queries = np.fromfile(DATA / ds / "queries.bin", "<f4").reshape(nq, d)
    return base, queries


def path(ds, case):
    return TMP / f"{ds}-{CASES[case].get('index', case)}.index"


def build(ds, case):
    cfg = CASES[case]
    threads = len(os.sched_getaffinity(0))
    base, _ = data(ds)
    base = np.ascontiguousarray(base)
    n, dim = base.shape
    start = time.perf_counter()
    if cfg["kind"] == "ivf":
        from rabitqlib import IvfIndex
        index = IvfIndex(dim, 4096, nbits=cfg["bits"], metric="l2", seed=42)
        cp = index.cp
        cp.niter = 10
        index.cp = cp
        index.train(base, num_threads=threads)
        index.add(base, num_threads=threads)
        built = time.perf_counter() - start
        index.save(str(path(ds, case)))
    elif cfg["kind"] == "symqg":
        from rabitqlib import SymqgIndex
        index = SymqgIndex(dim, max_degree=32, metric="l2", nbits=cfg["bits"], ef_construction=200, init="pipnn")
        index.add(base, num_threads=threads)
        built = time.perf_counter() - start
        index.save(str(path(ds, case)))
    else:
        import faiss
        faiss.omp_set_num_threads(threads)
        index = faiss.index_factory(dim, f"IVF4096,PQ{dim // 2}x4fs,RFlat")
        index.train(base)
        index.add(base)
        built = time.perf_counter() - start
        faiss.write_index(index, str(path(ds, case)))
    info = dict(case=case, build_s=built, threads=threads, index_bytes=path(ds, case).stat().st_size)
    (OUT / f"{ds}-{case}-build.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def search(ds, case):
    cfg = CASES[case]
    dst = OUT / "raw" / f"{ds}-{case}.jsonl"
    if dst.exists():
        return
    _, queries = data(ds)
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    if cfg["kind"] == "ivf":
        from rabitqlib import IvfIndex
        index = IvfIndex.load(str(path(ds, case)))

        def setup(s):
            return lambda q: index.search(q, k=K, nprobe=s, num_threads=1)[0]
    elif cfg["kind"] == "symqg":
        from rabitqlib import SymqgIndex
        index = SymqgIndex.load(str(path(ds, case)))

        def setup(s):
            return lambda q: index.search(q, k=K, ef_search=s, num_threads=1)[0]
    else:
        import faiss
        faiss.omp_set_num_threads(1)
        index = faiss.read_index(str(path(ds, case)))

        def setup(s):
            faiss.ParameterSpace().set_index_parameter(index, "nprobe", s[0])
            index.k_factor = s[1]
            return lambda q: index.search(q, K)[1]
    part = TMP / f"{ds}-{case}.part"
    bad = 0
    with part.open("w") as f:
        for s in cfg["grid"]:
            name = f"nprobe{s[0]}-kf{s[1]}" if isinstance(s, tuple) else f"{'nprobe' if cfg['kind'] == 'ivf' else 'ef'}{s}"
            one = setup(s)
            for rep in range(4):
                for qi in range(len(queries)):
                    q = queries[qi:qi + 1]
                    t0 = time.perf_counter()
                    ids = one(q)
                    ms = (time.perf_counter() - t0) * 1e3
                    if rep:
                        ids = [int(i) for i in np.asarray(ids).ravel()[:K]]
                        bad += len(ids) != K or len(set(ids)) != K or min(ids) < 0
                        print(json.dumps(dict(plan=name, rep=rep - 1, q=qi, ms=ms, ids=ids)), file=f)
            print(case, name, "done", flush=True)
    print(case, "answers with missing or repeated ids:", bad, flush=True)
    part.replace(dst)


if __name__ == "__main__":
    for p in ("raw", "logs"):
        (OUT / p).mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    {"build": build, "search": search}[sys.argv[1]](*sys.argv[2:])
