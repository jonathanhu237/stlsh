"""Round 34 ADSampling baselines (Gao and Long, SIGMOD 2023) on the 1,000-query GIST1M set, with the unmodified
upstream sources (github.com/gaoj0017/ADSampling at ADS_COMMIT, copied by run_r34_lib.sh to out/diag/r34/ads/src).

Preprocessing follows the upstream scripts: data/randomized.py (a random orthogonal P from np.random.seed(0) and the
QR of a Gaussian matrix, X' = X P) and data/ivf.py (Faiss IVF4096,Flat k-means on the raw data, centroids rotated by P).
Each rotated point goes to its nearest rotated centroid, as in the upstream IVF constructor.

  python3 -I r34_ads.py prep <set>               all job CPUs (Faiss k-means and assignment)
  python3 -I r34_ads.py compile                  g++ -O3 -march=native -ffast-math (upstream: -O3) so that the scalar
                                                 distance loops vectorize, which can only help ADSampling
  python3 -I r34_ads.py build-ivf <set>          IVF++ (the first 32 dimensions stored apart, as upstream)
  python3 -I r34_ads.py build-hnsw <set>         HNSW with M 32 and efConstruction 500 (as our hnswlib baseline)
  python3 -I r34_ads.py search <set> <case> <epsilon0>    one CPU; case ivf (IVF++), hnsw-ads (HNSW++) or hnsw-plain
Rows go to out/r34/raw/<set>-ads-<case>-e<epsilon0>.jsonl as in r34.py (plan, rep, q, ms, ids), plus the number of
dimensions scanned (dims). Every setting runs one warm pass and three timed passes. The query rotation is inside the
timed region, as the upstream programs add the rotation time to every query.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "out/pylib"))
import numpy as np  # noqa: E402

ADS_COMMIT = "0d05ba42d73a75036ed9b223ee7911c6cc471450"
OUT = ROOT / "out/r34"
ADS = ROOT / "out/diag/r34/ads"
DATA = ROOT / "out/data"
K = 50
C = 4096
GRID = {
    "ivf": [16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
    "hnsw-ads": [50, 64, 80, 100, 128, 160, 200, 256, 320, 400, 512, 640, 800, 1024, 1280, 1600, 2048, 2560, 3200,
                 4000, 5120],
}
GRID["hnsw-plain"] = GRID["hnsw-ads"]


def shape(ds):
    meta = json.loads((DATA / ds / "metadata.json").read_text())
    return meta["num_points_in_base"], meta["num_dimensions"], meta["num_queries"]


def prep(ds):
    import faiss
    n, d, _ = shape(ds)
    dst = ADS / ds
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "prep.json").exists():
        return
    threads = len(os.sched_getaffinity(0))
    faiss.omp_set_num_threads(threads)
    t0 = time.perf_counter()
    x = np.fromfile(DATA / ds / "base.bin", "<f4").reshape(n, d)
    np.random.seed(0)
    g = np.random.randn(d, d).astype("float32")
    p, _ = np.linalg.qr(g)
    p = np.ascontiguousarray(p, dtype="<f4")
    t1 = time.perf_counter()
    index = faiss.index_factory(d, f"IVF{C},Flat")
    index.train(x)
    cent = index.quantizer.reconstruct_n(0, index.nlist)
    t2 = time.perf_counter()
    xp = np.ascontiguousarray(x @ p, dtype="<f4")
    del x
    cp = np.ascontiguousarray(cent @ p, dtype="<f4")
    flat = faiss.IndexFlatL2(d)
    flat.add(cp)
    _, lab = flat.search(xp, 1)
    t3 = time.perf_counter()
    p.tofile(dst / "P.f32")
    cp.tofile(dst / "cent.f32")
    lab.astype("<u4").ravel().tofile(dst / "assign.u32")
    xp.tofile(dst / "base.f32")
    sizes = np.bincount(lab.ravel(), minlength=C)
    info = dict(set=ds, n=n, d=d, C=C, threads=threads, rotation_s=t1 - t0, kmeans_s=t2 - t1, assign_s=t3 - t2,
                total_s=time.perf_counter() - t0, orth_err=float(np.abs(p.T @ p - np.eye(d)).max()),
                list_min=int(sizes.min()), list_max=int(sizes.max()), empty=int((sizes == 0).sum()),
                faiss=faiss.__version__, numpy=np.__version__)
    (dst / "prep.json").write_text(json.dumps(info, indent=2) + "\n")
    (OUT / f"{ds}-ads-prep.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def compile_():
    src = ADS / "src"
    flags = ["g++", "-std=c++17", "-O3", "-march=native", "-ffast-math", "-fopenmp", f"-I{src}",
             "-I/usr/include/eigen3", "-w"]
    for name in ("ads_ivf", "ads_hnsw"):
        subprocess.run(flags + [str(ROOT / f"baselines/adsampling/{name}.cc"), "-o", str(ADS / name)], check=True)
    print("compiled", flush=True)


def build_ivf(ds):
    n, d, _ = shape(ds)
    dst = ADS / ds
    if (OUT / f"{ds}-ads-ivf-build.json").exists():
        return
    t0 = time.perf_counter()
    subprocess.run([str(ADS / "ads_ivf"), "build", str(dst / "base.f32"), str(n), str(d), str(dst / "cent.f32"),
                    str(C), str(dst / "assign.u32"), "32", str(dst / "ivf32.index")], check=True)
    prep_s = json.loads((dst / "prep.json").read_text())["total_s"]
    info = dict(case="ads-ivf", build_s=time.perf_counter() - t0, prep_s=prep_s,
                index_bytes=(dst / "ivf32.index").stat().st_size)
    (OUT / f"{ds}-ads-ivf-build.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def build_hnsw(ds):
    n, d, _ = shape(ds)
    dst = ADS / ds
    if (OUT / f"{ds}-ads-hnsw-build.json").exists():
        return
    threads = len(os.sched_getaffinity(0))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    t0 = time.perf_counter()
    subprocess.run([str(ADS / "ads_hnsw"), "build", str(dst / "base.f32"), str(n), str(d), "32", "500",
                    str(dst / "hnsw32.index")], check=True, env=env)
    prep_s = json.loads((dst / "prep.json").read_text())["rotation_s"]
    info = dict(case="ads-hnsw", build_s=time.perf_counter() - t0, rotation_s=prep_s, threads=threads,
                index_bytes=(dst / "hnsw32.index").stat().st_size)
    (OUT / f"{ds}-ads-hnsw-build.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def search(ds, case, eps):
    n, d, nq = shape(ds)
    dst = OUT / "raw" / f"{ds}-ads-{case}-e{eps}.jsonl"
    if dst.exists():
        return
    grid = GRID[case]
    settings = ",".join(str(s) for s in grid for _ in range(4))
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    if case == "ivf":
        cmd = [str(ADS / "ads_ivf"), "search", str(ADS / ds / "ivf32.index"), str(DATA / ds / "queries.bin"),
               str(nq), str(ADS / ds / "P.f32"), str(K), settings, eps]
        label = "nprobe"
    else:
        cmd = [str(ADS / "ads_hnsw"), "search", str(ADS / ds / "hnsw32.index"), str(DATA / ds / "queries.bin"),
               str(nq), str(ADS / ds / "P.f32"), str(K), settings, eps, "1" if case == "hnsw-ads" else "0"]
        label = "ef"
    part = ADS / f"{ds}-{case}-e{eps}.part"
    rows = 0
    with part.open("w") as f, subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True,
                                               env=dict(os.environ, OMP_NUM_THREADS="1")) as proc:
        for line in proc.stdout:
            if not line.startswith("IDS "):
                continue
            tok = line.split()
            s, q, ms, dims = int(tok[1]), int(tok[2]), float(tok[3]), int(tok[4])
            ids = [int(t) for t in tok[5:]]
            if len(ids) != K or len(set(ids)) != K or max(ids) >= n:
                raise SystemExit(f"bad answer {case} setting {s} query {q}: {len(ids)} ids")
            if s % 4:
                print(json.dumps(dict(plan=f"{label}{grid[s // 4]}", rep=s % 4 - 1, q=q, ms=ms, dims=dims, ids=ids)),
                      file=f)
                rows += 1
    if proc.returncode or rows != 3 * nq * len(grid):
        raise SystemExit(f"{case} exit {proc.returncode} rows {rows}")
    part.replace(dst)
    print(case, eps, "rows", rows, flush=True)


if __name__ == "__main__":
    for p in ("raw",):
        (OUT / p).mkdir(parents=True, exist_ok=True)
    ADS.mkdir(parents=True, exist_ok=True)
    cmd, args = sys.argv[1], sys.argv[2:]
    {"prep": prep, "compile": compile_, "build-ivf": build_ivf, "build-hnsw": build_hnsw,
     "search": search}[cmd](*args)
