"""TurboQuant (Zandieh et al., ICLR 2026) as a search baseline: its MSE code in Faiss's fast scan, over 4,096 lists, with
exact distances for the best rows (README, round 69; trials in baselines/turboquant).

After centring and a random rotation, TurboQuant gives every coordinate the same 2^b Lloyd-Max levels. Fast scan reads
4-bit symbols, so one symbol holds 4 / b coordinates and its codebook is every combination of their levels, scaled by the
root mean square of the coordinates. The rows are coded without subtracting the list centre: coding the residual gave the
same recall and took three to four times as long, because the tables must be rebuilt for every list. The levels are those
of Faiss's QT_<b>bit_tqmse. Faiss's own TurboQuant scan has no SIMD path at 4 bits, which is why it is not used here.

    python3 -I r70_tq.py build <set>             all job CPUs: out/diag/r34/<set>-tq-<b>.index for b = 2 and 4
    python3 -I r70_tq.py search <set> <b>        one CPU, one query per call, one warm pass, three timed passes
"""
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r34_lib  # noqa: E402  (puts out/pylib on the path)
import faiss  # noqa: E402
import numpy as np  # noqa: E402

K, NLIST = 50, 4096
NPROBE = (64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 1024, 1536, 2048, 3072, 4096)
KF = {2: (10, 20, 40, 100), 4: (2, 5, 20)}  # rows with exact distances: K times this


def index_path(ds, bits):
    return r34_lib.TMP / f"{ds}-tq-{bits}.index"


def build(ds):
    base, _ = r34_lib.data(ds)
    base = np.ascontiguousarray(base)
    n, d = base.shape
    t0 = time.perf_counter()
    mean = base.mean(0)
    rot = faiss.RandomRotationMatrix(d, d)
    rot.init(42)
    A = faiss.vector_to_array(rot.A).reshape(d, d)
    lt = faiss.LinearTransform(d, d, True)  # x -> A (x - mean)
    faiss.copy_array_to_vector(A.ravel(), lt.A)
    faiss.copy_array_to_vector((-A @ mean).astype(np.float32), lt.b)
    lt.is_trained = True
    rows = lt.apply(base)
    km = faiss.Kmeans(d, NLIST, niter=10, seed=42)
    km.train(rows)
    coarse = faiss.IndexFlatL2(d)
    coarse.add(km.centroids)
    sigma = float(np.sqrt((rows[:200000].astype(np.float64) ** 2).mean()))
    shared = time.perf_counter() - t0
    for bits in (2, 4):
        t0 = time.perf_counter()
        sq = faiss.ScalarQuantizer(d, getattr(faiss.ScalarQuantizer, f"QT_{bits}bit_tqmse"))
        sq.train(rows[:1000])
        levels = np.sort(faiss.vector_to_array(sq.trained)[:2 ** bits])
        levels = levels * np.sqrt(d) if levels.max() < 0.5 else levels  # unit-vector scale to unit variance
        per = 4 // bits
        if d % per:
            raise SystemExit(f"{d} coordinates do not fill symbols of {per}")
        book = np.array(list(itertools.product(levels * sigma, repeat=per)), np.float32)
        ivf = faiss.IndexIVFPQFastScan(coarse, d, NLIST, d // per, 4, faiss.METRIC_L2)
        ivf.by_residual = False
        faiss.copy_array_to_vector(np.tile(book[None], (d // per, 1, 1)).ravel(), ivf.pq.centroids)
        ivf.is_trained = True
        ivf.add(rows)
        index = faiss.IndexPreTransform(lt, ivf)
        faiss.write_index(index, str(index_path(ds, bits)))
        info = dict(set=ds, bits=bits, build_s=shared + time.perf_counter() - t0, shared_s=shared, sigma=sigma,
                    levels=levels.tolist(), code_bytes=int(ivf.code_size), index_bytes=index_path(ds, bits).stat().st_size,
                    threads=faiss.omp_get_max_threads(), faiss=faiss.__version__)
        (r34_lib.OUT / f"{ds}-tq-{bits}-build.json").write_text(json.dumps(info, indent=2) + "\n")
        print(info, flush=True)


def search(ds, bits, grid=None, dst=None):
    bits = int(bits)
    dst = dst or r34_lib.OUT / "raw" / f"{ds}-tq-{bits}.jsonl"
    if dst.exists():
        return
    base, queries = r34_lib.data(ds)
    codes = faiss.read_index(str(index_path(ds, bits)))
    flat = faiss.IndexFlatL2(base.shape[1])
    flat.add(np.ascontiguousarray(base))
    index = faiss.IndexRefine(codes, flat)
    faiss.omp_set_num_threads(1)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    part, bad = r34_lib.TMP / f"{ds}-tq-{bits}.part", 0
    with part.open("w") as f:
        for nprobe, kf in grid or itertools.product(NPROBE, KF[bits]):
            par = faiss.IndexRefineSearchParameters(k_factor=float(kf), base_index_params=faiss.SearchParametersPreTransform(
                index_params=faiss.IVFPQSearchParameters(nprobe=nprobe)))
            for rep in range(4):
                for q in range(len(queries)):
                    x = queries[q:q + 1]
                    t0 = time.perf_counter()
                    ids = index.search(x, K, params=par)[1]
                    ms = (time.perf_counter() - t0) * 1e3
                    if rep:
                        ids = [int(i) for i in ids[0]]
                        bad += len(set(ids)) != K or min(ids) < 0
                        print(json.dumps(dict(plan=f"nprobe{nprobe}-kf{kf}", rep=rep - 1, q=q, ms=ms, ids=ids)), file=f)
            print(bits, nprobe, kf, "done", flush=True)
    print("answers with missing or repeated ids:", bad, flush=True)
    part.replace(dst)


if __name__ == "__main__":
    {"build": build, "search": search}[sys.argv[1]](*sys.argv[2:])
