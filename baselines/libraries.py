#!/usr/bin/env python3
"""The competitors that come as Python packages: RaBitQ, SymphonyQG, Faiss IVF-PQ, TurboQuant and Vamana.

    python3 libraries.py build  <data set> <method> <index> [--lists 4096] [--rotation hadamard]
    python3 libraries.py search <data set> <method> <index> <settings ...> --out answers.jsonl [--k 50] [--one-table]

method        settings                              package
rabitq        nprobe                                rabitqlib 0.10.1, raw vectors (RABITQ_EPS sets its error bound, see README.md)
rabitq5       nprobe                                rabitqlib 0.10.1, 5 bits per coordinate
rabitq9       nprobe                                rabitqlib 0.10.1, 9 bits per coordinate
symphonyqg    ef                                    rabitqlib 0.10.1
faiss         nprobe:f  (k f exact distances)       faiss-cpu 1.16.1, IVF-PQ with 4-bit fast scan
turboquant2   nprobe:f                              faiss-cpu 1.16.1, 2 bits per coordinate
turboquant4   nprobe:f                              faiss-cpu 1.16.1, 4 bits per coordinate
vamana        width of the search window            scalable-vs 0.5.1, 32-bit floats
vamana16      width of the search window            the same graph, and the vectors as 16-bit floats

The build uses all threads that the process may use. The search uses one thread and one query per call: one pass to warm up, then three timed ones,
with one line per setting, pass and query in the format of the stlsh program. The time includes the call from Python, 4 to 12 microseconds.
RaBitQ and SymphonyQG follow the settings of the library's own benchmark: 4,096 lists, 10 rounds of k-means, degree 32, efConstruction 200.
The small data sets have fewer lists, see README.md.

TurboQuant (Zandieh et al.) gives every coordinate the same Lloyd-Max levels after a random rotation. Fast scan reads 4-bit symbols, so a symbol holds
2 coordinates at 2 bits and 1 at 4 bits, and its codebook is every combination of their levels. The codes are of the rotated vectors, not of their
difference to the centroid: that gave the same recall and took 3 to 4 times as long. The rotation is a product of Hadamard transforms and random signs,
which takes O(d log d) time per query, or a dense matrix (--rotation dense), which takes O(d^2).

--one-table selects implementation 11 of the FastScan search in Faiss. It packs the lookup table once per query instead of once per list and collects the
results in a reservoir. It applies to IVF-PQ and TurboQuant.
"""
import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np

RABITQ_BITS = {"rabitq": 32, "rabitq5": 5, "rabitq9": 9}  # 32: codes of 1 bit and the raw vectors


def data(folder, read):
    d = json.loads((folder / "metadata.json").read_text())["num_dimensions"]
    return read(folder / "base.bin", "<f4").reshape(-1, d), np.fromfile(folder / "queries.bin", "<f4").reshape(-1, d)


def centered_rotation(base, kind):
    """The Faiss transforms that map x to R (x - mean) for a random rotation R."""
    import faiss
    d, mean = base.shape[1], base.mean(0, dtype=np.float64).astype(np.float32)
    if kind == "dense":
        rotation = faiss.RandomRotationMatrix(d, d)
        rotation.init(42)
        A = faiss.vector_to_array(rotation.A).reshape(d, d)
        move = faiss.LinearTransform(d, d, True)
        faiss.copy_array_to_vector(A.ravel(), move.A)
        faiss.copy_array_to_vector((-A @ mean).astype(np.float32), move.b)
        move.is_trained = True
        return [move]
    center = faiss.CenteringTransform(d)
    faiss.copy_array_to_vector(mean, center.mean)
    center.is_trained = True
    rotation = faiss.HadamardRotation(d, 42, False)  # pads the vectors with zeros
    rotation.train(base[:1000])
    return [center, rotation]


def turboquant(base, bits, count, kind):
    import faiss
    transforms, rows = centered_rotation(base, kind), base
    for transform in transforms:
        rows = transform.apply(rows)
    d = rows.shape[1]
    means = faiss.Kmeans(d, count, niter=10, seed=42)
    means.train(rows)
    coarse = faiss.IndexFlatL2(d)
    coarse.add(means.centroids)
    sigma = float(np.sqrt((rows[:200000].astype(np.float64) ** 2).mean()))
    quantizer = faiss.ScalarQuantizer(d, getattr(faiss.ScalarQuantizer, f"QT_{bits}bit_tqmse"))
    quantizer.train(rows[:1000])
    levels = np.sort(faiss.vector_to_array(quantizer.trained)[:2 ** bits])
    levels = levels * np.sqrt(d) if levels.max() < 0.5 else levels  # to unit variance
    per = 4 // bits
    if d % per:
        raise SystemExit(f"{d} coordinates do not fill symbols of {per}")
    book = np.array(list(itertools.product(levels * sigma, repeat=per)), np.float32)
    lists = faiss.IndexIVFPQFastScan(coarse, d, count, d // per, 4, faiss.METRIC_L2)
    lists.by_residual = False
    faiss.copy_array_to_vector(np.tile(book[None], (d // per, 1, 1)).ravel(), lists.pq.centroids)
    lists.is_trained = True
    lists.add(rows)
    index = faiss.IndexPreTransform(lists)
    for transform in reversed(transforms):
        index.prepend_transform(transform)
    return index


def build(base, method, path, threads, count, rotation):
    """Returns the seconds without the writing of the index."""
    d, start = base.shape[1], time.perf_counter()
    if method in RABITQ_BITS:
        from rabitqlib import IvfIndex
        index = IvfIndex(d, count, nbits=RABITQ_BITS[method], metric="l2", seed=42)
        clustering = index.cp
        clustering.niter = 10
        index.cp = clustering
        index.train(base, num_threads=threads)
        index.add(base, num_threads=threads)
        write = lambda: index.save(str(path))
    elif method == "symphonyqg":
        from rabitqlib import SymqgIndex
        index = SymqgIndex(d, max_degree=32, metric="l2", nbits=32, ef_construction=200, init="pipnn")
        index.add(base, num_threads=threads)
        write = lambda: index.save(str(path))
    elif method in ("vamana", "vamana16"):
        import svs
        index = svs.Vamana.build(svs.VamanaBuildParameters(alpha=1.2, graph_max_degree=64, window_size=200), base, svs.DistanceType.L2, num_threads=threads)

        def write():
            path.mkdir(parents=True, exist_ok=True)
            index.save(*(str(path / part) for part in ("config", "graph", "data")))
            if method == "vamana16":
                svs.write_vecs(base.astype(np.float16), str(path / "data16.hvecs"))
                svs.convert_vecs_to_svs(str(path / "data16.hvecs"), str(path / "data16.svs"), dtype=svs.DataType.float16)
                (path / "data16.hvecs").unlink()
    else:
        import faiss
        faiss.omp_set_num_threads(threads)
        if method == "faiss":
            index = faiss.index_factory(d, f"IVF{count},PQ{d // 2}x4fs,RFlat")
            index.train(base)
            index.add(base)
        else:
            index = turboquant(base, int(method[-1]), count, rotation)
        write = lambda: faiss.write_index(index, str(path))
    seconds = time.perf_counter() - start
    write()
    return seconds


def searcher(base, method, path, k, one_table):
    """A function from a setting to a function from a query to ids."""
    if method in RABITQ_BITS:
        from rabitqlib import IvfIndex
        index = IvfIndex.load(str(path))
        return lambda s: lambda q: index.search(q, k=k, nprobe=int(s), num_threads=1)[0]
    if method == "symphonyqg":
        from rabitqlib import SymqgIndex
        index = SymqgIndex.load(str(path))
        return lambda s: lambda q: index.search(q, k=k, ef_search=int(s), num_threads=1)[0]
    if method in ("vamana", "vamana16"):
        import svs
        half = method == "vamana16"
        vectors = svs.VectorDataLoader(str(path / ("data16.svs" if half else "data")), svs.DataType.float16 if half else svs.DataType.float32, dims=base.shape[1])
        index = svs.Vamana(str(path / "config"), svs.GraphLoader(str(path / "graph")), vectors, svs.DistanceType.L2, num_threads=1)

        def window(s):
            index.search_window_size = int(s)
            return lambda q: index.search(q, k)[0]
        return window
    import faiss
    faiss.omp_set_num_threads(1)
    index = faiss.read_index(str(path))
    if one_table:
        faiss.downcast_index(index.base_index if method == "faiss" else index.index).implem = 11
    if method == "faiss":
        def probes(s):
            nprobe, f = s.split(":")
            faiss.ParameterSpace().set_index_parameter(index, "nprobe", int(nprobe))
            index.k_factor = float(f)
            return lambda q: index.search(q, k)[1]
        return probes
    refined = faiss.IndexRefineFlat(index, faiss.swig_ptr(np.ascontiguousarray(base)))  # copies the vectors

    def rerank(s):
        nprobe, f = s.split(":")
        inner = faiss.SearchParametersPreTransform(index_params=faiss.IVFPQSearchParameters(nprobe=int(nprobe)))
        parameters = faiss.IndexRefineSearchParameters(k_factor=float(f), base_index_params=inner)
        return lambda q: refined.search(q, k, params=parameters)[1]
    rerank.keep = index
    return rerank


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "search"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("method", choices=(*RABITQ_BITS, "symphonyqg", "faiss", "turboquant2", "turboquant4", "vamana", "vamana16"))
    parser.add_argument("index", type=Path)
    parser.add_argument("settings", nargs="*")
    parser.add_argument("--lists", type=int, default=4096, help="lists of an IVF index, for build")
    parser.add_argument("--rotation", choices=("hadamard", "dense"), default="hadamard", help="rotation of TurboQuant, for build")
    parser.add_argument("--one-table", action="store_true", help="one lookup table per query in Faiss, for search")
    parser.add_argument("--k", type=int, default=50, help="neighbors, for search")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    base, queries = data(a.dataset, np.fromfile if a.action == "build" else lambda path, kind: np.memmap(path, kind, "r"))  # the indexes hold the vectors
    if a.action == "build":
        threads = len(os.sched_getaffinity(0))
        print(json.dumps(dict(method=a.method, build_s=build(base, a.method, a.index, threads, a.lists, a.rotation), threads=threads)))
        return
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    prepare = searcher(base, a.method, a.index, a.k, a.one_table)
    with a.out.open("w") as out:
        for setting in a.settings:
            search, times = prepare(setting), np.empty((3, len(queries)))
            for step in range(-1, 3):  # -1 warms up
                for q in range(len(queries)):
                    x = queries[q:q + 1]
                    start = time.perf_counter()
                    ids = search(x)
                    ms = 1e3 * (time.perf_counter() - start)
                    if step >= 0:
                        times[step, q] = ms
                        print(json.dumps({"setting": setting, "pass": step, "query": q, "ms": ms, "ids": np.asarray(ids).ravel()[:a.k].tolist()}), file=out)
            print(f"{a.method} {setting}: {np.median(times, axis=0).mean():.3f} ms per query", flush=True)


if __name__ == "__main__":
    main()
