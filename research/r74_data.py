"""Round 74, part B data: nested random subsets of DEEP (deep-image-96-angular.hdf5 of ann-benchmarks, 9,990,000 base
rows and 10,000 test queries, 96 dimensions, unit length) for the experiment on the number of points.

    python3 -I r74_data.py queries <hdf5> <old folder> <out file>   host Python with h5py: the 10,000 test rows
    python3 -I r74_data.py subsets <old folder> <query file> <root>  base files, queries and metadata of the five sets
    python3 -I r74_data.py truth <set folder>                        the 300 closest rows with float64 distances
    python3 -I r74_data.py check <root>                              file sizes and sha256 against <root>/r74.sha256

<old folder> is next-lsh/deep10m: its base.bin holds all base rows and its 100 queries are the first 100 test rows.
The rows are put into the order of numpy default_rng(74).permutation, and the set of size n holds the first n of them,
so every set is a uniform random sample and contains the smaller ones. Queries: test rows 0 to 999.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
N, D, NQ = 9990000, 96, 1000
SETS = {"deep100k-r74": 100000, "deep300k-r74": 300000, "deep1m-r74": 1000000, "deep3m-r74": 3000000,
        "deep10m-r74": N}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def unit(a):
    a = np.asarray(a, np.float64)
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)


def queries(src, old, dst):
    import h5py
    with h5py.File(src, "r") as f:
        t = f["test"][:]
    assert t.shape == (10000, D), t.shape
    q = unit(t)
    first = np.fromfile(Path(old) / "queries.bin", "<f4").reshape(100, D)
    print("first 100 equal to the old queries:", np.array_equal(q[:100], first),
          "largest difference", float(np.abs(q[:100] - first).max()))
    q[:100] = first
    q.tofile(dst)
    print("wrote", dst, sha(dst))


def subsets(old, qfile, root):
    root = Path(root)
    x = np.fromfile(Path(old) / "base.bin", "<f4").reshape(N, D)
    q = np.fromfile(qfile, "<f4").reshape(10000, D)[:NQ]
    perm = np.random.default_rng(74).permutation(N)
    y = x[perm]
    del x
    lines = [f"{hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest()}  permutation"]
    for ds, n in SETS.items():
        dst = root / ds
        dst.mkdir(parents=True, exist_ok=True)
        y[:n].tofile(dst / "base.bin")
        q.tofile(dst / "queries.bin")
        meta = dict(source=f"deep-image-96-angular.hdf5 train rows in the order of default_rng(74), first {n}; test rows "
                           f"0..{NQ - 1}", num_points_in_base=n, num_dimensions=D, num_queries=NQ, k=100,
                    metric="euclidean")
        (dst / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        lines += [f"{sha(dst / f)}  {ds}/{f}" for f in ("base.bin", "queries.bin")]
        print(lines[-2], flush=True)
    new = "\n".join(lines) + "\n"
    old_sums = root / "r74.sha256"
    if old_sums.exists():  # made on the other machine and copied here: the files must be the same
        want = old_sums.read_text().splitlines()
        assert [w for w in want if w.split("  ")[1].endswith(("permutation", "base.bin", "queries.bin"))] == lines
        print("same files as", old_sums)
    else:
        old_sums.write_text(new)


def truth(folder):
    sys.path.insert(0, str(ROOT))
    from r35_data import exact
    dst = Path(folder)
    n = SETS[dst.name]
    x = np.memmap(dst / "base.bin", "<f4", mode="r", shape=(n, D))
    q = np.fromfile(dst / "queries.bin", "<f4").reshape(NQ, D)
    ids, d2, worst = exact(x, q)
    gt = np.zeros((NQ, 100, 2), "<u4")
    gt[:, :, 0] = np.sqrt(d2[:, :100]).astype("<f4").view("<u4")
    gt[:, :, 1] = ids[:, :100]
    gt.tofile(dst / "ground_truth.bin")
    np.savez(dst / "exact.npz", ids=ids.astype("<i4"), d2=d2)
    ties = {k: int(sum((d2[i] == d2[i, k - 1]).sum() > 1 for i in range(NQ))) for k in (1, 10, 50, 100)}
    info = dict(set=dst.name, n=n, queries_with_cutoff_ties=ties, worst_relative_margin=worst,
                r1_median=float(np.median(np.sqrt(d2[:, 0]))), r50_median=float(np.median(np.sqrt(d2[:, 49]))),
                hashes={f: sha(dst / f) for f in ("ground_truth.bin", "exact.npz", "metadata.json")})
    (dst / "truth.json").write_text(json.dumps(info, indent=2) + "\n")
    print({k: v for k, v in info.items() if k != "hashes"}, flush=True)


def check(root, *sets):
    """The files of the named sets, or of all of them, against their recorded hashes."""
    root, sets = Path(root), sets or tuple(SETS)
    for line in (root / "r74.sha256").read_text().splitlines():
        h, name = line.split("  ")
        if name.split("/")[0] in sets:
            assert sha(root / name) == h, name
    for ds in sets:
        info = json.loads((root / ds / "truth.json").read_text())
        for f, h in info["hashes"].items():
            assert sha(root / ds / f) == h, (ds, f)
    print("all files match", root, *sets)


if __name__ == "__main__":
    {"queries": queries, "subsets": subsets, "truth": truth, "check": check}[sys.argv[1]](*sys.argv[2:])
