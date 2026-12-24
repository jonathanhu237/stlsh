#!/usr/bin/env python3
"""Convert a dataset directory (base.bin, queries.bin, ground_truth.bin, metadata.json) into the input
formats of the in-memory LSH baselines. Usage:

    python3 convert.py <dataset_dir> <out_dir> <format> [--k 50]

Formats (each writes into <out_dir>):
  zhao    DB-LSH and LSH-APG: <name>.data_new = uint32 [4, 200 + n, d] + 200 query rows (the real
          queries repeated) + base rows; <name>.bench and <name>.bench_graph = uint32 [200, kk] +
          200 x kk int32 ids + 200 x kk float32 L2 distances (kk = ground-truth k, capped at 100).
  fvecs   PM-LSH: <name>.data_all and <name>.data_all_query (int32 d before each row; the reader
          skips these 4 bytes) and a text ground truth ANN/<name>_result_pmlsh.txt:
          "<nq> <k>" then per query "id<TAB>dist<TAB>..." for the first k neighbours.
  detlsh  DET-LSH: data.bin = base rows + 100 padding rows (the code drops the last 100), query.bin,
          gt.bin = nq x k int64 ids.
  srs     SRS (patched reader): data.bin = base rows as raw float32 (read with
          `-y b`; the original text reader would need a ~5 GB data.txt for trevi), query.txt
          ("nq d" then "qid v1..vd", read with fscanf %f, exact for %.9g), gt.txt ("nq k" then
          "qid dist1..distk", plain L2), gt_ids.txt ("nq k" then "qid id1..idk", 0-based base ids,
          used by the patched driver for Recall@k).
Ground-truth distances in ground_truth.bin are plain L2 (not squared); ids are 0-based base ids.
"""

import json
import sys
from pathlib import Path

import numpy as np


def load(ds):
    meta = json.loads((ds / "metadata.json").read_text())
    n, d, nq, kgt = meta["num_points_in_base"], meta["num_dimensions"], meta["num_queries"], meta["k"]
    base = np.fromfile(ds / "base.bin", dtype="<f4").reshape(n, d)
    queries = np.fromfile(ds / "queries.bin", dtype="<f4").reshape(nq, d)
    gt = np.fromfile(ds / "ground_truth.bin", dtype=[("dist", "<f4"), ("id", "<u4")]).reshape(nq, kgt)
    return base, queries, gt


def fvecs(path, x):
    out = np.empty((x.shape[0], x.shape[1] + 1), dtype="<f4")
    out[:, 0] = np.frombuffer(np.int32(x.shape[1]).tobytes(), dtype="<f4")[0]
    out[:, 1:] = x
    out.tofile(path)


def main():
    ds, out, fmt = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    k = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 50
    out.mkdir(parents=True, exist_ok=True)
    base, queries, gt = load(ds)
    n, d = base.shape
    nq = queries.shape[0]
    name = ds.name
    if fmt == "zhao":
        q200 = queries[np.arange(200) % nq]
        g200 = gt[np.arange(200) % nq]
        kk = min(gt.shape[1], 100)
        with open(out / f"{name}.data_new", "wb") as f:
            np.array([4, 200 + n, d], dtype="<u4").tofile(f)
            q200.astype("<f4").tofile(f)
            base.astype("<f4").tofile(f)
        for suffix in ("bench", "bench_graph"):
            with open(out / f"{name}.{suffix}", "wb") as f:
                np.array([200, kk], dtype="<u4").tofile(f)
                g200["id"][:, :kk].astype("<i4").tofile(f)
                g200["dist"][:, :kk].astype("<f4").tofile(f)
    elif fmt == "fvecs":
        # PM-LSH (DataMetric::loadData) skips 4 bytes before each row and reads d floats, and opens
        # <dir>/<name>.data_all, <dir>/<name>.data_all_query and <dir>/ANN/<name>_result_pmlsh.txt
        # (Real_Result::load reads "<nq> <k>" then k "id dist" pairs per query, whitespace separated).
        fvecs(out / f"{name}.data_all", base)
        fvecs(out / f"{name}.data_all_query", queries)
        (out / "ANN").mkdir(exist_ok=True)
        with open(out / "ANN" / f"{name}_result_pmlsh.txt", "w") as f:
            f.write(f"{nq} {k}\n")
            for i in range(nq):
                f.write("\t".join(f"{gt['id'][i, j]}\t{gt['dist'][i, j]:.6f}" for j in range(k)) + "\n")
    elif fmt == "detlsh":
        with open(out / "data.bin", "wb") as f:
            base.astype("<f4").tofile(f)
            base[:100].astype("<f4").tofile(f)
        queries.astype("<f4").tofile(out / "query.bin")
        gt["id"][:, :k].astype("<i8").tofile(out / "gt.bin")
    elif fmt == "srs":
        base.astype("<f4").tofile(out / "data.bin")
        with open(out / "query.txt", "w") as f:
            f.write(f"{nq} {d}\n")
            for i in range(nq):
                f.write(f"{i + 1} " + " ".join(f"{v:.9g}" for v in queries[i]) + "\n")
        with open(out / "gt.txt", "w") as f:
            f.write(f"{nq} {k}\n")
            for i in range(nq):
                f.write(f"{i + 1} " + " ".join(f"{v:.6f}" for v in gt["dist"][i, :k]) + "\n")
        with open(out / "gt_ids.txt", "w") as f:
            f.write(f"{nq} {k}\n")
            for i in range(nq):
                f.write(f"{i + 1} " + " ".join(str(int(v)) for v in gt["id"][i, :k]) + "\n")
    else:
        sys.exit(f"unknown format {fmt}")
    print(f"{name}: n={n} d={d} nq={nq} -> {fmt} in {out}")


if __name__ == "__main__":
    main()
