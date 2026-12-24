"""Round 43 data: out-of-distribution text-to-image sets from VIBE (CC-BY 4.0, huggingface.co/datasets/
vector-index-bench/vibe, downloaded 2026-12-19 to ~/datasets/raw/vibe, checked against SHA256SUMS there).

For each source <src>, from the VIBE file in SOURCES:
  <src>-ood-q1000    base = the VIBE "train" rows minus 100 held-out rows, queries = the first 1,000 "test" rows (text)
  <src>-id-q100      the same base, queries = the 100 held-out image rows (in distribution)
  <src>-learn-q1000  the same base, queries = the first 1,000 "learn" rows (text queries VIBE gives for tuning)
The held-out rows are 100 rows drawn without replacement by numpy default_rng(43), and the base keeps the other rows
in their VIBE order. Every vector is renormalized as in r35_data (float64 norm, then float32). Exact truth as in
r35_data.exact: the 300 closest IDs with float64 squared distances, ties broken by ID.

  python3 r43_data.py extract <src>    host Python with h5py, under srun (the calibration image lacks h5py)
  python3 -I r43_data.py truth <set>   calibration image, all job CPUs
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "out/data"
OUT = ROOT / "out/r43"
RAW = Path.home() / "datasets/raw/vibe"
SOURCES = {"laion1m": "laion-clip-512-normalized.hdf5", "imagenet1m": "imagenet-align-640-normalized.hdf5",
           "coco": "coco-nomic-768-normalized.hdf5"}
HELD, NQ = 100, 1000


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def unit(a):
    a = np.asarray(a, np.float64)
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)


def meta(n, d, nq, source):
    return dict(source=source, num_points_in_base=n, num_dimensions=d, num_queries=nq, k=100, metric="euclidean")


def extract(src):
    import h5py
    f = h5py.File(RAW / SOURCES[src], "r")
    keys = {k: list(f[k].shape) for k in f.keys()}
    train = f["train"]
    N, d = train.shape
    held = np.sort(np.random.default_rng(43).choice(N, HELD, replace=False))
    keep = np.ones(N, bool)
    keep[held] = False
    ood, idq, learn = (DATA / f"{src}-{t}" for t in ("ood-q1000", "id-q100", "learn-q1000"))
    for p in (ood, idq, learn, OUT):
        p.mkdir(parents=True, exist_ok=True)
    x = train[:]
    norms = np.linalg.norm(x.astype(np.float64), axis=1)
    unit(x[keep]).tofile(ood / "base.bin")
    unit(x[held]).tofile(idq / "queries.bin")
    unit(f["test"][:NQ]).tofile(ood / "queries.bin")
    unit(f["learn"][:NQ]).tofile(learn / "queries.bin")
    for p in (idq, learn):
        if not (p / "base.bin").exists():
            (p / "base.bin").hardlink_to(ood / "base.bin")
    n = int(keep.sum())
    label = f"VIBE {SOURCES[src]}"
    (ood / "metadata.json").write_text(json.dumps(meta(n, d, NQ, f"{label}: train minus 100 held-out rows, "
                                                                 f"test rows 0..{NQ - 1}"), indent=2) + "\n")
    (idq / "metadata.json").write_text(json.dumps(meta(n, d, HELD, f"{label}: the 100 held-out train rows"),
                                                  indent=2) + "\n")
    (learn / "metadata.json").write_text(json.dumps(meta(n, d, NQ, f"{label}: learn rows 0..{NQ - 1}"),
                                                    indent=2) + "\n")
    # VIBE's own neighbours of the test queries, in the new IDs (held-out rows dropped), for the cross-check in truth
    newid = np.cumsum(keep) - 1
    vibe = f["neighbors"][:NQ].astype(np.int64)
    np.save(OUT / f"{src}-vibe-neighbors.npy", np.where(keep[vibe], newid[vibe], -1))
    info = dict(src=src, file=SOURCES[src], file_sha256=sha(RAW / SOURCES[src]), keys=keys, N=int(N), n=n, d=int(d),
                held=held.tolist(), norm_min=float(norms.min()), norm_max=float(norms.max()),
                base_sha256=sha(ood / "base.bin"))
    (OUT / f"{src}-extract.json").write_text(json.dumps(info, indent=2) + "\n")
    print(src, "extracted", {k: v for k, v in info.items() if k not in ("held",)}, flush=True)


def truth(ds):
    sys.path.insert(0, str(ROOT))
    from r35_data import exact
    dst = DATA / ds
    done = OUT / f"{ds}-prep.json"
    if done.exists() and (dst / "exact.npz").exists():
        return
    m = json.loads((dst / "metadata.json").read_text())
    n, d, nq = m["num_points_in_base"], m["num_dimensions"], m["num_queries"]
    if (dst / "base.bin").stat().st_size != n * d * 4:
        raise SystemExit("base size")
    x = np.memmap(dst / "base.bin", "<f4", mode="r", shape=(n, d))
    q = np.fromfile(dst / "queries.bin", "<f4").reshape(nq, d)
    exact_i, exact_d, worst = exact(x, q)
    gt = np.zeros((nq, 100, 2), "<u4")
    gt[:, :, 0] = np.sqrt(exact_d[:, :100]).astype("<f4").view("<u4")
    gt[:, :, 1] = exact_i[:, :100]
    gt.tofile(dst / "ground_truth.bin")
    np.savez(dst / "exact.npz", ids=exact_i.astype("<i4"), d2=exact_d)
    ties = {k: int(sum((exact_d[i] == exact_d[i, k - 1]).sum() > 1 for i in range(nq))) for k in (1, 10, 50, 100)}
    info = dict(queries_with_cutoff_ties=ties, worst_relative_margin=worst,
                r1_median=float(np.median(np.sqrt(exact_d[:, 0]))), r50_median=float(np.median(np.sqrt(exact_d[:, 49]))),
                hashes={f: sha(dst / f) for f in ("base.bin", "queries.bin", "ground_truth.bin", "exact.npz",
                                                  "metadata.json")})
    src = ds.rsplit("-", 2)[0]
    vibe = OUT / f"{src}-vibe-neighbors.npy"
    if ds.endswith("-ood-q1000") and vibe.exists():
        # VIBE's top 50 (held-out rows dropped) against our top 50, query by query
        v = np.load(vibe)[:, :50]
        agree = [len(set(v[i][v[i] >= 0]) & set(exact_i[i, :50])) / max(1, int((v[i] >= 0).sum())) for i in range(nq)]
        info["vibe_top50_agreement"] = dict(mean=float(np.mean(agree)), min=float(np.min(agree)),
                                            below_1=int(sum(a < 1 for a in agree)))
    done.write_text(json.dumps(info, indent=2) + "\n")
    print(ds, "truth", {k: v for k, v in info.items() if k != "hashes"}, flush=True)


if __name__ == "__main__":
    {"extract": extract, "truth": truth}[sys.argv[1]](*sys.argv[2:])
