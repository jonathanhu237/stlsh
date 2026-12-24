"""Round 74, part A: does the storage order of the rows matter for the guaranteed mode?

The frozen code reads a row order from --rank. All earlier runs used the locality order of rp_order.cc (recursive
median splits), whose time was not part of the reported build time. This script runs the frozen binary with three
orders of the same set: rp (that file), id (the order of base.bin) and rand (a random permutation, seed 74).

    python3 -I r74_order.py make <n> <folder>                      write rank-id-<n>.bin and rank-rand-<n>.bin
    python3 -I r74_order.py sign <data> <folder> [bits]            write rank-sign-<n>.bin (numpy)
    python3 -I r74_order.py tree <data> <folder> [dims] [leaf]     write rank-kd<dims>-<n>.bin (numpy)
    python3 -I r74_order.py run <name> <data> <page> <basis> <tables> <seeds> <rp rank file> <folder> [levels]
    python3 -I r74_order.py show <name> [...]                      mean ms per order and level, against rp

run times the orders one after the other for every seed, forwards and then backwards (rp id rand rand id rp), so that a
slow drift of the machine cancels. Output: out/r74/order/<name>-<seed>-<order>-<pass>.jsonl.
"""
import json
import os
import subprocess
import sys
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/r74/order"
EXE = Path(os.environ.get("STLSH_EXE", ROOT / "src54/stlsh_r54"))
ORDERS = ("rp", "id", "rand")


def make(n, folder):
    import random
    n, folder = int(n), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    row = array("I", range(n))
    (folder / f"rank-id-{n}.bin").write_bytes(row.tobytes())
    perm = list(range(n))
    random.Random(74).shuffle(perm)
    (folder / f"rank-rand-{n}.bin").write_bytes(array("I", perm).tobytes())
    print("made", n, folder, flush=True)


def sign(data, folder, bits="24", seed="74"):
    """The order of a sign key: the rows sorted by their first signs on random directions (numpy)."""
    import time
    import numpy as np
    data, bits = Path(data), int(bits)
    meta = json.loads((data / "metadata.json").read_text())
    n, d = meta["num_points_in_base"], meta["num_dimensions"]
    base = np.memmap(data / "base.bin", np.float32, "r", shape=(n, d))
    t = time.time()
    g = np.random.default_rng(int(seed)).standard_normal((d, bits), np.float32)
    mean = sum(base[i:i + 65536].sum(0, dtype=np.float64) for i in range(0, n, 65536)) / n
    key = np.zeros(n, np.uint64)
    for i in range(0, n, 65536):
        s = (base[i:i + 65536] - mean.astype(np.float32)) @ g >= 0
        key[i:i + 65536] = s @ (np.uint64(1) << np.arange(bits, dtype=np.uint64))
    row = np.empty(n, np.uint32)
    row[np.argsort(key, kind="stable")] = np.arange(n, dtype=np.uint32)
    row.tofile(Path(folder) / f"rank-sign-{n}.bin")
    print("sign order", n, f"{time.time() - t:.2f} s", len(np.unique(key)), "keys", flush=True)


def tree(data, folder, dims="16", leaf="256", block="1024"):
    """The leaf order of a kd-tree over the first <dims> principal coordinates: every cell is halved along the coordinate that
    varies most in it, at a multiple of <block> rows, and inside a block at a multiple of <leaf>, so that a block is one cell."""
    import time
    import numpy as np
    data, dims, leaf, block = Path(data), int(dims), int(leaf), int(block)
    meta = json.loads((data / "metadata.json").read_text())
    n, d = meta["num_points_in_base"], meta["num_dimensions"]
    base = np.memmap(data / "base.bin", np.float32, "r", shape=(n, d))
    t = time.time()
    mean = sum(base[i:i + 65536].sum(0, dtype=np.float64) for i in range(0, n, 65536)) / n
    cov = np.zeros((d, d))
    for i in range(0, n, 65536):
        x = base[i:i + 65536] - mean.astype(np.float32)
        cov += x.T @ x
    val, vec = np.linalg.eigh(cov)
    top = vec[:, ::-1][:, :dims].astype(np.float32)
    y = np.concatenate([(base[i:i + 65536] - mean.astype(np.float32)) @ top for i in range(0, n, 65536)])
    fit = time.time() - t
    perm, cells = np.arange(n), [(0, n)]
    while cells:
        a, b = cells.pop()
        unit = block if b - a > block else leaf
        parts = -(-(b - a) // unit)
        if parts <= 1:
            continue
        rows = perm[a:b]
        z = y[rows]
        cut = (parts // 2) * unit
        perm[a:b] = rows[np.argpartition(z[:, z.var(0).argmax()], cut)]
        cells += [(a, a + cut), (a + cut, b)]
    row = np.empty(n, np.uint32)
    row[perm] = np.arange(n, dtype=np.uint32)
    row.tofile(Path(folder) / f"rank-kd{dims}-{n}.bin")
    share = val[::-1][:dims].sum() / val.sum()
    print("kd order", n, f"{dims} coordinates hold {share:.1%} of the variance, PCA {fit:.1f} s, tree {time.time() - t - fit:.1f} s", flush=True)


def run(name, data, page, basis, tables, seeds, rp, folder, levels="10000,1000"):
    OUT.mkdir(parents=True, exist_ok=True)
    data, folder = Path(data), Path(folder)
    meta = json.loads((data / "metadata.json").read_text())
    n, nq = meta["num_points_in_base"], meta["num_queries"]
    files = dict(rp=Path(rp), id=folder / f"rank-id-{n}.bin", rand=folder / f"rank-rand-{n}.bin")
    levels = [int(x) for x in levels.split(",")]
    threads = len(os.sched_getaffinity(0))
    plan = folder / f"plan-order-{name}"
    plan.write_text("".join(f"L2048-{p} depth 2048 192 {p} 64 0 0 0 2 8 3\n" for p in levels))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    for seed in seeds.split(","):
        for i, order in enumerate(ORDERS + ORDERS[::-1]):
            dst = OUT / f"{name}-{seed}-{order}-{i // 3}.jsonl"
            if dst.exists():
                continue
            part = folder / f"order-{name}.part"
            cmd = [EXE, data, "--rank", files[order], "--page", page, "--center", 1, "--order-plan", plan,
                   "--order-basis", basis, "--order-tables", tables, "--build-threads", threads, "--M", 2048,
                   "--pca", 0, "--seed", seed, "--k", 50, "--check", 0, "--order-passes", 3, "--order-version", 33,
                   "--order-exact", 1, "--q8", 1, "--shift", 0, "--out", part]
            res = subprocess.run([str(c) for c in cmd], cwd=folder, env=env, capture_output=True, text=True)
            if res.returncode or "order test failed" in res.stderr:
                raise SystemExit((name, order, res.stderr[-2000:]))
            head, *body = [json.loads(x) for x in part.read_text().splitlines()]
            if len(body) != len(levels) * 3 * nq or head["n"] != n:
                raise SystemExit((name, order, len(body)))
            dst.write_bytes(part.read_bytes())  # the two folders may be on different disks
            part.unlink()
            print(name, seed, order, f"build {head['build_s']:.2f} s", flush=True)


def show(*names):
    for name in names:
        per, work = {}, {}
        for f in sorted(OUT.glob(f"{name}-*.jsonl")):
            seed, order, half = f.stem[len(name) + 1:].split("-")
            _, *body = [json.loads(x) for x in f.read_text().splitlines()]
            for r in body:
                per.setdefault((r["plan"], order), {}).setdefault((seed, half, r["q"]), []).append(r["ms"])
                if r["rep"]:
                    continue  # the counts are in the records of the first pass
                w = work.setdefault((r["plan"], order), [0, 0, 0])
                w[0] += r["cand"]
                w[1] += r["checked"]
                w[2] += 1
        print(f"\n### {name}\n\n| level | order | mean ms | against rp | by bank | candidates | exact distances |")
        print("|---|---|---|---|---|---|---|")
        plans = sorted({p for p, _ in per}, key=lambda p: -int(p.split("-")[1]))
        for plan in plans:
            base = {}
            for order in ORDERS:
                if (plan, order) not in per:
                    continue
                bank = {}
                for (seed, half, q), v in per[plan, order].items():
                    v = sorted(v)
                    bank.setdefault((seed, half), []).append(v[len(v) // 2])
                bank = {k: sum(v) / len(v) for k, v in bank.items()}
                mean = sum(bank.values()) / len(bank)
                if order == "rp":
                    base = dict(bank, all=mean)
                rel = [f"{bank[k] / base[k] - 1:+.1%}" for k in sorted(bank) if k in base]
                c, e, m = work[plan, order]
                print(f"| {plan} | {order} | {mean:.3f} | {mean / base['all'] - 1:+.1%} | {', '.join(rel)} | "
                      f"{c / m:.0f} | {e / m:.0f} |")


if __name__ == "__main__":
    {"make": make, "sign": sign, "tree": tree, "run": run, "show": show}[sys.argv[1]](*sys.argv[2:])
