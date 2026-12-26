"""Round 85 (untimed count): how many more points pass because the points of a group share one threshold (README, round 85).

    slurm_py.sh r85.py [sets]          out/r85/summary.md

For each query: its own number of signs t and depth m (from the records of round 84: 192 of the first m <= 2,048 directions or 384 of
m <= 4,096), the radius r_k* (k = 50), and 64 groups formed from the lengths of all points. Each draw takes new directions, new jitter
and a new random sample of points. A point passes its own test if its jittered count, rounded down to a multiple of 1/16, does not
reach the threshold for its own length. It passes the shared test if the count does not reach the threshold that holds for every
length of its group. Exact binomial law, without the rounding of the lookup table. "192 for all" is the setting counted in round 74.
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")  # the draws run in parallel

import numpy as np  # noqa: E402
from scipy.special import bdtrc, ndtr  # noqa: E402

ROOT, SAMPLE, QUERIES, DRAWS, K, GROUPS = Path(__file__).resolve().parent, 20000, 250, 20, 50, 64
SETS = dict(gist1m="gist1m-q1000", t2i1m="t2i1m-anchor-q1000", laion1m="laion1m-test-q1000", coco="coco-ood-q1000", imagenet1m="imagenet1m-ood-q1000")
SETTINGS = [(alpha, old) for old in (False, True) for alpha in (0.01, 0.001)]
NODE, WEIGHT = np.polynomial.legendre.leggauss(160)
GRID = np.linspace(-1 + 1e-9, 1 - 1e-9, 4001)
now = {}  # the dataset at hand, shared with the workers by fork


def mismatch(s, rho):
    """P(sign mismatch | strength at least s) at the cosines rho, by Gauss-Legendre on [s, s + 9]."""
    h = s + 4.5 * (NODE + 1)
    w = 4.5 * WEIGHT * np.exp(-h * h / 2) / np.sqrt(2 * np.pi)
    slope = rho / np.sqrt(np.maximum(1 - rho * rho, 1e-12))
    return ndtr(-h[None, :] * slope[:, None]) @ w / ndtr(-s)


def prepare(name):
    folder = ROOT / "out/data" / SETS[name]
    d = json.loads((folder / "metadata.json").read_text())["num_dimensions"]
    base = np.memmap(folder / "base.bin", "<f4", "r").reshape(-1, d)
    n, mu = len(base), np.zeros(d)
    for i in range(0, n, 65536):
        mu += base[i:i + 65536].sum(0, dtype=np.float64)
    mu /= n
    length = np.concatenate([np.sqrt(((base[i:i + 65536] - mu) ** 2).sum(1)) for i in range(0, n, 65536)])
    edge = np.sort(length)[[j * n // GROUPS for j in range(1, GROUPS)]]
    group = np.searchsorted(edge, length, side="right")
    lo, hi = (np.array([f(length[group == g]) for g in range(GROUPS)]) for f in (np.min, np.max))
    chosen = {}
    for line in open(ROOT / f"out/r84/raw/{name}-401-full.jsonl"):
        r = json.loads(line)
        if "t" in r and r["q"] < QUERIES:  # only the diagnostic pass writes t
            chosen[int(r["plan"]) / 1e6, r["q"]] = (r["t"], r["depth"])
    now.update(d=d, base=base, mu=mu, length=length, group=group, lo=lo, hi=hi, chosen=chosen,
               q=np.fromfile(folder / "queries.bin", "<f4").reshape(-1, d)[:QUERIES] - mu,
               radius2=np.load(folder / "exact.npz")["d2"][:, K - 1])


def draw(seed):
    """For each setting: points that pass their own threshold, and points that pass the shared one, over all queries."""
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(now["base"]), SAMPLE, replace=False))
    a = rng.standard_normal((4096, now["d"]))
    sign = np.empty((SAMPLE, 4096), bool)
    x = now["base"][pick] - now["mu"]
    for j in range(0, 4096, 512):
        sign[:, j:j + 512] = x @ a[j:j + 512].T > 0
    u, b, g = rng.integers(0, 16, SAMPLE) / 16, now["length"][pick], now["group"][pick]
    total = np.zeros((len(SETTINGS), 2), int)
    for row, (alpha, old) in enumerate(SETTINGS):
        for i, y in enumerate(now["q"]):
            t, depth = (192, 2048) if old else now["chosen"][alpha, i]
            la, r2 = np.linalg.norm(y), now["radius2"][i]
            z = a[:depth] @ y / la
            order = np.argsort(-np.abs(z))
            s, sel = abs(z[order[t]]) if depth > t else 0.0, order[:t]
            count = (sign[:, sel] != (z[sel] > 0)).sum(1)

            def cosine(v):
                return np.clip((v * v + la * la - r2) / (2 * v * la), GRID[0], GRID[-1])
            # The smallest boundary cosine over the lengths of a group is the hardest one for the test.
            worst = cosine(np.clip(np.sqrt(max(la * la - r2, 0.0)), now["lo"], now["hi"]))
            table = mismatch(s, GRID)
            own, shared = (u * bdtrc(count, t, p) + (1 - u) * bdtrc(count - 1, t, p) > alpha
                           for p in (np.interp(cosine(b), GRID, table), np.interp(worst, GRID, table)[g]))
            assert not (own & ~shared).any()
            total[row] += own.sum(), shared.sum()
    return total


def main(*names):
    (ROOT / "out/r85").mkdir(parents=True, exist_ok=True)
    out = ["# Round 85: points that pass the shared thresholds of the groups, over the points that pass their own", "",
           f"{DRAWS} draws of the directions, each with {SAMPLE:,} random points, {QUERIES} queries, radius r_{K}*. In brackets: smallest and largest draw.", "",
           "| set | alpha | setting | queries with t = 384 | pass their own | pass the shared | ratio | spread of the lengths |", "|---|---|---|---|---|---|---|---|"]
    for name in names or SETS:
        prepare(name)
        with Pool(min(DRAWS, len(os.sched_getaffinity(0)))) as pool:
            got = np.array(pool.map(draw, range(8500, 8500 + DRAWS), chunksize=1))
        for row, (alpha, old) in enumerate(SETTINGS):
            own, shared = got[:, row].sum(0) / (DRAWS * QUERIES * SAMPLE)
            each = got[:, row, 1] / got[:, row, 0]
            big = 0 if old else np.mean([now["chosen"][alpha, i][0] == 384 for i in range(QUERIES)])
            out.append(f"| {name} | {alpha:g} | {'192 for all' if old else 'final'} | {100 * big:.0f}% | {100 * own:.3f}% | {100 * shared:.3f}% "
                       f"| {shared / own:.3f} ({each.min():.3f} to {each.max():.3f}) | {now['length'].std() / now['length'].mean():.3f} |")
            print(out[-1], flush=True)
    (ROOT / "out/r85/summary.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
