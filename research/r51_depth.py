"""Round 51: the selection depth table m_loc(theta) of consult/r50/depth (equations 6 and 7).

    python3 r51_depth.py <out folder> [ppm ...]      default ppm 10000 5000 3000 1000

For the count test with t = 192 at level alpha, the depth m (the top t of the first m directions of the bank) that
maximizes the expected slope of the exact randomized power at the boundary cosine theta,

    J_s(theta) = -t p_s'(theta) [(1 - gamma) b_{t-1,p}(c) + gamma b_{t-1,p}(c - 1)],   p = p_s(theta),
    m_loc(theta) = argmax_m E[J_{S_m}(theta)],   2 Phi-bar(S_m) ~ Beta(t + 1, m - t),   S_t = 0,

on the grid cosines (g - 300) / 500, g = 0..800, ties to the larger depth, 2048 for theta <= 0 and t at theta = 1.
The table only plans: any depth fixed before the bank is drawn keeps the guarantee, so it needs no certified
arithmetic. Writes depth192-<ppm>.txt (801 integers) and prints a few entries next to the table of consult/r50/depth (1.3).
p_s(v) = 1/2 - T(s, k) / Phi-bar(s), k = v / sqrt(1 - v^2), T Owen's T function, checked against quadrature.
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, special, stats

T, M = 192, int(os.environ.get("MAX_DEPTH", 2048))
DEPTHS = np.unique(np.concatenate([np.arange(T, 512, 4), np.arange(512, 1024, 8), np.arange(1024, M + 1, 16)]))
NODES = 64


def ps(s, v):
    k = v / np.sqrt(1 - v * v)
    return np.where(s > 0, 0.5 - special.owens_t(s, k) / stats.norm.sf(s), np.arccos(v) / np.pi)


def dps(s, v):
    w = np.sqrt(1 - v * v)
    return np.where(s > 0, -np.exp(-s * s / (2 * w * w)) / (2 * np.pi * stats.norm.sf(s) * w), -1 / (np.pi * w))


def slope(s, v, alpha):
    p = np.clip(ps(s, v), 1e-300, 1 - 1e-16)
    c = stats.binom.isf(alpha, T, p).astype(int)  # smallest c with P(B > c) <= alpha
    sf = stats.binom.sf(c, T, p)
    gam = (alpha - sf) / stats.binom.pmf(c, T, p)
    lo, hi = stats.binom.pmf(c, T - 1, p), stats.binom.pmf(c - 1, T - 1, p)
    return -T * dps(s, v) * ((1 - gam) * lo + gam * hi)


def table(alpha):
    g = np.arange(801)
    v = (g - 300) / 500.
    inner = (v > 0) & (v < 1)
    vi = v[inner]
    u = (np.arange(NODES) + .5) / NODES
    best = np.full(vi.shape, -1.)
    arg = np.full(vi.shape, M)
    for m in DEPTHS:  # increasing, so >= keeps the larger depth on ties
        s = np.zeros(1) if m == T else stats.norm.isf(stats.beta.ppf(u, T + 1, m - T) / 2)
        j = slope(s[None, :], vi[:, None], alpha).mean(1)
        better = j >= best
        best[better], arg[better] = j[better], m
    out = np.full(801, M)
    out[inner] = arg
    out[g == 800] = T
    return out


def main(folder, ppms):  # MAX_DEPTH=4096: a bank of 4,096 directions (round 75)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for s, v in ((1.67436, .8), (1.67436, .9), (.5, .95), (1.2, .3)):
        q = integrate.quad(lambda h: stats.norm.pdf(h) * stats.norm.cdf(-v * h / np.sqrt(1 - v * v)), s, np.inf,
                           epsabs=1e-16, epsrel=1e-12)[0] / stats.norm.sf(s)
        assert abs(ps(np.array(s), v) - q) <= 1e-9 * q + 1e-15, (s, v, ps(np.array(s), v), q)
    for ppm in ppms:
        tab = table(ppm / 1e6)
        (folder / f"depth{T}-{ppm}.txt").write_text("\n".join(map(str, tab)) + "\n")
        pick = {th: int(tab[300 + round(500 * th)]) for th in (.15, .6, .7, .75, .8, .85, .9, .95, .99)}
        print(ppm, pick)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]] or [10000, 5000, 3000, 1000])
