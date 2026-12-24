"""Round 74 D: the depth tables of r51_depth.py for other numbers of directions t.

    python3 r74_depth.py <out folder> <t,t,...> [ppm ...]      default ppm 50000 20000 10000 5000 3000 1000

Same computation, with the depths from t to 2048. Writes depth<t>-<ppm>.txt. t = 192 must match the tables of round 51.
"""
import sys

import numpy as np

import r51_depth as r

if __name__ == "__main__":
    for t in (int(x) for x in sys.argv[2].split(",")):
        r.T = t
        step = [np.arange(t, 512, 4), np.arange(max(t, 512), 1024, 8), np.arange(max(t, 1024), r.M + 1, 16)]
        r.DEPTHS = np.unique(np.concatenate([[t]] + step))
        r.main(sys.argv[1], [int(x) for x in sys.argv[3:]] or [50000, 20000, 10000, 5000, 3000, 1000])
