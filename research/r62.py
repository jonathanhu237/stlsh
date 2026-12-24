"""Round 62: the frozen STLSH beside the LSH rivals on GIST1M, one exclusive job (run_r62.sh; README, round 62).

    python3 -I r62.py stlsh <label> <seed> [levels in ppm]

Runs the round 59 set gist1m-r59 (1,000 queries). The LSH rivals use the first 100 of these queries, so the comparison
takes the same 100 queries from the STLSH rows. Writes out/r62/stlsh/."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r32
import r34
import r54
import r59


def main(action, label, seed, levels=None):
    assert action == "stlsh"
    out = ROOT / "out/r62/stlsh"
    for d in (out, r34.OUT / "raw", r34.OUT / "logs", r34.TMP, r54.WORK):
        d.mkdir(parents=True, exist_ok=True)
    r32.JOB = os.environ.get("SLURM_JOB_ID", "local")
    r32.THREADS = r54.THREADS
    levels = tuple(map(int, levels.split(","))) if levels else r54.LEVELS
    pca, m = r54.rule(r59.SET)["rank"], r54.where(r59.SET)[4]
    r54.stlsh_once(r59.SET, int(seed), int(seed), r54.plans(pca, m, levels), f"gist1m-r62-{label}-stlsh", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
