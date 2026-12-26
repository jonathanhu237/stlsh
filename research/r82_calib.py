"""Round 82: the calibration of the pair (384 signs of 4,096 directions) with the program of round 81 (untimed, aquila, run_r82_aquila.sh).

    laion1m    the first 100 text queries of LAION-1M, the program as it ships: both pairs occur and many points pass
    gist384    GIST1M with 384 signs of 4,096 directions for every query, with the landmark depth

  calib <set> <first seed> <last seed>     as in r55.py
  summary                                  the table of r55.py, then the event rate by the number of signs, and out/r82/calib.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r55  # noqa: E402
import r79_calib as c  # noqa: E402

R82 = c.ROOT / "out/r82"
r55.OUT, r55.TMP, r55.TABLES = R82, c.ROOT / "out/diag/r82/calib", c.ROOT / "out/diag/r81/tables"
r55.MS.update(dict.fromkeys(c.SETS, 4096))

if __name__ == "__main__":
    if sys.argv[1:2] == ["calib"]:
        ds = sys.argv[2]
        r55.SIGNS = c.SETS[ds][2]
        r55.EXTRA = () if r55.SIGNS else ("--order-ts", "192:2048,384:4096")
        r55.calib(ds, int(sys.argv[3]), int(sys.argv[4]))
    else:
        c.summary()
