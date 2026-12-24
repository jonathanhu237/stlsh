"""Round 76: builds TurboQuant on one source again, twice, because its time on LAION in the one job was 25% above the earlier run
(README, results of round 76). Calibration image, exclusive job. Records: out/r34/<source>-r76b-tq-2-build.json and -r76c-.

    python3 -I r76_again.py <source>
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r70_tq  # noqa: E402

src = sys.argv[1]
target = os.readlink(ROOT / f"out/data/{src}-r76")
for tag in "bc":
    ds = f"{src}-r76{tag}"
    dst = ROOT / f"out/data/{ds}"
    if not dst.is_symlink():
        dst.symlink_to(target)
    r70_tq.build(ds)
    for bits in (2, 4):
        r70_tq.index_path(ds, bits).unlink()
    dst.unlink()
    print("built", ds, flush=True)
