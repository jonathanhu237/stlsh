"""Round 77, the small sets again with their rivals in one job, huge pages for every method (run_r77.sh submit-small; README, round 77).

The rivals are those of round 54 (r54_small.py) and our rows are those of r77.py. Records go to out/r77/small and work files to
out/diag/r77/small, so the records of round 54 and of job 1839 stay as they are.

    python3 -I r77_small.py ours <set> <seeds>          the guaranteed mode, six levels
    python3 -I r77_small.py <action> <set> [<label>]    an action of r54_small.py (round 27 container)
    python3 -I r77_small.py table                       out/r77/summary-small.md (calibration image)
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
R77 = ROOT / "out/r77"


def ours(ds, seeds):
    import r77
    r77.R77 = R77 / "small"
    r73, r54, _ = r77.begin()
    r77.runs(r54, ds, seeds, r73.guaranteed(r54.rule(ds)["rank"], 512), f"{ds}-stlsh-f")


def table():
    import summarize_r54 as T
    T.R54 = R77
    T.small(T.SMALL)
    path = R77 / "summary-small.md"
    moved = io.StringIO()
    with contextlib.redirect_stdout(moved):
        T.drift()
    text = path.read_text()
    old = "# Round 54: the four small sets\n"
    assert text.startswith(old)
    path.write_text("# Round 77: the four small sets, one job, huge pages for every method\n" + text[len(old):] +
                    "\n## Drift within the job (the STLSH anchor is the program of round 54)\n\n" + moved.getvalue())


def main(action, *args):
    if action in ("ours", "table"):
        return dict(ours=ours, table=table)[action](*args)
    import r31
    import r54_small as S
    S.OUT, S.TMP, S.ANCHORS = R77 / "small", ROOT / "out/diag/r77/small", R77 / "anchors"
    r31.OUT, r31.TMP = S.OUT, S.TMP
    S.main(action, *args)


if __name__ == "__main__":
    main(*sys.argv[1:])
