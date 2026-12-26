"""Round 80 (timed, Centaurus): the rivals of one source of the main tables again (README, round 80; run_r80.sh).

In round 79 the anchors of PQR on LAION were up to 3.6% faster than in round 70, which timed the rivals. The rule written before
round 79 asks for the rivals again when an anchor moves by more than 3%. The code, the indexes, the grids and the queries are
those of round 70. Our rows stay those of round 79, and our anchors run here too, so the two jobs can be compared.

    python3 -I r80.py setup|rule|pqr <src>              project image
    python3 -I r80.py hnsw <src> 32|64
    python3 -I r80.py anchor <src> start|end            the final guaranteed mode, PQR and HNSW
    python3 -I r80.py lib <src> <case>                  calibration image
    python3 -I r80.py summary <src>                     calibration image, out/r80/summary-<src>.md, our rows of round 79
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r70  # noqa: E402
import r79  # noqa: E402  (the final program, and the names of the fast mode)

R80 = ROOT / "out/r80"
r70.TAG, r70.R70 = "r80", R80


def summary(src):
    """The summary of round 79 with the rivals timed here, and how far our own anchors moved between the two jobs."""
    r79.link(R80 / "raw", "../r79/raw")  # our two modes
    r70.TAG, r79.R79, r79.RIVALS[src] = "r79", R80, "r80"
    r79.summary(src)
    both = [[r79.mean_ms(r79.ANCHORS / f"{src}-{tag}-{x}-stlsh.jsonl") for x in ("start", "end")] for tag in ("r79", "r80")]
    old, new = ({p: (a[p] + b[p]) / 2 for p in a} for a, b in both)
    line = "The guaranteed mode at bank 400, round 79 -> this round: " + ", ".join(f"{p} {old[p]:.3f} -> {new[p]:.3f} ({new[p] / old[p] - 1:+.1%})" for p in sorted(old))
    path = R80 / f"summary-{src}.md"
    path.write_text(path.read_text() + "\n" + line + "\n")
    print(line)


if __name__ == "__main__":
    R80.mkdir(parents=True, exist_ok=True)
    action, src, *args = sys.argv[1:]
    summary(src) if action == "summary" else r70.main(action, src, *args)
