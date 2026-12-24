"""Export the named commits of the rivals from clones in ~/code to out/r27/src, without altering any checkout.

STAGE_TO=<rsync target> sends the archives to another folder or host."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
sources = json.loads((here / "sources.json").read_text())
paths = {
    "detlsh": ["include", "src", "globals.h", "config.h"],
    "dblsh": ["dbLSH/src"],
    "pmlsh": ["pmlsh/src", "pmlsh/Makefile"],
    "lshapg": ["cppCode/LSH-APG/src", "cppCode/LSH-APG/Makefile"],
    "srs": ["*.cpp", "*.h", "Makefile"],
    "disk-r2lsh": ["src", "Makefile"],
    "disk-vhp": ["src", "Makefile"],
}
with tempfile.TemporaryDirectory() as tmp:
    for m in sys.argv[1:] or paths:
        url, rev = sources[m]
        repo = Path.home() / "code" / url.split("/")[-1].lower()
        dst = Path(tmp) / (m + ".tar.gz")
        subprocess.run(["git", "-C", repo, "archive", "--format=tar.gz", "-o",
                        dst, rev, *paths[m]], check=True)
    target = os.environ.get("STAGE_TO")
    if not target:
        target = here.parents[1] / "out/r27/src"
        target.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-az", tmp + "/", f"{target}/"], check=True)
