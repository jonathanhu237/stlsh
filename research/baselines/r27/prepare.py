"""Convert inputs once per job. Record time and process RSS for the build."""
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

m, ds = sys.argv[1:]
data = Path(os.getenv("R27_DATA") or "/data") / ds
work = Path(os.getenv("R27_ROOT") or "/s/out/r27") / "work" / os.environ["R27_JOB"]
work.mkdir(parents=True)
cpus = list(map(int, os.environ["R27_CPUS"].split(",")))[:8]
if len(cpus) != 8:
    raise RuntimeError("Need eight physical cores")
os.sched_setaffinity(0, cpus)
os.environ.update(OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8", OMP_PROC_BIND="true",
                  OMP_PLACES=",".join("{%d}" % c for c in cpus))
start = time.monotonic()
if m == "lccs":
    import numpy as np

    if ds in ("enron", "p53", "gist1m"):
        d = json.loads((data/"metadata.json").read_text())["num_dimensions"]
        pairs = np.fromfile(data/"base.bin", dtype="<f4", count=2048*d).reshape(2048, d)
        width = np.median(np.linalg.norm(pairs[:1024] - pairs[1024:], axis=1))
        (work/"width").write_text(str(float(width)))
    cmd = None
elif m == "pqr":
    cmd = ["pqr_disk.py", "build", data, work / "idx"]
elif m in ("disk-r2lsh", "disk-vhp"):
    script = "convert.py" if m == "disk-r2lsh" else "convert_vhp.py"
    cmd = [f"baselines/{m}/{script}", data, work / ds]
else:
    fmt = {"pdetlsh": "detlsh", "dblsh": "zhao", "lshapg": "zhao", "pmlsh": "fvecs"}.get(m, m)
    cmd = ["baselines/convert.py", data, work / ds, fmt]
if cmd:
    subprocess.run([sys.executable, "-I", *cmd], check=True)
info = dict(seconds=time.monotonic() - start,
            peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024)
(work / "prep.json").write_text(json.dumps(info))
