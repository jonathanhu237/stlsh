"""Round 76 (timed, Centaurus): build time and index size of every method of the main tables, in one exclusive job, with 22
threads and huge pages for all (run_r76.sh). The build times of the rivals in rounds 34 to 61 were taken without huge pages
and in many jobs (README). Build code and settings are those that made the indexes of the main tables. Every index is built
under a new set name <src>-r76, weighed and deleted, so nothing of the earlier rounds is touched.

    python3 -I r76.py setup|ours|fast|hnsw <src>    project image
    python3 -I r76.py pqr|tq|ads <src>              calibration image
    python3 -I r76.py lib <src> <case>              calibration image
    python3 -I r76.py table                         out/r76/summary.md
"""
import json
import math
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
R76 = ROOT / "out/r76"
SOURCES = ("gist1m", "t2i1m", "laion1m", "coco", "imagenet1m")


def begin(src):
    """Project image: the set <src>-r76 with the final programs of round 73. Also gives r32 its job name and threads."""
    import os
    import r32
    import r54
    import r70
    import r73
    r70.TAG, r70.R70 = "r76", R76
    r54.R54 = R76  # the rank rule runs again, because its time is part of the build
    (R76 / "raw").mkdir(parents=True, exist_ok=True)
    r32.JOB, r32.THREADS = os.environ.get("SLURM_JOB_ID", "local"), r54.THREADS
    return r73, r70, r54, r73.register(src)


def setup(src):
    import r34
    _, r70, _, ds = begin(src)
    dst = r34.folder(ds)
    if not dst.is_symlink():
        dst.symlink_to(r70.BASE[src])
    r34.check((dst / "base.bin").is_file(), dst)


def ours(src):
    r73, _, r54, ds = begin(src)
    rank = r54.rule(ds)["rank"]
    r54.stlsh_once(ds, 401, 401, r73.guaranteed(rank, r54.where(ds)[4], (10000,)), f"{ds}-stlsh", R76 / "raw", checks=0)


def fast(src):
    r73, r70, _, ds = begin(src)
    r70.fast(src, "401", f"{ds}-fast7", r73.plans(src)[:1])


def hnsw(src):
    import r32
    import r34
    *_, ds = begin(src)
    path = r34.KEEP / f"{ds}-hnsw-32.index"
    build = r32.graph_build(f"{ds}-hnsw-32", path, [ROOT / "hnsw_time_r31", "build", "--data", r34.folder(ds), "--index", path,
                                                    "--seed", 7, "--M", 32, "--efc", 500])
    r34.check(build is not None, "HNSW hit the 3 hour limit")
    path.unlink()


def pqr(src):
    import r32
    import r34
    *_, ds = begin(src)
    work = r34.TMP / f"{ds}-pqr-7"
    r34.check(not work.exists(), work)
    _, cost = r32.run(f"{ds}-pqr", [sys.executable, "-I", ROOT / "pqr_disk.py", "build", r34.folder(ds), work, "--seed", 7], r32.THREADS)
    cost["sizes"] = {p.name: p.stat().st_size for p in work.iterdir()}
    r34.save(r34.OUT / f"{ds}-pqr-build.json", cost)
    shutil.rmtree(work)


def lib(src, case):
    import r34_lib
    r34_lib.build(f"{src}-r76", case)
    r34_lib.path(f"{src}-r76", case).unlink()


def tq(src):
    import r70_tq
    r70_tq.build(f"{src}-r76")
    for bits in (2, 4):
        r70_tq.index_path(f"{src}-r76", bits).unlink()


def ads(src):
    import r34_ads
    ds = f"{src}-r76"
    home = r34_ads.ADS / ds
    if home.exists() or home.is_symlink():
        raise SystemExit(f"{home} exists")
    r34_ads.prep(ds)
    r34_ads.build_ivf(ds)
    r34_ads.build_hnsw(ds)
    shutil.rmtree(home)


def table():
    """Seconds (index GB, peak anonymous memory of the build in GiB). Our index sizes are computed: they live in memory only."""
    out34 = ROOT / "out/r34"

    def load(path):
        return json.loads(path.read_text()) if path.exists() else None

    def cell(src, method):
        ds = f"{src}-r76"
        if method == "ours":
            rec, rule = load(R76 / f"raw/{ds}-stlsh.json"), load(R76 / f"{src}-rankrule.json")
            if not rec:
                return None
            m = rec["meta"]
            size = m["n"] * (rec_m(rec) / 8 + 64 * math.ceil((m["d"] + 16) / 64) + 6) + 4 * m["d"] * rec_m(rec)
            return m["build_s"] + rule["rule_s"], size, f"{m['build_s']:.2f} + rule {rule['rule_s']:.2f}"
        if method == "fast":
            log = out34 / f"logs/{ds}-fast7.txt"
            got = re.search(r" build ([0-9.]+) s, index ([0-9.]+) GB", log.read_text()) if log.exists() else None
            return got and (float(got[1]), float(got[2]) * 1e9, "")
        if method == "hnsw":
            c = load(out34 / f"{ds}-hnsw-32-build.json")
            return c and (c["seconds"], c["bytes"], "")
        if method == "pqr":
            c = load(out34 / f"{ds}-pqr-build.json")
            return c and (c["wall_s"], sum(c["sizes"].values()), "with writing the files")
        if method == "hnswpp":
            c = load(out34 / f"{ds}-ads-hnsw-build.json")
            return c and (c["build_s"] + c["rotation_s"], c["index_bytes"], "")
        if method == "ivfpp":
            c = load(out34 / f"{ds}-ads-ivf-build.json")
            return c and (c["build_s"] + c["prep_s"], c["index_bytes"], "")
        c = load(out34 / f"{ds}-{method}-build.json")
        return c and (c["build_s"], c["index_bytes"], "")

    def rec_m(rec):
        return int(rec["plans"][0].split()[2])

    names = {"ours": "STLSH", "fast": "STLSH fast", "pqr": "PQR", "hnsw": "HNSW (32)", "hnswpp": "HNSW++", "rabitq-symqg-raw": "SymphonyQG",
             "rabitq-ivf-raw": "RaBitQ", "faiss-ivfpqfs": "IVF-PQ", "tq-2": "TurboQuant (2 bits)", "ivfpp": "IVF++"}
    lines = ["# Round 76: build time in seconds, 22 threads, huge pages, one job (index size in GB, without the vectors where the file has none)", "",
             "| method | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
    for method, name in names.items():
        cells = [cell(src, method) for src in SOURCES]
        lines.append(f"| {name} | " + " | ".join("" if not c else f"{c[0]:.1f} ({c[1] / 1e9:.2f}){' ' + c[2] if c[2] else ''}" for c in cells) + " |")
    text = "\n".join(lines) + "\n"
    (R76 / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    dict(setup=setup, ours=ours, fast=fast, hnsw=hnsw, pqr=pqr, lib=lib, tq=tq, ads=ads, table=table)[sys.argv[1]](*sys.argv[2:])
