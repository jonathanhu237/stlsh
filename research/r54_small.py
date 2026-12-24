"""Round 54, small sets: the rivals of round 31 rerun in the same exclusive job as STLSH (run_r54.sh small).

Runs inside the round 27 container (baselines/r27/container.sh) with the code of r31.py, its records moved to
out/r54/small and its work files to out/diag/r54/small, so that round 31 stays untouched.

    python3 -I r54_small.py <action> <set> [<label>]
  pqr-build   PQR (pqr_disk.py) at seeds 7 and 73, timed builds (NumPy: run with slurm_py.sh --r27)
  prepare     the LSH-APG input format of round 31 (NumPy: run with slurm_py.sh --r27)
  pqr         the AVX2 port at both seeds over m1 {128, 256, D} x beta {0.1, 0.01, 0.005, 0.001, 0.0001} x probes
              {0, 1, 2}: round 31's grid plus beta 0.005, the beta of the 0.995 target
  rabitq      the full 1-bit RaBitQ scan and the estimate-only scan of round 31, both seeds
  graphs      HNSW at (M, efc) = (32, 200), (64, 200), (64, 500) and LSH-APG, both seeds (round 31's graphs)
  scan        the exact scan
  anchor      fixed settings timed at the start and at the end of the job, a fast and a slow one per method:
              STLSH bank 400 at 10,000 and 1,000 ppm, PQR seed 7 with all D bits at beta 0.01 and 0.001 (one probe),
              HNSW on an anchor index (M 32, efc 200, seed 7, built at the start) at ef 64 and 512
The eleven LSH methods of round 31 are not rerun: at every target they were at least ten times slower than STLSH
(the closest, Falconn++ on MNIST at 0.99, took 5.9 ms against 0.48 ms), so a 1% to 6% drift between jobs cannot change
a comparison with them. Their round 31 numbers (job 1533) are reported with that job named.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r31
from r31 import check, csv, four, lines, load, parse, save, timed

R31_OUT = r31.OUT
OUT = ROOT / "out/r54/small"
TMP = ROOT / "out/diag/r54/small"
ANCHORS = ROOT / "out/r54/anchors"
EXE = ROOT / "src54/stlsh_r54"
TABLES = ROOT / "out/diag/r53/tables"
r31.OUT, r31.TMP = OUT, TMP


def setup(ds):
    for d in (OUT / "logs", OUT / "plans", OUT / "raw", TMP, ANCHORS):
        d.mkdir(parents=True, exist_ok=True)
    if not (TMP / "bin").exists():
        (TMP / "bin").symlink_to(ROOT / "out/diag/r31/bin")  # Falconn++ and PUFFINN of round 31 (unused here)
    if not (OUT / f"{ds}.json").exists():
        shutil.copyfile(R31_OUT / f"{ds}.json", OUT / f"{ds}.json")  # n, d, page and data hashes of the set


def pqr(ds, seed, m, beta, probes, tag, dst=None):
    """r31.rotation at scan 0 with the grid as arguments. dst None: a round 31 record in OUT/raw, else a jsonl."""
    folder = TMP / f"{ds}-pqr-{seed}"
    d = load(folder / "info.json")["D"]
    grid = [(a or d, b, c) for a in m for b in beta for c in probes]
    stats = TMP / "pqr.jsonl"
    stats.write_text("")
    text, cost = r31.run(tag, [ROOT / "pqr_time_r31", "--data", r31.DATA / ds, "--idx", folder, "--passes", 3,
                               "--answers", 1, "--beta", csv(beta), "--m1", csv(m), "--nprobe", csv(probes),
                               "--page", r31.spec(ds)["page"], "--scan", 0, "--out", stats, "--warm", 1,
                               "--oracle", 0])
    native = lines(stats)
    check([(r["m1"], r["beta"], r["nprobe"]) for r in native] == grid, tag)
    rows = []
    for line in text.splitlines():
        mark, i, *v = line.split()
        if mark != "R31":
            continue
        rows.append(dict(plan=str(i), rep=int(v[0]), q=int(v[1]), ms=float(v[2]), checked=int(v[3]),
                         ids=list(map(int, v[4:]))))
    check(len(rows) == len(grid) * 100 * 3, tag)
    plans = {str(i): dict(m=a, beta=b, probe=c) for i, (a, b, c) in enumerate(grid)}
    if dst is None:
        r31.record(tag, dict(ds=ds, method="pqr", seed=seed, plans=plans, **cost), rows)
        return
    with dst.open("w") as f:
        for r in rows:
            a, b, c = grid[int(r["plan"])]
            print(json.dumps(dict(r, plan=f"m{a}-b{b}-p{c}")), file=f)
    save(dst.with_suffix(".json"), dict(cost=cost, native=native))


def anchor(ds, label):
    rule = load(ROOT / f"out/r54/{ds}-rankrule.json")  # written by r54.py rule, the first step of the job
    rank = rule["rank"]
    basis = Path(rule["basis"]) if rank else ROOT / f"out/diag/r31/{ds}.V"
    kind, tag = ("count", "E") if rank else ("depth", "L")
    rows = [f"{tag}512-{p} {kind} 512 192 {p} 64 0 0 0 2 8 3\n" for p in (10000, 1000)]
    name = f"{ds}-{label}-stlsh"
    dst = ANCHORS / f"{name}.jsonl"
    if not dst.exists():
        plan = TMP / f"plan-{name}"
        plan.write_text("".join(rows))
        part = TMP / f"{name}.part"
        _, cost = r31.run(name, [EXE, r31.DATA / ds, "--rank", r31.rankfile(ds), "--page", r31.spec(ds)["page"],
                                 "--center", 1, "--order-plan", plan, "--order-basis", basis,
                                 "--order-tables", TABLES, "--savebank", TMP / "bank", "--build-threads", 8,
                                 "--M", 512, "--pca", rank, "--seed", 400, "--k", 50, "--check", 2,
                                 "--order-passes", 3, "--order-version", 33, "--order-exact", 1, "--q8", 1,
                                 "--shift", 0, "--out", part], 8)
        meta, *body = lines(part)
        check(meta["rank"] == rank and len(body) == len(rows) * 3 * 100, name)
        save(dst.with_suffix(".json"), dict(meta=meta, cost=cost, plans=rows))
        part.replace(dst)
    dst = ANCHORS / f"{ds}-{label}-pqr.jsonl"
    if not dst.exists():
        pqr(ds, 7, [0], [.01, .001], [1], f"{ds}-{label}-pqr", dst)
    idx = TMP / f"anchor-hnsw-{ds}"
    exe = ROOT / "hnsw_time_r31"
    if not idx.exists():
        r31.run(f"{ds}-anchor-hnsw-build", [exe, "build", "--data", r31.DATA / ds, "--index", idx, "--M", 32,
                                            "--efc", 200, "--seed", 7], 8)
    dst = ANCHORS / f"{ds}-{label}-hnsw.jsonl"
    if not dst.exists():
        efs = [64, 512]
        text, cost = r31.run(f"{ds}-{label}-hnsw", [exe, "search", "--data", r31.DATA / ds, "--index", idx,
                                                    "--ef", csv(four(efs)), "--passes", 1, "--answers", 1,
                                                    "--out", "/dev/null"])
        blocks = timed(parse(text, four(efs)))
        check(len(blocks) == 6 and all(len(b) == 100 for b in blocks), dst)
        with dst.open("w") as f:
            for j, b in enumerate(blocks):
                for r in b:
                    print(json.dumps(dict(plan=f"M32-ef{efs[j // 3]}", rep=j % 3, **r)), file=f)
        save(dst.with_suffix(".json"), dict(cost=cost))
    if label == "end":
        idx.unlink()


def main(action, ds, *args):
    check(ds in r31.SETS, ds)
    setup(ds)
    if action == "pqr-build":
        for seed in r31.REBUILDS:
            r31.build_pqr(ds, seed)
    elif action == "pqr":
        for seed in r31.REBUILDS:
            if not r31.done(f"{ds}-pqr-{seed}"):
                pqr(ds, seed, [128, 256, 0], [.1, .01, .005, .001, .0001], [0, 1, 2], f"{ds}-pqr-{seed}")
    elif action == "rabitq":
        for seed in r31.REBUILDS:
            for scan, method in ((1, "rabitq"), (2, "estimate")):
                if not r31.done(f"{ds}-{method}-{seed}"):
                    r31.rotation(ds, seed, scan)
    elif action == "prepare":  # NumPy: the calibration image (slurm_py.sh --r27), as in run_r31.sh
        r31.prepare(ds, "zhao")
    elif action == "graphs":
        for seed in r31.REBUILDS:
            r31.graphs(ds, seed)
    elif action == "scan":
        r31.pure(ds, "scan", 0)
    elif action == "anchor":
        anchor(ds, *args)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(*sys.argv[1:])
