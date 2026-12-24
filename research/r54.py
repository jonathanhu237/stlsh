"""Round 54 (timed, Centaurus): the frozen design against its rivals, one exclusive job per group (run_r54.sh).

    python3 -I r54.py rule <set>                the round 31 rank rule on the base of <set>, timed
    python3 -I r54.py stlsh <set> <seeds>       STLSH, one run per bank
    python3 -I r54.py pqr <set>                 PQR (the AVX2 port of rounds 31 to 46) over its grid, saved index
    python3 -I r54.py hnsw <set> <M>            HNSW over its ef grid (r34.hnsw), saved index
    python3 -I r54.py anchor <set> <label>      the drift anchors of a million-row set (r54_small.py: small sets)

The frozen design is tag q (round 46) with the PCA rank of the round 31 rule (adopted 2026-12-20). The rule fits the
top 4 PCA directions of the centred base (the basis mode of the binary, timed here and saved to
out/r54/<source>-rankrule.json) and picks rank 16 if they hold at least half of the variance, else rank 0. Rank 0
runs with the landmark depth (plan kind "depth", round 51), rank 16 without it (kind "count"), since the depth needs
rank 0. Binary src54/stlsh_r54 (round 54: the landmark sums vectorized, answers checked identical on aquila, job
2756), --q8 1, --order-exact 1, --shift 0, the count tables of round 36 and the depth tables of r51_depth.py
(out/diag/r53/tables). M follows the M rule, n t / (32 d) rounded to a power of two in [512, 2048]: 2048 on every
million-row set, 512 on the four small sets. Plans at 50,000, 20,000, 10,000, 5,000, 3,000 and 1,000 ppm in a
shuffled order per bank; alpha = 1 - target picks 10,000, 5,000 and 1,000. Three timed passes, --check 10 on the first
bank and 2 on the others. Small sets (mnist, enron, trevi, p53) read /data/<set>, the 100 queries of rounds 27 to 53.

Outputs: million-row sets write out/r34/raw/<set>-stlsh-f-<seed>.jsonl and out/r34/raw/<set>-pqr54.jsonl next to the
other methods of rounds 34, 35 and 43 (the round 54 sets have new names). Small sets write out/r54/small/raw/.
Anchors write out/r54/anchors/<set>-<label>-<method>.jsonl.
"""
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r32
import r34
import r35  # noqa: F401  (registers the T2I sets of round 35 in r34.SETS)
import r42
import r43
import r44
from r34 import KEEP, OUT, TMP, check, csv, folder, four, lines, load, parse, save, sha, timed

EXE = ROOT / "src54/stlsh_r54"
TABLES = ROOT / "out/diag/r53/tables"
R54 = ROOT / "out/r54"
WORK = ROOT / "out/diag/r54"
LEVELS = (50000, 20000, 10000, 5000, 3000, 1000)
ANCHOR_LEVELS = (10000, 1000)
ANCHOR_SEED = 400
SMALL = ("mnist", "enron", "trevi", "p53")
THREADS = len(os.sched_getaffinity(0))
# Round 54 query sets (r54_data.py), over the base of the round 35 or 43 set of the same source.
NEW = {"t2i1m-test-q10000": 10000, "t2i1m-val-q1000": 1000, "t2i1m-anchor-q1000": 1000, "laion1m-test-q1000": 1000}


def register(ds):
    """Make r34.SETS know <ds>: the round 43 and 35 sets through their modules, the round 54 sets here."""
    src = ds.split("-")[0]
    if src in r43.SOURCES:
        r43.setup(src)
    if ds in NEW:
        r34.SETS[ds] = dict(r34.SETS[f"{src}-ood-q1000"], nq=NEW[ds])
    check(ds in r34.SETS, ds)
    meta = load(folder(ds) / "metadata.json")
    check(meta["num_queries"] == r34.SETS[ds]["nq"] and meta["num_points_in_base"] == r34.SETS[ds]["n"], meta)


def plans(rank, m, levels=LEVELS):
    kind, tag = ("count", "E") if rank else ("depth", "L")  # the landmark depth needs rank 0
    return [f"{tag}{m}-{p} {kind} {m} 192 {p} 64 0 0 0 2 8 3\n" for p in levels]


def where(ds):
    """data folder, rank file, page size, rank 0 basis prefix, M and the record folder of a set"""
    if ds in SMALL:
        data, rank_file, page, basis = r42.where(ds)
        return data, rank_file, page, basis, 512, R54 / "small"
    rank_file, page, basis = r44.where(r34.SETS[ds]["src"])
    return folder(ds), rank_file, page, basis, 2048, OUT


def rule(ds):
    """The round 31 rank rule, run as the first build step. The cost of the rule is the rank 4 fit, plus the rank 16
    fit when the rule picks the head (the basis mode also fits rank 8 and, at rank 0, rank 16; those are not counted).
    The rule depends only on the base, so the sets of one source share the record of the first set that ran it."""
    src = ds if ds in SMALL else r34.SETS[ds]["src"]
    dst = R54 / f"{src}-rankrule.json"
    if dst.exists():
        return load(dst)
    data, rank_file, page, _, _, _ = where(ds)
    prefix = WORK / f"{src}-pca"
    text, cost = r32.run(f"{src}-rankrule", [EXE, data, "--rank", rank_file, "--page", page, "--center", 1,
                                            "--order-plan", "basis", "--order-basis", prefix,
                                            "--build-threads", THREADS, "--order-version", 33], THREADS)
    fits = {r["rank"]: r for r in map(json.loads, text.splitlines())}
    rank = 16 if fits[4]["energy"] >= 0.5 else 0
    out = dict(src=src, set=ds, rank=rank, top4=fits[4]["energy"], fits=fits, cost=cost, basis=str(prefix),
               rule_s=fits[4]["seconds"] + (fits[16]["seconds"] if rank else 0))
    save(dst, out)
    return out


def stlsh_once(ds, seed, first, rows, name, raw, options=(), checks=None):
    """One STLSH run of the frozen design on <ds> with bank <seed> and the plan rows <rows>. Round 73 passes more options."""
    data, rank_file, page, basis, m, _ = where(ds)
    picked = rule(ds)
    pca = picked["rank"]
    if pca:
        basis = Path(picked["basis"])
    meta_in = load(data / "metadata.json")
    n, nq = meta_in["num_points_in_base"], meta_in["num_queries"]
    dst = raw / f"{name}.jsonl"
    if dst.exists():
        return
    plan = WORK / f"plan-{name}"
    plan.write_text("".join(rows))
    part = WORK / f"{name}.part"
    text, cost = r32.run(name, [EXE, data, "--rank", rank_file, "--page", page, "--center", 1,
                                "--order-plan", plan, "--order-basis", basis, "--order-tables", TABLES,
                                "--savebank", WORK / "bank", "--build-threads", THREADS, "--M", m,
                                "--pca", pca, "--seed", seed, "--k", r34.K, "--check", (10 if seed == first else 2) if checks is None else checks,
                                "--order-passes", 3, "--order-version", 33, "--order-exact", 1, "--q8", 1,
                                "--shift", 0, *options, "--out", part], THREADS)
    err = r32.OUT / "logs" / f"{name}.txt"
    check(not err.exists() or "order test failed" not in err.read_text(), name)
    meta, *body = lines(part)
    check(meta["n"] == n and meta["rank"] == pca and meta["q8"] == 1 and meta["shift"] == 0 and
          len(body) == len(rows) * 3 * nq, (name, len(body)))
    save(raw / f"{name}.json", dict(meta=meta, cost=cost, plans=rows, rankrule=picked,
                                    bank_sha256=sha(WORK / "bank")))
    part.replace(dst)


def stlsh(ds, seeds):
    _, _, _, _, m, rec = where(ds)
    raw = rec / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    seeds = list(map(int, seeds.split(",")))
    pca = rule(ds)["rank"]
    for seed in seeds:
        rows = plans(pca, m)
        random.Random(seed).shuffle(rows)
        stlsh_once(ds, seed, seeds[0], rows, f"{ds}-stlsh-f-{seed}", raw)


def pqr_grid(ds, betas, probes, m1=None, name=None, dst_dir=None):
    """r35.pqr with the beta values as an argument: the round 54 grid adds 0.005, the beta of the 0.995 target."""
    s = r34.SETS[ds]
    idx = KEEP / f"{s['src']}-100-pqr-7"
    check((idx / "info.json").is_file(), idx)
    name = name or f"{ds}-pqr"
    dst = (dst_dir or OUT / "raw") / f"{name}.jsonl"
    if dst.exists():
        return
    info = load(idx / "info.json")
    dim = info["D"]
    if m1 is None:
        m1 = [m for m in info["prefixes"] if m < dim] + [0]  # the stage-1 prefixes of the index, then all D bits
    grid = [(a or dim, b, c) for a in m1 for b in betas for c in probes]
    stats = TMP / "pqr.jsonl"
    stats.write_text("")
    text, cost = r32.run(name, [ROOT / "pqr_time_r31", "--data", folder(ds), "--idx", idx, "--passes", 3,
                                "--answers", 1, "--beta", csv(betas), "--m1", csv(m1), "--nprobe", csv(probes),
                                "--page", s["page"], "--scan", 0, "--out", stats, "--warm", 1, "--oracle", 0], 1)
    native = lines(stats)
    check([(r["m1"], r["beta"], r["nprobe"]) for r in native] == grid, name)
    part = dst.with_suffix(".part")
    with part.open("w") as f:
        for line in text.splitlines():
            mark, i, *v = line.split()
            if mark != "R31":
                continue
            m, b, p = grid[int(i)]
            print(json.dumps(dict(plan=f"m{m}-b{b}-p{p}", rep=int(v[0]), q=int(v[1]), ms=float(v[2]),
                                  checked=int(v[3]), ids=list(map(int, v[4:])))), file=f)
    save(dst.with_suffix(".json"), dict(cost=cost, native=native))
    part.replace(dst)


def pqr(ds):
    """The PQR grid of round 54, saved as <set>-pqr54 (rounds 35 and 43 saved <set>-pqr without beta 0.005)."""
    pqr_grid(ds, [.01, .005, .003, .001], [0, 1], name=f"{ds}-pqr54")


def hnsw_efs(ds, m, efs, name, dst_dir):
    """HNSW with a fixed ef list, one warm and three timed passes (for the anchors)."""
    s = r34.SETS[ds]
    index = KEEP / f"{s['src']}-100-hnsw-{m}.index"
    check(index.is_file(), index)
    dst = dst_dir / f"{name}.jsonl"
    if dst.exists():
        return
    text, cost = r32.run(name, [ROOT / "hnsw_time_r31", "search", "--data", folder(ds), "--index", index,
                                "--ef", csv(four(efs)), "--passes", 1, "--answers", 1, "--k", r34.K,
                                "--out", "/dev/null"], 1)
    blocks = timed(parse(text, four(efs)))
    check(len(blocks) == 3 * len(efs) and all(len(b) == s["nq"] for b in blocks), name)
    part = dst.with_suffix(".part")
    with part.open("w") as f:
        for j, b in enumerate(blocks):
            for r in b:
                print(json.dumps(dict(plan=f"M{m}-ef{efs[j // 3]}", rep=j % 3, q=r["q"], ms=r["ms"], ids=r["ids"])),
                      file=f)
    save(dst.with_suffix(".json"), dict(cost=cost, index=str(index)))
    part.replace(dst)


def anchor(ds, label):
    """Fixed settings timed at the start and at the end of a job, a fast and a slow one per method: STLSH bank 400 at
    10,000 and 1,000 ppm, PQR with all D bits at beta 0.01 and 0.001 (one probe), HNSW M = 32 at ef 128 and 1024.
    The drift of each setting's mean time decides reruns (README, round 54)."""
    out = R54 / "anchors"
    out.mkdir(parents=True, exist_ok=True)
    pca = rule(ds)["rank"]
    _, _, _, _, m, _ = where(ds)
    stlsh_once(ds, ANCHOR_SEED, ANCHOR_SEED, plans(pca, m, ANCHOR_LEVELS), f"{ds}-{label}-stlsh", out)
    pqr_grid(ds, [.01, .001], [1], m1=[0], name=f"{ds}-{label}-pqr", dst_dir=out)
    hnsw_efs(ds, 32, [128, 1024], f"{ds}-{label}-hnsw", out)


def main(action, *args):
    for part in ("raw", "logs"):
        (OUT / part).mkdir(parents=True, exist_ok=True)
    for d in (TMP, R54, WORK):
        d.mkdir(parents=True, exist_ok=True)
    r32.JOB = os.environ.get("SLURM_JOB_ID", "local")
    r32.THREADS = THREADS
    if args[0] not in SMALL:
        register(args[0])
    {"rule": rule, "stlsh": stlsh, "pqr": pqr, "hnsw": lambda ds, m: r34.hnsw(ds, int(m)),
     "anchor": anchor}[action](*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
