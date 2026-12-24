"""Round 73 (timed, Centaurus): the main tables of round 70 again, with both modes as round 74 left them.
Sources, queries, rivals, grids, repetitions and the rule for picking settings are those of r70.py, whose code this uses.
One exclusive job per source (run_r73.sh). Raw results under the set names <src>-r73, tables in out/r73.

    python3 -I r73.py <action> <src> [...]      the actions of r70.py
    python3 -I r73.py summary <src> ours        only our rows were timed again, the rivals come from round 70 (README, round 73)
    python3 -I r73.py scan8 <src>               the exact scan of the int8 copy, without a test
    python3 -I r73.py rank <src> <seeds>        the K rows with the smallest estimated distance, without a test
    python3 -I r73.py recall t2i1m <seeds>      the guaranteed mode on all 10,000 T2I test queries, alpha 0.01 and 0.001
    python3 -I r73.py recall-table              its recall, calibration image
    python3 -I r73.py <action> <src>@id [...]   the 100 image queries of a source (set <src>-r73i): setup, stlsh, fast, hnsw, lib, summary
                                                (<src>@idt: the same as a trial, set <src>-r73it)

The guaranteed mode (src74/stlsh_r74) has no setting but alpha. The fast mode (fast/fast7.cc) has the same number of signs on every
source and a level that the target fixes (README, round 74, part J). Only its patience is swept, over one grid for every
source, as the rivals sweep ef or nprobe. Its run builds the index from nothing, so its log holds the build time.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r54  # noqa: E402
import r70  # noqa: E402

SIGNS = 192  # directions that a query counts on, 0: chosen per query (stlsh.cc --order-ts)
DEPTH = True  # the depth rule, for the sets without a PCA head
REGISTER, PLAIN = r70.register, r54.where
r54.EXE = ROOT / "src74/stlsh_r74"
r54.TABLES = ROOT / "out/diag/r74/tables"


def guaranteed(rank, m, levels=r54.LEVELS):
    kind = "depth" if DEPTH and not rank else "count"
    return [f"{'E' if rank else 'L'}{m}-{p} {kind} {m} {SIGNS} {p} 0 0 0 0 3 8 3\n" for p in levels]


r54.plans = guaranteed

# fast mode: signs, level of the test -> standard deviations of the second look, near units, standard deviations at the end. The
# patience is the share of the units without progress after which a query stops.
FAST_SIGNS, LEVEL, NEAR, FINISH = 128, {.003: 2.75, .001: 3.09}, 4, 4
PATIENCE = (.01, .02, .03, .04, .05, .065, .08, .1, .13, .16, .2, .25, .32, .4, .5, .63, .8, 1)
r70.FAST_LEVEL = lambda target: "-a0.003" if target <= .995 else "-a0.001"
RANKS = (100, 300, 1000, 3000, 10000, 30000, 100000)


def register(src):
    ds = REGISTER(src)
    old = r54.where  # data folder, rank file, page size, basis, M, record folder
    r54.where = lambda name: (lambda data, _, *rest: (data, "sign", *rest))(*old(name))
    return ds


r70.register = register


def plans(src):
    w = PATIENCE[3::6] if r70.TRIAL else PATIENCE
    return [f"w{x:g}-a{a:g} {FAST_SIGNS} {a:g} {NEAR} {x:g} {z:g} {FINISH} 1\n" for x in w for a, z in LEVEL.items()]


r70.TAG, r70.R70, r70.FAST, r70.fast_plans = "r73", ROOT / "out/r73", "fast7", plans
r70.EXTRA = {"int8 scan": (ROOT / "out/r34/raw", "{ds}-scan8.jsonl"), "ranked by estimate": (ROOT / "out/r34/raw", "{ds}-rank-*.jsonl")}


def scan8(src):
    import r34
    ds = r70.name_of(src)
    r54.stlsh_once(ds, 401, 401, ["scan8 scan8 2048 192 10000 64 0 0 0\n"], f"{ds}-scan8", r34.OUT / "raw", ("--terms", 0))


def rank(src, seeds):
    import r34
    ds = r70.name_of(src)
    for seed in map(int, seeds.split(",")):
        r54.stlsh_once(ds, seed, seed, [f"rank{k} rank 2048 192 10000 {k} 0 0 0 3 8 3\n" for k in RANKS], f"{ds}-rank-{seed}", r34.OUT / "raw", checks=0)


def recall(src, seeds):
    import r34
    ds = "t2i1m-test-q10000"
    r54.where = PLAIN
    r54.register(ds)
    data, _, *rest = r54.where(ds)
    r54.where = lambda name: (data, "sign", *rest)
    for seed in map(int, seeds.split(",")):
        r54.stlsh_once(ds, seed, seed, guaranteed(0, 2048, (10000, 1000)), f"{ds}-r73-{seed}", r34.OUT / "raw", checks=2)


def recall_table(ds="t2i1m-test-q10000"):
    import numpy as np
    import summarize_r34 as S
    score, nq = S.scorer(ds)
    files = sorted((ROOT / "out/r34/raw").glob(f"{ds}-r73-*.jsonl"))
    got = [S.table([r for r in S.rows(f) if "plan" in r], score, nq) for f in files]
    for plan in sorted(got[0]):
        each = [g[plan][2].mean() for g in got]
        print(f"{ds} {plan}: recall {np.mean(each):.5f}, by bank {', '.join(f'{x:.5f}' for x in each)}, {nq} queries")


r70.STEPS.update(scan8=scan8, rank=rank, recall=recall)
IMAGE = ("rabitq-symqg-raw", "rabitq-ivf-raw")  # the libraries that also answer the image queries


def image(action, src, *args):
    """Image queries: the held-out images of rounds 35 and 43, over the same base and the same saved indexes."""
    src, tail = src.split("@")
    base = f"{src}-id-q100"
    r54.NEW[base], r70.BASE[src], r70.TAG, r70.TRIAL = 100, base, "r73" + tail[0] + tail[2:], tail == "idt"
    if action != "setup":
        return r70.main(action, src, *args)
    from r34 import TMP, check, folder, load
    ds = r70.name_of(src)
    for dst, target in [(folder(ds), base)] + [(TMP / f"{ds}-{c}.index", f"{base}-{c}.index") for c in IMAGE]:
        check((dst.parent / target).exists(), (dst, target))
        if not dst.is_symlink():
            dst.symlink_to(target)
    check(load(folder(ds) / "metadata.json")["num_queries"] == 100 and (folder(ds) / "exact.npz").is_file(), ds)
    print("setup ok", ds, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "summary" and sys.argv[3:] == ["ours"]:
        r70.RIVALS[sys.argv[2]] = "r70"
        del sys.argv[3:]
    if sys.argv[1:] == ["recall-table"]:
        recall_table()
    elif "@id" in sys.argv[2]:
        image(*sys.argv[1:])
    else:
        r70.main(*sys.argv[1:])
