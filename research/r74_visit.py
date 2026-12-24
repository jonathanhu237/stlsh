"""Round 74, parts A and C: the guaranteed mode without sorting (plan field visit = 3, order33.h), and the storage order
of the rows.

    python3 -I r74_visit.py run <name> <data> <page> <basis> <tables> <seeds> <rank file> <folder> <pca> <M> <checks> \
        <passes> <arms, e.g. v2,v3-256,v3-128> [levels]
    python3 -I r74_visit.py show <name> [...]

Arm v2 is the frozen visit order (1,024 buckets by bound), v2-t0 the same where every query chooses its t, v3-<f> the visit in storage order with a first sweep over
about n / f rows, v3-0 one sweep. v3-<f>-p<j> fetches the int8 copy j rows ahead instead of 8, v3-<f>-w<w> visits the w rows with the
smallest bounds first instead of 64 (0: none, the first sweep starts without a radius), v3-<f>-t<t> counts on t directions instead of 192 (-t0:
every query chooses its t from TS, default 128,384, by the pilot sample),
-l<l> fetches l cache lines of an int8 row ahead instead of all (0: the visiting loop before 2026-12-23 16:30), -d<s> reads a block of
1,024 rows whole when more than s percent of its rows pass (33: a third), -b0 keeps the counts as
16-bit numbers, -s1 lets the test alone decide (64 groups by norm, one uniform per row), -s2 also opens with
the rows of fewest mismatches, -c1 reads the blocks where most rows pass first, -k<k> makes blocks of k rows, -j0 projects in double precision, -r<x> sets the cost of a scattered byte for -t0, -i0 keeps
the three terms of an int8 row in an array of their own, a last -n leaves out the depth rule, and
scan8 is the exact scan of the int8 copy without a test (first level only). A suffix says how the rows are
stored: none or @rp for the locality order of rp_order.cc (the <rank file>), @id for the order of base.bin, @rand for a random one (r74_order.py make writes both to <folder>),
@sign for a key of 24 signs (r74_order.py sign), and @key for the program's own order by the first 64 signs (--rank sign).
Every arm runs the same program and directions. The arms of every second bank run in reverse, so that a slow drift of the
machine cancels. Output: out/r74/visit/<name>-<seed>-<arm>.jsonl.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("VISIT_OUT", ROOT / "out/r74/visit"))
EXE = Path(os.environ.get("STLSH_EXE", ROOT / "stlsh_r74"))


KINDS = {"n": "count", "ord": "ord", "kl": "kl", "hoeff": "hoeff"}  # the t strongest of all M directions, the first t directions, two classical bounds


def options(way):
    """The settings of an arm. After v3-<first> the options may come in any order. -n, -ord, -kl and -hoeff name another test (KINDS),
    -o leaves out the int8 lower bound, -u the randomization, -m<M> and -h<rank> change the bank size and the PCA head."""
    if way in ("v2", "v2-t0", "scan8"):
        return 2, 256, 8, 64, 0 if way == "v2-t0" else 192, 0, 0, 0, 0, 0, 3, 0, None, None, 0, 1024
    found = re.fullmatch(r"v3-(\d+)((?:-[pwtldbsjrimhck]\d+|-n|-ord|-kl|-hoeff|-o|-u)*)", way)
    if not found:
        raise SystemExit(("arm", way))
    given = re.findall(r"-([pwtldbsjrimhck])(\d+)", found[2])
    if len(given) != len(dict(given)):
        raise SystemExit(("option twice", way))
    given = {k: int(v) for k, v in given}
    return (3, int(found[1]), *(given.get(k, v) for k, v in (("p", 8), ("w", 64), ("t", 192), ("l", 99), ("d", 0), ("b", 1), ("s", 0), ("j", 1), ("r", 3), ("i", 1), ("m", None), ("h", None), ("c", 0), ("k", 1024))))


def run(name, data, page, basis, tables, seeds, rank, folder, pca, m, checks, passes, arms, levels="10000,5000,1000"):
    OUT.mkdir(parents=True, exist_ok=True)
    data, folder = Path(data), Path(folder)
    meta = json.loads((data / "metadata.json").read_text())
    n, nq = meta["num_points_in_base"], meta["num_queries"]
    levels = [int(x) for x in levels.split(",")]
    threads = len(os.sched_getaffinity(0))
    for turn, seed in enumerate(seeds.split(",")):
        for arm in arms.split(",")[::-1 if turn % 2 else 1]:
            dst = OUT / f"{name}-{seed}-{arm}.jsonl"
            if dst.exists():
                continue
            way, _, stored = arm.partition("@")
            visit, first, ahead, warm, t, lines, dense, small, direct, fproj, rho, terms, M, head, blocks, block = options(way)
            M, head = M or int(m), int(pca) if head is None else head
            here = levels[:1] if way == "scan8" else levels
            test = next((KINDS[x] for x in way.split("-") if x in KINDS), "count" if head else "depth")
            table = tables if M <= 2048 or test != "depth" else f"{tables}-m{M}"  # a depth rule that may use all M directions
            rows = rank if stored in ("", "rp") else "sign" if stored == "key" else folder / f"rank-{stored}-{n}.bin"
            plan, part = folder / f"plan-visit-{name}-{seed}", folder / f"visit-{name}-{seed}.part"  # own names: jobs may overlap
            plan.write_text("".join(f"{p} scan8 {M} 192 {p} 64 0 0 0\n" if way == "scan8" else f"{p} {test} {M} {t} {p} {warm} 0 0 0 {visit} 8 3\n" for p in here))
            cmd = [EXE, data, "--rank", rows, "--page", page, "--center", 1, "--order-plan", plan, "--order-basis", basis,
                   "--order-tables", table, "--build-threads", threads, "--M", M, "--pca", head, "--seed", seed, "--k", 50,
                   "--check", checks, "--order-passes", passes, "--order-version", 33, "--order-exact", 1, "--q8", 1,
                   "--shift", 0, "--first", first, "--pf-sig", ahead, "--pf-lines", lines, "--dense", 1 / 3 if dense == 33 else dense / 100, "--bytes", small, "--direct", direct, "--fproj", fproj, "--terms", terms, "--blocks", blocks, "--block", block, "--out", part]
            if M > 2048:  # the cut may pass 2, the end of the tables
                cmd += ["--wide", 1]
            if M < 512:  # the program checks its default levels against the bank, although this search does not use them
                cmd += ["--levels", "32,48,64,96,128,192,256"]
            if "o" in way.split("-"):
                cmd += ["--look8", 0]
            if "u" in way.split("-"):
                cmd += ["--uniforms", 0]
            if t == 0:
                cmd += ["--order-ts", os.environ.get("TS", "128,384"), "--order-rho", rho]
            env = dict(os.environ, OMP_NUM_THREADS=str(threads))
            res = subprocess.run([str(c) for c in cmd], cwd=folder, env=env, capture_output=True, text=True)
            if res.returncode or "order test failed" in res.stderr:
                raise SystemExit((name, arm, res.returncode, res.stderr[-2000:]))
            body = part.read_text().splitlines()
            if len(body) != 1 + len(here) * int(passes) * nq:
                raise SystemExit((name, arm, len(body)))
            dst.write_bytes(part.read_bytes())
            part.unlink()
            print(name, seed, arm, "build", json.loads(body[0])["build_s"], flush=True)


def show(*names):
    for name in names:
        per = {}
        for f in sorted(OUT.glob(f"{name}-*.jsonl")):
            seed, arm = f.stem[len(name) + 1:].split("-", 1)
            for line in f.read_text().splitlines()[1:]:
                r = json.loads(line.replace(":inf", ":1e300"))  # no radius yet after the first rows
                per.setdefault((int(r["plan"]), arm), {}).setdefault((seed, r["q"]), []).append(r)
        print(f"\n### {name}\n\n| level | arm | mean ms | against v2 | by bank | rows with an int8 bound | exact distances | rows bounded | "
              "same answers | sort, visit (ms, diagnostic run) |\n|---|---|---|---|---|---|---|---|---|---|")
        for level in sorted({k[0] for k in per}, reverse=True):
            first = next((a for lv, a in per if lv == level and a.startswith("v2")), next(a for lv, a in per if lv == level))  # what the others are compared with
            base = per[level, first]
            time = {}
            for (lv, arm), g in per.items():
                if lv == level:
                    for (seed, q), v in g.items():
                        time.setdefault(arm, {}).setdefault(seed, []).append(sorted(x["ms"] for x in v)[len(v) // 2])
            ref = {s: sum(v) / len(v) for s, v in time[first].items()}
            for arm in sorted(time, key=lambda s: (not s.startswith("v2"), s)):
                g = per[level, arm]
                mean = {s: sum(v) / len(v) for s, v in time[arm].items()}
                rel = {s: mean[s] / ref[s] - 1 for s in mean if s in ref}
                same = sum(set(v[0]["ids"]) == set(base[k][0]["ids"]) for k, v in g.items() if k in base)
                avg = lambda key: sum(v[0][key] for v in g.values()) / len(g)  # noqa: E731
                ph = [sum(v[0]["phase"][x] for v in g.values()) / len(g) for x in (6, 7)]
                print(f"| {level} | {arm} | {sum(mean.values()) / len(mean):.3f} | {sum(rel.values()) / max(len(rel), 1):+.1%} | "
                      f"{', '.join(f'{rel[s]:+.1%}' for s in sorted(rel))} | {avg('q8'):.0f} | {avg('checked'):.0f} | {avg('heads'):.0f} | "
                      f"{same} of {len(g)} | {ph[0]:.2f}, {ph[1]:.2f} |")


if __name__ == "__main__":
    {"run": run, "show": show}[sys.argv[1]](*sys.argv[2:])
