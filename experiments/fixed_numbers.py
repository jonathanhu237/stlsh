#!/usr/bin/env python3
"""The last row of the ablation table: the fixed numbers of STLSH halved and doubled, one at a time.

    python3 fixed_numbers.py <data set> <work folder> [--seeds 401] [--passes 3]

These numbers are constants in the source, so every row of CHANGES gets a program of its own: a copy of the source in <work folder>/source with one
constant replaced. The answers go to <work folder>/<name>-<seed>.jsonl, and "stlsh" is the program without a change. The threshold tables are those
of stlsh.py, in <work folder>/../tables, so run "stlsh.py ... main" first. The table of the paper has the slowest of these runs over "stlsh". It uses
one seed, two passes on the large data sets and ten on the small ones.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from stlsh import run

ROOT = Path(__file__).resolve().parent.parent
WEIGHT = ("src/query_state.h", "constexpr double kRandomRead = 3;", "constexpr double kRandomRead = {};")
SAMPLE = ("src/index_data.h", "constexpr int kSample = 1024;", "constexpr int kSample = {};")
FIT = ("src/query_state.h", "std::clamp(x.sample / 16, std::min(8, x.sample), 64)", "std::min(x.sample, {})")
GROUPS = ("src/index.cc", "sorted[size_t(k) * n / kCount]", "sorted[size_t(kCount == kGroups ? k / {0} * {0} : k) * n / kCount]")
OPENING = ("src/query_state.h", "std::max(1. / 1024, 4. * options.k / x.n)", "std::max(1. / {}, {}. * options.k / x.n)")
CHANGES = {
    "stlsh": None,
    "weight-1.5": (WEIGHT, 1.5), "weight-6": (WEIGHT, 6),                      # of a byte of a scattered int8 row in the cost formula
    "sample-512": (SAMPLE, 512), "sample-2048": (SAMPLE, 2048),                # sample points. The estimate fits a sixteenth of them, at most 64, so 512 also halves the fit
    "fit-32": (FIT, 32), "fit-128": (FIT, 128),                                # smallest sample distances in the estimate of the k-th distance
    "groups-32": (GROUPS, 2),                                                  # two neighboring groups become one. The lookup has no room for more than 64
    "opening-half": (OPENING, 2048, 2), "opening-double": (OPENING, 512, 8),  # the opening aims at max(n / 2048, 2 k) and max(n / 512, 8 k) points
}


def program(work, name, change):
    source = work / "source" / name
    if source.exists():
        shutil.rmtree(source)
    source.mkdir(parents=True)
    for part in ("include", "src", "tools", "examples", "tests"):
        shutil.copytree(ROOT / part, source / part)
    shutil.copy(ROOT / "CMakeLists.txt", source)
    if change:
        (path, old, new), *values = change
        text = (source / path).read_text()
        if text.count(old) != 1:
            raise SystemExit(f"{path} does not hold {old!r} once")
        (source / path).write_text(text.replace(old, new.format(*values)))
    subprocess.run(["cmake", "-S", source, "-B", source / "build"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", source / "build", "-j", "--target", "stlsh_tool"], check=True, stdout=subprocess.DEVNULL)
    return source / "build/bin/stlsh"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--seeds", default="401")
    parser.add_argument("--passes", type=int, default=3)
    a = parser.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    for name, change in CHANGES.items():
        binary = program(a.work, name, change)
        for seed in a.seeds.split(","):
            run(binary, a.dataset, "--tables", a.work.parent / "tables", "--alpha", "0.01,0.001", "--seed", seed, "--passes", a.passes,
                "--out", a.work / f"{name}-{seed}.jsonl")


if __name__ == "__main__":
    main()
