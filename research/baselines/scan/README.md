# Exact scan in round 27

Source is `STLSH research/scan_time.cc` at `c6f518ca695c993c981022e3416c7acfdf2962d3`.

From the research directory on Centaurus, build with `bash run_r27.sh build core`. Once it succeeds run `bash baselines/scan/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

The source revision is the repository base. The new uncommitted file is `research/scan_time.cc`. No external patches.

Each query scans every point using four AVX2 FMA accumulators, a scalar tail and a size 50 heap ordered by squared distance and ID. The control has no index and no quality parameter. Small differences from the frozen IDs can occur when distances tie or float sums round differently.
