# HNSW in round 27

Source is [nmslib/hnswlib](https://github.com/nmslib/hnswlib/tree/3f3429661187e4c24a490a0f148fc6bc89042b3d) at `3f3429661187e4c24a490a0f148fc6bc89042b3d`.

From the research directory on Centaurus, build with `bash run_r27.sh build core`. Once it succeeds run `bash baselines/hnsw/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

The headers are the vendored hnswlib 0.8.0. There are no changes to the library. The optional `--answers 1` switch in `research/hnsw_time.cc` writes the first pass IDs and times and suppresses the early exit when a setting is exact. Round 27 uses one pass.

Use seed 100. The original round 20 settings are M 32 with efConstruction 200 and M 64 with efConstruction 500. Also run M 64 with efConstruction 200 for a comparison at the same construction budget. The default runs all three. Set `R27_HNSW_EFC=500` when submitting to run just the larger budget.

Build with eight threads and count the saved graph including vectors. The search grid starts at k and follows the earlier roughly geometric ef grid through 1024, then extends through 12800 for the high recall tail. Graph construction order can vary across builds.
