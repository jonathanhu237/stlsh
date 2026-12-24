# PQR-Search in round 27

Source is `STLSH research/pqr_time.cc` at `c6f518ca695c993c981022e3416c7acfdf2962d3`.

From the research directory on Centaurus, build with `bash run_r27.sh build core`. Once it succeeds run `bash baselines/pqr/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

Use the requested local AVX2 implementation of [Algorithm 2](https://arxiv.org/abs/2611.07579). The [upstream fast scan](https://github.com/suanlab/pqr-search) requires AVX-512BW. This comparison covers the local implementation. It omits the two bit stage and several optimizations listed in the file header.

`pqr_disk.py build` uses seed 7 and allows eight threads. The SciPy inverse beta import now happens only inside the Python query function. The builder runs without that symbol and the timed C++ search uses its own implementation. `pqr_time.cc --answers 1` now reports original IDs using the order array and writes the timed pass. Count the NumPy files and include load, reordering and stage preparation in build time. Search uses one thread. Beta runs from 0.1 to 0.0001 in factors of ten including the matched 0.01. The first stage uses 128, 256 or all D bits. Try 0, 1 and 2 fully visited partitions to cover the earlier sweep and the paper settings.
