# SRS in round 27

Source is [DBAIWangGroup/SRS](https://github.com/DBAIWangGroup/SRS/tree/0bdf8aa436d237c23d278160dce85c589298daec) at `0bdf8aa436d237c23d278160dce85c589298daec`.

From the research directory on Centaurus, build with `bash run_r27.sh build srs`. Once it succeeds run `bash baselines/srs/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

Apply [srs.patch](srs.patch) for the cover tree duplicate fix, binary input, chi square calculations and diagnostics. Then `r27.patch` prints the IDs already in the result vector alongside the measured wall time. Count index.bin separately from the raw data copy.

Use m 6 and seed 1000. Include the author's cal_param recommendation at c 4. SRS-1 uses r 2 to disable early stopping and raises T from .003n to n. The actual bound is T + k minus one. Check that exhaustive searches visit n points. SRS-2 sweeps the early termination probability from .5 to .9999 at T = n.
