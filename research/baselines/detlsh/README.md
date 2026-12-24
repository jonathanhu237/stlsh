# DET-LSH in round 27

Source is [WeiJiuQi/DET-LSH](https://github.com/WeiJiuQi/DET-LSH/tree/f54bcddbae2f88f8ab56c59d82bda486f6accf8e) at `f54bcddbae2f88f8ab56c59d82bda486f6accf8e`.

From the research directory on Centaurus, build with `bash run_r27.sh build detlsh`. Once it succeeds run `bash baselines/detlsh/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

Apply `detlsh.patch`, then `r27.patch` and `pin.h`. Project one query, run all four tree searches on that query, merge and verify before advancing. Time the whole query and dump original IDs outside the timer. Skip the old program's aggregate reporting. Fork settings after the common build to isolate the upstream query allocations. CPU mode 1 uses one worker and one queue. The serial distance loop is unchanged.

Follow the source README with K 16, L 4, uniform sampling of a tenth of the base, leaf size 100 or 1000 for Enron where the smaller leaf fails. Sweep beta from .005 to 1 including .1. The cap is the lesser of n and floor(beta times n) plus 50. Use radius 1e30 to admit all leaves because these four sets have no specified initial radius. This avoids fitting radii to the test queries and can cost more tree work than a good fixed radius. Record resident growth across construction.
