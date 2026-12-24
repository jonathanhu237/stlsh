# DB-LSH in round 27

Source is [Jacyhust/DB-LSH](https://github.com/Jacyhust/DB-LSH/tree/9e0f446154c3f6e302e42d2c3575f7a0c362e6a4) at `9e0f446154c3f6e302e42d2c3575f7a0c362e6a4`.

From the research directory on Centaurus, build with `bash run_r27.sh build dblsh`. Once it succeeds run `bash baselines/dblsh/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

The local mirror matches the upstream revision. `r27.patch` supplies two missing standard headers, uses the converted benchmark path, times construction and each Query constructor and records the returned IDs. The query algorithm is unchanged. Index bytes estimate resident growth after loading.

Use c 1.5, L 5 and K 10. The beta list includes the source main program's .02 through .20 in .02 steps, smaller budgets from .001 and .4, .6, .8 and 1 for the upper end. Use the R_min values in basis.cpp for MNIST and Trevi and the program default 1 for Enron and P53. The internal stopping test can end the search before the cap.
