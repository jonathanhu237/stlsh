# PM-LSH in round 27

Source is [Jacyhust/PM-LSH](https://github.com/Jacyhust/PM-LSH/tree/7dc54bac4548106c1537a53644f313c9fe714a52) at `7dc54bac4548106c1537a53644f313c9fe714a52`.

From the research directory on Centaurus, build with `bash run_r27.sh build pmlsh`. Once it succeeds run `bash baselines/pmlsh/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

The local mirror matches the upstream revision. Apply only [pmlsh.patch](pmlsh.patch). It changes the projection, the seed, portability, the ID output and the wall timing. Count projected data and directions in addition to the tree RSS increase.

Use 15 projections, seed 1 and c 1.5. Sweep beta from .002 to 1 including .1 and the source example .06. Include the paper alpha1 of 1/e at beta .1 and at the paper's reported .2809. The upstream code takes beta directly. At beta .1 also run the paper c grid 1.1 through 2 in steps of .1. Fix the initial radius by the same rule as [DB-LSH](../dblsh/README.md).

With a full budget, reduce alpha1 from .01 to .001 and .0001 to test the termination limit. The initial grid stopped below .999 on Enron even under the tie rule. Extend this sweep through 1e-5, 1e-6, 1e-8 and 1e-10 on all four sets. The full grid replaces the initial runs.
