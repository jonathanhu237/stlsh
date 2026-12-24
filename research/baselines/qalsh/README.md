# QALSH in memory in round 27

Source is [HuangQiang/QALSH_Mem](https://github.com/HuangQiang/QALSH_Mem/tree/c3e92ae7784fa6f5b62cc5dd2c0dc597e276f8a0) at `c3e92ae7784fa6f5b62cc5dd2c0dc597e276f8a0`.

From the research directory on Centaurus, build with `bash run_r27.sh build qalsh`. Once it succeeds run `bash baselines/qalsh/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

Use the author's QALSH_Mem for float32 data. The build script supplies the missing standard header with `-include cstdint` and exposes the query candidate limit in a temporary copy of qalsh.h. The construction formula still uses the default 100, so changing the search budget reuses exactly the same tables. The algorithm can stop earlier on its distance test. Count the library's memory estimate.

Use p 2, zeta 0, seed 6, and the author's c 2 plus c 1.5 for tighter stopping. Double the cap from 100 to 12800 and add n minus 49 because the code adds k minus one. The original 100 setting is included.

The first MNIST sweep stopped below the recall targets even with the largest cap. On all four sets also try the README's c 3 and c values 1.75, 1.4, 1.3, 1.2 and 1.1 with caps 100, 1600 and n minus 49. Each c value builds a new index. The number of tables grows quickly as c approaches one. A full cap still allows the original distance test to stop the search. Set `R27_QALSH_C=1.1` at submission to run just the tightest ratio.
