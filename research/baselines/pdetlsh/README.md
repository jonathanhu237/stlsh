# PDET-LSH in round 27

Source is [WeiJiuQi/DET-LSH](https://github.com/WeiJiuQi/DET-LSH/tree/f54bcddbae2f88f8ab56c59d82bda486f6accf8e) at `f54bcddbae2f88f8ab56c59d82bda486f6accf8e`.

From the research directory on Centaurus, build with `bash run_r27.sh build detlsh`. Once it succeeds run `bash baselines/pdetlsh/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

The [same binary and grid](../detlsh/README.md) use the parallel code in mode 81 with four queues. The mode normally selects 0, 2, 4, 6, 8, 10, 12 and 14. CPUs 12 and 14 are SMT siblings of 0 and 2 on this host and the list can exceed the allocation. The main thread uses the first selected core, pthreads bind to the selected physical cores by worker number, and OpenMP uses explicit places. Waiting workers sleep. One query uses all eight workers before the next begins.

The extra [patch](../detlsh/r27.patch) switches the unsupported AVX-512 distance call to the repository's AVX helper with a scalar tail for Enron. It makes shared flags atomic, uses byte entries with atomic writes instead of packed bits and allocates space for n candidates because parallel leaf batches can exceed the requested cap. The parallel order can vary.
