# LSH-APG in round 27

Source is [Jacyhust/LSH-APG](https://github.com/Jacyhust/LSH-APG/tree/291d5d7ea5160945eafeaccc480040759458989b) at `291d5d7ea5160945eafeaccc480040759458989b`.

From the research directory on Centaurus, build with `bash run_r27.sh build lshapg`. Once it succeeds run `bash baselines/lshapg/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

Apply [lshapg.patch](lshapg.patch) for the existing portability, ID output, graph save and query timer changes. No further graph changes. Build on eight cores, then query the serialized graph on one core. Use the measured repeat following the driver's warmup.

Use L 2, K 18, T 24, efC 80, pC .95, pQ .9, seed 0 and the default automatic entry budget. Sweep ef from k through 8000, extending the previous upper end of 2000 to test high recall. This method combines LSH and a graph.
