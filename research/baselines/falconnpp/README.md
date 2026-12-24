# Falconn++ in round 27

Source is [NinhPham/FalconnPP](https://github.com/NinhPham/FalconnPP/tree/c6c4cf1e5de4e9430ec7f36f30ca091561cb444c) at `c6c4cf1e5de4e9430ec7f36f30ca091561cb444c`.

From the research directory on Centaurus, build with `bash run_r27.sh build falconnpp`. Once it succeeds run `bash baselines/falconnpp/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

The official static two layer 1D code is unchanged. Center raw points and queries on the base mean. Let R be the largest centered base norm. Add one coordinate, negative squared norm divided by 2R for each point and R for each query. Their dot product is (squared query norm minus squared distance) divided by two. The author's extra centering of the lifted data subtracts a query dependent constant from every score. Thus the exact inner product ordering agrees with Euclidean distance in real arithmetic. The candidate search is approximate.

Include both lifts in the timers. Use seed 27, eight build threads and one query thread. The official glove200 example sets 200 tables, 256 projections, bucket minimum 50, scale .01 and three indexing probes. Sweep its 1000 through 5000 query probes and double through 320000. The implementation may pad short lists with zeros. Reject repeated IDs.

That index fell short of .99 on three sets. To test a larger candidate budget, repeat all four sets with 16 projections and a bucket minimum of 65535, the largest representable bucket size. This uses fewer buckets and keeps more entries per bucket. The transform still uses all input coordinates, padded to the next power of two. Sweep 100 to 25600 probes. The upper limit follows from the source's per layer probe count, the ceiling of the square root of twice the probe count divided by the number of tables. It must be at most 16. The index settings and probe count are arguments in the upstream README.

With 256 projections and 1000 probes, Enron query 34 had only 25 distinct output IDs including zero padding. Exclude the entire setting. The 16 projection sweep reached full tie recall on all four datasets.
