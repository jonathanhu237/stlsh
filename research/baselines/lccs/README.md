# LCCS-LSH in round 27

Source is [1flei/lccs-lsh](https://github.com/1flei/lccs-lsh/tree/c903e557587de366e6ad67e8681b04061989bd6f) at `c903e557587de366e6ad67e8681b04061989bd6f`.

From the research directory on Centaurus, build with `bash run_r27.sh build lccs`. Once it succeeds run `bash baselines/lccs/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

Use E2Eigen, LCCS_SORT_INT, calc_l2_dist and MinK_List directly as in app/composible_index.cpp. Supply the missing standard header with `-include array`. No search code changes. The caller constructs the same code array and retains zero based IDs. Count the library's memory estimates for hashes, codes and sorted lists.

Use L 128 from scripts/method_config.py, step 1 and the built in seed 666. Widths 1270 and 1600 follow scripts/dataset_config.py for MNIST784 and Trevi. For Enron and P53 use the median distance between corresponding rows of the first two blocks of 1024 base points. Use the source's per side scan steps 1 through 512 in powers of two and extend to 8192.

The smallest scans produced fewer than 50 distinct results for some queries. These were scans 1, 2 and 4 on Enron and 1 and 2 on P53. They remain in the rejection log and are excluded from the rankings. No other search fills the missing slots.
