# PUFFINN in round 27

Source is [puffinn/puffinn](https://github.com/puffinn/puffinn/tree/fd86b0d6591450dcaf32aa8f7bd988f7301adb1a) at `fd86b0d6591450dcaf32aa8f7bd988f7301adb1a`.

From the research directory on Centaurus, build with `bash run_r27.sh build puffinn`. Once it succeeds run `bash baselines/puffinn/run_r27.sh`. Pass dataset names to run a subset. See the [common protocol](../R27.md) for staging and evaluation.

Use independent SimHash tables, the analytical hyperplane collision probability and `FilterType::None`. The default sketch filter can discard candidates. [r27.patch](r27.patch) uses the library's real vector storage and Gaussian projections to avoid 16 bit fixed point quantization, caps the table count at 64 within the 4 GiB example budget and clamps the two edge ranges to the actual unpadded data. It leaves the independent table stopping calculation intact.

Center on the base mean and divide both sides by the maximum centered base norm R. For scaled point x put z = (1 minus squared norm of x) / 2. Append z and sqrt(1 minus squared norm of x minus z squared). Append 1 and 0 to the scaled query and normalize it. The two unit vectors have dot product (1 plus squared scaled query norm minus squared scaled distance) divided by twice the lifted query length. This preserves the original ordering in real arithmetic. Centering and lifting are timed. Ask for 100 neighbors and rerank those in original L2 for the top 50 inside the query timer.

On Enron the maximum centered norm is about 295660 and the median is 239. For a squared distance difference of 100, the resulting similarity difference can be less than 3e-10. The initial float32 run collapsed distinct scores and had mean ID recall .177 even at the highest target. The [build script](build.sh) also makes `puffinn64` with double precision vector storage, projections, similarity and candidate scores. Enron uses this binary for all settings. The probability API still takes a float. The other sets use the float32 build. Each file identifies the binary by its hash.

Use seed 27. Sweep target recall from .5 through .9999 including .8 from the source example and the three round targets. The guarantee is the model's expected recall for independent hashes and unfiltered search. Floating point rounding, ties, the lift and the finite implementation are reasons to report measured ID recall separately. These observations alone cannot certify a per query probability.
