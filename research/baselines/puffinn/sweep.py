targets = [.5, .8, .9, .95, .99, .995, .999, .9999]
family = "independent-simhash-fp64" if ds == "enron" else "independent-simhash"
if os.getenv("R27_EXTRA"):
    fast = [.8, .9, .95, .99, .995, .999]
    native([dict(recall=t, filter="none", rerank=100, hash=family, memory_gib=32, tables=256) for t in fast],
           [exe, *base, *fast], "t256-", R27_PUFFINN_GB="32", R27_PUFFINN_TABLES="256")
for gb in () if os.getenv("R27_EXTRA") else (8, 32) if ds == "gist1m" else (4,):  # the raw vectors alone take 3.6 GiB on GIST1M
    extra = dict(memory_gib=gb) if ds == "gist1m" else {}
    native([dict(recall=t, filter="none", rerank=100, hash=family, **extra) for t in targets],
           [exe, *base, *targets], f"g{gb}-" if extra else "", R27_PUFFINN_GB=str(gb))
# The patch caps the number of tables at 64, so both budgets above gave the same index. R27_EXTRA=1 (run_r62.sh extra)
# raises the cap.
