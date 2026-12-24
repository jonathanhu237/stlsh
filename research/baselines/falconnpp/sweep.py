grids = [
    (256, 50, [1000, 2000, 3000, 4000, 5000, 10000, 20000, 40000, 80000, 160000, 320000]),
    (16, 65535, [100, 200, 500, 1000, 2000, 4000, 8000, 16000, 25600]),
]
for D, limit, probes in grids:
    native([dict(L=200, D=D, bucketMin=limit, alpha=.01, iProbes=3, qProbes=p) for p in probes],
           [exe, *base, *probes], suffix="" if D == 256 else "wide-",
           R27_PROJECTIONS=str(D), R27_BUCKET=str(limit))
