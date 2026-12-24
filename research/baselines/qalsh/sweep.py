caps = [100, 200, 400, 800, 1600, 3200, 6400, 12800, n - 49]
ratios = (2, 1.5, 3, 1.75, 1.4, 1.3, 1.2, 1.1)
only = os.getenv("R27_QALSH_C")
if only and float(only) not in ratios:
    raise ValueError("unknown QALSH ratio")
if ds == "gist1m":  # the two ratios with the full budget grid
    ratios = (2, 1.5)
    caps = caps[:-1] + [25600, 51200, 102400, 204800, 409600]
for c in ratios:
    if only and c != float(only):
        continue
    budgets = caps if c in (2, 1.5) else [100, 1600, n - 49]
    native([dict(c=c, cap=v) for v in budgets], [exe, *base, *budgets],
           f"c{c}-", "memory", R27_C=str(c))
