radius = {"mnist": 500, "trevi": 700}.get(ds, 1.0)
params = [(1.5, b, .01) for b in (.002, .005, .01, .02, .05, .1, .2, .5, 1)]
params += [(i/10, .1, .01) for i in range(11, 21) if i != 15]
params += [(1.5, 1, a) for a in (.001, .0001)]
params += [(1.5, .06, .01), (1.5, .1, .36787944117144233)]
params += [(1.5, .2809, .36787944117144233)]
params += [(1.5, 1, a) for a in (1e-5, 1e-6, 1e-8, 1e-10)]
(work/"experiment").mkdir()
c, b, a = [",".join(map(str, col)) for col in zip(*params)]
text, _, peak = run([exe, ds, n, d, 15, c, b, radius, a, 1], PMLSH_DATASET_DIR=str(work/ds))
seconds, size = re.search(r"build_s=([0-9.]+) index_bytes=(\d+)", text).groups()
rows = []
for ln in text.splitlines():
    if ln.startswith("IDS "):
        _, s, q, ms, count, *ids = ln.split()
        rows.append((int(s), int(q), float(ms), list(map(int, ids))))
write([dict(c=c, beta=b, alpha=a, m=15, R=radius) for c, b, a in params],
      rows, float(seconds), int(size) + 4*15*(n+d), peak, "resident delta plus projections")
