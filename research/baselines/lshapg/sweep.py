efs = [50, 60, 80, 100, 150, 200, 300, 500, 800, 1200, 2000, 4000, 8000]
idx = work / "idx"
idx.mkdir()
args = [50, 2, 18, 24, 80, .95, .9, 0, work/ds, idx]
_, wall, rss = run([exe, ds, 0, *args, 0, "", 0, 8, 0], threads=8)
size = (idx/f"{ds}.index_divGraph").stat().st_size
dump = work / "ids"
_, _, peak = run([exe, ds, 1, *args, ",".join(map(str, efs)), dump, 1, 1, 0])
rows = []
for ln in dump.read_text().splitlines():
    rep, ef, q, ms, *ids = ln.split()
    if int(rep) == 1:
        rows.append((efs.index(int(ef)), int(q), float(ms), list(map(int, ids))))
write([dict(ef=e, efC=80, K=18, L=2, T=24) for e in efs],
      rows, wall, size, max(peak, rss), "disk", 8)
