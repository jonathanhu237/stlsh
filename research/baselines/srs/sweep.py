idx = work/"index"
idx.mkdir()
folder = str(idx) + "/"
_, wall, rss = run([exe, "-I", "-d", d, "-i", folder, "-m", 6, "-n", n, "-s", work/ds/"data.bin",
                    "-y", "b", "-e", 1000])
size = (idx/"index.bin").stat().st_size
cal, _, _ = run([bin_dir/"cal_param", "-n", n, "-m", 6, "-c", 4])
r = float(re.search(r"prob_thres[^=]*=\s*([0-9.eE+-]+)", cal)[1])
T = int(re.search(r"T_max[^=]*=\s*(\d+)", cal)[1])
grid = [(4, r, T)] + [(1, 2, round(n*f)) for f in (.003, .01, .03, .07, .1, .2, .4, .6, .8, 1)]
grid += [(1, r, n) for r in (.5, .8, .95, .99, .999, .9999)]
for j, (c, r, T) in enumerate(grid):
    text, _, peak = run([exe, "-Q", "-g", work/ds/"gt.txt", "-G", work/ds/"gt_ids.txt",
                         "-q", work/ds/"query.txt", "-i", folder, "-k", 50, "-c", c, "-r", r, "-t", T])
    if T == n and r == 2 and re.findall(r"checked (\d+)", text) != [str(n)]*100:
        raise ValueError("SRS did not visit all points")
    write([dict(c=c, r=r, T=T, m=6)], parse(text), wall, size, max(rss, peak), suffix=f"{j:02}-")
