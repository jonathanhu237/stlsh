width = {"mnist": 1270, "trevi": 1600}[ds] if ds in ("mnist", "trevi") else None
if width is None:
    width = float((work/"width").read_text())
steps = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
native([dict(L=128, step=1, width=width, scan=v) for v in steps],
       [exe, *base, *steps], storage="memory", R27_L="128", R27_WIDTH=str(width))
