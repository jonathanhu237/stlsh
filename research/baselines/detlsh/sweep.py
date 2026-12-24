parallel = method == "pdetlsh"
cpu_type, queues = (81, 4) if parallel else (1, 1)
leaf = 1000 if ds == "enron" else 100
betas = [.005, .01, .02, .05, .1, .2, .4, .6, .8, 1]
caps = [min(n, int(n*b) + 50) for b in betas]
settings = [dict(K=16, L=4, leaf=leaf, beta=b, cap=cap, radius=1e30, queues=queues)
            for b, cap in zip(betas, caps)]
native(settings, [exe, "--dataset", work/ds/"data.bin", "--dataset-size", n+100,
                  "--queries", work/ds/"query.bin", "--queries-size", 100,
                  "--groundtruth", work/ds/"gt.bin", "--data-dimensionality", d,
                  "--LSH-dimensionality", 16, "--l-size", 4, "--leaf-size", leaf,
                  "--sample-size", n//10, "--sample-type", 2, "--k-size", 50,
                  "--cpu-type", cpu_type, "--queue-number", queues,
                  "--settings", ",".join(f"1e30:{v}" for v in caps)], OMP_WAIT_POLICY="PASSIVE")
