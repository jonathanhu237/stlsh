betas = [.001, .002, .005, .01, .02, .04, .06, .08, .10, .12, .14, .16, .18, .2, .4, .6, .8, 1.]
radius = {"mnist": 500, "trevi": 700}.get(ds, 1.0)
native([dict(c=1.5, L=5, K=10, R=radius, beta=b) for b in betas],
       [exe, ds, 1.5, 50, 5, 10, 0, radius, *betas], cwd=work/ds)
