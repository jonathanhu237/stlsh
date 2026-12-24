"""Round 32. Run each stage from run_r32.sh under Slurm."""
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import r31
from r31 import check, csv, done, four, lines, load, pack, parse, record, save, sha, timed

OUT = ROOT / "out/r32"
TMP = ROOT / "out/diag/r32"
TABLES = ROOT / "out/diag/r31/tables"
DATA = Path("/nl")
SETS = {"gist1m": (1000000, 960, 16384), "dbpedia3l": (999900, 3072, 65536)}
SCALES = (10, 30, 100)
BANKS = (201, 202, 203, 204)
BUDGETS = sorted(r31.BUDGETS, reverse=True)
THREADS = 16
SAMPLE_SEED = 20261216
JOB = os.environ.get("R32_JOB")
# Use the existing stream writers and parsers in this process only.
r31.OUT, r31.TMP = OUT, TMP


def log(name, **fields):
    with (OUT / name).open("a") as f:
        print(json.dumps(dict(job=JOB, utc=time.strftime("%FT%TZ", time.gmtime()), **fields)), file=f)


def run(tag, args, threads=1, cwd=TMP, **extra):
    cpus = sorted(os.sched_getaffinity(0))[:threads]
    check(len(cpus) == threads and JOB, (cpus, threads, JOB))
    env = dict(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="false", OMP_WAIT_POLICY="passive",
               OMP_PROC_BIND="true", OMP_PLACES=",".join("{%d}" % c for c in cpus),
               OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), **extra)
    cmd = ["taskset", "-c", csv(cpus), *map(str, args)]
    print(time.strftime("%FT%TZ", time.gmtime()), tag, flush=True)
    log("commands.jsonl", tag=tag, cmd=cmd, env=env, cwd=str(cwd))
    stream = TMP / "stdout"
    err = OUT / "logs" / (tag + ".txt")
    with stream.open("w") as stdout, err.open("w") as stderr:
        start = time.monotonic()
        child = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, **env}, stdout=stdout, stderr=stderr)
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
    cost = dict(wall_s=time.monotonic()-start, peak=usage.ru_maxrss*1024, cpus=cpus, job=JOB)
    log("elapsed.jsonl", tag=tag, status=child.returncode, **{k:v for k,v in cost.items() if k!="job"})
    if child.returncode:
        print(err.read_text(errors="replace")[-1500:], stream.read_text(errors="replace")[-500:])
        raise subprocess.CalledProcessError(child.returncode, cmd)
    if not err.stat().st_size:
        err.unlink()
    return stream.read_text(errors="replace"), cost


def dataset(ds):
    name, pct = ds.split("-")
    scale = int(pct)
    check(scale in SCALES, ds)
    n, d, page = SETS[name]
    full = scale == 100
    folder = DATA/name if full else TMP/"input"/ds
    rank = ROOT/f"out/rank/rank-{name}.bin" if full else folder/"rank"
    return n*scale//100, d, page, folder, rank


def inputs(name):
    import numpy as np
    src = DATA/name
    n, d, _ = SETS[name]
    meta = load(src/"metadata.json")
    check((meta["num_points_in_base"], meta["num_dimensions"], meta["num_queries"], meta["k"])
          == (n,d,100,100), meta)
    for file, size in (("base.bin", n*d*4), ("queries.bin", 100*d*4), ("ground_truth.bin", 80000)):
        check((src/file).stat().st_size == size, file)
    x = np.memmap(src/"base.bin", "<f4", mode="r", shape=(n,d))
    permutation = np.random.default_rng(SAMPLE_SEED).permutation(n)
    for pct in SCALES[:-1]:
        key = f"{name}-{pct}"
        m, _, _, folder, _ = dataset(key)
        folder.mkdir(parents=True, exist_ok=True)
        ids = np.sort(permutation[:m]).astype("<u4")
        ids.tofile(folder/"original.u32")
        with (folder/"base.bin").open("wb") as f:
            for start in range(0, m, 8192):
                x[ids[start:start+8192]].tofile(f)
        shutil.copyfile(src/"queries.bin", folder/"queries.bin")
        save(folder/"metadata.json", dict(meta, num_points_in_base=m, subset_seed=SAMPLE_SEED))


def prepare(ds):
    import struct
    n, d, page, folder, rank = dataset(ds)
    name, scale = ds.split("-")
    full = scale == "100"
    target = OUT/f"{ds}.json"
    if target.exists() and rank.is_file() and (folder/"ground_truth.bin").is_file():
        check(sha(rank) == load(target)["hashes"]["rank"], ds)
        return
    fresh = TMP/(ds+".rank") if full else rank
    _, cost = run(ds+"-rank", [ROOT/"rp_order_r24", folder, fresh], THREADS)
    check(fresh.stat().st_size == 4*n and sha(fresh) == sha(rank), ds+" RP permutation")
    exact = TMP/(ds+".exact") if full else folder/"ground_truth.bin"
    _, scan = run(ds+"-truth", [ROOT/"stlsh_r32_truth", folder, n, d, exact], THREADS)
    def read_ids(path):
        values = [i for _, i in struct.iter_unpack("<fI", path.read_bytes())]
        check(len(values)==10000 and min(values)>=0 and max(values)<n, path)
        return [values[j:j+50] for j in range(0,10000,100)]
    truth = read_ids(exact)
    supplied = read_ids(folder/"ground_truth.bin")
    missing = {q: sorted(set(a)-set(b)) for q,(a,b) in enumerate(zip(truth,supplied)) if set(a)!=set(b)}
    check(all(len(set(row))==50 for row in truth), ds)
    hashes = {key:sha(folder/key) for key in ("base.bin","queries.bin","ground_truth.bin","metadata.json")}
    hashes.update(rank=sha(rank), exact=sha(exact))
    if not full:
        hashes["original.u32"] = sha(folder/"original.u32")
    save(target, dict(n=n,d=d,page=page,source=str(folder),rank=str(rank),hashes=hashes,
                      order_cost=cost, truth_cost=scan, supplied_missing=missing,
                      order_changes=sum(a!=b for a,b in zip(truth,supplied)), truth=truth,
                      subset_seed=None if full else SAMPLE_SEED))
    print(ds, "queries with a different top 50", len(missing), flush=True)


def audit(name):
    """Independently resolve discrepancies at the cutoff using original coordinates."""
    import numpy as np
    ds = name+"-100"
    meta = load(OUT/(ds+".json"))
    n,d,_,folder,_ = dataset(ds)
    base = np.memmap(folder/"base.bin", "<f4", mode="r", shape=(n,d))
    query = np.fromfile(folder/"queries.bin","<f4").reshape(100,d)
    supplied = np.fromfile(folder/"ground_truth.bin","<u4").reshape(100,100,2)[:,:,1]
    evidence = []
    for i, truth in enumerate(meta["truth"]):
        old = list(map(int,supplied[i,:50]))
        pool = sorted(set(truth).union(map(int,supplied[i])))
        delta = base[pool].astype(float) - query[i]
        scores = {p:math.fsum(sq) for p,sq in zip(pool,delta*delta)}
        best = sorted(pool,key=lambda p:(scores[p],p))[:50]
        check(set(best)==set(truth), (ds,i,best,truth))
        if set(old)!=set(truth):
            def pairs(a,b):
                return [[p,scores[p]] for p in sorted(set(a)-set(b))]
            evidence.append(dict(q=i,added=pairs(truth,old),removed=pairs(old,truth),
                                 cutoff2=scores[best[-1]]))
    save(OUT/(ds+"-audit.json"), dict(job=JOB,matched=100-len(evidence),differences=evidence,
                                     supplied=supplied[:,:50].tolist()))


def basis(ds):
    n, d, page, folder, rank = dataset(ds)
    path = OUT/(ds+"-basis.json")
    if path.exists():
        info = load(path)
        if not info["rank"] or (TMP/(ds+".V16")).exists():
            return info
    text, cost = run(ds+"-basis", [ROOT/"stlsh_r31",folder,"--rank",rank,"--page",page,
                     "--center",1,"--order-plan","basis","--order-basis",TMP/(ds+".V"),
                     "--build-threads",THREADS], THREADS)
    fits = {str(r["rank"]): r for r in map(json.loads, text.splitlines())}
    check(set(fits)=={"4","8","16"} and 0 <= fits["4"]["energy"] <= 1, fits)
    r = 16 if fits["4"]["energy"] >= .5 else 0
    hashes = {k:sha(TMP/(ds+".V"+k)) for k in fits}
    save(path, dict(**cost,rank=r,fits=fits,hashes=hashes))
    return load(path)


def signs(ds):
    n, d, page, folder, rank = dataset(ds)
    fit = basis(ds)
    r = fit["rank"]
    for seed in BANKS:
        tag = f"{ds}-stlsh-{seed}"
        if done(tag):
            continue
        budgets = BUDGETS.copy()
        random.Random(seed).shuffle(budgets)
        plans = {str(p):dict(ppm=p,M=512,t=192,rank=r,warm=64) for p in budgets}
        plan = OUT/"plans"/tag
        plan.write_text("".join(f"{p} count 512 192 {p} 64 0 0 0\n" for p in budgets))
        bank, dump = TMP/"bank", TMP/"order.jsonl"
        checks = 100 if seed == BANKS[0] else 2
        _, cost = run(tag,[ROOT/"stlsh_r31",folder,"--rank",rank,"--page",page,"--center",1,
                      "--order-plan",plan,"--order-basis",TMP/(ds+".V"),"--order-tables",TABLES,
                      "--savebank",bank,"--build-threads",THREADS,"--M",512,"--pca",r,
                      "--seed",seed,"--k",50,"--check",checks,"--order-passes",3,"--out",dump],THREADS)
        meta, *rows = lines(dump)
        check((meta["n"],meta["d"],meta["seed"],meta["rank"],meta["cells"])==(n,d,seed,r,1), meta)
        check(len(rows)==300*len(plans) and bank.stat().st_size==4*d*512, tag)
        check(all(v["checked"]+v["excluded"]==n for v in rows if v["rep"]==0), tag)
        err = OUT/"logs"/(tag+".txt")
        changed = err.read_text().count("order effect") if err.exists() else 0
        record(tag,dict(ds=ds,method="stlsh",seed=seed,plans=plans,bank_sha256=sha(bank),meta=meta,
                        checks=checks,changed=changed,**cost),rows)


def bind_legacy(ds):
    # The old harness expects one directory per set, with the set key as its name.
    _, _, page, folder, _ = dataset(ds)
    r31.DATA = TMP/"input"
    source = r31.DATA/ds
    if source != folder and not source.is_symlink():
        source.symlink_to(folder, target_is_directory=True)
    check(source.resolve() == folder.resolve(), ds)
    r31.spec = lambda name: dict(page=page)
    r31.winners = grid
    def invoke(tag, args, threads=1, cwd=TMP, **env):
        if threads > 1 or Path(args[0]).name in ("dblsh","pmlsh"):
            threads = THREADS
        return run(tag,args,threads,cwd,**env)
    r31.run = invoke


def rotations(ds, build):
    bind_legacy(ds)
    seed = 7
    methods = ["pqr","rabitq"] if ds.endswith("-100") else ["pqr"]
    if all(done(f"{ds}-{m}-{seed}") for m in methods):
        return
    folder = TMP/f"{ds}-pqr-{seed}"
    path = OUT/f"{ds}-build-pqr-{seed}.json"
    if build:
        if (folder/"info.json").exists() and not path.exists():
            shutil.rmtree(folder)
        r31.build_pqr(ds,seed)
        return
    info = load(path)
    check(all(sha(folder/k)==v for k,v in info["hashes"].items()), ds)
    for scan,m in enumerate(methods):
        if not done(f"{ds}-{m}-{seed}"):
            r31.rotation(ds,seed,scan)
    shutil.rmtree(folder)


def graph_build(tag, path, args):
    # Preserve a completed build across job restarts until its search is saved.
    marker = OUT/(tag+"-build.json")
    if path.exists() and marker.exists():
        build = load(marker)
        check(build["bytes"]==path.stat().st_size, tag)
        return build
    try:
        text, cost = run(tag+"-build", ["timeout","-k","30s","3h",*args], THREADS)
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 124:
            raise
        save(OUT/(tag+"-limit.json"), dict(job=JOB,seconds=10800))
        if path.is_file():
            path.unlink()
        return None
    if "hnsw" in tag:
        native = json.loads(text)
        check(native["threads"]==THREADS, native)
        seconds = native["build_s"]
    else:
        seconds = float(re.search(r"BUILD_S ([0-9.]+)",text)[1])
    check(path.stat().st_size > 0 and seconds>0, tag)
    save(marker,dict(**cost,bytes=path.stat().st_size,seconds=seconds))
    return load(marker)


def hnsw(ds):
    _, _, _, folder, _ = dataset(ds)
    truth = [set(row) for row in load(OUT/(ds+".json"))["truth"]]
    seed = 7
    exe = ROOT/"hnsw_time_r31"
    for m in (32,64):
        tag = f"{ds}-hnsw-{m}"
        if done(tag) or (OUT/(tag+"-limit.json")).exists():
            continue
        path = TMP/(tag+".index")
        build = graph_build(tag,path,[exe,"build","--data",folder,"--index",path,"--seed",seed,
                                      "--M",m,"--efc",500])
        if not build:
            continue
        blocks, plans, costs = [], [], []
        for efs in ([50,80,100,128,160,200,256,320,400,512], [640,800,1024,1280,1600,2048],
                    [2560,3200,4000,5120], [6400,8000]):
            text,cost = run(tag+f"-{efs[0]}",[exe,"search","--data",folder,"--index",path,
                            "--ef",csv(four(efs)),"--passes",1,"--answers",1,"--k",50,"--out","/dev/null"])
            chunk = timed(parse(text,four(efs)))
            check(all(len(b)==100 for b in chunk),tag)
            blocks += chunk
            plans += [dict(M=m,efc=500,ef=e) for e in efs]
            costs.append(cost)
            hits = [sum(len(truth[r["q"]].intersection(r["ids"])) for r in b) for b in chunk]
            if max(hits)>=4995:
                break
        cost.update(build=build,size=path.stat().st_size,peak=max(c["peak"] for c in costs),
                    wall_s=sum(c["wall_s"] for c in costs))
        pack(tag,ds,"hnsw",seed,plans,blocks,cost)
        path.unlink()


def apg(ds):
    tag = ds+"-lshapg"
    if done(tag) or (OUT/(tag+"-limit.json")).exists():
        return
    exe = r31.R27/"bin/lshapg"
    idx = TMP/tag
    idx.mkdir(exist_ok=True)
    source = TMP/"convert-zhao"/ds
    path = idx/(ds+".index_divGraph")
    prefix = [50,2,18,24,80,.95,.9,0,source,idx]
    seed = 7
    build = graph_build(tag,path,[exe,ds,0,*prefix,0,"",0,THREADS,seed])
    if not build:
        return
    efs = [50,80,100,150,200,300,400,500,640,800,1024,1280,1600,2000,3000,4000,6000,8000]
    dump = TMP/"apg-ids"
    _,cost = run(tag,[exe,ds,1,*prefix,csv(efs),dump,3,1,seed])
    blocks = [[] for _ in four(efs)]
    for line in dump.read_text().splitlines():
        rep,e,q,ms,*ids = line.split()
        blocks[4*efs.index(int(e))+int(rep)].append(dict(q=int(q),ms=float(ms),ids=list(map(int,ids))))
    cost.update(build=build,size=path.stat().st_size)
    pack(tag,ds,"lshapg",seed,[dict(ef=e,L=2,K=18,T=24,efc=80) for e in efs],timed(blocks),cost)
    shutil.rmtree(idx)


def grid(ds, method):
    if method == "scan":
        return [{}]
    if method == "dblsh":
        return [dict(c=1.5,L=5,K=10,R=1,beta=b) for b in (.05,.15,.3,.5,.7,.9,1)]
    if method == "pmlsh":
        params = [(.1,.01),(.4,.01),(.8,.01),(1,.01),(1,.0001),(1,1e-7),(1,1e-10)]
        return [dict(c=1.5,m=15,R=1,beta=b,alpha=a) for b,a in params]
    check(method=="falconnpp",method)
    variants = [(256,50,[5000,10000,20000,40000,80000,160000,320000]),
                (16,65535,[100,200,500,1000,2000,4000,8000,16000,25600])]
    return [dict(D=d,L=200,alpha=.01,bucketMin=limit,iProbes=3,qProbes=p)
            for d,limit,probes in variants for p in probes]


def hashes(ds, action):
    bind_legacy(ds)
    if action in ("zhao","fvecs"):
        r31.prepare(ds,action)
    elif action=="zhao-search":
        apg(ds)
        r31.pure(ds,"dblsh",0)
        r31.clean(ds,"zhao")
    elif action=="pm":
        r31.pure(ds,"pmlsh",1)
        r31.clean(ds,"fvecs")
    elif action=="other":
        r31.pure(ds,"scan",0)
        r31.pure(ds,"falconnpp",27)


def clean():
    # Never follow a link into the mounted datasets.
    for name in SETS:
        for pct in SCALES:
            ds = f"{name}-{pct}"
            for suffix in (".V4",".V8",".V16",".rank",".exact","-hnsw-32.index","-hnsw-64.index"):
                (TMP/(ds+suffix)).unlink(missing_ok=True)
            for path in (TMP/"input"/ds, TMP/(ds+"-pqr-7"), TMP/(ds+"-lshapg"),
                         TMP/"convert-zhao"/ds, TMP/"convert-fvecs"/ds):
                if path.is_symlink():
                    path.unlink()
                elif path.is_dir():
                    shutil.rmtree(path)
    for name in ("bank","apg-ids","order.jsonl","pqr.jsonl","stdout"):
        (TMP/name).unlink(missing_ok=True)


def main(action, *args):
    global JOB
    JOB = args[0]
    for part in ("logs","plans","raw"):
        (OUT/part).mkdir(exist_ok=True)
    if action in ("inputs","audit"):
        for name in SETS:
            (inputs if action == "inputs" else audit)(name)
    elif action == "clean":
        clean()
    else:
        for ds in args[1:]:
            if action in ("rotate-build","rotate-search"):
                rotations(ds,action=="rotate-build")
            elif action in ("zhao","fvecs","zhao-search","pm","other"):
                hashes(ds,action)
            else:
                {"prepare":prepare, "signs":signs, "graphs":hnsw}[action](ds)


if __name__ == "__main__":
    main(*sys.argv[1:])
