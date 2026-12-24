"""Serial sweeps in the existing images. Launch with run_r31.sh."""
from collections import defaultdict
import csv as csvfile
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/r31"
TMP = ROOT / "out/diag/r31"
R27 = ROOT / "out/r27"
DATA = Path("/data")
SETS = ("mnist", "enron", "trevi", "p53")
REG = list(range(51, 55))
BANKS = list(range(101, 113))
PRIMARY = (10000, 1000)
CURVE = (300000, 200000, 100000, 50000, 20000, *PRIMARY, 3000)
BUDGETS = (*CURVE, 200, 20)
REBUILDS = (7, 73)
GRAPHS = ((32, 200), (64, 200), (64, 500))
LSH = ("falconnpp", "pmlsh", "srs", "dblsh", "detlsh", "puffinn", "lccs", "qalsh",
       "disk-r2lsh", "disk-vhp", "pdetlsh")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def lines(path):
    with path.open() as f:
        return [json.loads(row.replace(":inf", ":Infinity")) for row in f]  # inf: no radius yet after the first rows


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def sha(path):
    key = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            key.update(chunk)
    return key.hexdigest()


def cores():
    cpu = list(map(int, os.environ["R27_CPUS"].split(",")))[:8]
    siblings = {Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read_text()
                for i in cpu}
    check(len(siblings) == 8 and set(cpu) <= os.sched_getaffinity(0), cpu)
    return cpu


def run(tag, args, threads=1, cwd=TMP, **env):
    cpus = cores()[:threads]
    env.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="false", OMP_WAIT_POLICY="passive",
               OMP_PROC_BIND="true", OMP_PLACES=",".join("{%d}" % i for i in cpus),
               OPENBLAS_NUM_THREADS=str(threads))
    cmd = ["taskset", "-c", ",".join(map(str, cpus)), *map(str, args)]
    job = os.environ["R27_JOB"]
    print(time.strftime("%FT%TZ", time.gmtime()), tag, flush=True)
    with (OUT / "commands.jsonl").open("a") as f:
        print(json.dumps(dict(job=job, tag=tag, cmd=cmd, cwd=str(cwd), env=env)), file=f)
    log = TMP / "stream"
    err = OUT / "logs" / (tag + ".txt")
    with log.open("w") as stdout, err.open("w") as stderr:
        start = time.monotonic()
        p = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, **env}, stdout=stdout, stderr=stderr)
        _, status, usage = os.wait4(p.pid, 0)
        wall = time.monotonic()-start
        p.returncode = os.waitstatus_to_exitcode(status)
    if p.returncode:
        print(err.read_text()[-2000:], log.read_text(errors="replace")[-500:])
        raise subprocess.CalledProcessError(p.returncode, cmd)
    if not err.stat().st_size:
        err.unlink()
    return log.read_text(errors="replace"), dict(wall_s=wall, peak=usage.ru_maxrss*1024, job=job,
                                                 cpus=cpus, smt_active=int(os.environ["R27_SMT"]))


def csv(seq):
    return ",".join(map(str, seq))


def spec(ds):
    jobs = [line.split() for line in (ROOT / "out/r29/jobs.txt").read_text().splitlines()]
    (page, rank, cuts), = {tuple(j[1:4]) for j in jobs if j[0] == ds and j[4] == "P"}
    return dict(page=int(page), old=int(rank), cuts=cuts, old_m=1024 if ds == "enron" else 512)


def rankfile(ds):
    return ROOT / f"out/rank/rank-{ds}.bin"


def archived(ds):
    return Path("/old/pqr") / ("idx-"+ds)


def inputs():
    import numpy as np
    for ds in SETS:
        folder = DATA / ds
        m = load(folder / "metadata.json")
        n, d = m["num_points_in_base"], m["num_dimensions"]
        check(m["k"] >= 50 and m["num_queries"] == 100, m)
        archive = archived(ds)
        check(load(archive/"info.json")["seed"] == 7, archive)
        order = np.load(archive / "order.npy")
        np.argsort(order).astype("<u4").tofile(TMP / (ds+".rank"))
        np.load(archive / "cent.npy").astype("<f4").tofile(TMP / (ds+".cent"))
        np.load(archive / "starts.npy").astype("<i4").tofile(TMP / (ds+".cuts"))
        hashes = {name: sha(folder/name) for name in ("queries.bin","base.bin","ground_truth.bin")}
        truth = np.fromfile(folder / "ground_truth.bin", "<u4").reshape(100,-1,2)
        hashes["truth_ids"] = hashlib.sha256(truth[:,:50,1].tobytes()).hexdigest()
        save(OUT / (ds+".json"), dict(n=n,d=d,hashes=hashes,**spec(ds)))
    tiny = TMP/"tiny"
    tiny.mkdir(exist_ok=True)
    x = np.zeros((139, 13), "<f4")
    x[1:70, 0] = np.arange(1,70)
    x[70:] = -x[1:70]
    x[66:69] = x[1]
    q = np.array([x[0],x[1],x[-1],x[1]*.5])
    x.tofile(tiny/"base.bin")
    q.tofile(tiny/"queries.bin")
    np.arange(len(x),dtype="<u4").tofile(tiny/"rank")
    save(tiny/"metadata.json",dict(num_points_in_base=len(x),num_dimensions=13,num_queries=len(q),k=50))


def basis(ds):
    text, cost = run(ds+"-basis",[ROOT/"stlsh_r31",DATA/ds,"--rank",rankfile(ds),
                     "--page",spec(ds)["page"],"--center",1,"--order-plan","basis",
                     "--order-basis",TMP/(ds+".V"),"--build-threads",8],8)
    rows = {str(r["rank"]):r for r in map(json.loads,text.splitlines())}
    r = 16 if rows["4"]["energy"]>=.5 else 0
    save(OUT/(ds+"-rank.json"), dict(**cost,rank=r,fits=rows))


def grid(ds):
    m = spec(ds)
    rank = load(OUT/(ds+"-rank.json"))["rank"]
    plans = defaultdict(dict)
    def add(ppm, r=rank, kind="count", M=512, t=192, warm=64, pages=0, byte=0, fixed=0, cells=False):
        name = f"{kind}-{M}-{t}-{r}-{warm}-{pages}-{byte}-{fixed}-{int(cells)}-{ppm}"
        plans[r,cells][name] = dict(kind=kind,M=M,t=t,rank=r,ppm=ppm,warm=warm,
                                      pages=pages,byte=byte,fixed=fixed,cells=cells)
    for ppm in BUDGETS:
        add(ppm)
    for ppm in PRIMARY:
        for n in (512,1024):
            for t in (96,192,384):
                add(ppm,M=n,t=t)
        for r in (0,8,16):
            for w in (64,128):
                add(ppm,r=r,warm=w)
        for unit in (0,1):
            for kind in ("count","conditional"):
                add(ppm,r=m["old"],kind=kind,M=m["old_m"],pages=unit)
        for t in (192,384):
            add(ppm,kind="conditionalW",t=t)
        for r in (0,rank):
            add(ppm,r=r,cells=True)
        add(ppm,kind="weight")
        add(ppm,kind="split",t=96)
        add(ppm,fixed=1)
        for kind in ("count","weight"):
            for byte in (0,1):
                add(ppm,kind=kind,pages=1,byte=byte)
    return plans


def plan_text(rows):
    return "".join(name+" "+" ".join(str(p[k]) for k in
                   ("kind","M","t","ppm","warm","pages","byte","fixed"))+"\n" for name,p in rows)


def record(tag, info, results):
    check(results,tag)
    target = OUT/"raw"/(tag+".gz")
    info.update(tag=tag)
    with gzip.open(target.with_suffix(".part"),"wt",compresslevel=2) as f:
        for row in [info,*results]:
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f)
    target.with_suffix(".part").replace(target)


def order(ds, seed, rank, cells, plans, verify=False):
    tag = f"{ds}-order-{seed}-{rank}-{int(cells)}"
    if verify:
        tag = "check-"+tag
    plan = OUT/"plans"/tag
    configs = list(plans.items())
    random.Random(seed+rank).shuffle(configs)
    plan.write_text(plan_text(configs))
    bank = TMP/"bank"
    max_m = max(768 if p["kind"]=="split" else p["M"] for _,p in configs)
    dump = TMP/"order.jsonl"
    opts = ["--order-cells",TMP/ds] if cells else []
    if verify:
        opts += ["--check",2,"--queries",2,"--order-passes",1]
    _, cost = run(tag,[ROOT/"stlsh_r31",DATA/ds,"--rank",TMP/(ds+".rank") if cells else rankfile(ds),
                 "--page",spec(ds)["page"],"--center",1,"--order-plan",plan,"--order-basis",TMP/(ds+".V"),
                 "--order-tables",TMP/"tables","--savebank",bank,"--build-threads",8,"--M",max_m,
                 "--seed",seed,"--pca",rank,"--out",dump,*opts],8)
    meta,*rows = lines(dump)
    check(len(rows)==len(plans)*(2 if verify else 300),tag)
    if verify:
        return len(rows)
    bank_hash = sha(bank)
    selected = {}
    with bank.open("rb") as f:
        for n in sorted(set([512,max_m])):
            f.seek(0)
            selected[n]=hashlib.sha256(f.read(4*meta["d"]*n)).hexdigest()
    record(tag,dict(ds=ds,method="order",seed=seed,plans=plans,bank_sha256=bank_hash,
                    prefixes=selected,meta=meta,**cost),rows)


def ladder(ds, seed, lists=False, verify=False):
    info = spec(ds)
    tag = f"{ds}-{'lists' if lists else 'ladder'}-{seed}"
    if verify:
        tag = "check-"+tag
    plan = OUT/"plans"/tag
    budgets = [10000] if verify else list(PRIMARY if lists else CURVE)
    sizes = (2048,8192) if lists else (info["old_m"],)
    rows = [(m,p) for m in sizes for p in budgets]
    random.Random(seed).shuffle(rows)
    reps = 1 if verify else 4
    plan.write_text("".join(f"{m} 1 1 0 0 {p/1e6}\n"*reps for m,p in rows))
    dump = TMP/"ladder.jsonl"
    bank = TMP/"bank"
    _, cost = run(tag,[ROOT/("stlsh_r31" if verify else "stlsh_r29"),DATA/ds,"--rank",rankfile(ds),
                  "--page",info["page"],"--pca",info["old"],"--center",1,"--lists",2 if lists else 0,
                  "--M",max(sizes),"--seed",seed,"--k",50,"--policy","top","--screen",0,
                  "--levels","64,96,128,192,256,320,384","--route-s",96,"--route-s2",192,
                  "--ladder",info["cuts"],"--alpha",csv(p/1e6 for p in budgets),"--rand",1,
                  "--qthreads",1,"--build-threads",8,"--timing-plan",plan,"--savebank",bank,"--out",dump],8)
    items=iter(lines(dump))
    header=next(items)
    results=[]
    for m,p in rows:
        for rep in range(reps):
            setup=next(items)
            check((setup["M"],setup["alpha"])==(m,p/1e6),setup)
            block=[next(items) for _ in range(100)]
            if rep==0 and not verify:
                continue
            for i,row in enumerate(block):
                check(row["q"]==i and len(set(row["ids"]))==50,tag)
                results.append(dict(plan=f"{m}-{p}",q=i,rep=max(0,rep-1),ms=row["ms"],
                                    ids=row["ids"],raw=row["raw_pages"],index=row["io"]-row["raw_pages"],
                                    stop=row["stop"],used=row["t_used"],radius2=row["radius2"]))
    check(next(items,None) is None,tag)
    if verify or (seed in REG and not lists):
        with gzip.open(ROOT/f"out/r29/runs/{ds}-P-{seed}.jsonl.gz","rt") as src:
            it=map(json.loads,src)
            next(it)
            for mode in it:
                ref=[next(it) for _ in range(100)]
                if mode["M"]==sizes[0] and not mode["screen"] and mode["alpha"]==.01:
                    break
            else:
                raise ValueError(tag)
        matches=[x for x in results if x["plan"].endswith("-10000") and x["rep"]==0]
        check(len(matches)==100,tag)
        for r,old in zip(matches,ref):
            check(r["ids"]==old["ids"] and r["stop"]==old["stop"] and r["raw"]==old["raw_pages"]
                  and r["radius2"]==old["radius2"], (tag,r,old))
    if not verify:
        record(tag,dict(ds=ds,method="lists" if lists else "ladder",seed=seed,meta=header,
                        bank_sha256=sha(bank),**cost),results)

def build_pqr(ds, seed):
    folder = TMP/f"{ds}-pqr-{seed}"
    ready = folder/"info.json"
    if not ready.exists():
        text,cost=run(f"{ds}-build-pqr-{seed}",[sys.executable,"-I",ROOT/"pqr_disk.py","build",
                      DATA/ds,folder,"--seed",seed],8)
        check(load(ready)["seed"]==seed,text)
        cost["sizes"]={p.name:p.stat().st_size for p in folder.iterdir()}
        cost["hashes"]={p.name:sha(p) for p in folder.iterdir()}
        save(OUT/f"{ds}-build-pqr-{seed}.json",cost)


def rotation(ds,seed,scan=0,verify=False):
    method=("pqr","rabitq","estimate")[scan]
    folder=archived(ds) if verify else TMP/f"{ds}-pqr-{seed}"
    tag = ("check-" if verify else "")+f"{ds}-{method}-{seed}"
    d=load(folder/"info.json")["D"]
    m=[0] if scan else ([256,0] if verify else [128,256,0])
    beta=[.01] if scan==2 else ([.01,.001] if verify else [.1,.01,.001,.0001])
    probes=[0] if scan or verify else [0,1,2]
    grid=[(a or d,b,c) for a in m for b in beta for c in probes]
    stats = TMP/"pqr.jsonl"
    stats.write_text("")
    reps=1 if verify else 3
    text,cost=run(tag,[ROOT/"pqr_time_r31","--data",DATA/ds,"--idx",folder,"--passes",reps,
                  "--answers",1,"--beta",csv(beta),"--m1",csv(m),"--nprobe",csv(probes),
                  "--page",spec(ds)["page"],"--scan",scan,"--out",stats,"--warm",int(not verify),
                  "--oracle",int(verify)])
    native=lines(stats)
    check([(r["m1"],r["beta"],r["nprobe"]) for r in native]==grid,tag)
    audit={}
    rows=[]
    for line in text.splitlines():
        mark,i,*v=line.split()
        i=int(i)
        if mark=="AUDIT":
            names=("ranges","clipped","scalar","suffix","exact","filtered","first","tail","raw",
                   "rotation_ms","lookup_ms")
            audit[i,int(v[0])]=dict(zip(names,map(float,v[1:])))
        else:
            check(mark=="R31",line)
            rows.append(dict(plan=str(i),rep=int(v[0]),q=int(v[1]),ms=float(v[2]),
                             checked=int(v[3]),ids=list(map(int,v[4:]))))
    check(len(rows)==len(grid)*100*reps and len(audit)==100*len(grid),tag)
    for r in rows:
        i=int(r["plan"])
        ar=audit[i,r["q"]]
        check(ar["exact"]==r["checked"] and len(set(r["ids"]))==50,tag)
        if r["rep"]==0:
            r["audit"]=ar
    if verify:
        return dict(filtered=sum(x["filtered"] for x in audit.values()),
                    clipped=sum(x["clipped"] for x in audit.values()),queries=len(audit),
                    eps=[r["eps"] for r in native])
    plans={str(i):dict(m=m,beta=b,probe=p) for i,(m,b,p) in enumerate(grid)}
    record(tag,dict(ds=ds,method=method,seed=seed,plans=plans,**cost),rows)


def prepare(ds,fmt):
    if fmt=="none":
        return
    folder=TMP/f"convert-{fmt}"/ds
    marker=folder/"ready.json"
    if marker.exists():
        return
    if fmt in ("disk-r2lsh","disk-vhp"):
        script=ROOT/"baselines"/fmt/("convert.py" if fmt=="disk-r2lsh" else "convert_vhp.py")
        args=[script,DATA/ds,folder]
    else:
        args=[ROOT/"baselines/convert.py",DATA/ds,folder,fmt]
    _,cost=run(f"prep-{ds}-{fmt}",[sys.executable,"-I",*args],8)
    import numpy as np
    q=np.fromfile(DATA/ds/"queries.bin","<f4").reshape(100,-1)
    d=q.shape[1]
    if fmt=="zhao":
        data=np.fromfile(folder/f"{ds}.data_new","<f4",count=200*d,offset=12).reshape(200,d)
        check(np.array_equal(data[100:],q),fmt)
        got=data[:100]
    elif fmt=="detlsh":
        got=np.fromfile(folder/"query.bin","<f4").reshape(100,d)
    elif fmt=="srs":
        got=np.loadtxt(folder/"query.txt",skiprows=1,dtype="<f4")[:,1:]
    else:
        file={"disk-vhp":"queries.fvecs","disk-r2lsh":"query.fvecs","fvecs":f"{ds}.data_all_query"}[fmt]
        got=np.fromfile(folder/file,"<f4").reshape(100,d+1)[:,1:]
    check(np.array_equal(got,q),fmt)
    save(marker,cost)


def pack(tag,ds,method,seed,plans,blocks,cost):
    check(len(blocks)==3*len(plans),(tag,len(blocks),len(plans)))
    rows=[]
    for j,block in enumerate(blocks):
        check([r["q"] for r in block]==list(range(100)),(tag,j,len(block)))
        for r in block:
            rows.append(dict(plan=str(j//3),rep=j%3,**r))
    record(tag,dict(ds=ds,method=method,seed=seed,plans={str(i):p for i,p in enumerate(plans)},**cost),rows)


def parse(text, settings):
    blocks=[[] for _ in settings]
    for line in text.splitlines():
        if "R27 " in line:
            i,q,ms,*ids=line.split("R27 ")[-1].split()
        elif line.startswith("IDS "):
            _,i,q,ms,_,*ids=line.split()
        else:
            continue
        blocks[int(i)].append(dict(q=int(q),ms=float(ms),ids=list(map(int,ids))))
    return blocks


def four(values):
    return [x for x in values for _ in range(4)]


def timed(blocks):
    return [b for i,b in enumerate(blocks) if i%4]


def graphs(ds,seed):
    folder=TMP/"convert-zhao"/ds
    for m,efc in GRAPHS:
        tag=f"{ds}-hnsw-{seed}-{m}-{efc}"
        if done(tag):
            continue
        idx=TMP/"graph"
        exe=ROOT/"hnsw_time_r31"
        _,build=run(tag+"-build",[exe,"build","--data",DATA/ds,"--index",idx,
                          "--M",m,"--efc",efc,"--seed",seed],8)
        efs=[50,64,80,100,128,160,200,256,320,400,512,640,800,1024,1280,1600,2048,3200,6400,12800]
        if seed!=REBUILDS[0]:
            efs.reverse()
        text,cost=run(tag,[exe,"search","--data",DATA/ds,"--index",idx,"--ef",csv(four(efs)),
                            "--passes",1,"--answers",1,"--out","/dev/null"])
        plans=[dict(M=m,efc=efc,ef=e) for e in efs]
        cost.update(build=build,size=idx.stat().st_size)
        pack(tag,ds,"hnsw",seed,plans,timed(parse(text,four(efs))),cost)
        idx.unlink()
    tag=f"{ds}-lshapg-{seed}"
    if done(tag):
        return
    idx=TMP/f"apg-{seed}-{ds}"
    idx.mkdir(exist_ok=True)
    exe=R27/"bin/lshapg"
    prefix=[50,2,18,24,80,.95,.9,0,folder,idx]
    _,build=run(tag+"-build",[exe,ds,0,*prefix,0,"",0,8,seed],8)
    efs=[50,60,80,100,150,200,300,500,800,1200,2000,4000,8000]
    if seed!=REBUILDS[0]:
        efs.reverse()
    dump=TMP/"apg-ids"
    _,cost=run(tag,[exe,ds,1,*prefix,csv(efs),dump,3,1,seed])
    blocks=[[] for _ in four(efs)]
    for line in dump.read_text().splitlines():
        rep,e,q,ms,*ids=line.split()
        blocks[4*efs.index(int(e))+int(rep)].append(dict(q=int(q),ms=float(ms),ids=list(map(int,ids))))
    cost.update(build=build,size=(idx/f"{ds}.index_divGraph").stat().st_size)
    pack(tag,ds,"lshapg",seed,[dict(ef=e) for e in efs],timed(blocks),cost)
    shutil.rmtree(idx)


def winners(ds,m):
    # Freeze the union of round 27 winners by ID and by distance.
    # If a method missed every target, retain its highest recall setting.
    rows=[r for r in lines(R27/"metrics.jsonl") if r["dataset"]==ds and r["method"]==m]
    selected={}
    for suffix in ("","_t"):
        for goal,complete in ((.99,0),(.995,0),(.999,0),(.99,.95)):
            pool=[r for r in rows if r["recall"+suffix]>=goal and r["exact"+suffix]>=complete]
            if pool:
                r=min(pool,key=lambda r:r["ms"])
                selected[r["file"]]=r["setting"]
    if not selected:
        r=max(rows,key=lambda r:(r["recall"],-r["ms"]))
        selected[r["file"]]=r["setting"]
    return list(selected.values())


FORMATS=dict(lshapg="zhao",dblsh="zhao",srs="srs",pmlsh="fvecs",detlsh="detlsh",pdetlsh="detlsh")
for name in ("disk-r2lsh","disk-vhp"):
    FORMATS[name]=name


def pure(ds,m,seed):
    tag=f"{ds}-{m}-{seed}"
    grid=winners(ds,m)
    binary="puffinn64" if ds=="enron" and m=="puffinn" else m
    if m=="scan":
        binary="scan_time_r27"
    exe=(TMP/"bin" if m in ("puffinn","falconnpp") else R27/"bin")/binary
    meta=load(OUT/(ds+".json"))
    n,d=meta["n"],meta["d"]
    folder=TMP/("convert-"+FORMATS.get(m,"none"))/ds
    base=[exe,DATA/ds,n,d]
    if m in ("disk-r2lsh","disk-vhp"):
        return disk_rival(ds,m,seed,grid,folder,exe,n,d,tag)
    if m=="falconnpp":
        sets=sorted(set((p["D"],p["bucketMin"]) for p in grid))
    elif m=="qalsh":
        sets=sorted(set((p["c"],0) for p in grid))
    else:
        sets=[(0,0)]
    for i,(opt,limit) in enumerate(sets):
        label=tag+f"-{i}"
        if done(label):
            continue
        g=grid
        env={"R31_SEED":str(seed)}
        threads=1
        costs={}
        cwd=TMP
        if m=="falconnpp":
            g=[p for p in g if p["D"]==opt]
            args=[*base,*four(p["qProbes"] for p in g)]
            env.update(R27_PROJECTIONS=str(opt),R27_BUCKET=str(limit))
            threads=8
        elif m=="puffinn":
            args=[*base,*four(p["recall"] for p in g)]
            threads=8
        elif m=="qalsh":
            g=[p for p in g if p["c"]==opt]
            args=[*base,*four(p["cap"] for p in g)]
            env.update(R27_C=str(opt))
        elif m=="lccs":
            args=[*base,*four(p["scan"] for p in g)]
            env.update(R27_L="128",R27_WIDTH=str(g[0]["width"]))
        elif m=="dblsh":
            args=[exe,ds,1.5,50,5,10,0,g[0]["R"],*four(p["beta"] for p in g)]
            cwd=folder
        elif m=="pmlsh":
            (TMP/"experiment").mkdir(exist_ok=True)
            c,b,a=[csv(four(p[k] for p in g)) for k in ("c","beta","alpha")]
            args=[exe,ds,n,d,15,c,b,g[0]["R"],a,seed]
            env.update(PMLSH_DATASET_DIR=str(folder))
        elif m in ("detlsh","pdetlsh"):
            threads=8 if m=="pdetlsh" else 1
            args=[exe,"--dataset",folder/"data.bin","--dataset-size",n+100,
                  "--queries",folder/"query.bin","--queries-size",100,"--groundtruth",folder/"gt.bin",
                  "--data-dimensionality",d,"--LSH-dimensionality",16,"--l-size",4,
                  "--leaf-size",g[0]["leaf"],"--sample-size",n//10,"--sample-type",2,"--k-size",50,
                  "--cpu-type",81 if threads==8 else 1,"--queue-number",g[0]["queues"],
                  "--settings",csv(four("1e30:"+str(p["cap"]) for p in g))]
        elif m in ("scan","srs"):
            blocks=[]
            if m=="srs":
                idx=TMP/f"srs-{ds}-{seed}"
                idx.mkdir(exist_ok=True)
                _,costs["build"]=run(label+"-build",[exe,"-I","-d",d,"-i",str(idx)+"/",
                     "-m",6,"-n",n,"-s",folder/"data.bin","-y","b","-e",seed])
                costs["size"]=(idx/"index.bin").stat().st_size
            for j,p in enumerate(four(g)):
                args=[*base,0] if m=="scan" else [exe,"-Q","-g",folder/"gt.txt","-G",folder/"gt_ids.txt",
                     "-q",folder/"query.txt","-i",str(idx)+"/","-k",50,"-c",p["c"],"-r",p["r"],"-t",p["T"]]
                text,cost=run(label+f"-{j}",args)
                blocks+=parse(text,[p])
            pack(label,ds,m,seed,g,timed(blocks),dict(**cost,**costs))
            if m=="srs":
                shutil.rmtree(idx)
            continue
        else:
            raise ValueError(m)
        text,cost=run(label,args,threads,cwd,**env)
        built=re.search(r"(?:R27BUILD |build_s=)([0-9.]+) (?:index_bytes=)?(\d+)",text)
        if built:
            cost.update(build=dict(wall_s=float(built[1])),size=int(built[2]))
        pack(label,ds,m,seed,g,timed(parse(text,four(g))),cost)

def disk_rival(ds,m,seed,grid,folder,exe,n,d,tag):
    if done(tag):
        return
    page=spec(ds)["page"]
    idx=TMP/(tag+"-work")
    idx.mkdir(exist_ok=True)
    link=idx/"recall.txt"
    if not link.exists():
        link.symlink_to(folder/"recall.txt")
    r2=m=="disk-r2lsh"
    params={}
    if r2:
        shared=["-d",d,"-sd",2,"-m",40,"-ring",30,"-of",str(idx)+"/"]
        extra=["-ds",folder/"data.fvecs"]
        queries=folder/"query.fvecs"
    else:
        for p in sorted({.9,*(v["p"] for v in grid)}):
            params[p]=idx/f"params-{p}"
            run(tag+f"-params-{p}",[exe,"-alg",4,"-m",80,"-lambda",84,"-prob",p,
                                    "-pf",params[p],"-seed",seed],cwd=idx)
        shared=["-d",d,"-of",str(idx)+"/","-topk",50]
        extra=["-ds",folder/"base.fvecs","-pf",params[.9]]
        queries=folder/"queries.fvecs"
    _,build=run(tag+"-build",[exe,"-alg",1,"-n",n,"-B",page,"-seed",seed,*extra,*shared],cwd=idx)
    size=sum(p.stat().st_size for p in idx.rglob("*") if p.is_file() and not p.is_symlink())
    blocks=[]
    for j,p in enumerate(four(grid)):
        opts=(["-lam",p["lam"],"-topK",50] if r2 else ["-pf",params[p["p"]],"-tol",p["tol"]])
        dump=idx/f"results{j}"
        _,cost=run(tag+f"-{j}",[exe,"-alg",2,"-qn",100,*shared,"-qs",queries,
                    "-ts",folder/"truth.txt",*opts,"-c",p["c"],"-rf",dump],cwd=idx)
        block=[]
        for line in dump.read_text().splitlines():
            if line.startswith("#"):
                continue
            h,_,pairs=line.partition("|")
            v=h.split()
            ids=v[10:] if r2 else pairs.split()[::2]
            block.append(dict(q=int(v[0]),ms=float(v[8 if r2 else 9])/1000,ids=list(map(int,ids))))
        blocks.append(block)
    pack(tag,ds,m,seed,grid,timed(blocks),dict(**cost,build=build,size=size))
    shutil.rmtree(idx)


def done(tag):
    return (OUT/"raw"/(tag+".gz")).is_file()


def regression():
    tiny=TMP/"tiny"
    fixture=OUT/"plans"/"fixture"
    fixture.write_text("".join(f"tiny{i} count 512 192 1000 64 {i} 0 0\n" for i in (0,1)))
    text,_=run("tiny",[ROOT/"stlsh_r31",tiny,"--rank",tiny/"rank","--center",0,"--check",4,
               "--page",512,"--order-tables",TMP/"tables","--order-plan",fixture,"--M",512,
               "--order-passes",1,"--build-threads",8],8)
    fixture_rows=list(map(json.loads,text.splitlines()))[1:]
    check(len(fixture_rows)==8 and fixture_rows[0]["ids"][0]==0,fixture_rows)
    save(OUT/"fixture.json",fixture_rows)
    for ds in SETS:
        path=OUT/(ds+"-check.json")
        if path.exists():
            continue
        if not (OUT/(ds+"-rank.json")).exists():
            basis(ds)
        verified=0
        for (r,c),plans in grid(ds).items():
            verified+=order(ds,51,r,c,plans,True)
        for seed in REG:
            ladder(ds,seed,verify=True)
        evidence={name:rotation(ds,7,i,True) for i,name in enumerate(("pqr","rabitq"))}
        save(path,dict(scalar_pairs=verified,reverse_pairs=verified,ladder_rows=400,**evidence))


def sweep(ds,regression_only):
    rank=load(OUT/(ds+"-rank.json"))["rank"]
    for seed in REG if regression_only else BANKS:
        actions=list(grid(ds).items())
        if seed%2:
            actions.reverse()
        if seed%2 and not done(f"{ds}-ladder-{seed}"):
            ladder(ds,seed)
        for (r,c),plans in actions:
            if regression_only:
                plans={k:p for k,p in plans.items() if r==rank and not c and p["kind"]=="count"
                       and p["M"]==512 and p["t"]==192 and p["warm"]==64 and not p["fixed"]
                       and not p["pages"] and p["ppm"] in PRIMARY}
            if plans and not done(f"{ds}-order-{seed}-{r}-{int(c)}"):
                order(ds,seed,r,c,plans)
        if not done(f"{ds}-ladder-{seed}"):
            ladder(ds,seed)
        if not regression_only and not done(f"{ds}-lists-{seed}"):
            ladder(ds,seed,lists=True)


def clean(ds,fmt):
    folder=TMP/f"convert-{fmt}"/ds
    if folder.is_dir() and fmt in FORMATS.values():
        shutil.rmtree(folder)


def repeat():
    # Keep the first collection intact. Repeat the whole batch that shared
    # each unstable setting's loaded index, including its stable settings.
    check(load(OUT/"verdicts.json")["W1"][0]=="FAIL","repeat needs a failed timing check")
    folder=OUT/"first"
    folder.mkdir(exist_ok=True)
    if not (folder/"builds.csv").exists():
        for name in ("summary.md","verdicts.json","intervals.csv","builds.csv"):
            shutil.copyfile(OUT/name,folder/name)
    with (folder/"builds.csv").open() as f:
        tags={r["tag"] for r in csvfile.DictReader(f) if float(r["spread"])>.05
              and (r["method"] not in ("order","lists","ladder") or int(r["seed"]) in BANKS)}
    for tag in sorted(tags):
        path=OUT/"raw"/(tag+".gz")
        if not (folder/path.name).exists():
            path.rename(folder/path.name)


def main(action,*args):
    for sub in ("logs","plans","raw"):
        (OUT/sub).mkdir(exist_ok=True)
    if action=="inputs":
        inputs()
    elif action=="repeat":
        repeat()
    elif action=="check":
        regression()
    elif action=="prepare":
        ds=args[0]
        for fmt in set(args[1:]):
            prepare(ds,fmt)
    elif action=="pqr-build":
        for seed in REBUILDS:
            build_pqr(args[0],seed)
    elif action=="compare":
        ds=args[0]
        for seed in REBUILDS:
            for scan,method in enumerate(("pqr","rabitq","estimate")):
                if not done(f"{ds}-{method}-{seed}"):
                    rotation(ds,seed,scan)
            graphs(ds,seed)
        pure(ds,"scan",0)
    elif action=="lsh":
        ds=args[0]
        for m in args[1:]:
            seeds={"pmlsh":[1,73],"srs":[1000,73],"falconnpp":[27,73],"puffinn":[27,73],
                   "disk-r2lsh":[1,73],"disk-vhp":[1,73]}.get(m,[0])
            for seed in seeds:
                pure(ds,m,seed)
        for fmt in set(FORMATS.get(m,"none") for m in args[1:]):
            clean(ds,fmt)
    elif action in ("reg","sweep"):
        sweep(args[0],action=="reg")
    else:
        raise ValueError(action)


if __name__=="__main__":
    main(*sys.argv[1:])
