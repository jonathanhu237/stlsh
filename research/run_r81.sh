#!/usr/bin/env bash
# Round 81 (README, round 81): 384 signs chosen among 4,096 directions instead of 2,048. An exclusive job on Centaurus, tuning queries.
#   bash run_r81.sh gate [dependency]
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
tag=r81
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=$tag-$job-$src-$1 status; shift; log "$name"; status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r81.sh inside "$@"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
case ${1:-} in
  inside) shift; exec "$@" ;;
  gate)
    jid=$(sbatch --parsable -J stlsh-r81-gate ${2:+--dependency="$2"} --exclusive -c 22 --mem 100G -t 3:00:00 -o "out/diag/stlsh-r81-gate-%j.log" --wrap "bash run_r81.sh job")
    sudo -n scontrol update jobid="$jid" nice=-9300 || true
    echo "$jid" ;;
  job)
    job=${SLURM_JOB_ID:?}
    mkdir -p out/r81/raw out/diag/r81/tables
    scontrol show job "$job" > "out/r81/alloc-$job.txt"; grep -q "OverSubscribe=NO" "out/r81/alloc-$job.txt"
    for p in 10000 1000; do cp out/diag/r74/tables/count{192,384}-$p.{bin,ref} out/diag/r74/tables/depth192-$p.txt out/diag/r81/tables/; done  # depth384 of 4,096 is already there
    [[ ! -e out/diag/r74/tables/enclosures.f64 ]] || cp out/diag/r74/tables/enclosures.f64 out/diag/r81/tables/
    src=all
    run build bash -c 'cd src81; g++ -std=c++17 -O3 -DNDEBUG -march=native -fopenmp -I/usr/include/eigen3 stlsh.cc -o stlsh_r81 -lmvec'
    sha256sum r81.py r74_visit.py run_r81.sh slurm_run.sh src78/stlsh_r78 src81/stlsh.cc src81/order33.h src81/consult/r31/order.h src81/stlsh_r81 \
      out/diag/r81/tables/*-{10000,1000}.* > "out/r81/sources-$job.sha256"
    for step in run check; do
      for src in gist1m t2i1m laion1m coco imagenet1m; do
        case $src in  # the tuning queries of round 74, never those of the main tables. GIST1M has one set of queries.
          gist1m) data=gist1m-q1000 page=16384 ;;
          t2i1m) data=t2i1m-val-q1000 page=4096 ;;
          laion1m) data=laion1m-learn-q1000 page=8192 ;;
          coco) data=coco-learn-q1000 page=16384 ;;
          imagenet1m) data=imagenet1m-learn-q1000 page=16384 ;;
        esac
        old=/s/out/diag/r74/tables; [[ $step == run ]] || old=
        run "$step" python3 -I r81.py "$step" "$src" "/s/out/data/$data" "$page" $old /s/out/diag/r81/tables /s/out/diag/r81
      done
    done
    python3 -I r81.py score > out/r81/gate.md
    cat out/r81/gate.md >&2
    sha256sum -c --quiet "out/r81/sources-$job.sha256"
    log done ;;
  *) echo "usage: bash run_r81.sh gate [dependency]" >&2; exit 2 ;;
esac
