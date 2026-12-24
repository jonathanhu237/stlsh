#!/usr/bin/env bash
# Round 75: the timed ablation of the guaranteed mode (README, round 75; r75.py). One exclusive job on Centaurus.
#   bash run_r75.sh submit "<sets>"     of mnist enron gist1m t2i1m laion1m coco imagenet1m
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
tag=r75
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=$tag-$job-$src-$1 status; shift; log "$name"; status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r75.sh inside "$@"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
case ${1:-} in
  inside) shift; exec "$@" ;;
  submit)
    jid=$(sbatch --parsable -J stlsh-r75 --exclusive -c 22 --mem 100G -t 6:00:00 -o "out/diag/stlsh-r75-%j.log" --wrap "bash run_r75.sh job $2")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  job)
    job=${SLURM_JOB_ID:?}; shift
    T=out/diag/r75/tables
    mkdir -p out/r75/raw $T $T-m4096
    scontrol show job "$job" > "out/r75/alloc-$job.txt"; grep -q "OverSubscribe=NO" "out/r75/alloc-$job.txt"
    sha256sum -c --quiet src78/sources.sha256
    [[ -x src78/stlsh_r78 ]]
    for p in 1000 10000; do  # copies: a link of the host has no target in the container
      cp out/diag/r74/tables/{count,depth}{192,384}-$p.* out/diag/r50/tables/{ord,kl,hoeff}192-$p.* out/diag/r79/tables/{ord,kl,hoeff}384-$p.* $T/
      cp out/diag/r74/tables/count{192,384}-$p.* out/diag/r75/depth-m4096/depth192-$p.txt out/diag/r79/depth-m4096/depth384-$p.txt $T-m4096/
    done
    sha256sum r75.py r74_visit.py r74_order.py run_r75.sh slurm_run.sh src78/stlsh_r78 $T/* $T-m4096/* > "out/r75/sources-$job.sha256"
    for src in "$@"; do
      banks=401,402 passes=2 m=2048 pca=0
      case $src in
        mnist) data=/data/mnist page=8192 row=mnist m=512 ;;
        enron) data=/data/enron page=32768 row=enron m=512 pca=16 ;;
        gist1m) data=/s/out/data/gist1m-q1000 page=16384 row=gist1m ;;
        t2i1m) data=/s/out/data/t2i1m-anchor-q1000 page=4096 row=t2i1m-id ;;
        laion1m) data=/s/out/data/laion1m-test-q1000 page=8192 row=laion1m ;;
        coco) data=/s/out/data/coco-ood-q1000 page=16384 row=coco ;;
        imagenet1m) data=/s/out/data/imagenet1m-ood-q1000 page=16384 row=imagenet1m ;;
        *) exit 2 ;;
      esac
      [[ $m == 2048 ]] || { banks=401,402,403,404; passes=10; }  # 100 queries
      host=${data/#\/s\//}; host=${host/#\/data/$HOME/datasets/qalsh-h}
      n=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["num_points_in_base"])' "$host/metadata.json")
      [[ -e out/diag/r74/rank-id-$n.bin ]] || run make python3 -I r74_order.py make "$n" /s/out/diag/r74
      run arms env STLSH_EXE=/s/src78/stlsh_r78 TS=192,384 VISIT_OUT=/s/out/r75/raw python3 -I r74_visit.py run "$src" "$data" "$page" "/s/out/diag/r54/$src-pca" "/s/$T" "$banks" \
        "/s/out/rank/rank-$row.bin" /s/out/diag/r74 "$pca" "$m" 2 "$passes" "$(python3 r75.py arms "$src")" 10000,1000
      run table python3 -I r75.py table
      sed -n '/^## alpha = 0.01/,/^Rows/p' out/r75/summary.md >&2
    done
    sha256sum -c --quiet "out/r75/sources-$job.sha256"
    log done ;;
  *) echo "usage: bash run_r75.sh submit \"<sets>\"" >&2; exit 2 ;;
esac
