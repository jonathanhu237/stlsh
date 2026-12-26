#!/usr/bin/env bash
# Round 83: the timed ablation of the guaranteed mode with the design of round 81 (README, round 83; r83.py). One exclusive job on Centaurus.
#   bash run_r83.sh submit "<sets>" [dependency]     of gist1m t2i1m laion1m coco imagenet1m
#   bash run_r83.sh aquila                           every arm on 100 queries of LAION against the scalar reference, untimed
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
tag=r83
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=$tag-$job-$src-$1 status; shift; log "$name"; status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r83.sh inside python3 -I r83.py "$@"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
case ${1:-} in
  inside) shift; exec "$@" ;;
  submit)
    jid=$(sbatch --parsable -J stlsh-r83 ${3:+--dependency="$3"} --exclusive -c 22 --mem 100G -t 9:00:00 -o "out/diag/stlsh-r83-%j.log" --wrap "bash run_r83.sh job $2")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  aquila)
    sbatch --parsable -J stlsh-r83-arms -c 20 --mem 40G -t 4:00:00 -o "$HOME/logs/%x-%j.out" --wrap "bash run_r83.sh aquila-job" ;;
  aquila-job)
    export STLSH_EXE=$PWD/src81/stlsh_r81 R83_OUT=$PWD/out/diag/r83/check R83_TABLES=$PWD/out/diag/r83/check-tables
    grep -v stlsh_r81 src81/sources.sha256 | sha256sum -c --quiet
    py="$HOME/venvs/stlsh/bin/python -I" W=$PWD/out/diag/r83/orders
    mkdir -p "$W"; $py r83.py tables
    $py r74_order.py make 1000348 "$W"
    $py r83.py run laion1m /data/stlsh/datasets/r79/laion1m-q100 8192 "$PWD/out/diag/r83/basis/laion1m-pca" "$PWD/out/rank/rank-laion1m.bin" "$W"
    $py r83.py table laion1m ;;
  job)
    job=${SLURM_JOB_ID:?} src=all; shift
    mkdir -p out/r83/raw out/diag/r83
    scontrol show job "$job" > "out/r83/alloc-$job.txt"; grep -q "OverSubscribe=NO" "out/r83/alloc-$job.txt"
    sha256sum -c --quiet src81/sources.sha256
    [[ -x src81/stlsh_r81 ]]
    run tables tables
    sha256sum r83.py r75.py r74_visit.py r74_order.py run_r83.sh slurm_run.sh src81/stlsh_r81 out/diag/r83/tables*/* > "out/r83/sources-$job.sha256"
    for src in "$@"; do
      case $src in
        gist1m) data=gist1m-q1000 page=16384 row=gist1m ;;
        t2i1m) data=t2i1m-anchor-q1000 page=4096 row=t2i1m-id ;;
        laion1m) data=laion1m-test-q1000 page=8192 row=laion1m ;;
        coco) data=coco-ood-q1000 page=16384 row=coco ;;
        imagenet1m) data=imagenet1m-ood-q1000 page=16384 row=imagenet1m ;;
        *) exit 2 ;;
      esac
      n=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["num_points_in_base"])' "out/data/$data/metadata.json")
      [[ -e out/diag/r74/rank-id-$n.bin ]]
      run arms run "$src" "/s/out/data/$data" "$page" "/s/out/diag/r54/$src-pca" "/s/out/rank/rank-$row.bin" /s/out/diag/r74
      (run table table) || log "SUMMARY FAILED $src"
      sed -n '/^## alpha = 0.01, time/,/^## alpha = 0.01, rows/p' out/r83/summary.md >&2 || true
    done
    sha256sum -c --quiet "out/r83/sources-$job.sha256"
    log done ;;
  *) echo "usage: bash run_r83.sh submit \"<sets>\" [dependency] | aquila" >&2; exit 2 ;;
esac
