#!/usr/bin/env bash
# Round 84: the ablation rows that changed more than one part, measured again (README, round 84; r84.py). One exclusive job on Centaurus.
#   bash run_r84.sh submit "<sets>" [dependency]     of gist1m t2i1m laion1m coco imagenet1m mnist enron
#   bash run_r84.sh aquila                           every arm on LAION (100 queries), MNIST and Enron against the scalar reference, untimed
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
tag=r84
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=$tag-$job-$src-$1 status; shift; log "$name"; status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r84.sh inside python3 -I r84.py "$@"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
case ${1:-} in
  inside) shift; exec "$@" ;;
  submit)
    jid=$(sbatch --parsable -J stlsh-r84 ${3:+--dependency="$3"} --exclusive -c 22 --mem 100G -t 3:00:00 -o "out/diag/stlsh-r84-%j.log" --wrap "bash run_r84.sh job $2")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  aquila)
    sbatch --parsable -J stlsh-r84-arms -c 20 --mem 40G -t 2:00:00 -o "$HOME/logs/%x-%j.out" --wrap "bash run_r84.sh aquila-job" ;;
  aquila-job)
    export STLSH_EXE=$PWD/src81/stlsh_r81 R84_OUT=$PWD/out/diag/r84/check R84_TABLES=$PWD/out/diag/r83/check-tables/tables R84_WORK=$PWD/out/diag/r84/work
    grep -v stlsh_r81 src81/sources.sha256 | sha256sum -c --quiet
    py="$HOME/venvs/stlsh/bin/python -I" D=/data/stlsh/datasets
    $py r84.py run laion1m $D/r79/laion1m-q100 8192 "$PWD/out/diag/r83/basis/laion1m-pca"
    $py r84.py run mnist $D/mnist 8192 "$PWD/out/diag/r84/basis/mnist-pca"
    $py r84.py run enron $D/enron 32768 "$PWD/out/diag/r84/basis/enron-pca"
    echo done ;;
  job)
    job=${SLURM_JOB_ID:?} src=all; shift
    mkdir -p out/r84/raw out/diag/r84
    scontrol show job "$job" > "out/r84/alloc-$job.txt"; grep -q "OverSubscribe=NO" "out/r84/alloc-$job.txt"
    sha256sum -c --quiet src81/sources.sha256
    [[ -x src81/stlsh_r81 ]]
    sha256sum r84.py r83.py r75.py run_r84.sh slurm_run.sh src81/stlsh_r81 out/diag/r83/tables/* > "out/r84/sources-$job.sha256"
    for src in "$@"; do
      case $src in
        mnist) data=/data/mnist page=8192 ;;
        enron) data=/data/enron page=32768 ;;
        gist1m) data=/s/out/data/gist1m-q1000 page=16384 ;;
        t2i1m) data=/s/out/data/t2i1m-anchor-q1000 page=4096 ;;
        laion1m) data=/s/out/data/laion1m-test-q1000 page=8192 ;;
        coco) data=/s/out/data/coco-ood-q1000 page=16384 ;;
        imagenet1m) data=/s/out/data/imagenet1m-ood-q1000 page=16384 ;;
        *) exit 2 ;;
      esac
      run arms run "$src" "$data" "$page" "/s/out/diag/r54/$src-pca"
      (run table table) || log "SUMMARY FAILED $src"
      sed -n '/^## alpha = 0.01, time/,/^## alpha = 0.01, rows/p' out/r84/summary.md >&2 || true
    done
    sha256sum -c --quiet "out/r84/sources-$job.sha256"
    log done ;;
  *) echo "usage: bash run_r84.sh submit \"<sets>\" [dependency] | aquila" >&2; exit 2 ;;
esac
