#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == job ]]; then
  cd "$HOME/code/stlsh/research"
else
  cd "$(dirname "$0")"
fi
root=out/r27
mkdir -p "$root"/{logs,raw,results,work}
mode=${1:?use build, run, evaluate, verify or summary}
shift
submit() {
  local tag=$1
  shift
  local limit=12:00:00
  if [[ $mode != run ]]; then limit=00:20:00; fi
  sbatch --parsable -J "stlsh-r27-$tag" -t "$limit" -o "$root/logs/%x-%j.log" "$@"
}
case $mode in
  build) for m in "$@"; do submit "build-$m" -c 2 --mem 10G slurm_run.sh --r27 bash baselines/r27/build.sh "$m"; done ;;
  run)
    method=${1:?method}
    shift
    if [[ $# == 0 ]]; then set -- mnist enron trevi p53; fi
    for ds in "$@"; do
      [[ $ds =~ ^(mnist|enron|trevi|p53)$ ]]
      submit "$method-$ds" -c 8 --hint=nomultithread --mem 32G run_r27.sh job "$method" "$ds"
    done ;;
  job)
    m=$1 ds=$2
    used=$(df --output=pcent / | tail -1 | tr -dc '0-9')
    ((used < 79)) || { echo "NVMe too full for a new index"; exit 1; }
    case $m in
      lccs|pqr|srs|detlsh|pdetlsh|lshapg|pmlsh|dblsh|disk-r2lsh|disk-vhp)
        bash slurm_py.sh --r27 baselines/r27/prepare.py "$m" "$ds" ;;
    esac
    bash slurm_run.sh --r27 python3 -I baselines/r27/run.py "$m" "$ds"
    ;;
  evaluate) submit evaluate -c 2 --mem 10G slurm_py.sh --r27 eval_r27.py "$@" ;;
  verify) submit verify -c 2 --mem 10G slurm_py.sh --r27 eval_r27.py --verify "$@" ;;
  summary) submit summary -c 2 --mem 4G slurm_py.sh --r27 summarize_r27.py "$@" ;;
  *) exit 2 ;;
esac
