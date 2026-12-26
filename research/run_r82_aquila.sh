#!/usr/bin/env bash
# Round 82 on aquila (untimed): the calibration of the design of round 81 (r82_calib.py) and the depth tables of the ablation.
#   bash run_r82_aquila.sh calib [dependency]
set -euo pipefail
cd ~/code/stlsh/research
export STLSH_EXE=$PWD/src81/stlsh_r81 STLSH_DATA=/data/stlsh/datasets STLSH_NL=/data/stlsh/datasets/next-lsh
py="$HOME/venvs/stlsh/bin/python -I"
sub() { local name=$1; shift; sbatch --parsable -J "stlsh-r82-$name" -o "$HOME/logs/%x-%A_%a.out" "$@"; }
case ${1:-} in
  sources) grep -v stlsh_r81 src81/sources.sha256 | sha256sum -c --quiet ;;  # the program is built here, only the sources match
  calib)
    T=out/diag/r81/tables
    for p in 50000 10000 5000 1000; do cp out/diag/r74/tables/count{192,384}-$p.{bin,ref} out/diag/r74/tables/depth192-$p.txt $T/; [[ -s $T/depth384-$p.txt ]]; done
    [[ ! -e out/diag/r74/tables/enclosures.f64 ]] || cp out/diag/r74/tables/enclosures.f64 $T/
    sub calib ${2:+--dependency="$2"} --array=0-19%5 -c 10 --mem 24G -t 6:00:00 --wrap "bash run_r82_aquila.sh task laion1m 5"   # seeds 8201 to 8300
    sub calibgist ${2:+--dependency="$2"} --array=0-9%3 -c 10 --mem 24G -t 6:00:00 --wrap "bash run_r82_aquila.sh task gist384 5" ;;  # seeds 8201 to 8250
  task)
    bash run_r82_aquila.sh sources
    first=$((8201 + SLURM_ARRAY_TASK_ID * $3))
    $py r82_calib.py calib "$2" "$first" "$((first + $3 - 1))"
    echo "$(date -u +%FT%TZ) $2 $first done" ;;
  *) echo "usage: bash run_r82_aquila.sh calib [dependency]" >&2; exit 2 ;;
esac
