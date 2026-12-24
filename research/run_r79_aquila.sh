#!/usr/bin/env bash
# Round 79 on aquila (untimed): the final program against the scalar reference on LAION, its calibration (r79_calib.py), and the
# threshold tables of the ablation's other tests for 384 signs.
#   bash run_r79_aquila.sh check | calib [dependency] | tables | arms | small-arms
set -euo pipefail
cd ~/code/stlsh/research
export STLSH_EXE=$PWD/src78/stlsh_r78 STLSH_DATA=/data/stlsh/datasets STLSH_NL=/data/stlsh/datasets/next-lsh
py="$HOME/venvs/stlsh/bin/python -I"
sub() { local name=$1; shift; sbatch --parsable -J "stlsh-r79-$name" -o "$HOME/logs/%x-%A_%a.out" "$@"; }
case ${1:-} in
  check) sub check -c 20 --mem 40G -t 1:00:00 --wrap "bash run_r79_aquila.sh sources && (cd /data/stlsh/datasets/r79 && sha256sum -c --quiet laion.sha256) && $py r79_calib.py data && $py r79_calib.py check $PWD/out/diag/r79/check" ;;
  sources) grep -v stlsh_r78 src78/sources.sha256 | sha256sum -c --quiet ;;  # the program is built here, only the sources match
  calib)
    sub calib ${2:+--dependency="$2"} --array=0-19%5 -c 10 --mem 24G -t 6:00:00 --wrap "bash run_r79_aquila.sh task laion1m 5"   # seeds 7901 to 8000
    sub calibgist ${2:+--dependency="$2"} --array=0-9%3 -c 10 --mem 24G -t 6:00:00 --wrap "bash run_r79_aquila.sh task gist384 5" ;;  # seeds 7901 to 7950
  task)
    bash run_r79_aquila.sh sources
    first=$((7901 + SLURM_ARRAY_TASK_ID * $3))
    $py r79_calib.py calib "$2" "$first" "$((first + $3 - 1))"
    echo "$(date -u +%FT%TZ) $2 $first done" ;;
  tables)
    sub tables -c 20 --mem 40G -t 2:00:00 --wrap "mkdir -p out/diag/r79/tables && g++ -std=c++17 -O2 -fopenmp consult/r74/table.cc -o consult/r74/table74 /usr/lib/x86_64-linux-gnu/libmpfr.so.6 && OMP_NUM_THREADS=20 consult/r74/table74 out/diag/r79/tables 192 ord192 384 ord384 hoeff384 kl384" ;;
  arms)  # the arms of the ablation on LAION, 3 queries per level against the scalar reference, three groups at a time
    IFS=, read -r -a all <<< "$(python3 r75.py arms laion1m)"
    for g in 0 1 2; do
      part=; for i in "${!all[@]}"; do (( i % 3 == g )) && part+=,${all[i]}; done
      sub "arms$g" -c 16 --mem 40G -t 3:00:00 --wrap "bash run_r79_aquila.sh arm-task $g ${part#,}"
    done ;;
  small-arms)  # the arms of the ablation on the two small sets, 5 queries per level against the scalar reference
    for ds in mnist enron; do sub "arms-$ds" -c 10 --mem 16G -t 1:00:00 --wrap "bash run_r79_aquila.sh small-task $ds"; done ;;
  small-task)
    bash run_r79_aquila.sh sources
    ds=$2 W=$PWD/out/diag/r79/arms-$2 T=$PWD/out/diag/r79/arm-tables-$2 page=8192 pca=0
    [[ $ds != enron ]] || { page=32768; pca=16; }
    mkdir -p "$W" "$T"
    cp out/diag/r79/pca/* "$W/"
    for p in 10000 1000; do cp out/diag/r74/tables/{count,depth}192-$p.* out/diag/r50/tables/{ord,kl,hoeff}192-$p.* "$T/"; done
    n=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["num_points_in_base"])' "$STLSH_DATA/$ds/metadata.json")
    $py r74_order.py make "$n" "$W"
    VISIT_OUT=$PWD/out/r79/arms $py r74_visit.py run "$ds" "$STLSH_DATA/$ds" "$page" "$W/$ds-pca" "$T" 7441 "$PWD/out/rank/rank-$ds.bin" "$W" "$pca" 512 5 1 "$(python3 r75.py arms "$ds")" 10000,1000 ;;
  arm-task)
    bash run_r79_aquila.sh sources
    W=$PWD/out/diag/r79/arms-$2 T=$PWD/out/diag/r79/arm-tables-$2
    mkdir -p "$W" "$T" "$T-m4096"
    for p in 10000 1000; do
      cp out/diag/r74/tables/{count,depth}{192,384}-$p.* out/diag/r50/tables/{ord,kl,hoeff}192-$p.* out/diag/r79/tables/{ord,kl,hoeff}384-$p.* "$T/"
      cp out/diag/r74/tables/count{192,384}-$p.* out/diag/r75/depth-m4096/depth192-$p.txt out/diag/r79/depth-m4096/depth384-$p.txt "$T-m4096/"
    done
    [[ $3 != *@id* ]] || $py r74_order.py make 1000348 "$W"
    TS=192,384 VISIT_OUT=$PWD/out/r79/arms $py r74_visit.py run laion1m /data/stlsh/datasets/r79/laion1m-q100 8192 "$W/laion-pca" "$T" 7441 "$PWD/out/rank/rank-laion1m.bin" "$W" 0 2048 3 1 "$3" 10000,1000 ;;
  *) echo "usage: bash run_r79_aquila.sh check|calib|tables|arms|small-arms" >&2; exit 2 ;;
esac
