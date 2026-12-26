#!/usr/bin/env bash
# Round 80: the rivals of one source of the main tables again (README, round 80; r80.py). One exclusive job, about 3.2 h for LAION.
#   bash run_r80.sh submit <source> [dependency]
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
tag=r80
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=$tag-$job-$src-$1 status; shift; log "$name"; status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r80.sh inside python3 -I r80.py "$@"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
py() { local name=$tag-$job-$src-$1; shift; log "$name"; MEM="out/diag/diag-$name.mem" bash slurm_py.sh "$@" > "out/diag/diag-$name.out" 2>&1 || fail "out/diag/diag-$name.out"; }
case ${1:-} in
  inside) shift; exec "$@" ;;
  submit)
    ! compgen -G "out/r34/raw/$2-r80-*" > /dev/null || { echo "outputs of $2-r80 present" >&2; exit 1; }
    jid=$(sbatch --parsable ${3:+--dependency="$3"} -J "stlsh-r80-$2" --exclusive -c 22 --mem 100G -t 6:00:00 -o "out/diag/stlsh-r80-$2-%j.log" --wrap "bash run_r80.sh job $2")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  job)
    job=${SLURM_JOB_ID:?} src=$2
    mkdir -p out/r80 out/r54/anchors out/diag/r54 out/r34/raw out/r34/logs
    scontrol show job "$job" > "out/r80/alloc-$job.txt"; grep -q "OverSubscribe=NO" "out/r80/alloc-$job.txt"
    trap 'log swap out, not finished; bash swap_r70.sh out "$src" >&2' EXIT  # a failed job must not fill the disk for the next one
    log swap in; bash swap_r70.sh in "$src" >&2
    [[ $(df --output=pcent / | tail -1 | tr -dc '0-9') -le 80 ]]
    sha256sum -c --quiet src78/sources.sha256
    export HUGE=1
    run setup setup "$src"
    sha256sum r80.py run_r80.sh r79.py r73.py r70.py r70_tq.py r54.py r59.py r43.py r44.py r35.py r34.py r32.py r31.py r34_lib.py r34_ads.py summarize_r34.py summarize_r54.py \
      swap_r70.sh slurm_run.sh slurm_py.sh cg_sample.sh src78/stlsh_r78 hnsw_time_r31 pqr_time_r31 > "out/r80/sources-$job.sha256"
    run rule rule "$src"
    run anchor-start anchor "$src" start
    blocks=$(python3 -c 'import random; b = ["hnsw32", "hnsw64", "pqr", "symqg", "ivf5", "ivf9", "ivfraw", "faiss", "tq2", "tq4", "ads-hnsw", "ads-ivf"]; random.Random(80).shuffle(b); print(*b)')
    log "order: $blocks"
    for b in $blocks; do
      case $b in
        hnsw*) run "$b" hnsw "$src" "${b#hnsw}" ;;
        pqr) run pqr pqr "$src" ;;
        symqg) py symqg r80.py lib "$src" rabitq-symqg-raw ;;
        ivf5|ivf9|ivfraw) py "$b" r80.py lib "$src" "rabitq-ivf-${b#ivf}" ;;
        faiss) py faiss r80.py lib "$src" faiss-ivfpqfs ;;
        tq*) py "$b" r80.py lib "$src" "tq-${b#tq}" ;;
        ads-hnsw) py ads-hnsw r34_ads.py search "$src-$tag" hnsw-ads 2.1 ;;
        ads-ivf) for e in 2.1 3.0 4.0; do py "ads-ivf-$e" r34_ads.py search "$src-$tag" ivf "$e"; done ;;
      esac
    done
    run anchor-end anchor "$src" end
    sha256sum -c --quiet "out/r80/sources-$job.sha256"
    py summary r80.py summary "$src"
    trap - EXIT
    log swap out; bash swap_r70.sh out "$src" >&2
    log done ;;
  *) echo "usage: bash run_r80.sh submit <source> [dependency]" >&2; exit 2 ;;
esac
