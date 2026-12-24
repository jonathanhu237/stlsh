#!/usr/bin/env bash
# Round 76: build time and index size of every method, one exclusive job (r76.py; README, round 76). About 2.5 h for all five sources.
#   bash run_r76.sh submit "<sources>"
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=r76-$job-$src-$1 status; log "$name"; status=$(bash slurm_run.sh "$name" run_r76.sh inside python3 -I r76.py "$1" "$src"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
py() { local name=r76-$job-$src-$1; shift; log "$name"; MEM="out/diag/diag-$name.mem" bash slurm_py.sh r76.py "$@" > "out/diag/diag-$name.out" 2>&1 || fail "out/diag/diag-$name.out"; }
case ${1:-} in
  inside) shift; exec "$@" ;;
  submit)
    jid=$(sbatch --parsable -J stlsh-r76-build --exclusive -c 22 --mem 100G -t 6:00:00 -o "out/diag/stlsh-r76-build-%j.log" --wrap "bash run_r76.sh job '$2'")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  job)
    job=${SLURM_JOB_ID:?}
    mkdir -p out/r76/raw out/r34/logs
    scontrol show job "$job" > "out/r76/alloc-$job.txt"; grep -q "OverSubscribe=NO" "out/r76/alloc-$job.txt"
    sha256sum -c --quiet src74/sources.sha256
    sha256sum r76.py run_r76.sh r73.py r70.py r70_tq.py r54.py r34.py r32.py r34_lib.py r34_ads.py pqr_disk.py slurm_run.sh slurm_py.sh src74/stlsh_r74 fast/fast7 \
      hnsw_time_r31 out/diag/r34/ads/ads_ivf out/diag/r34/ads/ads_hnsw > "out/r76/sources-$job.sha256"
    for src in $2; do
      [[ $(df --output=pcent / | tail -1 | tr -dc '0-9') -le 79 ]]  # one source needs under 10 GB (1%) at a time
      run setup; run ours; run fast; run hnsw
      py pqr pqr "$src"
      for c in rabitq-symqg-raw rabitq-ivf-raw faiss-ivfpqfs; do py "$c" lib "$src" "$c"; done
      py tq tq "$src"
      py ads ads "$src"
    done
    sha256sum -c --quiet "out/r76/sources-$job.sha256"
    src=all; py table table
    log done ;;
  *) echo "usage: bash run_r76.sh submit \"<sources>\"" >&2; exit 2 ;;
esac
