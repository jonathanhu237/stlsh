#!/usr/bin/env bash
# Round 76, one cell again (r76_again.py): TurboQuant's build time on one source, twice, in an exclusive job of a few minutes.
#   bash run_r76_again.sh submit <source> [dependency]
set -euo pipefail
cd ~/code/stlsh/research
case ${1:-} in
  submit)
    jid=$(sbatch --parsable -J stlsh-r76-again ${3:+--dependency="$3"} --exclusive -c 22 --mem 100G -t 0:30:00 -o "out/diag/stlsh-r76-again-%j.log" --wrap "bash run_r76_again.sh job $2")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  job)
    job=${SLURM_JOB_ID:?}
    echo "$(date -u +%FT%TZ) start" >&2
    MEM="out/diag/diag-r76-again-$job.mem" bash slurm_py.sh r76_again.py "$2" > "out/diag/diag-r76-again-$job.out" 2>&1 || { tail -n 40 "out/diag/diag-r76-again-$job.out" >&2; exit 1; }
    cat "out/diag/diag-r76-again-$job.out" >&2
    echo "$(date -u +%FT%TZ) done" >&2 ;;
  *) echo "usage: bash run_r76_again.sh submit <source> [dependency]" >&2; exit 2 ;;
esac
