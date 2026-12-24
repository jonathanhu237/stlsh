#!/usr/bin/env bash
# Round 77: our rows in the tables of the small sets, of the LSH methods and of other k (r77.py; README, round 77). One exclusive job, under 1 h.
#   bash run_r77.sh submit
#   bash run_r77.sh submit-small [dependency] [sets]    the small sets with their rivals in one job, huge pages for all (r77_small.py), about 1.5 h.
#       With [sets] only those are measured again: their old records move to out/r77/before-<job>/
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=r77-$job-$1 status; shift; log "$name"; status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r77.sh inside python3 -I r77.py "$@"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
case ${1:-} in
  inside) shift; exec "$@" ;;
  submit)
    jid=$(sbatch --parsable -J stlsh-r77 --exclusive -c 22 --mem 100G -t 3:00:00 -o "out/diag/stlsh-r77-%j.log" --wrap "bash run_r77.sh job")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  job)
    job=${SLURM_JOB_ID:?} banks=401,402,403,404
    mkdir -p out/r77/raw
    scontrol show job "$job" > "out/r77/alloc-$job.txt"; grep -q "OverSubscribe=NO" "out/r77/alloc-$job.txt"
    sha256sum -c --quiet src74/sources.sha256; sha256sum -c --quiet src54/sources.sha256
    sha256sum r77.py run_r77.sh r73.py r59.py r54.py r42.py r34.py r32.py slurm_run.sh slurm_py.sh src74/stlsh_r74 src54/stlsh_r54 out/diag/r59/tables/* > "out/r77/sources-$job.sha256"
    export HUGE=0  # as when the rivals of these two tables were timed
    for s in mnist enron trevi p53; do
      run "$s-old" old "$s"
      run "$s" small "$s" 401,402,403,404,405,406,407,408,409,410,411,412
    done
    run gist1m-old old gist1m
    run gist1m-first first $banks
    export HUGE=1
    for k in 10 100 1 50 20; do run "k$k" k "$k" $banks; done
    sha256sum -c --quiet "out/r77/sources-$job.sha256"
    log table; bash slurm_py.sh r77.py table > "out/diag/diag-r77-$job-table.out" 2>&1 || fail "out/diag/diag-r77-$job-table.out"
    log done ;;
  submit-small)
    jid=$(sbatch --parsable ${2:+--dependency="$2"} -J stlsh-r77-small --exclusive -c 22 --mem 100G -t 4:00:00 -o "out/diag/stlsh-r77-small-%j.log" --wrap "bash run_r77.sh job-small ${3:-}")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  job-small)
    job=${SLURM_JOB_ID:?}
    export HUGE=1
    shift; again=$#; [[ $again -gt 0 ]] || set -- mnist enron trevi p53
    mkdir -p out/r77/small out/r77/anchors out/diag/r77/small
    if [[ $again -gt 0 ]]; then
      for s in "$@"; do for d in small small/raw small/logs small/plans anchors; do
        mkdir -p "out/r77/before-$job/$d"; find "out/r77/$d" -maxdepth 1 -type f -name "$s*" -exec mv {} "out/r77/before-$job/$d/" \;
      done; done
    fi
    scontrol show job "$job" > "out/r77/alloc-$job.txt"; grep -q "OverSubscribe=NO" "out/r77/alloc-$job.txt"
    sha256sum -c --quiet src74/sources.sha256; sha256sum -c --quiet src54/sources.sha256
    sha256sum r77_small.py r77.py run_r77.sh r54_small.py r31.py pqr_disk.py r73.py r59.py r54.py r42.py r34.py r32.py slurm_run.sh slurm_py.sh baselines/r27/container.sh \
      baselines/convert.py src74/stlsh_r74 src54/stlsh_r54 hnsw_time_r31 pqr_time_r31 out/r27/bin/lshapg out/r27/bin/scan_time_r27 out/diag/r53/tables/* > "out/r77/sources-$job.sha256"
    r27() {  # name, kind (run or py), then the arguments of r77_small.py
      local name=r77-$job-$1 kind=$2; shift 2; log "$name"
      if [[ $kind == py ]]; then set -- bash slurm_py.sh --r27 r77_small.py "$@"; else set -- bash slurm_run.sh --r27 python3 -I r77_small.py "$@"; fi
      "$@" > "out/diag/diag-$name.out" 2>&1 || fail "out/diag/diag-$name.out"
    }
    for s in "$@"; do
      r27 "$s-pqr-build" py pqr-build "$s"
      r27 "$s-prepare" py prepare "$s"
      r27 "$s-anchor-start" run anchor "$s" start
      blocks=$(python3 -c 'import random, sys; b = sys.argv[1:]; random.Random(77).shuffle(b); print(*b)' ours pqr rabitq graphs scan)
      log "$s order: $blocks"
      for b in $blocks; do
        case $b in
          ours)
            name=r77-$job-$s-ours; log "$name"
            status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r77.sh inside python3 -I r77_small.py ours "$s" 401,402,403,404,405,406,407,408,409,410,411,412)
            [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err" ;;
          *) r27 "$s-$b" run "$b" "$s" ;;
        esac
      done
      r27 "$s-anchor-end" run anchor "$s" end
    done
    sha256sum -c --quiet "out/r77/sources-$job.sha256"
    log table; bash slurm_py.sh r77_small.py table > "out/diag/diag-r77-$job-table.out" 2>&1 || fail "out/diag/diag-r77-$job-table.out"
    rm -r out/diag/r77/small  # converted data and PQR indexes, all rebuilt by this job
    log done ;;
  check-trevi)  # is a process slow by chance? See r77_trevi.py
    jid=$(sbatch --parsable -J stlsh-r77-check --exclusive -c 22 --mem 100G -t 0:15:00 -o "out/diag/stlsh-r77-check-%j.log" \
      --wrap "export HUGE=1; bash slurm_run.sh --r27 python3 -I r77_trevi.py runs 20 && bash slurm_run.sh --r27 python3 -I r77_trevi.py table")
    sudo -n scontrol update jobid="$jid" nice=-9900 || true
    echo "$jid" ;;
  *) echo "usage: bash run_r77.sh submit | submit-small [dependency] [sets] | check-trevi" >&2; exit 2 ;;
esac
