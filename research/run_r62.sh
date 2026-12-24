#!/usr/bin/env bash
# Round 62: the in-memory LSH rivals of round 27 on GIST1M beside the frozen STLSH (README, round 62).
# On Centaurus from research/:
#   bash run_r62.sh trial [methods]   untimed trial, results are thrown away
#   bash run_r62.sh submit            the exclusive timing job
#   bash run_r62.sh extra puffinn scan   later: PUFFINN with 256 tables and the linear scan, with their own anchors
# Each rival runs in the round 27 container (index on 8 cores, queries on one thread) with a limit of LIMIT hours.
# A method that fails or runs out of time is logged and skipped. Results: out/r62/{raw,results,logs,stlsh}.
set -euo pipefail
[[ ${1:-} == job || ${1:-} == inside* ]] && cd ~/code/stlsh/research || cd "$(dirname "$0")"
ALL="dblsh pmlsh detlsh lshapg falconnpp puffinn qalsh lccs"
mode=${1:?trial or submit}
case $mode in
  trial|submit|extra)
    shift
    opt=(--exclusive -c 22 --mem 100G -t 30:00:00)
    mkdir -p out/r62 out/diag
    jid=$(sbatch --parsable -J "stlsh-r62-$mode" "${opt[@]}" -o "out/diag/stlsh-r62-$mode-%j.log" \
      --wrap "bash run_r62.sh job $mode $*")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  inside)
    shift
    exec python3 -I r62.py "$@" ;;
  inside-build)
    exec bash baselines/puffinn/build.sh /s/out/r62/bin -std=c++17 -O3 -DNDEBUG -march=native -fopenmp \
      -I/s/baselines/r27 -I/usr/include/eigen3 ;;
  job)
    kind=$2 job=${SLURM_JOB_ID:?}
    shift 2
    methods=${*:-$ALL}
    root=out/r62
    log() { echo "$(date -u +%FT%TZ) $*" >&2; }
    fail() { tail -n 40 "$1" >&2; exit 1; }
    mkdir -p $root/{bin,logs,raw,results,work,stlsh}
    scontrol show job "$job" > "$root/alloc-$job.txt"
    grep -q "OverSubscribe=NO" "$root/alloc-$job.txt"
    [[ $(df --output=pcent / | tail -1 | tr -dc '0-9') -lt 79 ]] || { echo "NVMe too full" >&2; exit 1; }
    sha256sum -c --quiet src54/sources.sha256
    for f in out/r27/bin/*; do [[ -e $root/bin/${f##*/} ]] || cp -P "$f" $root/bin/; done
    export R27_ROOT=/s/out/r62 R27_DATA=/nl
    log build
    bash slurm_run.sh --r27 bash run_r62.sh inside-build > "$root/logs/build-$job.log" 2>&1 || fail "$root/logs/build-$job.log"
    sha256sum r62.py run_r62.sh baselines/r27/{run.py,prepare.py,container.sh} baselines/*/sweep.py \
      baselines/puffinn/main.cc $root/bin/* src54/stlsh_r54 > "$root/sources-$job.sha256"
    stlsh() {
      local name=r62-$job-$1 status
      shift
      log "$name"
      status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r62.sh inside stlsh "$@")
      [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"
    }
    label=
    [[ $kind == extra ]] && { label=extra-; export R27_EXTRA=1; }
    [[ $kind == trial ]] && label=trial-
    stlsh "${label}start" "${label}start" 400 10000,1000
    [[ $kind != submit ]] || for s in 401 402 403 404; do stlsh "bank-$s" "bank-$s" "$s"; done
    order=$(python3 -c 'import random, sys; b = sys.argv[1:]; random.Random(62).shuffle(b); print(*b)' $methods)
    log "order: $order"
    for m in $order; do
      for step in prepare run; do
        out="$root/logs/$m-$step-$job.log"
        case $step-$m in prepare-falconnpp|prepare-puffinn|prepare-qalsh|prepare-scan) continue ;; esac
        log "$m $step"
        if [[ $step == prepare ]]; then cmd=(bash slurm_py.sh --r27 baselines/r27/prepare.py "$m" gist1m)
        else cmd=(bash slurm_run.sh --r27 python3 -I baselines/r27/run.py "$m" gist1m); fi
        rc=0
        timeout "${LIMIT:-4}h" "${cmd[@]}" > "$out" 2>&1 || rc=$?
        if ((rc)); then
          docker stop "stlsh-$job" > /dev/null 2>&1 || true
          log "$m $step FAILED rc=$rc"
          tail -n 5 "$out" >&2
          break
        fi
      done
      rm -rf "${root:?}/work/${job:?}"
      sleep 2
    done
    stlsh "${label}end" "${label}end" 400 10000,1000
    log evaluate
    bash slurm_py.sh --r27 eval_r27.py --root out/r62 --data /nl > "$root/logs/evaluate-$job.log" 2>&1 \
      || { log "evaluate failed"; tail -n 20 "$root/logs/evaluate-$job.log" >&2; }
    log done ;;
  *) exit 2 ;;
esac
