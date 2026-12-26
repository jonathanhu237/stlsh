#!/usr/bin/env bash
# Round 82: our rows of the large sets again with the design of round 81 (README, round 82; r82.py). One exclusive job, about 3 h.
#   bash run_r82.sh submit [dependency] [parts]    parts: sources of the main tables, and other (first queries, k, 10,000 queries)
# Every step keeps what exists, so a job that stopped goes on where it was.
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
tag=r82
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=$tag-$job-$src-$1 status; shift; log "$name"; status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r82.sh inside python3 -I r82.py "$@"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
py() { local name=$tag-$job-$src-$1; shift; log "$name"; MEM="out/diag/diag-$name.mem" bash slurm_py.sh r82.py "$@" > "out/diag/diag-$name.out" 2>&1 || fail "out/diag/diag-$name.out"; }
graph() {  # in or out: the HNSW index of the anchors between the hard disk and NVMe, as in swap_r70.sh
  local p=out/diag/r33/keep/$src-100-hnsw-32.index h
  h=/data/$(id -un)/stlsh/code/stlsh/research/$p
  if [[ $1 == in ]]; then
    if [[ -L $p ]]; then [[ $(readlink "$p") == "$h" ]]; cp "$h" "$p.part"; cmp "$h" "$p.part"; rm "$p"; mv -T "$p.part" "$p"; fi
  elif [[ ! -L $p ]]; then
    cmp "$h" "$p"; rm "$p"; ln -s "$h" "$p"
  fi
}
case ${1:-} in
  inside) shift; exec "$@" ;;
  submit)
    jid=$(sbatch --parsable ${2:+--dependency="$2"} -J stlsh-r82 --exclusive -c 22 --mem 100G -t 7:00:00 -o "out/diag/stlsh-r82-%j.log" \
      --wrap "bash run_r82.sh job ${3:-laion1m coco imagenet1m gist1m t2i1m other}")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  job)
    job=${SLURM_JOB_ID:?} banks=401,402,403,404 src=all; shift
    mkdir -p out/r82/raw out/r82/build out/r54/anchors out/r34/raw out/r34/logs
    scontrol show job "$job" > "out/r82/alloc-$job.txt"; grep -q "OverSubscribe=NO" "out/r82/alloc-$job.txt"
    sha256sum -c --quiet src78/sources.sha256; sha256sum -c --quiet src81/sources.sha256
    for f in out/diag/r74/tables/count{192,384}-*.{bin,ref} out/diag/r74/tables/depth192-*.txt out/diag/r74/tables/enclosures.f64; do cp "$f" out/diag/r81/tables/; done  # depth384 of 4,096 is there
    list=(r82.py run_r82.sh r79.py r77.py r73.py r70.py r59.py r54.py r44.py r43.py r42.py r35.py r34.py r32.py r31.py summarize_r34.py summarize_r54.py slurm_run.sh slurm_py.sh
      cg_sample.sh src81/stlsh_r81 src78/stlsh_r78 hnsw_time_r31 pqr_time_r31 out/diag/r81/tables/{count,depth}{192,384}-*)
    sha256sum "${list[@]}" > "out/r82/sources-$job.sha256"
    export HUGE=1
    for part in "$@"; do
      src=$part
      if [[ $part != other ]]; then
        trap 'log graph out, not finished; graph out' EXIT
        log graph in; graph in
        run setup setup "$src"
        run rule rule "$src"
        run anchor-start anchor "$src" start
        run old old "$src"
        run build build "$src"
        run stlsh stlsh "$src" $banks
        [[ $src != t2i1m && $src != laion1m ]] || run rank rank "$src" 401,402
        if [[ $src != gist1m ]]; then
          run id-setup setup "$src@id"
          run id-stlsh stlsh "$src@id" $banks
          (py id-summary summary "$src@id") || log "SUMMARY FAILED $src image queries"
        fi
        run anchor-end anchor "$src" end
        (py summary summary "$src") || log "SUMMARY FAILED $src"  # a table can be made again, the timing goes on
        sed -n '/^## Drift/,/^Cells/p; /^| STLSH guaranteed/p; /^## This round/,$p' "out/r82/summary-$src.md" >&2 || true
        graph out; trap - EXIT
      else
        for k in 10 100 1 50 20; do run "k$k" k "$k" $banks; done
        HUGE=0 run first first $banks  # as when the LSH methods of that table were timed
        run recall recall $banks
        (py recall-table recall-table && cp "out/diag/diag-$tag-$job-$src-recall-table.out" out/r82/recall-10k.md) || log "SUMMARY FAILED recall"
        (py table table) || log "SUMMARY FAILED other tables"
        cat out/r82/recall-10k.md out/r82/summary.md >&2 || true
      fi
      sha256sum -c --quiet "out/r82/sources-$job.sha256"
    done
    log done ;;
  *) echo "usage: bash run_r82.sh submit [dependency] [parts]" >&2; exit 2 ;;
esac
