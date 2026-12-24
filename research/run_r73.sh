#!/usr/bin/env bash
# Round 73: the main tables again with both modes of round 74 (README, round 73; r73.py). One exclusive job per source.
#   bash run_r73.sh trial <source>        the timing job with two settings per method, on the set <source>-r73t
#   bash run_r73.sh submit "<sources>" [dependency]    one timing job per source, one after the other, the first one after <dependency>.
#                                         <source>@ours times only our rows (and the anchors, which decide whether the rivals of
#                                         round 70 may stay)
#   bash run_r73.sh recall [dependency]   recall of the guaranteed mode on all 10,000 T2I test queries, not timed (r73.py recall)
# Inside a timing job: the source's indexes go to NVMe, start anchors, the methods in an order shuffled with seed 73, end
# anchors, summary, and the indexes go back to links.
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
tag=r73
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=$tag-$job-$src-$1 status; shift; log "$name"; status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r73.sh inside "$@"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
py() { local name=$tag-$job-$src-$1; shift; log "$name"; MEM="out/diag/diag-$name.mem" bash slurm_py.sh "$@" > "out/diag/diag-$name.out" 2>&1 || fail "out/diag/diag-$name.out"; }
case ${1:-} in
  inside) shift; exec "$@" ;;
  trial)
    jid=$(sbatch --parsable -J "stlsh-r73-trial" --exclusive -c 22 --mem 100G -t 2:00:00 -o "out/diag/stlsh-r73-trial-%j.log" --wrap "bash run_r73.sh job $2@trial")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  submit)
    dep=(${3:+--dependency="$3"})
    for src in $2; do
      ! compgen -G "out/r34/raw/${src%@*}-r73-*" > /dev/null && ! compgen -G "out/r73/raw/${src%@*}-r73-*" > /dev/null || { echo "outputs of $src-r73 present" >&2; exit 1; }
    done
    for src in $2; do
      jid=$(sbatch --parsable "${dep[@]}" -J "stlsh-r73-${src/@/-}" --exclusive -c 22 --mem 100G -t 14:00:00 -o "out/diag/stlsh-r73-${src/@/-}-%j.log" --wrap "bash run_r73.sh job $src")
      sudo -n scontrol update jobid="$jid" nice=-1000 || true
      dep=(--dependency="afterany:$jid")
      echo "$src $jid"
    done ;;
  recall)
    jid=$(sbatch --parsable ${2:+--dependency="$2"} -J stlsh-r73-recall --exclusive -c 22 --mem 60G -t 2:00:00 -o "out/diag/stlsh-r73-recall-%j.log" --wrap "bash run_r73.sh job-recall")
    sudo -n scontrol update jobid="$jid" nice=-1000 || true
    echo "$jid" ;;
  job-recall)
    job=${SLURM_JOB_ID:?} src=t2i1m-10k
    mkdir -p out/r73
    sha256sum -c --quiet src74/sources.sha256
    run recall python3 -I r73.py recall t2i1m 401,402,403,404
    py recall-table r73.py recall-table; cp "out/diag/diag-$tag-$job-$src-recall-table.out" out/r73/recall-10k.md; cat out/r73/recall-10k.md >&2
    log done ;;
  job)
    job=${SLURM_JOB_ID:?} arg=$2 src=${2%@*} banks=401,402,403,404 fbanks=401,402 eps="2.1 3.0 4.0"
    ours=; if [[ $arg == *@trial ]]; then tag=r73t banks=401 fbanks=401 eps=2.1; fi
    if [[ $arg == *@ours ]]; then ours=ours arg=$src; fi
    mkdir -p out/r73 out/r54/anchors out/diag/r54 out/r34/raw out/r34/logs
    scontrol show job "$job" > "out/r73/alloc-$arg-$job.txt"; grep -q "OverSubscribe=NO" "out/r73/alloc-$arg-$job.txt"
    trap 'log swap out, not finished; bash swap_r70.sh out "$src" >&2' EXIT  # a failed job must not fill the disk for the next one
    log swap in; bash swap_r70.sh in "$src" >&2
    [[ $(df --output=pcent / | tail -1 | tr -dc '0-9') -le 80 ]]
    sha256sum -c --quiet src74/sources.sha256
    [[ -x src74/stlsh_r74 && -x fast/fast7 ]]
    run setup python3 -I r73.py setup "$arg"
    sha256sum r73.py r70.py r70_tq.py r54.py r59.py r43.py r44.py r35.py r34.py r32.py r31.py r34_lib.py r34_ads.py summarize_r34.py summarize_r54.py run_r73.sh \
      swap_r70.sh slurm_run.sh slurm_py.sh cg_sample.sh fast/fast7.cc fast/scan7.h fast/fast7 src74/stlsh_r74 hnsw_time_r31 pqr_time_r31 > "out/r73/sources-$arg-$job.sha256"
    run rule python3 -I r73.py rule "$arg"
    run anchor-start python3 -I r73.py anchor "$arg" start
    blocks=$(python3 -c 'import random; b = ["stlsh", "fast", "hnsw32", "hnsw64", "pqr", "symqg", "ivf5", "ivf9", "ivfraw", "faiss", "tq2", "tq4", "ads-hnsw", "ads-ivf", "scan8", "rank"]; random.Random(73).shuffle(b); print(*b)')
    [[ -z $ours ]] || blocks=$(printf "%s\n" $blocks | grep -x -E "stlsh|fast|scan8|rank" | tr "\n" " ")
    log "order: $blocks"
    for b in $blocks; do
      [[ $tag == r73 || $b != hnsw* ]] || continue  # unchanged since round 61, and the anchors read the same index
      case $b in
        stlsh) run stlsh python3 -I r73.py stlsh "$arg" $banks ;;
        fast) run fast python3 -I r73.py fast "$arg" $fbanks ;;
        scan8) run scan8 python3 -I r73.py scan8 "$arg" ;;
        rank) [[ $src != t2i1m && $src != laion1m ]] || run rank python3 -I r73.py rank "$arg" $fbanks ;;  # the table of alternatives
        hnsw32) run hnsw32 python3 -I r73.py hnsw "$arg" 32 ;;
        hnsw64) run hnsw64 python3 -I r73.py hnsw "$arg" 64 ;;
        pqr) run pqr python3 -I r73.py pqr "$arg" ;;
        symqg) py symqg r73.py lib "$arg" rabitq-symqg-raw ;;
        ivf5) py ivf5 r73.py lib "$arg" rabitq-ivf-5 ;;
        ivf9) py ivf9 r73.py lib "$arg" rabitq-ivf-9 ;;
        ivfraw) py ivfraw r73.py lib "$arg" rabitq-ivf-raw ;;
        faiss) py faiss r73.py lib "$arg" faiss-ivfpqfs ;;
        tq2) py tq2 r73.py lib "$arg" tq-2 ;;
        tq4) py tq4 r73.py lib "$arg" tq-4 ;;
        ads-hnsw) py ads-hnsw r34_ads.py search "$src-$tag" hnsw-ads 2.1 ;;
        ads-ivf) for e in $eps; do py "ads-ivf-$e" r34_ads.py search "$src-$tag" ivf "$e"; done ;;
      esac
    done
    if [[ $src != gist1m ]]; then  # the 100 image queries, which are easy (README, round 73)
      id=$src@id; [[ $tag == r73 ]] || id=$src@idt
      run id-setup python3 -I r73.py setup "$id"
      run id-stlsh python3 -I r73.py stlsh "$id" $banks
      run id-fast python3 -I r73.py fast "$id" $fbanks
      run id-hnsw32 python3 -I r73.py hnsw "$id" 32
      py id-symqg r73.py lib "$id" rabitq-symqg-raw
      py id-ivfraw r73.py lib "$id" rabitq-ivf-raw
      py id-summary r73.py summary "$id"
    fi
    run anchor-end python3 -I r73.py anchor "$arg" end
    sha256sum -c --quiet "out/r73/sources-$arg-$job.sha256"
    py summary r73.py summary "$arg" $ours
    trap - EXIT
    log swap out; bash swap_r70.sh out "$src" >&2
    log done ;;
  *) echo "usage: bash run_r73.sh trial <source> | submit \"<sources>\"" >&2; exit 2 ;;
esac
