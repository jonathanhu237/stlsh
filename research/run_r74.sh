#!/usr/bin/env bash
# Round 74 (README, round 74): three checks of the guaranteed mode in exclusive jobs on Centaurus.
#   bash run_r74.sh visit "<sources>"   parts A and C: visit order and storage order of the rows (r74_visit.py)
#   bash run_r74.sh ahead "<sources>"   part C: how many rows ahead the int8 copy is fetched
#   bash run_r74.sh gate "<sources>"    part D: 128 to 512 directions, and the int8 scan without a test
#   bash run_r74.sh confirm "<sources>" part M: the base after the gate and four arms on two fresh banks (r74_gate.py confirm, settle)
#   bash run_r74.sh fast "<sources>"    part E: the fast mode without one of its changes at a time, on the tuning queries (r74_fast.py)
#   bash run_r74.sh trial               part B: time and build time on the 100,000 points of DEEP, which also tests the code (r74.py)
#   bash run_r74.sh scale [dependency]  part B: the same on 1,000,000 and 9,990,000 points
# Part B needs out/data/raw/deep-test-q10000.bin, out/data/r74.sha256 and the truth files of r74_data.py.
set -euo pipefail
[[ ${1:-} == inside ]] || cd ~/code/stlsh/research
tag=r74
log() { echo "$(date -u +%FT%TZ) $*" >&2; }
fail() { tail -n 60 "$1" >&2; exit 1; }
run() { local name=$tag-$job-$src-$1 status; shift; log "$name"; status=$(OMP_WAIT_POLICY=passive bash slurm_run.sh "$name" run_r74.sh inside "$@"); [[ $status == "$name exit 0" ]] || fail "out/diag/diag-$name.err"; }
py() { local name=$tag-$job-$src-$1; shift; log "$name"; MEM="out/diag/diag-$name.mem" bash slurm_py.sh "$@" > "out/diag/diag-$name.out" 2>&1 || fail "out/diag/diag-$name.out"; }
submit() { local jid; jid=$(sbatch --parsable -J "stlsh-r74-$1" ${5:+--dependency="$5"} --exclusive -c 22 --mem 100G -t "$2" -o "out/diag/stlsh-r74-$1-%j.log" --wrap "$3"); sudo -n scontrol update jobid="$jid" nice="$4" || true; echo "$jid"; }
case ${1:-} in
  inside) shift; exec "$@" ;;
  visit) submit visit 1:30:00 "bash run_r74.sh job-visit $2" -9000 ;;
  prof) submit prof 0:20:00 "bash run_r74.sh job-visit prof $2" -9300 ;;
  blocks) submit blocks 1:30:00 "bash run_r74.sh job-visit blocks $2" -9300 ;;
  trees) submit trees 1:45:00 "bash run_r74.sh job-visit trees $2" -9300 ;;
  gate) submit gate 3:00:00 "bash run_r74.sh job-visit gate $2" -9200 "${3:-}" ;;  # third argument: a dependency, e.g. afterok:<job>
  confirm) submit confirm 1:45:00 "bash run_r74.sh job-visit confirm $2" -9200 "${3:-}" ;;
  ahead) submit ahead 0:40:00 "bash run_r74.sh job-visit ahead $2" -9000 ;;
  fast) submit fast 2:30:00 "bash run_r74.sh job-fast $2" -9100 ;;
  trial) submit trial 1:00:00 "bash run_r74.sh job-scale deep100k-r74" -6500 ;;
  small) submit scale100k 1:00:00 "bash run_r74.sh job-scale deep100k-r74@ours" -1000 "${2:-}" ;;  # our rows of the smallest set alone, which also tries the script
  scale) submit scale 10:00:00 "bash run_r74.sh job-scale 'deep100k-r74 deep1m-r74 deep10m-r74'" -1000 "${2:-}" ;;
  job-visit)
    job=${SLURM_JOB_ID:?}; shift
    only=all; [[ ! $1 =~ ^(ahead|final|prof|gate|blocks|trees|confirm)$ ]] || { only=$1; shift; }
    mkdir -p out/r74/visit out/diag/r74
    scontrol show job "$job" > "out/r74/alloc-visit-$job.txt"; grep -q "OverSubscribe=NO" "out/r74/alloc-visit-$job.txt"
    src=all
    run build bash -c "g++ -std=c++17 -O3 -DNDEBUG -march=native -fopenmp -I/usr/include/eigen3 stlsh.cc -o stlsh_r74 -lmvec"
    [[ -s out/diag/r74/tables/count768-1000.ref ]] || run tables bash -c 'g++ -std=c++17 -O2 -fopenmp consult/r74/table.cc -o consult/r74/table74 $(ls /usr/lib/x86_64-linux-gnu/libmpfr.so* | head -n 1) && OMP_NUM_THREADS=$(nproc) consult/r74/table74 out/diag/r74/tables 192 128 256 384 512 768'
    for p in 10000 5000 1000; do cmp out/diag/r53/tables/count192-$p.bin out/diag/r74/tables/count192-$p.bin; cmp out/diag/r53/tables/depth192-$p.txt out/diag/r74/tables/depth192-$p.txt; done
    sha256sum r74_visit.py r74_gate.py r74_order.py run_r74.sh stlsh.cc order33.h consult/r31/order.h stlsh_r74 out/diag/r74/tables/{count,depth}* > "out/r74/sources-visit-$job.sha256"
    W=/s/out/diag/r74 T=/s/out/diag/r74/tables  # t = 192: the files of rounds 36 and 51
    if [[ $only == ahead ]]; then
      run prefetch bash -c "g++ -std=c++17 -O3 -DNDEBUG -march=native prefetch74.cc -o prefetch74 && ./prefetch74 282260 768 .53 && ./prefetch74 1281167 640 .04 && ./prefetch74 1000448 512 .07 && ./prefetch74 1000000 960 .0035"
      cat "out/diag/diag-$tag-$job-$src-prefetch.jsonl" >&2
    fi
    for src in "$@"; do
      case $src in
        # The design is settled on the tuning queries, not on those of the main tables (jobs up to 1825 ran on the latter: t2i1m-anchor, laion1m-test,
        # coco-ood, imagenet1m-ood). The points are the same files. GIST1M has one set of queries.
        gist1m) data=gist1m-q1000 page=16384 row=gist1m ;;
        t2i1m) data=t2i1m-val-q1000 page=4096 row=t2i1m-id ;;
        laion1m) data=laion1m-learn-q1000 page=8192 row=laion1m ;;
        coco) data=coco-learn-q1000 page=16384 row=coco ;;
        imagenet1m) data=imagenet1m-learn-q1000 page=16384 row=imagenet1m ;;
        *) exit 2 ;;
      esac
      n=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["num_points_in_base"])' "out/data/$data/metadata.json")
      [[ -e out/diag/r74/rank-rand-$n.bin ]] || run make python3 -I r74_order.py make "$n" "$W"
      visit() { run "$1" python3 -I r74_visit.py run "$src" "/s/out/data/$data" "$page" "$W/unused.V" "$T" "$2" "/s/out/rank/rank-$row.bin" "$W" 0 2048 "${CHECKS:-2}" "${5:-2}" "$3" "$4"; }
      if [[ $only == ahead ]]; then
        visit ahead 404 v3-0@key,v3-256@key,v3-0@rp,v3-0-p4@key,v3-0-p16@key,v3-0-p9999@key,v2@rp 10000
      elif [[ $only == prof ]]; then
        visit prof ${SEEDS:-411} ${ARMS:-v3-1024-w0@key,v3-0-w256@key,v3-1024-w0-t384@key} 10000
      elif [[ $only == blocks ]]; then  # part K: the order of the blocks, and the share above which a block is read whole
        B=v3-1024-w0
        visit blocks ${SEEDS:-416} ${ARMS:-$B-d20-s2@key,$B-d36-s2@key,$B-d36-s2-c1@key,$B-d20-s2-c1@key,$B-d50-s2-c1@key,$B-s2-c1@key,v3-256-w0-d36-s2-c1@key,v3-4096-w0-d36-s2-c1@key,$B-d36-s1-c1@key,$B-t384-d36-s2-c1@key} 10000,1000
      elif [[ $only == trees ]]; then  # part K: the order of the blocks, their size, and a storage order from the main directions of the data
        B=v3-1024-w0-d33-s2
        [[ -e out/diag/r74/rank-kd16-$n.bin ]] || { py tree r74_order.py tree "out/data/$data" out/diag/r74 16; tail -n 1 "out/diag/diag-$tag-$job-$src-tree.out" >&2; }
        CHECKS=0 visit trees ${SEEDS:-421,422} ${ARMS:-$B-c1@key,$B@key,$B-c1-k256@key,$B-c1@kd16,$B-c1-k256@kd16} 10000,1000
      elif [[ $only == gate ]]; then  # part D: other numbers of directions, one change at a time, and the scan without a test
        source out/r74/order.env  # what r74_gate.py order decided from the job before
        run gate env STORED="$STORED" ORDER="$ORDER" BLOCK="$BLOCK" python3 -I r74_gate.py run "$src" "/s/out/data/$data" "$page" "$T" "$W" ${SEEDS:-}
      elif [[ $only == confirm ]]; then
        run confirm python3 -I r74_gate.py confirm "$src" "/s/out/data/$data" "$page" "$T" "$W"
      elif [[ $only == final ]]; then
        visit final 405,406 v2@rp,v3-256@key,v3-256-w0@key,v3-1024-w0@key,v3-0-w256@key 10000,1000
      else
      visit main 401,402 v2@rp,v3-256@rp,v3-256@id 10000,5000,1000
      visit sweep 403 v2@rp,v2@id,v3-256@rand,v3-64@id,v3-256@id,v3-1024@id,v3-0@id 10000
      fi
      [[ $only != prof && $only != gate && $only != blocks && $only != trees && $only != confirm ]] || continue  # read with out/r74/prof.py and out/r74/gate.py
      run show python3 -I r74_visit.py show "$src"
      cat "out/diag/diag-$tag-$job-$src-show.jsonl" >&2
    done
    [[ $only != gate ]] || { src=all; py gate r74_gate.py score; cp "out/diag/diag-$tag-$job-all-gate.out" out/r74/gate.md; }
    [[ $only != confirm ]] || { python3 -I r74_gate.py settle > out/r74/confirm.md || log "a rule asks for a change"; cat out/r74/confirm.md >&2; }
    [[ $only != trees ]] || { src=all; py order r74_gate.py order; cp "out/diag/diag-$tag-$job-all-order.out" out/r74/order.md; cat out/r74/order.md >&2; }
    sha256sum -c --quiet "out/r74/sources-visit-$job.sha256"
    log done ;;
  job-fast)
    job=${SLURM_JOB_ID:?}; shift
    mkdir -p out/r74/f7 out/diag/r74; scontrol show job "$job" > "out/r74/alloc-fast-$job.txt"; grep -q "OverSubscribe=NO" "out/r74/alloc-fast-$job.txt"
    src=all
    run build bash -c 'for f in 0 32; do g++ -O3 -march=native -std=c++20 -fopenmp -I/usr/include/eigen3 -DCOORDINATES=$f -DPHASES fast/fast7.cc -o fast/fast7p$f || exit 1; done'
    sha256sum fast/fast7.cc fast/scan7.h fast/fast7p{0,32} r74_fast.py run_r74.sh slurm_run.sh slurm_py.sh > "out/r74/sources-fast-$job.sha256"
    for src in "$@"; do
      case $src in
        gist1m) set=gist1m-q1000 d=960 ;; t2i1m) set=t2i1m-val-q1000 d=200 ;; laion1m) set=laion1m-learn-q1000 d=512 ;;
        coco) set=coco-learn-q1000 d=768 ;; imagenet1m) set=imagenet1m-learn-q1000 d=640 ;; *) exit 2 ;;
      esac
      p=out/r74/f7/$set; py plans r74_fast.py plans "$set" "$p"
      go() { run "$1" "fast/fast7p$2" "out/data/$set/base.bin" "out/data/$set/queries.bin" "$d" 401 "$p-$1.txt" 1 "$p-$1" "labels=out/r72/t/$set.lab" "${@:3}"; grep "^seed" "out/diag/diag-$tag-$job-$src-$1.err" >&2 || true; }
      go full 32; go centre 32 order=centre; go nohead 0; go gauss 32 dirs=g
      py table r74_fast.py table "out/data/$set" "$p"; cp "out/diag/diag-$tag-$job-$src-table.out" "out/r74/fast-$set.md"
      sed -n '/^| version |/,$p' "out/r74/fast-$set.md" >&2
    done
    sha256sum -c --quiet "out/r74/sources-fast-$job.sha256"
    log done ;;
  job-scale)
    job=${SLURM_JOB_ID:?} sets=$2
    mkdir -p out/r74/raw out/diag/r74 out/r54 out/diag/r54 out/r34/raw out/r34/logs out/rank
    scontrol show job "$job" > "out/r74/alloc-scale-$job.txt"; grep -q "OverSubscribe=NO" "out/r74/alloc-scale-$job.txt"
    sha256sum -c --quiet src74/sources.sha256; sha256sum -c --quiet src81/sources.sha256
    [[ -x src74/stlsh_r74 && -x src81/stlsh_r81 && -x fast/fast7 ]]
    sha256sum r74.py r82.py r79.py r74_data.py r73.py r70.py r54.py r43.py r44.py r35.py r34.py r32.py r31.py r34_lib.py pqr_disk.py summarize_r34.py run_r74.sh \
      slurm_run.sh slurm_py.sh cg_sample.sh fast/fast7.cc fast/scan7.h fast/fast7 src74/stlsh_r74 src81/stlsh_r81 hnsw_time_r31 pqr_time_r31 out/diag/r81/tables/{count,depth}{192,384}-* > "out/r74/sources-scale-$job.sha256"
    src=deep
    [[ -e out/data/deep10m-r74/base.bin ]] || py subsets r74_data.py subsets /nl/deep10m out/data/raw/deep-test-q10000.bin out/data
    py check r74_data.py check out/data $(for e in $sets; do echo "${e%@*}"; done)
    for entry in $sets; do
      src=${entry%@*}
      if [[ $entry == *@ours ]]; then  # the rivals were timed before, only our rows run
        run again python3 -I r74.py stlsh-again "$src"
        grep "program of round 74" "out/diag/diag-$tag-$job-$src-again.jsonl" >&2
        continue
      fi
      [[ $(df --output=pcent / | tail -1 | tr -dc '0-9') -le 80 ]] || { df -h / >&2; exit 1; }
      run rule python3 -I r74.py rule "$src"
      blocks=$(python3 -c 'import random, sys; b = ["stlsh", "fast", "scan8", "hnsw", "pqr", "ivf9", "ivfraw", "symqg"]; random.Random(sys.argv[1]).shuffle(b); print(*b)' "$src")
      log "order: $blocks"
      for b in $blocks; do
        case $b in
          stlsh|fast|scan8|hnsw) run "$b" python3 -I r74.py "$b" "$src" ;;
          pqr) py pqr-build r74.py pqr-build "$src"; run pqr python3 -I r74.py pqr "$src" ;;
          ivf9) py ivf9 r74.py lib "$src" rabitq-ivf-9 ;;
          ivfraw) py ivfraw r74.py lib "$src" rabitq-ivf-raw ;;
          symqg) py symqg r74.py lib "$src" rabitq-symqg-raw ;;
        esac
      done
      (py summary r74.py summary) || log "SUMMARY FAILED $src"
    done
    sha256sum -c --quiet "out/r74/sources-scale-$job.sha256"
    log done ;;
  *) echo "usage: bash run_r74.sh visit \"<sources>\" | trial | scale" >&2; exit 2 ;;
esac
