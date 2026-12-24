#!/usr/bin/env bash
# One STLSH run in the project image as a Slurm job (Centaurus). Submit from research/, for example:
#   sbatch -J stlsh-r24 -c 16 --mem 32G -t 2:00:00 -o ~/logs/stlsh-r24-%j.out \
#     slurm_run.sh <name> <binary> <dataset dir in container> <STLSH options...>
# Let the queue order the jobs (no --dependency chains). The container gets exactly the job's CPUs and memory, and the
# program uses as many threads as the job has. Output: out/diag/diag-<name>.jsonl and .err.
# Memory: out/diag/diag-<name>.mem gets the container's peak memory (cgroup memory.peak, page cache included) and the
# largest anonymous memory seen (memory.stat anon, sampled every 5 s), both in MiB, plus the wall time in seconds.
# The datasets (~/datasets/qalsh-h, ~/datasets/next-lsh) and the image (qalsh-h-cmax100:local) keep their old names.
# THREADS=<t> overrides the thread count (for example THREADS=1 with -c 2 for single-thread timing on one whole core).
# OMP_WAIT_POLICY=passive is passed on when set (idle OpenMP threads then sleep, for single-thread query timing).
# Huge pages (default since round 65): HUGE=1 sets glibc.malloc.hugetlb=1, so malloc asks for 2 MB pages in every method
# alike. The mmap threshold of 32 MB keeps blocks below 2 MB on the heap, which malloc also puts on 2 MB pages (else a
# method that stores each cluster in its own small block gets few of them). HUGE=0 turns it off, as before round 65. thp_max_mib in the .mem file says how much was granted.
set -u
if [[ ${1:-} == --r27 ]]; then
  shift
  exec bash "$HOME/code/stlsh/research/baselines/r27/container.sh" run "$@"
fi
name=$1 bin=$2
shift 2
cd ~/code/stlsh/research || exit 1
mkdir -p out/diag || exit 1
CPUS=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)
TH=${THREADS:-${SLURM_CPUS_PER_TASK:-2}}
cname=stlsh-${SLURM_JOB_ID:-$$}
mem=out/diag/diag-"$name".mem
: > "$mem"
t0=$(date +%s)
bash cg_sample.sh "$cname" "$mem" &
SAMPLER=$!
EXTRA=()
[[ ${HUGE:-1} == 1 ]] && EXTRA+=(-e GLIBC_TUNABLES=${TUNE:-glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=33554432})
[ -n "${OMP_WAIT_POLICY:-}" ] && EXTRA+=(-e OMP_WAIT_POLICY="$OMP_WAIT_POLICY")
docker run --rm --name $cname --user "$(id -u):$(id -g)" --cpuset-cpus "$CPUS" --memory "${SLURM_MEM_PER_NODE}m" -e HOME=/tmp \
  -e OMP_NUM_THREADS="$TH" "${EXTRA[@]}" \
  -v ~/datasets/qalsh-h:/data:ro -v ~/datasets/next-lsh:/nl:ro -v "$PWD":/s -w /s qalsh-h-cmax100:local ./"$bin" "$@" \
  > out/diag/diag-"$name".jsonl 2> out/diag/diag-"$name".err
rc=$?
kill $SAMPLER 2>/dev/null
echo "$(cat $mem 2>/dev/null) wall_s $(( $(date +%s) - t0 )) threads $TH" > $mem
echo "$name exit $rc"
