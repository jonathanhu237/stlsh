#!/usr/bin/env bash
# One Python script in the qalsh-h-calibration:local image (it has NumPy and SciPy; qalsh-h-cmax100:local has no
# NumPy) as a Slurm job on Centaurus. Submit from research/, for example:
#   sbatch -J stlsh-bank -c 8 --mem 24G -t 2:00:00 -o ~/logs/stlsh-bank-%j.out \
#     slurm_py.sh write_bank.py 128 out/bank.bin
# The container gets exactly the job's CPUs and memory. Datasets as in slurm_run.sh (/data and /nl, read-only).
# Huge pages (default since round 65): HUGE=1 sets glibc.malloc.hugetlb=1, so malloc asks for 2 MB pages in every method
# alike. The mmap threshold of 32 MB keeps blocks below 2 MB on the heap, which malloc also puts on 2 MB pages (else a
# method that stores each cluster in its own small block gets few of them). HUGE=0 turns it off, as before round 65. thp_max_mib in the .mem file says how much was granted.
set -u
if [[ ${1:-} == --r27 ]]; then
  shift
  exec bash "$HOME/code/stlsh/research/baselines/r27/container.sh" py "$@"
fi
cd ~/code/stlsh/research || exit 1
CPUS=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)
TH=${SLURM_CPUS_PER_TASK:-2}
cname=stlsh-py-${SLURM_JOB_ID:-$$}
EXTRA=()
[[ ${HUGE:-1} == 1 ]] && EXTRA+=(-e GLIBC_TUNABLES=${TUNE:-glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=33554432})
# MEM=<file> keeps the memory samples of cg_sample.sh
if [[ -n ${MEM:-} ]]; then
  bash cg_sample.sh "$cname" "$MEM" &
  trap "kill $! 2>/dev/null" EXIT
fi
docker run --rm --name "$cname" --user "$(id -u):$(id -g)" --cpuset-cpus "$CPUS" \
  --memory "${SLURM_MEM_PER_NODE}m" -e HOME=/tmp -e OMP_NUM_THREADS="$TH" -e OPENBLAS_NUM_THREADS="$TH" \
  -e SLURM_CPUS_PER_TASK="$TH" -e PYTHONDONTWRITEBYTECODE=1 "${EXTRA[@]}" \
  -v ~/datasets/qalsh-h:/data:ro -v ~/datasets/next-lsh:/nl:ro -v "$PWD":/s -w /s qalsh-h-calibration:local \
  python3 -I "$@"
