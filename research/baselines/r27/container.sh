#!/usr/bin/env bash
set -euo pipefail
cd ~/code/stlsh/research
kind=$1
shift
mask=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)
cpus=$(python3 - <<'PY'
import os
from pathlib import Path
cores = {}
for cpu in sorted(os.sched_getaffinity(0)):
    siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
    cores.setdefault(siblings, cpu)
print(",".join(map(str, cores.values())))
PY
)
if [[ $kind == py ]]; then
  image=qalsh-h-calibration:local
  set -- python3 -I "$@"
else
  image=qalsh-h-cmax100:local
fi
smt=$(cat /sys/devices/system/cpu/smt/active)
echo "job=$SLURM_JOB_ID mask=$mask cores=$cpus smt_active=$smt image=$image $*"
mounts=()
for repo in puffinn lccs-lsh falconnpp qalsh-mem; do
  if [[ -d $HOME/code/$repo ]]; then mounts+=(-v "$HOME/code/$repo:/src/$repo:ro"); fi
done
huge=()
[[ ${HUGE:-1} == 1 ]] && huge+=(-e GLIBC_TUNABLES=${TUNE:-glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=33554432})  # as slurm_run.sh
exec docker run --rm --name "stlsh-$SLURM_JOB_ID" "${huge[@]}" --user "$(id -u):$(id -g)" \
  --cpuset-cpus "$cpus" --memory "${SLURM_MEM_PER_NODE}m" -e HOME=/tmp \
  -e R27_JOB="$SLURM_JOB_ID" -e R27_SMT="$smt" -e R27_MASK="$mask" -e R27_CPUS="$cpus" \
  -e R27_HNSW_EFC="${R27_HNSW_EFC:-}" \
  -e R27_QALSH_C="${R27_QALSH_C:-}" -e R27_ROOT="${R27_ROOT:-}" -e R27_DATA="${R27_DATA:-}" -e R27_EXTRA="${R27_EXTRA:-}" \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -v ~/datasets/qalsh-h:/data:ro -v ~/datasets/next-lsh:/nl:ro \
  ${OLD_RUNS:+-v "$OLD_RUNS:/old:ro"} \
  "${mounts[@]}" -v "$PWD":/s -w /s "$image" "$@"
