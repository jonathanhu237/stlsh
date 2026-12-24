#!/usr/bin/env bash
# Sample a container's memory every 5 s into <file> until killed: cg_sample.sh <container> <file>
# peak_mib: cgroup memory.peak, page cache included. anon_max_mib: the largest anonymous memory. thp_max_mib: the
# largest part of it on 2 MB pages (memory.stat anon_thp).
anon=0 thp=0
while sleep 5; do
  id=$(docker inspect -f '{{.Id}}' "$1" 2>/dev/null) || continue
  cg=/sys/fs/cgroup/system.slice/docker-$id.scope
  [ -r $cg/memory.peak ] || continue
  peak=$(( $(cat $cg/memory.peak) / 1048576 ))
  read -r a h < <(awk '$1 == "anon" {a = $2} $1 == "anon_thp" {h = $2} END {printf "%d %d\n", a/1048576, h/1048576}' $cg/memory.stat)
  [ "$a" -gt $anon ] && anon=$a
  [ "$h" -gt $thp ] && thp=$h
  echo "peak_mib $peak anon_max_mib $anon thp_max_mib $thp" > "$2"
done
