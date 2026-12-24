#!/bin/bash
# Round 70: the rival indexes of one source between the hard disk and NVMe. The container mounts only NVMe.
#   bash swap_r70.sh in <src>    links to the hard disk become NVMe copies, each compared byte for byte
#   bash swap_r70.sh out <src>   NVMe copies equal to their hard-disk copy become links again (the hard-disk copies stay)
# Run on the Centaurus host from research/. Restartable.
set -euo pipefail
way=$1 src=$2
cd ~/code/stlsh/research/out/diag
H=/data/$(id -un)/stlsh/code/stlsh/research/out/diag
base=$src-ood-q1000; [[ $src != gist1m ]] || base=gist1m-q1000
for p in r34/$base-{rabitq-ivf-5,rabitq-ivf-9,rabitq-ivf-raw,rabitq-symqg-raw,faiss-ivfpqfs}.index r33/keep/$src-100-hnsw-{32,64}.index r34/ads/$base; do
  [[ -e $H/$p ]] || { echo "no hard-disk copy: $p" >&2; exit 1; }
  if [[ $way == in ]]; then
    [[ -L $p ]] || { echo "already on nvme: $p"; continue; }
    [[ $(readlink "$p") == "$H/$p" ]] || { echo "odd link: $p" >&2; exit 1; }
    rm -rf "${p:?}.part"
    cp -r "$H/$p" "$p.part"
    diff -rq "$H/$p" "$p.part"
    rm "$p"  # the link only
    mv -T "$p.part" "$p"
  else
    [[ ! -L $p ]] || { echo "already a link: $p"; continue; }
    diff -rq "$H/$p" "$p"
    rm -r "${p:?}"
    ln -s "$H/$p" "$p"
  fi
  echo "$way $p"
done
df -h / | tail -n 1
