#!/usr/bin/env bash
set -euo pipefail
dst=/s/out/r27/bin
mkdir -p "$dst"
flags=(-std=c++17 -O3 -DNDEBUG -march=native -fopenmp -I/s/baselines/r27 -I/usr/include/eigen3)
for method in "$@"; do
  echo "Building $method"
  case $method in
    core)
      g++ "${flags[@]}" -shared -fPIC baselines/r27/score.cc -o "$dst/score.so"
      g++ "${flags[@]}" -mavx2 -mfma scan_time.cc -o "$dst/scan_time_r27"
      g++ "${flags[@]}" -Ithird_party/hnswlib-0.8.0 hnsw_time.cc -o "$dst/hnsw_time_r27"
      g++ "${flags[@]}" pqr_time.cc -o "$dst/pqr_time_r27"
      ;;
    detlsh|dblsh|pmlsh|lshapg|srs|disk-r2lsh|disk-vhp)
      bash baselines/r27/legacy.sh "$method" "$dst" ;;
    *) bash baselines/"$method"/build.sh "$dst" "${flags[@]}" ;;
  esac
done
