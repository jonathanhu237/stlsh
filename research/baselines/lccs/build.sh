#!/usr/bin/env bash
set -euo pipefail
dst=$1
shift
cd /src/lccs-lsh
g++ "$@" -include array -I. /s/baselines/lccs/main.cc pri_queue.cc -o "$dst/lccs"
