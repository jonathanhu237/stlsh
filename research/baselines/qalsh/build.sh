#!/usr/bin/env bash
set -euo pipefail
dst=$1
shift
cp -r /src/qalsh-mem/methods /tmp/qalsh
cd /tmp/qalsh
sed -i 's/int   candidates = CANDIDATES+top_k-1/int   candidates = std::atoi(std::getenv("R27_CAP"))+top_k-1/' qalsh.h
g++ "$@" -include cstdint -I. /s/baselines/qalsh/main.cc pri_queue.cc random.cc util.cc -o "$dst/qalsh"
