#!/usr/bin/env bash
set -euo pipefail
dst=$1
shift
cd /src/falconnpp/src
gcc -O3 -march=native -c fht.c -o /tmp/fht.o
gcc -O3 -march=native -c fast_copy.c -o /tmp/copy.o
g++ "$@" -I. /s/baselines/falconnpp/main.cc falconnpp.cpp utilities.cpp /tmp/{fht,copy}.o -o "$dst/falconnpp"
