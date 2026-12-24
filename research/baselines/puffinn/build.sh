#!/usr/bin/env bash
set -euo pipefail
dst=$1
shift
cp -r /src/puffinn/include /tmp/include
cd /tmp/include
git apply /s/baselines/puffinn/r27.patch
g++ "$@" -I. /s/baselines/puffinn/main.cc -o /tmp/puffinn
if ! cmp -s /tmp/puffinn "$dst/puffinn"; then
  cp /tmp/puffinn "$dst/puffinn.next"
  mv "$dst/puffinn.next" "$dst/puffinn"
fi

# Enron needs double precision for the lift and candidate comparisons.
sed -i 's/float/double/g' puffinn/format/real_vector.hpp
sed -i -e 's/float compute_similarity(float\* x, float\* y/double compute_similarity(double* x, double* y/' \
       -e 's/const float \* const vec/const double * const vec/' \
       -e 's/float dot = 0/double dot = 0/' puffinn/hash/simhash.hpp
sed -i -e 's/uint32_t, float/uint32_t, double/' -e 's/float minval/double minval/' \
       -e 's/float value/double value/' -e 's/1.0f/1.0/g' -e 's/0.0f/0.0/g' puffinn/maxbuffer.hpp
g++ "$@" -I. /s/baselines/puffinn/main.cc -o "$dst/puffinn64"
