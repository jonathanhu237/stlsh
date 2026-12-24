#!/usr/bin/env bash
set -euo pipefail
m=$1 dst=$2
src=/s/baselines/$m
tmp=$(mktemp -d)
cd "$tmp"
tar xzf "/s/out/r27/src/$m.tar.gz"
if [[ $m != dblsh ]]; then
  git apply --whitespace=nowarn "$src/${m#disk-}.patch"
fi
if [[ -f $src/r27.patch ]]; then
  git apply --whitespace=nowarn "$src/r27.patch"
fi
case $m in
  dblsh) g++ -std=c++14 -O3 -march=native -I/s/baselines/r27 dbLSH/src/*.cpp -o "$dst/$m" ;;
  pmlsh) make -B -C pmlsh && cp pmlsh/pmlsh "$dst/$m" ;;
  lshapg) make -B -C cppCode/LSH-APG OPT=-O3 lgo && cp cppCode/LSH-APG/lgo "$dst/$m" ;;
  srs)
    make -B srs cal_param
    cp srs cal_param "$dst/" ;;
  disk-*) make -B && cp "${m#disk-}" "$dst/$m" ;;
  detlsh)
    flags=(-D_GNU_SOURCE -I"$src" -O3 -march=native -fopenmp -w -Iinclude -I. -I/s/baselines/r27)
    gcc "${flags[@]}" -fcommon -c src/utils/isax/{isax_first_buffer_layer,isax_index,isax_node,isax_node_buffer,isax_node_record,isax_node_split,pqueue}.c \
      src/utils/sax/{sax,ts}.c src/utils/{query,indexing,encoding}_support.c
    g++ "${flags[@]}" src/main/DETLSH.cpp ./*.o -lm -lpthread -o "$dst/$m"
    ln -sf detlsh "$dst/pdetlsh" ;;
esac
