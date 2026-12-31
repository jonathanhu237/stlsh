#!/usr/bin/env bash
# Fetches a method at the revision that we measured, applies our patch and compiles it.
#
#   bash baselines/build.sh <work folder> <method ...>
#
# Methods: scan hnsw dblsh pmlsh srs lshapg detlsh qalsh puffinn falconnpp lccs roargraph adsampling pqr. The programs go to <work folder>/bin.
# RaBitQ, SymphonyQG, Faiss, TurboQuant and Vamana come from Python packages (see README.md).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(mkdir -p "$1" && cd "$1" && pwd)
shift
bin=$work/bin drivers=$here/drivers
export GIT_CEILING_DIRECTORIES=$work  # git apply must not take a surrounding repository for its own
mkdir -p "$bin"
flags=(-std=c++17 -O3 -DNDEBUG -march=native -fopenmp -I"$drivers" -I/usr/include/eigen3)

fetch() {  # <name> <url> <commit>: a clean copy in <work folder>/<name>
  if [[ ! -d $work/$1.git ]]; then git clone -q --bare "$2" "$work/$1.git"; fi
  rm -rf "${work:?}/$1"
  mkdir "$work/$1"
  git -C "$work/$1.git" archive "$3" | tar x -C "$work/$1"
  cd "$work/$1"
}
apply() { for p in "$@"; do git apply --whitespace=nowarn "$here/patches/$p.patch"; done; }

for method in "$@"; do
  echo "== $method"
  case $method in
    scan) g++ "${flags[@]}" "$drivers/scan.cc" -o "$bin/scan" ;;
    hnsw) g++ "${flags[@]}" -I"$here/../third_party/hnswlib-0.8.0" "$drivers/hnsw.cc" -o "$bin/hnsw" ;;
    dblsh)
      fetch dblsh https://github.com/Jacyhust/DB-LSH 9e0f446154c3f6e302e42d2c3575f7a0c362e6a4
      apply dblsh
      g++ -std=c++14 -O3 -march=native -I"$drivers" dbLSH/src/*.cpp -o "$bin/dblsh" ;;
    pmlsh)
      fetch pmlsh https://github.com/Jacyhust/PM-LSH 7dc54bac4548106c1537a53644f313c9fe714a52
      apply pmlsh
      make -B -C pmlsh
      cp pmlsh/pmlsh "$bin/pmlsh" ;;
    srs)
      fetch srs https://github.com/DBAIWangGroup/SRS 0bdf8aa436d237c23d278160dce85c589298daec
      apply srs srs-timing
      make -B srs cal_param
      cp srs cal_param "$bin/" ;;
    lshapg)
      fetch lshapg https://github.com/Jacyhust/LSH-APG 291d5d7ea5160945eafeaccc480040759458989b
      apply lshapg
      make -B -C cppCode/LSH-APG OPT=-O3 lgo
      cp cppCode/LSH-APG/lgo "$bin/lshapg" ;;
    detlsh)
      fetch detlsh https://github.com/WeiJiuQi/DET-LSH f54bcddbae2f88f8ab56c59d82bda486f6accf8e
      apply detlsh detlsh-timing
      cp "$drivers/detlsh_pin.h" pin.h
      c=(-D_GNU_SOURCE -O3 -march=native -fopenmp -w -Iinclude -I. -I"$drivers")
      gcc "${c[@]}" -fcommon -c src/utils/isax/{isax_first_buffer_layer,isax_index,isax_node,isax_node_buffer,isax_node_record,isax_node_split,pqueue}.c \
        src/utils/sax/{sax,ts}.c src/utils/{query,indexing,encoding}_support.c
      g++ "${c[@]}" src/main/DETLSH.cpp ./*.o -lm -lpthread -o "$bin/detlsh" ;;
    qalsh)
      fetch qalsh https://github.com/HuangQiang/QALSH_Mem c3e92ae7784fa6f5b62cc5dd2c0dc597e276f8a0
      cd methods  # the number of candidates becomes a setting
      sed -i 's/int   candidates = CANDIDATES+top_k-1/int   candidates = std::atoi(std::getenv("BENCH_CAP"))+top_k-1/' qalsh.h
      grep -q BENCH_CAP qalsh.h
      g++ "${flags[@]}" -include cstdint -I. "$drivers/qalsh.cc" pri_queue.cc random.cc util.cc -o "$bin/qalsh" ;;
    puffinn)
      fetch puffinn https://github.com/puffinn/puffinn fd86b0d6591450dcaf32aa8f7bd988f7301adb1a
      cd include
      apply puffinn
      g++ "${flags[@]}" -I. "$drivers/puffinn.cc" -o "$bin/puffinn" ;;
    falconnpp)
      fetch falconnpp https://github.com/NinhPham/FalconnPP c6c4cf1e5de4e9430ec7f36f30ca091561cb444c
      cd src
      gcc -O3 -march=native -c fht.c fast_copy.c
      g++ "${flags[@]}" -I. "$drivers/falconnpp.cc" falconnpp.cpp utilities.cpp fht.o fast_copy.o -o "$bin/falconnpp" ;;
    lccs)
      fetch lccs https://github.com/1flei/lccs-lsh c903e557587de366e6ad67e8681b04061989bd6f
      g++ "${flags[@]}" -include array -I. "$drivers/lccs.cc" pri_queue.cc -o "$bin/lccs" ;;
    roargraph)
      fetch robin-map https://github.com/Tessil/robin-map 5eace6f
      fetch roargraph https://github.com/matchyc/RoarGraph 7c9ef95
      patch -p1 < "$here/patches/roargraph.patch"
      g++ -std=c++17 -Ofast -DNDEBUG -march=native -mtune=native -ftree-vectorize -DINFO -fopenmp -Iinclude -I../robin-map/include \
        src/index_bipartite.cpp src/index.cpp "$drivers/roargraph.cc" -o "$bin/roargraph" ;;
    adsampling)
      fetch adsampling https://github.com/gaoj0017/ADSampling 0d05ba42d73a75036ed9b223ee7911c6cc471450
      for part in ivf hnsw; do g++ "${flags[@]}" -ffast-math -w -Isrc "$drivers/adsampling_$part.cc" -o "$bin/adsampling_$part"; done ;;
    pqr) g++ "${flags[@]}" "$drivers/pqr.cc" -o "$bin/pqr" ;;
    *) echo "unknown method $method" >&2; exit 2 ;;
  esac
done
