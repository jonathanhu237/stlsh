# Builds the programs where the experiment scripts look for them. Linux on x86-64 with AVX2 and FMA, GCC 11 or newer.
#   make            the two modes of STLSH and the generator of the threshold tables
#   make rivals     our drivers for HNSW, PQR and the exact scan
#   make earlier    two earlier versions of the guaranteed mode, which some experiments run
#   make example    builds, then runs research/example.py on synthetic data (needs NumPy and SciPy)
# Settings: CXX, EIGEN (folder that holds Eigen/Dense), ARCH (native, or x86-64-v3 for a binary that runs on other CPUs), MPFR.
ifeq ($(origin CXX),default)
CXX := g++
endif
EIGEN ?= /usr/include/eigen3
ARCH ?= native
MPFR ?= -lmpfr
PYTHON ?= python3
R := research
FLAGS := -O3 -DNDEBUG -march=$(ARCH) -fopenmp -I$(EIGEN)

all: $(R)/src81/stlsh_r81 $(R)/fast/fast7 $(R)/consult/r74/table74
rivals: $(R)/hnsw_time_r31 $(R)/pqr_time_r31 $(R)/scan_time
earlier: $(R)/src78/stlsh_r78 $(R)/src74/stlsh_r74

# The guaranteed mode: src81 is the final version
$(R)/src81/stlsh_r81: $(R)/src81/stlsh.cc $(R)/src81/order33.h $(R)/src81/consult/r31/order.h
	$(CXX) -std=c++17 $(FLAGS) $< -o $@ -lmvec

$(R)/src78/stlsh_r78: $(R)/src78/stlsh.cc $(R)/src78/order33.h $(R)/src78/consult/r31/order.h
	$(CXX) -std=c++17 $(FLAGS) $< -o $@ -lmvec

$(R)/src74/stlsh_r74: $(R)/src74/stlsh.cc $(R)/src74/order33.h $(R)/src74/consult/r31/order.h
	$(CXX) -std=c++17 $(FLAGS) $< -o $@ -lmvec

# The fast mode
$(R)/fast/fast7: $(R)/fast/fast7.cc $(R)/fast/scan7.h
	$(CXX) -std=c++20 $(filter-out -DNDEBUG,$(FLAGS)) -DCOORDINATES=32 $< -o $@

# The threshold tables
$(R)/consult/r74/table74: $(R)/consult/r74/table.cc
	$(CXX) -std=c++17 -O2 -fopenmp $< -o $@ $(MPFR)

# HNSW: hnsw_time.cc with the seed of the graph as an option
$(R)/hnsw_time_r31: $(R)/hnsw_time.cc
	sed 's/efc, 100)/efc, std::stoul(get("seed", "100")))/' $< > $@.cc
	grep -q 'efc, std::stoul' $@.cc
	$(CXX) -std=c++17 $(FLAGS) -I$(R)/third_party/hnswlib-0.8.0 $@.cc -o $@
	rm $@.cc

$(R)/pqr_time_r31: $(R)/pqr_r31.cc
	$(CXX) -std=c++17 $(FLAGS) $< -o $@

$(R)/scan_time: $(R)/scan_time.cc $(R)/baselines/r27/common.h
	$(CXX) -std=c++17 $(FLAGS) -I$(R)/baselines/r27 $< -o $@

example: all
	$(PYTHON) $(R)/example.py

clean:
	rm -f $(R)/src81/stlsh_r81 $(R)/src78/stlsh_r78 $(R)/src74/stlsh_r74 $(R)/fast/fast7 $(R)/consult/r74/table74 $(R)/hnsw_time_r31 $(R)/pqr_time_r31 $(R)/scan_time

.PHONY: all rivals earlier example clean
