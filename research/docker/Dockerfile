# The image of the experiments: GCC 14.3 with Eigen, MPFR, NumPy and SciPy. The scripts know it under two names:
#   docker build -t qalsh-h-cmax100:local research/docker
#   docker tag qalsh-h-cmax100:local qalsh-h-calibration:local
FROM gcc:14.3.0
RUN apt-get update && apt-get install -y --no-install-recommends \
      libeigen3-dev libmpfr-dev libboost-dev libcli11-dev nlohmann-json3-dev cmake ninja-build \
      python3 python3-numpy python3-scipy util-linux \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
