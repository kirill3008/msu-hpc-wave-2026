#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
module load OpenMPI/4.0.0
mkdir -p experiments/cuda-two-layer/bin build
nvcc=/usr/local/cuda-10.2/bin/nvcc
for arch in sm_35 sm_60; do
 flags=(-O3 -std=c++11 -lineinfo -DOMPI_SKIP_MPICXX -arch="$arch" -ccbin=mpicc)
 "$nvcc" "${flags[@]}" src/wave_cuda.cu -lstdc++ -lm \
   -o "experiments/cuda-two-layer/bin/two_$arch"
 "$nvcc" "${flags[@]}" tests/cuda_kernel.cu -lstdc++ -lm \
   -o "experiments/cuda-two-layer/bin/check_$arch"
done
"$nvcc" -O3 -std=c++11 -lineinfo -DOMPI_SKIP_MPICXX -arch=sm_60 -ccbin=mpicc \
 experiments/cuda-two-layer/baseline/wave_cuda.cu -lstdc++ -lm \
 -o experiments/cuda-two-layer/bin/three_sm_60
sha256sum src/* tests/cuda_kernel.cu experiments/cuda-two-layer/baseline/* \
 experiments/cuda-two-layer/bin/* > build/two-layer-provenance.txt
