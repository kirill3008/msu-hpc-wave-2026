#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
module load OpenMPI/4.0.0
mkdir -p experiments/cuda-polish/bin build
nvcc=/usr/local/cuda-10.2/bin/nvcc
flags=(-O3 -std=c++11 -lineinfo -DOMPI_SKIP_MPICXX -arch=sm_60 -ccbin=mpicc)
"$nvcc" "${flags[@]}" experiments/cuda-polish/baseline/wave_cuda.cu -lstdc++ -lm \
  -o experiments/cuda-polish/bin/baseline
for bx in 32 64; do
  for depth in 16 32 64; do
    "$nvcc" "${flags[@]}" -DBX="$bx" -DDEPTH="$depth" src/wave_cuda.cu -lstdc++ -lm \
      -o "experiments/cuda-polish/bin/b${bx}d${depth}"
  done
done
"$nvcc" "${flags[@]}" tests/cuda_kernel.cu -lstdc++ -lm \
  -o experiments/cuda-polish/bin/check
"$nvcc" "${flags[@]}" tests/cuda_reduction.cu -lstdc++ -lm \
  -o experiments/cuda-polish/bin/check-reduction
"$nvcc" -O3 -std=c++11 -lineinfo -DOMPI_SKIP_MPICXX -arch=sm_35 -ccbin=mpicc \
  src/wave_cuda.cu -lstdc++ -lm \
  -o experiments/cuda-polish/bin/sm35
sha256sum src/* experiments/cuda-polish/bin/* > build/polish-provenance.txt
