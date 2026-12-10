#!/bin/bash
set -euo pipefail
source /etc/profile.d/modules.sh
module unload mpi/mpich/4.3.0
module load mpi/mpich/4.3.0
out=experiments/final-20261117
mkdir -p "$out/bin"
make -C solution -j2 ARCH_FLAGS='-march=icelake-server -mtune=icelake-server -mprefer-vector-width=512'
for kind in serial omp mpi hybrid; do cp "solution/bin/wave_$kind" "$out/bin/$kind"; done
{ g++ --version; mpichversion; echo 'ARCH_FLAGS=-march=icelake-server -mtune=icelake-server -mprefer-vector-width=512'; sha256sum solution/src/* "$out/bin/"*; } > "$out/build-provenance.txt"
