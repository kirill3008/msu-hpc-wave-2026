#!/bin/bash
set -eo pipefail
module load OpenMPI/4.0.0
out=experiments/final-20261117
mkdir -p "$out/bin" "$out/objects" "$out/runtime"
cp -L build/gcc13/runtime/libgomp.so.1 "$out/runtime/libgomp.so.1"
cc="$PWD/toolchains/gcc13/bin/powerpc64le-conda-linux-gnu-g++"
headers=(-nostdinc++ -isystem /usr/include/c++/4.8.2 -isystem /usr/include/c++/4.8.2/ppc64le-redhat-linux -isystem /usr/include/c++/4.8.2/backward -isystem /usr/include)
flags=(-D__remove_cv=__libstdcxx48_remove_cv -O3 -std=c++11 -mcpu=power8 -mtune=power8 -DOMPI_SKIP_MPICXX -Ibuild/gcc13/include -Isolution/src)
"$cc" "${headers[@]}" "${flags[@]}" -c solution/src/common.cc -o "$out/objects/common.o"
"$cc" "${headers[@]}" "${flags[@]}" -I/polusfs/soft/ompi4.0.0/include -c solution/src/mpi_common.cc -o "$out/objects/mpi_common.o"
for kind in serial omp mpi hybrid; do
 extra=(-fopenmp-simd); libs=(); objs=("$out/objects/common.o"); linker=g++
 case "$kind" in mpi|hybrid) extra+=(-I/polusfs/soft/ompi4.0.0/include -pthread); linker=mpicxx; objs+=("$out/objects/mpi_common.o");; esac
 case "$kind" in omp|hybrid) extra+=(-fopenmp); libs=("$PWD/$out/runtime/libgomp.so.1" '-Wl,-rpath,$ORIGIN/../runtime' -pthread);; esac
 "$cc" "${headers[@]}" "${flags[@]}" "${extra[@]}" -c "solution/src/wave_$kind.cpp" -o "$out/objects/$kind.o"
 "$linker" "$out/objects/$kind.o" "${objs[@]}" "${libs[@]}" -o "$out/bin/$kind"
done
for kind in cuda mpi_cuda gpu_block; do
 /usr/local/cuda-10.2/bin/nvcc -O3 -std=c++11 -arch=sm_60 -DOMPI_SKIP_MPICXX -Isolution/src -I/polusfs/soft/ompi4.0.0/include -Xcompiler -pthread -c "solution/src/wave_$kind.cu" -o "$out/objects/$kind.o"
 mpicxx "$out/objects/$kind.o" -L/usr/local/cuda-10.2/lib64 -Wl,-rpath,/usr/local/cuda-10.2/lib64 -lcudart -o "$out/bin/$kind"
done
{ "$cc" --version; /usr/local/cuda-10.2/bin/nvcc --version; printf '%s\n' "${flags[*]}"; sha256sum solution/src/* "$out/bin/"* "$out/runtime/"*; } > "$out/build-provenance.txt"
