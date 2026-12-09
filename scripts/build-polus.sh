#!/bin/bash
set -eo pipefail
module load OpenMPI/4.0.0
: "${WAVE_TOOLCHAIN_ROOT:?Set WAVE_TOOLCHAIN_ROOT to the existing GCC13 toolchain project}"
mkdir -p build runtime bin
cp -L "$WAVE_TOOLCHAIN_ROOT/build/gcc13/runtime/libgomp.so.1" runtime/libgomp.so.1
cc="$WAVE_TOOLCHAIN_ROOT/toolchains/gcc13/bin/powerpc64le-conda-linux-gnu-g++"
headers=(-nostdinc++ -isystem /usr/include/c++/4.8.2 -isystem /usr/include/c++/4.8.2/ppc64le-redhat-linux -isystem /usr/include/c++/4.8.2/backward -isystem /usr/include)
flags=(-D__remove_cv=__libstdcxx48_remove_cv -O3 -std=c++11 -mcpu=power8 -mtune=power8 -DOMPI_SKIP_MPICXX -Isrc -I"$WAVE_TOOLCHAIN_ROOT/build/gcc13/include")
"$cc" "${headers[@]}" "${flags[@]}" -c src/common.cc -o build/common.o
"$cc" "${headers[@]}" "${flags[@]}" -I/polusfs/soft/ompi4.0.0/include -c src/mpi_common.cc -o build/mpi_common.o
for kind in serial omp mpi hybrid; do
 extra=(); libs=(); objs=(build/common.o); linker=g++
 case "$kind" in mpi|hybrid) extra+=(-I/polusfs/soft/ompi4.0.0/include -pthread); linker=mpicxx; objs+=(build/mpi_common.o);; esac
 case "$kind" in omp|hybrid) extra+=(-fopenmp); libs=("$PWD/runtime/libgomp.so.1" '-Wl,-rpath,$ORIGIN/../runtime' -pthread);; mpi) extra+=(-fopenmp-simd);; esac
 "$cc" "${headers[@]}" "${flags[@]}" "${extra[@]}" -c "src/wave_$kind.cpp" -o "build/$kind.o"
 "$linker" "build/$kind.o" "${objs[@]}" "${libs[@]}" -o "bin/wave_$kind"
done
for arch in sm_35 sm_60; do
 make -B cuda NVCC=/usr/local/cuda-10.2/bin/nvcc ARCH="$arch" HOST_COMP=mpicc
 cp bin/wave_cuda "bin/wave_cuda_$arch"
done
make bin/cuda_kernel_test NVCC=/usr/local/cuda-10.2/bin/nvcc ARCH=sm_60 HOST_COMP=mpicc
{ "$cc" --version; /usr/local/cuda-10.2/bin/nvcc --version; sha256sum src/* bin/*; } > build/provenance.txt
