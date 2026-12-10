CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -Wpedantic
# Архитектура задаётся явно: frontend и вычислительный узел могут различаться.
ARCH_FLAGS ?=
MPI_FLAGS ?= -DOMPI_SKIP_MPICXX
LDLIBS ?=

.PHONY: all cpu test clean
all: bin/wave_serial bin/wave_omp bin/wave_mpi bin/wave_hybrid
cpu: bin/wave_serial bin/wave_omp

bin:
	mkdir -p bin

bin/wave_serial: src/wave_serial.cpp src/common.cc src/common.h src/profile.h | bin
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) $(filter %.cpp %.cc,$^) $(LDLIBS) -o $@

bin/wave_omp: src/wave_omp.cpp src/common.cc src/common.h src/profile.h | bin
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) -fopenmp $(filter %.cpp %.cc,$^) $(LDLIBS) -o $@

MPI_COMMON = src/common.cc src/common.h src/mpi_common.cc src/mpi_common.h src/profile.h
bin/wave_mpi: src/wave_mpi.cpp $(MPI_COMMON) | bin
	$(MPICXX) $(CXXFLAGS) $(ARCH_FLAGS) $(MPI_FLAGS) -fopenmp-simd \
		$(filter %.cpp %.cc,$^) $(LDLIBS) -o $@

bin/wave_hybrid: src/wave_hybrid.cpp $(MPI_COMMON) | bin
	$(MPICXX) $(CXXFLAGS) $(ARCH_FLAGS) $(MPI_FLAGS) -fopenmp \
		$(filter %.cpp %.cc,$^) $(LDLIBS) -o $@

test: all
	python3 tests/check.py

clean:
	rm -rf bin

bin/serial_test.o: src/wave_serial.cpp src/common.h | bin
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) -fopenmp-simd -Dmain=solver_main -c $< -o $@

bin/omp_test.o: src/wave_omp.cpp src/common.h | bin
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) -fopenmp -Dmain=solver_main -c $< -o $@

bin/mpi_test.o: src/wave_mpi.cpp src/common.h src/mpi_common.h | bin
	$(MPICXX) $(CXXFLAGS) $(ARCH_FLAGS) $(MPI_FLAGS) -fopenmp-simd \
		-Dmain=solver_main -c $< -o $@

bin/hybrid_test.o: src/wave_hybrid.cpp src/common.h src/mpi_common.h | bin
	$(MPICXX) $(CXXFLAGS) $(ARCH_FLAGS) $(MPI_FLAGS) -fopenmp -Dmain=solver_main -c $< -o $@

bin/check_serial: tests/local_kernel.cpp tests/kernel_reference.h bin/serial_test.o src/common.cc
	$(CXX) $(CXXFLAGS) -Isrc $(filter %.cpp %.cc %.o,$^) $(LDLIBS) -o $@

bin/check_omp: tests/local_kernel.cpp tests/kernel_reference.h bin/omp_test.o src/common.cc
	$(CXX) $(CXXFLAGS) -Isrc -fopenmp $(filter %.cpp %.cc %.o,$^) $(LDLIBS) -o $@

bin/check_mpi: tests/mpi_kernel.cpp tests/kernel_reference.h bin/mpi_test.o $(MPI_COMMON)
	$(MPICXX) $(CXXFLAGS) $(MPI_FLAGS) -Isrc $(filter %.cpp %.cc %.o,$^) $(LDLIBS) -o $@

bin/check_hybrid: tests/mpi_kernel.cpp tests/kernel_reference.h bin/hybrid_test.o $(MPI_COMMON)
	$(MPICXX) $(CXXFLAGS) $(MPI_FLAGS) -Isrc -fopenmp \
		$(filter %.cpp %.cc %.o,$^) $(LDLIBS) -o $@

test: bin/check_serial bin/check_omp bin/check_mpi bin/check_hybrid

# Required CUDA build interface; CUDA 10.2 supports both Kepler and Pascal.
ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCC ?= nvcc
CUDA_FLAGS ?= -O3 -std=c++11 -lineinfo -DOMPI_SKIP_MPICXX

.PHONY: cuda
cuda: bin/wave_cuda

bin/wave_cuda: src/wave_cuda.cu src/cuda_common.cuh src/rolling.cuh src/warp_reduce.cuh src/gpu_profile.cuh src/profile.h | bin
	$(NVCC) $(CUDA_FLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) $< -lstdc++ -lm -o $@

bin/cuda_kernel_test: tests/cuda_kernel.cu src/wave_cuda.cu src/rolling.cuh src/warp_reduce.cuh src/gpu_profile.cuh src/profile.h | bin
	$(NVCC) $(CUDA_FLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) $< -lstdc++ -lm -o $@

bin/cuda_reduction_test: tests/cuda_reduction.cu src/cuda_common.cuh src/warp_reduce.cuh | bin
	$(NVCC) $(CUDA_FLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) $< -lstdc++ -lm -o $@
