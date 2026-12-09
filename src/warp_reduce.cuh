#pragma once

// Kepler CC3.5 supports shuffle of 32-bit registers. Split FP64 explicitly.
__device__ double warp_max(double value) {
    for (int offset = 16; offset; offset /= 2) {
        int lo = __shfl_down_sync(0xffffffffu, __double2loint(value), offset);
        int hi = __shfl_down_sync(0xffffffffu, __double2hiint(value), offset);
        value = fmax(value, __hiloint2double(hi, lo));
    }
    return value;
}

// Eight slots per block allow both 128- and 256-thread kernels to share storage.
// Every thread reaches this function, including inactive boundary lanes.
const int BLOCK_LIMIT = 4096;
const int REDUCE_STRIDE = BLOCK_LIMIT * 8;

__device__ void store_errors(double error, double modal, double *partial) {
    error = warp_max(error);
    modal = warp_max(modal);
    if ((threadIdx.x & 31) == 0) {
        int q = blockIdx.x * 8 + threadIdx.x / 32;
        partial[q] = error;
        partial[REDUCE_STRIDE + q] = fmax(partial[REDUCE_STRIDE + q], error);
        partial[2 * REDUCE_STRIDE + q] = fmax(partial[2 * REDUCE_STRIDE + q], modal);
    }
}
