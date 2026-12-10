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

// Каждый блок — один warp. Shared memory и атомарные операции не используются.
const int FINAL_WARPS = 128;
__global__ void reduce_partials(const double *partial, double *scratch) {
    const int metric = blockIdx.y;
    double value = 0;
    for (int q = blockIdx.x * 32 + threadIdx.x; q < 2 * REDUCE_STRIDE;
         q += FINAL_WARPS * 32) {
        const int offset = (q / REDUCE_STRIDE * 3 + metric) * REDUCE_STRIDE;
        value = fmax(value, partial[offset + q % REDUCE_STRIDE]);
    }
    value = warp_max(value);
    if (threadIdx.x == 0) scratch[metric * FINAL_WARPS + blockIdx.x] = value;
}

__global__ void reduce_final(const double *scratch, double *result) {
    const int metric = blockIdx.x;
    double value = 0;
    for (int q = threadIdx.x; q < FINAL_WARPS; q += 32)
        value = fmax(value, scratch[metric * FINAL_WARPS + q]);
    value = warp_max(value);
    if (threadIdx.x == 0) result[metric] = value;
}
