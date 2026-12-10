// A block processes tiles in j/k and short runs in i. Curr is never overwritten.
#ifndef BX
#define BX 64
#endif
#ifndef DEPTH
#define DEPTH 64
#endif
const int BY = 4;
const int ROLL_THREADS = BX * BY;
#include "warp_reduce.cuh"

template <int TileX = BX>
__global__ void rolling(double *prev, const double *curr,
                        const double *sine, int ni, int nj, int nk, int origin,
                        int pitch, size_t plane, int sx, int sy, int sz,
                        double ax, double ay, double az, double dt2, bool first,
                        double exact, double modal, double *partial) {
    double error = 0, mode_error = 0;
    const int tx = threadIdx.x % TileX, ty = threadIdx.x / TileX;
    const int tiles_k = (nk + TileX - 1) / TileX, tiles_j = (nj + BY - 1) / BY;
    const int count = tiles_k * tiles_j * ((ni + DEPTH - 1) / DEPTH);
    for (int tile = blockIdx.x; tile < count; tile += gridDim.x) {
        const int k = origin + (tile % tiles_k) * TileX + tx;
        const int j = origin + ((tile / tiles_k) % tiles_j) * BY + ty;
        const int start = origin + (tile / (tiles_k * tiles_j)) * DEPTH;
        const int end = min(origin + ni, start + DEPTH);
        if (j < origin + nj && k < origin + nk) {
            size_t q = size_t(start) * plane + size_t(j) * pitch + k;
            double xm = curr[q - plane], center = curr[q];
            const double sj = sine[sy + j], sk = sine[sz + k];
            for (int i = start; i < end; ++i, q += plane) {
                const double xp = curr[q + plane];
                const double lap = (xm - 2 * center + xp) * ax +
                    (curr[q - pitch] - 2 * center + curr[q + pitch]) * ay +
                    (curr[q - 1] - 2 * center + curr[q + 1]) * az;
                const double value = (first ? center : 2 * center - prev[q]) +
                    (first ? .5 : 1.) * dt2 * lap;
                // Только этот поток читает и перезаписывает prev[q].
                prev[q] = value;
                const double phi = sine[sx + i] * sj * sk;
                error = fmax(error, isfinite(value) ? fabs(value - phi * exact) : INFINITY);
                mode_error = fmax(mode_error,
                    isfinite(value) ? fabs(value - phi * modal) : INFINITY);
                xm = center;
                center = xp;
            }
        }
    }
    store_errors(error, mode_error, partial);
}

int rolling_blocks(int ni, int nj, int nk, int tile_x = BX) {
    return std::min(BLOCK_LIMIT,
        ((nk + tile_x - 1) / tile_x) * ((nj + BY - 1) / BY) * ((ni + DEPTH - 1) / DEPTH));
}
