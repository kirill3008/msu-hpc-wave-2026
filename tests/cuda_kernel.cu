#define main solver_main
#include "../src/wave_cuda.cu"
#undef main

// Проверяется каждый узел, включая неизменяемые границы, после каждого шага.
template <int TileX>
void check_fields() {
    const std::array<int, 3> shapes[] = {{{3, 5, 7}}, {{19, 17, 13}},
                                        {{65, 33, 67}}, {{129, 65, 31}}};
    for (const auto &shape : shapes) {
        Grid g{shape[0], shape[1], shape[2], 1, 1, 1};
        size_t cells = size_t(g.nx + 2) * (g.ny + 2) * (g.nz + 2);
        int n = std::max(g.nx, std::max(g.ny, g.nz)) + 2;
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<double> curr(cells), prev(cells), got(cells), sine(n, 1);
            for (int i = 0; i < g.nx + 2; ++i)
                for (int j = 0; j < g.ny + 2; ++j)
                    for (int k = 0; k < g.nz + 2; ++k) {
                        size_t q = g.idx(i, j, k);
                        curr[q] = std::sin(.17 * i + .13 * j) + std::cos(.11 * k);
                        prev[q] = .97 * curr[q] + .003 * std::sin(double(q));
                    }
            Buffer dc(cells), dp(cells), ds(n), partial(6 * STRIDE);
            CUDA(cudaMemcpy(dc.data, curr.data(), cells * 8, cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(dp.data, prev.data(), cells * 8, cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(ds.data, sine.data(), n * 8, cudaMemcpyHostToDevice));
            double *current = dc.data, *previous = dp.data;
            for (int step = 0; step < 7; ++step) {
                bool first = step == 0;
                CUDA(cudaMemset(partial.data, 0, 6 * STRIDE * 8));
                if (mode != 2) {
                    int origin = mode == 1 ? 2 : 1, cut = mode == 1 ? 2 : 0;
                    rolling<TileX><<<rolling_blocks(g.nx-cut, g.ny-cut, g.nz-cut, TileX),
                                     TileX * BY>>>(
                        previous, current, ds.data, g.nx-cut, g.ny-cut, g.nz-cut,
                        origin, g.nz+2, size_t(g.ny+2) * (g.nz+2),
                        0, 0, 0, 1.1, 1.7, 2.3, .01, first, 1, 1, partial.data);
                }
                if (mode != 0) {
                    size_t work = mode == 1 ? g.volume() - g.bulk() : g.volume();
                    advance<<<blocks(work), BLOCK>>>(
                        previous, current, ds.data, g, mode == 1 ? 2 : 0, work,
                        1.1, 1.7, 2.3, .01, first, 1, 1, partial.data + 3 * STRIDE);
                }
                CUDA(cudaGetLastError());
                CUDA(cudaMemcpy(got.data(), previous, cells * 8, cudaMemcpyDeviceToHost));
                std::vector<double> next = prev;
                for (int i = 1; i <= g.nx; ++i)
                    for (int j = 1; j <= g.ny; ++j)
                        for (int k = 1; k <= g.nz; ++k) {
                            size_t q = g.idx(i,j,k);
                            double c = curr[q];
                            double lap = (curr[g.idx(i-1,j,k)]-2*c+curr[g.idx(i+1,j,k)])*1.1 +
                                (curr[g.idx(i,j-1,k)]-2*c+curr[g.idx(i,j+1,k)])*1.7 +
                                (curr[g.idx(i,j,k-1)]-2*c+curr[g.idx(i,j,k+1)])*2.3;
                            next[q] = (first ? c : 2*c-prev[q]) + (first ? .5 : 1.)*.01*lap;
                        }
                for (size_t q = 0; q < cells; ++q)
                    if (!std::isfinite(got[q]) || std::abs(got[q]-next[q]) > 2e-12)
                        throw std::runtime_error("two-layer full-field CUDA mismatch");
                prev.swap(curr);
                curr.swap(next);
                std::swap(previous, current);
            }
        }
    }
}

int main() {
    try {
        CUDA(cudaSetDevice(0));
        check_fields<32>();
        check_fields<64>();
        std::cout << "PASS: two layers, asymmetric fields, 7 steps, both blocks, 3 modes\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
