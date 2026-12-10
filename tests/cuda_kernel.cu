#define main solver_main
#include "../src/wave_cuda.cu"
#undef main

int main() {
    try {
        CUDA(cudaSetDevice(0));
        const std::array<int, 3> shapes[] = {{{3, 5, 7}}, {{19, 17, 13}},
                                            {{65, 33, 67}}, {{129, 65, 31}}};
        for (const auto &shape : shapes) {
            Grid g{shape[0], shape[1], shape[2], 1, 1, 1};
            size_t cells = size_t(g.nx + 2) * (g.ny + 2) * (g.nz + 2);
            int n = std::max(g.nx, std::max(g.ny, g.nz)) + 2;
            std::vector<double> curr(cells), prev(cells), got(cells), sine(n, 1);
            for (int i = 0; i < g.nx + 2; ++i)
                for (int j = 0; j < g.ny + 2; ++j)
                    for (int k = 0; k < g.nz + 2; ++k) {
                        size_t q = g.idx(i, j, k);
                        curr[q] = std::sin(.17 * i + .13 * j) + std::cos(.11 * k);
                        prev[q] = .97 * curr[q] + .003 * std::sin(double(q));
                    }
            Buffer dc(cells), dp(cells), dn(cells), ds(n), partial(6 * STRIDE);
            CUDA(cudaMemcpy(dc.data, curr.data(), cells * 8, cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(dp.data, prev.data(), cells * 8, cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(ds.data, sine.data(), n * 8, cudaMemcpyHostToDevice));
            for (int first = 0; first < 2; ++first) {
                for (int split = 0; split < 2; ++split) {
                    CUDA(cudaMemset(dn.data, 0, cells * 8));
                    CUDA(cudaMemset(partial.data, 0, 6 * STRIDE * 8));
                    int origin = split ? 2 : 1, cut = split ? 2 : 0;
                    rolling<BX><<<rolling_blocks(g.nx - cut, g.ny - cut, g.nz - cut),
                              ROLL_THREADS>>>(
                        dp.data, dc.data, dn.data, ds.data, g.nx - cut, g.ny - cut,
                        g.nz - cut, origin, g.nz + 2, size_t(g.ny + 2) * (g.nz + 2),
                        0, 0, 0, 1.1, 1.7, 2.3, .01, first, 1, 1, partial.data);
                    if (split) {
                        size_t work = g.volume() - g.bulk();
                        advance<<<blocks(work), BLOCK>>>(
                            dp.data, dc.data, dn.data, ds.data, g, 2, work,
                            1.1, 1.7, 2.3, .01, first, 1, 1, partial.data + 3 * STRIDE);
                    }
                    CUDA(cudaGetLastError());
                    CUDA(cudaMemcpy(got.data(), dn.data, cells * 8, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < g.nx + 2; ++i)
                        for (int j = 0; j < g.ny + 2; ++j)
                            for (int k = 0; k < g.nz + 2; ++k) {
                                size_t q = g.idx(i, j, k);
                                double ref = 0;
                                if (i && i <= g.nx && j && j <= g.ny && k && k <= g.nz) {
                                    double c = curr[q];
                                    double lap = (curr[g.idx(i-1,j,k)] - 2*c +
                                                  curr[g.idx(i+1,j,k)]) * 1.1 +
                                        (curr[g.idx(i,j-1,k)] - 2*c + curr[g.idx(i,j+1,k)]) * 1.7 +
                                        (curr[g.idx(i,j,k-1)] - 2*c + curr[g.idx(i,j,k+1)]) * 2.3;
                                    ref = (first ? c : 2*c - prev[q]) +
                                          (first ? .5 : 1.) * .01 * lap;
                                }
                                if (!std::isfinite(got[q]) || std::abs(got[q] - ref) > 2e-12)
                                    throw std::runtime_error("full-field CUDA mismatch");
                            }
                }
            }
        }
        std::cout << "PASS: asymmetric fields, full/split kernels, first/ordinary steps\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
