#pragma once
#include "common.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>

Errors update_step(bool first, const Grid &grid, const Field &curr, Field &prev,
                   const std::array<std::vector<double>, 3> &sine, std::array<double, 3> invh2,
                   double scale, double exact_amp, double modal_amp);

// Несимметричное поле: обмены разных осей не должны случайно компенсировать друг друга.
inline double initial(int i, int j, int k, int n) {
    double x = double(i) / (n - 1), y = double(j) / (n - 1), z = double(k) / (n - 1);
    return x * (1 - x) * y * (1 - y) * z * (1 - z) * (1 + x + 2 * y + 3 * z);
}

inline void check_kernel(int n, const Grid &local, const std::function<void(Field &)> &exchange) {
    Options options;
    options.n = n;
    options.length = {{1, 1.5, 2}};
    const auto c = coefficients(options);
    const auto sine = sine_table(options, local);
    Grid whole(n);
    Field previous(whole), current(whole), next(whole), prev(local), curr(local);
    previous.clear();
    current.clear();
    next.clear();
    prev.clear();
    curr.clear();
    for (int i = 0; i < n - 2; ++i)
        for (int j = 0; j < n - 2; ++j)
            for (int k = 0; k < n - 2; ++k)
                current(i, j, k) = initial(i + 1, j + 1, k + 1, n);
    for (int i = 0; i < local.count[0]; ++i)
        for (int j = 0; j < local.count[1]; ++j)
            for (int k = 0; k < local.count[2]; ++k)
                curr(i, j, k) = initial(local.global_index(0, i), local.global_index(1, j),
                                        local.global_index(2, k), n);

    for (int step = 1; step <= 21; ++step) {
        double scale = (step == 1 ? 0.5 : 1) * c.dt * c.dt;
        // Независимый трёхслойный эталон, прямые индексы без SIMD и указателей на строки.
        for (int i = 0; i < n - 2; ++i)
            for (int j = 0; j < n - 2; ++j)
                for (int k = 0; k < n - 2; ++k) {
                    double lap =
                        (current(i - 1, j, k) - 2 * current(i, j, k) + current(i + 1, j, k)) *
                            c.invh2[0] +
                        (current(i, j - 1, k) - 2 * current(i, j, k) + current(i, j + 1, k)) *
                            c.invh2[1] +
                        (current(i, j, k - 1) - 2 * current(i, j, k) + current(i, j, k + 1)) *
                            c.invh2[2];
                    next(i, j, k) =
                        (step == 1 ? current(i, j, k) : 2 * current(i, j, k) - previous(i, j, k)) +
                        scale * lap;
                }
        previous.swap(current);
        current.swap(next);
        exchange(curr);
        update_step(step == 1, local, curr, prev, sine, c.invh2, scale, 1, 1);
        prev.swap(curr);
        for (int i = 0; i < local.count[0]; ++i)
            for (int j = 0; j < local.count[1]; ++j)
                for (int k = 0; k < local.count[2]; ++k) {
                    double expected =
                        current(local.global_index(0, i) - 1, local.global_index(1, j) - 1,
                                local.global_index(2, k) - 1);
                    assert(std::isfinite(curr(i, j, k)));
                    assert(std::abs(curr(i, j, k) - expected) < 2e-12);
                }
    }
}
