// Вариант 1: волновое уравнение, FP64, два временных слоя.
#include "mpi_common.h"
#include <algorithm>
#include "profile.h"
#include <cmath>
#include <iostream>
#include <omp.h>

template <bool first>
Errors update(const Grid &d, const Field &curr, Field &prev,
              const std::array<std::vector<double>, 3> &sine, std::array<double, 3> invh2,
              double scale, double exact_amp, double modal_amp) {
    double error = 0, modal = 0;
    const double cx = invh2[0], cy = invh2[1], cz = invh2[2];
// Строки распределяются статически; после цикла объединяются максимумы потоков.
#pragma omp parallel for collapse(2) schedule(static) reduction(max : error, modal)
    for (int i = 0; i < d.count[0]; ++i) {
        for (int j = 0; j < d.count[1]; ++j) {
            const double *center = &curr(i, j, 0);
            const double *xm = &curr(i - 1, j, 0), *xp = &curr(i + 1, j, 0);
            const double *ym = &curr(i, j - 1, 0), *yp = &curr(i, j + 1, 0);
            // Записываемое поле не перекрывается с curr и таблицами синусов.
            double *__restrict__ destination = &prev(i, j, 0);
            const double *sz = sine[2].data();
            const double phi_xy = sine[0][i] * sine[1][j];
            double row_error = 0, row_modal = 0;
// SIMD обрабатывает точки строки; редукция объединяет максимумы векторных полос.
#pragma omp simd reduction(max : row_error, row_modal)
            for (int k = 0; k < d.count[2]; ++k) {
                double lap = (xm[k] - 2 * center[k] + xp[k]) * cx +
                             (ym[k] - 2 * center[k] + yp[k]) * cy +
                             (center[k - 1] - 2 * center[k] + center[k + 1]) * cz;
                double value = (first ? center[k] : 2 * center[k] - destination[k]) + scale * lap;
                destination[k] = value;
                double phi = phi_xy * sz[k];
                row_error = std::max(row_error, std::abs(value - phi * exact_amp));
                row_modal = std::max(row_modal, std::abs(value - phi * modal_amp));
            }
            error = std::max(error, row_error);
            modal = std::max(modal, row_modal);
        }
    }
    return Errors{error, modal};
}

Errors update_step(bool first, const Grid &d, const Field &curr, Field &prev,
                   const std::array<std::vector<double>, 3> &sine, std::array<double, 3> invh2,
                   double scale, double exact_amp, double modal_amp) {
    // Выбор первого шага выполняется один раз до параллельного цикла.
    if (first)
        return update<true>(d, curr, prev, sine, invh2, scale, exact_amp, modal_amp);
    return update<false>(d, curr, prev, sine, invh2, scale, exact_amp, modal_amp);
}

void solve(const Options &o) {
    auto &profile = host_profile();
    const double setup_begin = wall_now();
    const auto c = coefficients(o);
    const double dt = c.dt;
    MpiDomain d(o.n, o.exchange);
    // Для шаблона нужны соседи только текущего слоя. Старый слой перезаписывается на месте.
    Field prev(d), curr(d);
    double mark = wall_now();
#pragma omp parallel for schedule(static)
    for (size_t q = 0; q < curr.storage_size(); ++q) {
        prev.zero_storage_element(q);
        curr.zero_storage_element(q);
    }
    profile.record("zero_loop", mark);
    mark = wall_now();
    const auto sine = sine_table(o, d);
    profile.record("sine_setup", mark);
    int threads = 1;
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
    }
    profile.record("setup_total", setup_begin);
    MPI_Barrier(d.comm);
    const double begin = MPI_Wtime();
    mark = wall_now();
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < d.count[0]; ++i)
        for (int j = 0; j < d.count[1]; ++j)
            for (int k = 0; k < d.count[2]; ++k)
                curr(i, j, k) = sine[0][i] * sine[1][j] * sine[2][k];
    profile.record("initialize_loop", mark);
    double max_error = 0, final_error = 0, modal_error = 0;
    double amp_prev = 1, amp_curr = 1;
    for (int step = 1; step <= o.steps; ++step) {
        mark = wall_now();
        d.exchange(curr);
        profile.record("halo_exchange", mark);
        double factor = step == 1 ? 0.5 : 1.0;
        double exact_amp = std::cos(std::sqrt(c.omega2) * step * dt);
        double amp_next = step == 1 ? 1 - 0.5 * dt * dt * c.lambda
                                    : (2 - dt * dt * c.lambda) * amp_curr - amp_prev;
        mark = wall_now();
        const Errors errors = update_step(step == 1, d, curr, prev, sine, c.invh2, factor * dt * dt,
                                          exact_amp, amp_next);
        profile.record("update_loop", mark);
        max_error = std::max(max_error, errors.analytic);
        final_error = errors.analytic;
        modal_error = std::max(modal_error, errors.modal);
        amp_prev = amp_curr;
        amp_curr = amp_next;
        // Все соседи читались из curr; старое prev уже заменено новым слоем.
        prev.swap(curr);
    }
    double errors[3] = {final_error, max_error, modal_error};
    mark = wall_now();
    MPI_Allreduce(MPI_IN_PLACE, errors, 3, MPI_DOUBLE, MPI_MAX, d.comm);
    profile.record("error_reduce", mark);
    double seconds = MPI_Wtime() - begin;
    mark = wall_now();
    MPI_Allreduce(MPI_IN_PLACE, &seconds, 1, MPI_DOUBLE, MPI_MAX, d.comm);
    profile.record("time_reduce", mark);
    print_result(o, d, dt, threads, seconds, errors, true);
    profile.cleanup_start = wall_now();
}

int main(int argc, char **argv) {
    auto &profile = host_profile();
    int provided = 0;
    // Только главный поток вызывает MPI, в том числе в hybrid.
    double mpi_begin = wall_now();
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    profile.record("mpi_init", mpi_begin);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (provided < MPI_THREAD_FUNNELED)
        MPI_Abort(MPI_COMM_WORLD, 1);
    try {
        solve(parse(argc, argv, true));
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    profile.record("cleanup", profile.cleanup_start);
    mpi_begin = wall_now();
    MPI_Finalize();
    profile.record("mpi_finalize", mpi_begin);
    profile.record("program_total", profile.epoch);
    profile.emit(rank);
    return 0;
}
