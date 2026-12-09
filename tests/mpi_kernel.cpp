// Проверка адресации и MPI-граней на несимметричных данных.
#include "mpi_common.h"
#include "kernel_reference.h"
#include <cassert>
#include <iostream>

double value(int x, int y, int z) {
    return 10000 * x + 100 * y + z;
}

void check(int n, Exchange method) {
    MpiDomain domain(n, method);
    Field field(domain), other(domain);
    field.clear();
    other.clear();
    for (int i = 0; i < domain.count[0]; ++i)
        for (int j = 0; j < domain.count[1]; ++j)
            for (int k = 0; k < domain.count[2]; ++k)
                field(i, j, k) = value(domain.global_index(0, i), domain.global_index(1, j),
                                       domain.global_index(2, k));

    check_kernel(n, domain, [&](Field &u) { domain.exchange(u); });

    // Проверяются повторный обмен и смена владельца буфера без копирования.
    for (int round = 0; round < 2; ++round) {
        domain.exchange(field);
        const Field &read = field;
        for (int i = -1; i <= domain.count[0]; ++i) {
            for (int j = -1; j <= domain.count[1]; ++j) {
                for (int k = -1; k <= domain.count[2]; ++k) {
                    int outside = (i == -1 || i == domain.count[0]) +
                                  (j == -1 || j == domain.count[1]) +
                                  (k == -1 || k == domain.count[2]);
                    int x = domain.global_index(0, i);
                    int y = domain.global_index(1, j);
                    int z = domain.global_index(2, k);
                    bool boundary =
                        x == 0 || x == n - 1 || y == 0 || y == n - 1 || z == 0 || z == n - 1;
                    // Рёбра и углы halo не участвуют в семиточечном шаблоне и не передаются.
                    double expected = boundary || outside > 1 ? 0 : value(x, y, z);
                    assert(read(i, j, k) == expected);
                }
            }
        }
        field.swap(other);
        assert(field(0, 0, 0) == 0);
        assert(other(0, 0, 0) == value(domain.start[0], domain.start[1], domain.start[2]));
        other.swap(field);
    }
}

int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    assert(provided >= MPI_THREAD_FUNNELED);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    for (auto method : {Exchange::Derived, Exchange::Packed}) {
        check(5, method);  // Включая подобласти толщиной в одну точку.
        check(19, method); // Неравномерное разбиение.
    }
    if (rank == 0)
        std::cout << "PASS: field indexing and halo exchange, ranks=" << ranks << '\n';
    MPI_Finalize();
}
