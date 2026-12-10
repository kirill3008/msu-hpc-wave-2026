#pragma once
#include <array>
#include <cstdlib>
#include <memory>
#include <vector>

enum class Exchange { Derived, Packed };

struct Errors {
    double analytic, modal;
};

struct Options {
    int n = 128, steps = 20;
    std::array<double, 3> length{{1, 1, 1}};
    double cfl = 0.5, dt = 0;
    Exchange exchange = Exchange::Packed;
};

Options parse(int argc, char **argv, bool allow_exchange = false);

struct Grid {
    int rank = 0, ranks = 1;
    std::array<int, 3> dims{{1, 1, 1}}, coord{{0, 0, 0}};
    std::array<int, 3> count; // Число собственных внутренних точек.
    std::array<int, 3> start; // Глобальный индекс первой собственной точки.

    explicit Grid(int n) {
        count.fill(n - 2);
        start.fill(1);
    }

    // Глобальный индекс на сетке, включающей физические границы 0 и n-1.
    int global_index(int axis, int local) const {
        return start[axis] + local;
    }
};

// Владение буфером передано unique_ptr; память malloc освобождается через free.
using DoubleBuffer = std::unique_ptr<double[], decltype(&std::free)>;
DoubleBuffer allocate_buffer(size_t n);

// Собственные точки: [0, count). Слой соседей: -1 и count по каждой оси.
// На внешней границе слой остаётся нулевым, внутри MPI-разбиения заполняется обменом.
// Смещение на одну ячейку существует только в адресации Field.
class Field {
  public:
    explicit Field(const Grid &grid)
        : shape_(storage_shape(grid.count)),
          size_(static_cast<size_t>(shape_[0]) * shape_[1] * shape_[2]),
          data_(allocate_buffer(size_)) {}

    static std::array<int, 3> storage_shape(const std::array<int, 3> &count) {
        return {{count[0] + 2, count[1] + 2, count[2] + 2}};
    }

    double &operator()(int i, int j, int k) {
        return data_[offset(i, j, k)];
    }

    const double &operator()(int i, int j, int k) const {
        return data_[offset(i, j, k)];
    }

    size_t storage_size() const {
        return size_;
    }

    // Отдельные элементы обнуляются вызывающими потоками для параллельного first-touch.
    void zero_storage_element(size_t q) {
        data_[q] = 0;
    }

    void clear() {
        for (size_t q = 0; q < size_; ++q)
            zero_storage_element(q);
    }

    // Меняются только буферы одинаковой формы; данные не копируются.
    void swap(Field &other) {
        data_.swap(other.data_);
    }

  private:
    size_t offset(int i, int j, int k) const {
        return (static_cast<size_t>(i + 1) * shape_[1] + (j + 1)) * shape_[2] + (k + 1);
    }

    std::array<int, 3> shape_;
    size_t size_;
    DoubleBuffer data_;
};

struct Coefficients {
    std::array<double, 3> invh2;
    double omega2 = 0, lambda = 0, dt = 0;
};

Coefficients coefficients(const Options &o);
std::array<std::vector<double>, 3> sine_table(const Options &o, const Grid &d);
void print_result(const Options &o, const Grid &d, double dt, int threads, double seconds,
                  const double errors[3], bool distributed = false);
