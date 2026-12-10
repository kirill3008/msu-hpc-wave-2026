#include "mpi_common.h"
#include <algorithm>
#include <stdexcept>
#include <limits>

MpiDomain::MpiDomain(int n, Exchange method) : Grid(n), method_(method) {
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    dims = {{0, 0, 0}};
    MPI_Dims_create(ranks, 3, dims.data());
    for (int axis = 0; axis < 3; ++axis)
        if (dims[axis] > n - 2)
            throw std::runtime_error("too many processes for this grid");

    int periods[3] = {0, 0, 0};
    // reorder=0 сохраняет соответствие MPI-рангов физическому размещению при запуске.
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims.data(), periods, 0, &comm);
    MPI_Comm_rank(comm, &rank);
    MPI_Cart_coords(comm, rank, 3, coord.data());
    for (int axis = 0; axis < 3; ++axis) {
        int q = (n - 2) / dims[axis], remainder = (n - 2) % dims[axis];
        count[axis] = q + (coord[axis] < remainder);
        start[axis] = 1 + coord[axis] * q + std::min(coord[axis], remainder);
        MPI_Cart_shift(comm, axis, 1, &low_[axis], &high_[axis]);
    }
    faces_.fill(MPI_DATATYPE_NULL);
    const auto sizes = Field::storage_shape(count);
    for (int axis = 0; axis < 3; ++axis) {
        if (method_ == Exchange::Derived) {
            int sub[3] = {count[0], count[1], count[2]}, origin[3] = {0, 0, 0};
            sub[axis] = 1;
            MPI_Type_create_subarray(3, sizes.data(), sub, origin, MPI_ORDER_C, MPI_DOUBLE,
                                     &faces_[axis]);
            MPI_Type_commit(&faces_[axis]);
        } else {
            size_t elements = 1;
            for (int other = 0; other < 3; ++other)
                if (other != axis)
                    elements *= count[other];
            if (elements > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("face exceeds MPI count limit");
            // Буферы выделяются один раз, до начала измерения решателя.
            auto &b = buffers_[axis];
            b.send_low.resize(elements);
            b.send_high.resize(elements);
            b.receive_low.resize(elements);
            b.receive_high.resize(elements);
        }
    }
}

namespace {
// Порядок элементов совпадает с MPI_ORDER_C в производном типе грани.
// Отдельные циклы по осям убирают деление и проверку оси из каждой итерации.
template <bool unpack>
void copy_face(Field &u, int axis, int coordinate, double *buffer,
               const std::array<int, 3> &count) {
    size_t q = 0;
    if (axis == 0) {
        for (int j = 0; j < count[1]; ++j)
            for (int k = 0; k < count[2]; ++k, ++q)
                if (unpack)
                    u(coordinate, j, k) = buffer[q];
                else
                    buffer[q] = u(coordinate, j, k);
    } else if (axis == 1) {
        for (int i = 0; i < count[0]; ++i)
            for (int k = 0; k < count[2]; ++k, ++q)
                if (unpack)
                    u(i, coordinate, k) = buffer[q];
                else
                    buffer[q] = u(i, coordinate, k);
    } else {
        for (int i = 0; i < count[0]; ++i)
            for (int j = 0; j < count[1]; ++j, ++q)
                if (unpack)
                    u(i, j, coordinate) = buffer[q];
                else
                    buffer[q] = u(i, j, coordinate);
    }
}
} // namespace

void MpiDomain::exchange_derived(Field &field, int axis) const {
    int send_low[3] = {0, 0, 0}, send_high[3] = {0, 0, 0};
    int receive_low[3] = {0, 0, 0}, receive_high[3] = {0, 0, 0};
    send_high[axis] = count[axis] - 1;
    receive_low[axis] = -1;
    receive_high[axis] = count[axis];
    MPI_Sendrecv(&field(send_low[0], send_low[1], send_low[2]), 1, faces_[axis], low_[axis],
                 2 * axis, &field(receive_high[0], receive_high[1], receive_high[2]), 1,
                 faces_[axis], high_[axis], 2 * axis, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&field(send_high[0], send_high[1], send_high[2]), 1, faces_[axis], high_[axis],
                 2 * axis + 1, &field(receive_low[0], receive_low[1], receive_low[2]), 1,
                 faces_[axis], low_[axis], 2 * axis + 1, comm, MPI_STATUS_IGNORE);
}

void MpiDomain::exchange_packed(Field &field, int axis) const {
    auto &b = buffers_[axis];
    if (low_[axis] != MPI_PROC_NULL)
        copy_face<false>(field, axis, 0, b.send_low.data(), count);
    if (high_[axis] != MPI_PROC_NULL)
        copy_face<false>(field, axis, count[axis] - 1, b.send_high.data(), count);

    int elements = static_cast<int>(b.send_low.size());
    MPI_Sendrecv(b.send_low.data(), elements, MPI_DOUBLE, low_[axis], 2 * axis,
                 b.receive_high.data(), elements, MPI_DOUBLE, high_[axis], 2 * axis, comm,
                 MPI_STATUS_IGNORE);
    MPI_Sendrecv(b.send_high.data(), elements, MPI_DOUBLE, high_[axis], 2 * axis + 1,
                 b.receive_low.data(), elements, MPI_DOUBLE, low_[axis], 2 * axis + 1, comm,
                 MPI_STATUS_IGNORE);

    // При MPI_PROC_NULL приёма не было: физическая граница должна остаться нулевой.
    if (low_[axis] != MPI_PROC_NULL)
        copy_face<true>(field, axis, -1, b.receive_low.data(), count);
    if (high_[axis] != MPI_PROC_NULL)
        copy_face<true>(field, axis, count[axis], b.receive_high.data(), count);
}

void MpiDomain::exchange(Field &field) const {
    // Для семиточечного шаблона достаточно граней: рёбра и углы не передаются.
    for (int axis = 0; axis < 3; ++axis) {
        if (method_ == Exchange::Packed)
            exchange_packed(field, axis);
        else
            exchange_derived(field, axis);
    }
}

MpiDomain::~MpiDomain() {
    for (auto &face : faces_)
        if (face != MPI_DATATYPE_NULL)
            MPI_Type_free(&face);
    MPI_Comm_free(&comm);
}
