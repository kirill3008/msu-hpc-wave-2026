#pragma once
#include "common.h"
#include <mpi.h>

// Разбиение внутренних точек и обмен шестью гранями одинаковы для MPI и hybrid.
class MpiDomain : public Grid {
  public:
    MPI_Comm comm = MPI_COMM_NULL;

    explicit MpiDomain(int n, Exchange method = Exchange::Packed);
    ~MpiDomain();
    void exchange(Field &field) const;

    MpiDomain(const MpiDomain &) = delete;
    MpiDomain &operator=(const MpiDomain &) = delete;

  private:
    struct FaceBuffers {
        std::vector<double> send_low, send_high, receive_low, receive_high;
    };

    void exchange_derived(Field &field, int axis) const;
    void exchange_packed(Field &field, int axis) const;

    Exchange method_;
    std::array<int, 3> low_, high_;
    std::array<MPI_Datatype, 3> faces_;
    mutable std::array<FaceBuffers, 3> buffers_;
};
