// FP64 Cartesian halo experiment. Production solver is kept unchanged.
#include <mpi.h>
#include "cuda_common.cuh"
#include "gpu_profile.cuh"
#include <algorithm>
#include <climits>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>
#include <cstdlib>

void mpi_check(int e, const char *what) {
    if (e != MPI_SUCCESS)
        throw std::runtime_error(what);
}

#define MPI_OK(x) mpi_check((x), #x)

// Выделяется закреплённая оперативная память для обмена данными с GPU.
struct Pinned {
    double *data;

    explicit Pinned(size_t n) : data(nullptr) {
        if (n)
            CUDA(cudaMallocHost((void **)&data, n * 8));
    }

    ~Pinned() {
        if (data)
            cudaFreeHost(data);
    }
};

struct Grid {
    int nx, ny, nz, sx, sy, sz;

    __host__ __device__ size_t idx(int i, int j, int k) const {
        return (size_t(i) * (ny + 2) + j) * (nz + 2) + k;
    }

    __host__ __device__ size_t volume() const {
        return size_t(nx) * ny * nz;
    }

    __host__ __device__ size_t bulk() const {
        return size_t(nx > 2 ? nx - 2 : 0) * (ny > 2 ? ny - 2 : 0) * (nz > 2 ? nz - 2 : 0);
    }

    __device__ void xyz(size_t q, int region, int &i, int &j, int &k) const {
        if (region == 0) {
            k = q % nz + 1;
            q /= nz;
            j = q % ny + 1;
            i = q / ny + 1;
            return;
        }
        if (region == 1) {
            k = q % (nz - 2) + 2;
            q /= nz - 2;
            j = q % (ny - 2) + 2;
            i = q / (ny - 2) + 2;
            return;
        }
        size_t xface = size_t(ny) * nz, xsize = xface * (nx > 1 ? 2 : 1);
        if (q < xsize) {
            i = q / xface == 0 ? 1 : nx;
            q %= xface;
            j = q / nz + 1;
            k = q % nz + 1;
            return;
        }
        q -= xsize;
        int ix = nx > 2 ? nx - 2 : 0;
        size_t yface = size_t(ix) * nz, ysize = yface * (ny > 1 ? 2 : 1);
        if (q < ysize) {
            j = q / yface == 0 ? 1 : ny;
            q %= yface;
            i = q / nz + 2;
            k = q % nz + 1;
            return;
        }
        q -= ysize;
        int jy = ny > 2 ? ny - 2 : 0;
        size_t zface = size_t(ix) * jy;
        k = q / zface == 0 ? 1 : nz;
        q %= zface;
        i = q / jy + 2;
        j = q % jy + 2;
    }
};

struct Faces {
    int peers[6], offset[6], count[6], total;
};

// CUDA-ядро исполняется потоками GPU; параметры запуска задают сетку блоков и число потоков.
__global__ void initialize(double *u, const double *sine, Grid g) {
    for (size_t q = size_t(blockIdx.x) * blockDim.x + threadIdx.x; q < g.volume();
         q += size_t(gridDim.x) * blockDim.x) {
        int i, j, k;
        g.xyz(q, 0, i, j, k);
        u[g.idx(i, j, k)] = sine[g.sx + i - 1] * sine[g.sy + j - 1] * sine[g.sz + k - 1];
    }
}

__global__ void face_copy(double *u, double *buf, Grid g, Faces f, bool unpack) {
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < f.total; q += gridDim.x * blockDim.x) {
        int a = 0;
        while (a < 6 && q >= f.offset[a] + f.count[a])
            ++a;
        int z = q - f.offset[a], axis = a / 2, side = a % 2, i, j, k;
        if (axis == 0) {
            i = side ? g.nx : 1;
            j = z / g.nz + 1;
            k = z % g.nz + 1;
            if (unpack)
                i = side ? g.nx + 1 : 0;
        } else if (axis == 1) {
            i = z / g.nz + 1;
            j = side ? g.ny : 1;
            k = z % g.nz + 1;
            if (unpack)
                j = side ? g.ny + 1 : 0;
        } else {
            i = z / g.ny + 1;
            j = z % g.ny + 1;
            k = side ? g.nz : 1;
            if (unpack)
                k = side ? g.nz + 1 : 0;
        }
        if (unpack)
            u[g.idx(i, j, k)] = buf[q];
        else
            buf[q] = u[g.idx(i, j, k)];
    }
}

#include "rolling.cuh"

const int STRIDE = REDUCE_STRIDE;

__global__ void advance(const double *prev, const double *curr, double *next, const double *sine,
                        Grid g, int region, size_t work, double ax, double ay, double az,
                        double dt2, bool first, double exact, double modal, double *partial) {
    double err = 0, mod = 0;
    for (size_t q = size_t(blockIdx.x) * blockDim.x + threadIdx.x; q < work;
         q += size_t(gridDim.x) * blockDim.x) {
        int i, j, k;
        g.xyz(q, region, i, j, k);
        size_t p = g.idx(i, j, k), plane = size_t(g.ny + 2) * (g.nz + 2);
        double lap = (curr[p - plane] - 2 * curr[p] + curr[p + plane]) * ax +
                     (curr[p - g.nz - 2] - 2 * curr[p] + curr[p + g.nz + 2]) * ay +
                     (curr[p - 1] - 2 * curr[p] + curr[p + 1]) * az;
        double value = (first ? curr[p] : 2 * curr[p] - prev[p]) + (first ? .5 : 1.) * dt2 * lap;
        next[p] = value;
        double phi = sine[g.sx + i - 1] * sine[g.sy + j - 1] * sine[g.sz + k - 1];
        err = fmax(err, isfinite(value) ? fabs(value - phi * exact) : INFINITY);
        mod = fmax(mod, isfinite(value) ? fabs(value - phi * modal) : INFINITY);
    }
    store_errors(err, mod, partial);
}

// Independent full-owned-domain scan detects omissions in compact shell indexing.
__global__ void verify_field(const double *u, const double *sine, Grid g, double amp, double *out) {
    double err = 0;
    for (size_t q = size_t(blockIdx.x) * blockDim.x + threadIdx.x; q < g.volume();
         q += size_t(gridDim.x) * blockDim.x) {
        int i, j, k;
        g.xyz(q, 0, i, j, k);
        double v = u[g.idx(i, j, k)],
               ref = sine[g.sx + i - 1] * sine[g.sy + j - 1] * sine[g.sz + k - 1] * amp;
        err = fmax(err, isfinite(v) ? fabs(v - ref) : INFINITY);
    }
    err = warp_max(err);
    if ((threadIdx.x & 31) == 0) {
        int q = blockIdx.x * 8 + threadIdx.x / 32;
        out[q] = fmax(out[q], err);
    }
}

int blocks(size_t n) {
    return int(std::min<size_t>((n + BLOCK - 1) / BLOCK, BLOCK_LIMIT));
}

template <int BlockX>
void solve(const Options &o, std::string layout, std::string mode, bool device_mpi,
           bool verify, bool profile, bool device_reduce,
           int rank, int ranks) {
    auto &hp_time = host_profile();
    const double setup_begin = wall_now();
    MPI_Comm local, comm;
    MPI_OK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local));
    int lr, ls, ng;
    MPI_Comm_rank(local, &lr);
    MPI_Comm_size(local, &ls);
    CUDA(cudaGetDeviceCount(&ng));
    if (ng < ls)
        throw std::runtime_error("one GPU per rank required");
    CUDA(cudaSetDevice(lr));
    GpuProfile gp(o.steps);
    char bus[32] = {0};
    CUDA(cudaDeviceGetPCIBusId(bus, 32, lr));
    std::vector<char> buses(32 * ls);
    MPI_Allgather(bus, 32, MPI_CHAR, buses.data(), 32, MPI_CHAR, local);
    for (int i = 0; i < ls; ++i)
        for (int j = i + 1; j < ls; ++j)
            if (!std::strcmp(&buses[32 * i], &buses[32 * j]))
                throw std::runtime_error("shared GPU");
    // Объединяются значения всех процессов; MPI_MAX выбирает максимальное время или погрешность.
    int leader = lr == 0, nodes;
    MPI_Allreduce(&leader, &nodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Comm_free(&local);
    int dims[3] = {0, 0, 0}, periods[3] = {0, 0, 0}, coord[3];
    if (layout == "slab") {
        dims[0] = ranks;
        dims[1] = dims[2] = 1;
    } else
        MPI_Dims_create(ranks, 3, dims);
    // Создаётся декартова топология процессов; физическое размещение по узлам задаётся при запуске.
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &comm);
    MPI_Cart_coords(comm, rank, 3, coord);
    int counts[3], starts[3];
    Faces f;
    f.total = 0;
    // Определяются соседние процессы вдоль координатной оси.
    for (int a = 0; a < 3; ++a) {
        int b = (o.n - 2) / dims[a], r = (o.n - 2) % dims[a];
        counts[a] = b + (coord[a] < r);
        starts[a] = 1 + coord[a] * b + std::min(coord[a], r);
        if (!counts[a])
            throw std::runtime_error("empty block");
        MPI_Cart_shift(comm, a, 1, &f.peers[2 * a], &f.peers[2 * a + 1]);
    }
    Grid g{counts[0], counts[1], counts[2], starts[0], starts[1], starts[2]};
    for (int a = 0; a < 6; ++a) {
        size_t count = a / 2 == 0   ? size_t(g.ny) * g.nz
                       : a / 2 == 1 ? size_t(g.nx) * g.nz
                                    : size_t(g.nx) * g.ny;
        if (count > INT_MAX / 6)
            throw std::runtime_error("halo too large");
        f.offset[a] = f.total;
        f.count[a] = f.peers[a] == MPI_PROC_NULL ? 0 : int(count);
        f.total += f.count[a];
    }
    char host[MPI_MAX_PROCESSOR_NAME];
    int hlen;
    MPI_Get_processor_name(host, &hlen);
    std::cerr << "rank=" << rank << " host=" << std::string(host, hlen) << " gpu=" << lr
              << " bus=" << bus << " dims=" << dims[0] << "," << dims[1] << "," << dims[2]
              << " local=" << g.nx << "," << g.ny << "," << g.nz << "\n";
    double pi = std::acos(-1.), inv[3], sum = 0, omega2 = 0, lambda = 0;
    for (int a = 0; a < 3; ++a) {
        double h = o.length[a] / (o.n - 1);
        inv[a] = 1 / (h * h);
        sum += inv[a];
        omega2 += pi * pi / (o.length[a] * o.length[a]);
        lambda += 4 * inv[a] * std::pow(std::sin(pi / (2 * (o.n - 1))), 2);
    }
    double dt = o.dt > 0 ? o.dt : o.cfl / std::sqrt(sum);
    if (!std::isfinite(dt) || dt <= 0 || dt * dt * sum > 1 + 1e-14)
        throw std::runtime_error("unstable dt");
    size_t free_bytes, total_bytes;
    CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    size_t cells = size_t(g.nx + 2) * (g.ny + 2) * (g.nz + 2), bytes = cells * 8;
    Buffer a(cells), b(cells), c(cells), sine(o.n), partial(6 * STRIDE), vf(STRIDE),
        send(std::max(1, f.total)), recv(std::max(1, f.total));
    Buffer reduction_scratch(device_reduce ? 3 * FINAL_WARPS : 1);
    Buffer reduction_result(device_reduce ? 3 : 1);
    Pinned hs(device_mpi ? 0 : f.total), hr(device_mpi ? 0 : f.total);
    double *mpi_send = device_mpi ? send.data : hs.data;
    double *mpi_recv = device_mpi ? recv.data : hr.data;
    size_t event = gp.begin("zero_buffers");
    CUDA(cudaMemset(a.data, 0, bytes));
    CUDA(cudaMemset(b.data, 0, bytes));
    CUDA(cudaMemset(c.data, 0, bytes));
    CUDA(cudaMemset(partial.data, 0, 6 * STRIDE * 8));
    CUDA(cudaMemset(vf.data, 0, STRIDE * 8));
    gp.end(event);
    std::vector<double> s(o.n, 0), hp(6 * STRIDE), hv(STRIDE);
    for (int i = 1; i < o.n - 1; ++i)
        s[i] = std::sin(pi * i / (o.n - 1));
    event = gp.begin("sine_h2d");
    CUDA(cudaMemcpy(sine.data, s.data(), o.n * 8, cudaMemcpyHostToDevice));
    gp.end(event);
    cudaStream_t compute, transfer;
    cudaEvent_t ready;
    CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CUDA(cudaDeviceSynchronize());
    hp_time.record("setup_total", setup_begin);
    MPI_Barrier(comm);
    double begin = MPI_Wtime(), phase[4] = {0, 0, 0, 0};
    double *prev = a.data, *curr = b.data, *next = c.data, amp_prev = 1, amp_curr = 1;
    event = gp.begin("initialize_kernel", compute);
    initialize<<<blocks(g.volume()), BLOCK, 0, compute>>>(curr, sine.data, g);
    CUDA(cudaGetLastError());
    gp.end(event, compute);
    for (int step = 1; step <= o.steps; ++step) {
        // Ожидается завершение операций в указанном CUDA-потоке.
        double mark = profile ? MPI_Wtime() : 0;
        double host_mark = wall_now();
        CUDA(cudaStreamSynchronize(compute));
        hp_time.record("previous_step_wait", host_mark);
        if (profile)
            phase[0] += MPI_Wtime() - mark;
        double amp = step == 1 ? 1 - .5 * dt * dt * lambda
                               : (2 - dt * dt * lambda) * amp_curr - amp_prev,
               exact = std::cos(std::sqrt(omega2) * step * dt);
        auto launch = [&](int region) {
            size_t work = region == 0 ? g.volume() : region == 1 ? g.bulk() : g.volume() - g.bulk();
            size_t ev = gp.begin(region == 2 ? "shell_kernel" : "bulk_kernel", compute);
            if (work && region != 2) {
                int origin = region == 1 ? 2 : 1;
                int cut = region == 1 ? 2 : 0;
                int ni = g.nx - cut, nj = g.ny - cut, nk = g.nz - cut;
                rolling<BlockX><<<rolling_blocks(ni, nj, nk, BlockX), BlockX * BY, 0, compute>>>(
                    prev, curr, next, sine.data, ni, nj, nk, origin,
                    g.nz + 2, size_t(g.ny + 2) * (g.nz + 2),
                    g.sx - 1, g.sy - 1, g.sz - 1, inv[0], inv[1], inv[2], dt * dt,
                    step == 1, exact, amp, partial.data);
            } else if (work) {
                // Compact boundary kernel stays unchanged; it waits for received halos.
                advance<<<blocks(work), BLOCK, 0, compute>>>(
                    prev, curr, next, sine.data, g, region, work, inv[0], inv[1], inv[2],
                    dt * dt, step == 1, exact, amp, partial.data + 3 * STRIDE);
            }
            CUDA(cudaGetLastError());
            gp.end(ev, compute);
        };
        if (f.total) {
            MPI_Request req[12];
            int nq = 0;
            // Начинается неблокирующий приём. До завершения запроса принятые данные нельзя
            // использовать.
            for (int face = 0; face < 6; ++face)
                if (f.count[face])
                    MPI_OK(MPI_Irecv(mpi_recv + f.offset[face], f.count[face], MPI_DOUBLE,
                                     f.peers[face], face ^ 1, comm, &req[nq++]));
            mark = profile ? MPI_Wtime() : 0;
            // Копирование ставится в очередь CUDA-потока. Перед использованием данных требуется
            // соответствующая синхронизация.
            event = gp.begin("pack_kernel", transfer);
            face_copy<<<blocks(f.total), BLOCK, 0, transfer>>>(curr, send.data, g, f, false);
            gp.end(event, transfer);
            CUDA(cudaGetLastError());
            // CUDA-aware MPI получает GPU-буфер; промежуточная копия не нужна.
            if (!device_mpi) {
                event = gp.begin("halo_d2h", transfer);
                CUDA(cudaMemcpyAsync(hs.data, send.data, f.total * 8,
                                     cudaMemcpyDeviceToHost, transfer));
                gp.end(event, transfer);
            }
            if (mode == "overlap")
                launch(1);
            host_mark = wall_now();
            CUDA(cudaStreamSynchronize(transfer));
            hp_time.record("send_ready_wait", host_mark);
            if (profile)
                phase[1] += MPI_Wtime() - mark;
            mark = profile ? MPI_Wtime() : 0;
            host_mark = wall_now();
            for (int face = 0; face < 6; ++face)
                if (f.count[face])
                    MPI_OK(MPI_Isend(mpi_send + f.offset[face], f.count[face], MPI_DOUBLE,
                                     f.peers[face], face, comm, &req[nq++]));
            // Ожидается завершение всех перечисленных неблокирующих операций.
            MPI_OK(MPI_Waitall(nq, req, MPI_STATUSES_IGNORE));
            hp_time.record("mpi_exchange", host_mark);
            if (profile)
                phase[2] += MPI_Wtime() - mark;
            mark = profile ? MPI_Wtime() : 0;
            // MPI_Waitall завершён до запуска ядра, читающего принятые данные.
            if (!device_mpi) {
                event = gp.begin("halo_h2d", transfer);
                CUDA(cudaMemcpyAsync(recv.data, hr.data, f.total * 8,
                                     cudaMemcpyHostToDevice, transfer));
                gp.end(event, transfer);
            }
            event = gp.begin("unpack_kernel", transfer);
            face_copy<<<blocks(f.total), BLOCK, 0, transfer>>>(curr, recv.data, g, f, true);
            gp.end(event, transfer);
            CUDA(cudaGetLastError());
            CUDA(cudaEventRecord(ready, transfer));
            CUDA(cudaStreamWaitEvent(compute, ready, 0));
            if (profile)
                phase[3] += MPI_Wtime() - mark;
        } else if (mode == "overlap")
            launch(1);
        if (mode == "blocking")
            launch(0);
        else {
            if (mode == "split")
                launch(1);
            launch(2);
        }
        if (verify) {
            size_t ev = gp.begin("verify_kernel", compute);
            verify_field<<<blocks(g.volume()), BLOCK, 0, compute>>>(next, sine.data, g, amp,
                                                                    vf.data);
            gp.end(ev, compute);
            CUDA(cudaGetLastError());
        }
        amp_prev = amp_curr;
        amp_curr = amp;
        std::swap(prev, curr);
        std::swap(curr, next);
    }
    double finish_mark = wall_now();
    CUDA(cudaStreamSynchronize(compute));
    hp_time.record("final_gpu_wait", finish_mark);
    double le[4] = {0, 0, 0, 0}, errors[4];
    if (device_reduce) {
        event = gp.begin("final_reduce_kernel");
        reduce_partials<<<dim3(FINAL_WARPS, 3), 32>>>(partial.data, reduction_scratch.data);
        reduce_final<<<3, 32>>>(reduction_scratch.data, reduction_result.data);
        CUDA(cudaGetLastError());
        gp.end(event);
        event = gp.begin("results_d2h");
        CUDA(cudaMemcpy(le, reduction_result.data, 3 * sizeof(double), cudaMemcpyDeviceToHost));
        gp.end(event);
    } else {
        event = gp.begin("results_d2h");
        CUDA(cudaMemcpy(hp.data(), partial.data, 6 * STRIDE * 8, cudaMemcpyDeviceToHost));
        gp.end(event);
    }
    finish_mark = wall_now();
    if (!device_reduce)
        for (int region = 0; region < 2; ++region)
            for (int m = 0; m < 3; ++m)
                for (int q = 0; q < STRIDE; ++q)
                    le[m] = std::max(le[m], hp[(region * 3 + m) * STRIDE + q]);
    if (verify) {
        CUDA(cudaMemcpy(hv.data(), vf.data, STRIDE * 8, cudaMemcpyDeviceToHost));
        for (double v : hv)
            le[3] = std::max(le[3], v);
    }
    hp_time.record("host_error_reduce", finish_mark);
    finish_mark = wall_now();
    MPI_Allreduce(le, errors, 4, MPI_DOUBLE, MPI_MAX, comm);
    hp_time.record("error_reduce", finish_mark);
    double elapsed = MPI_Wtime() - begin, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    for (double e : errors)
        if (!std::isfinite(e))
            throw std::runtime_error("nonfinite error");
    if (verify && errors[3] > 2e-12)
        throw std::runtime_error("independent full-field verification failed");
    if (profile) {
        const char *dir = std::getenv("WAVE_PROFILE_DIR");
        std::ostringstream p;
        p << std::setprecision(17) << "{\"rank\":" << rank << ",\"phases_seconds\":[" << phase[0]
          << "," << phase[1] << "," << phase[2] << "," << phase[3]
          << "],\"sent_bytes\":" << size_t(f.total) * 8 * o.steps << ",\"local_shape\":[" << g.nx
          << "," << g.ny << "," << g.nz << "]}\n";
        if (dir) {
            std::ofstream file(std::string(dir) + "/gpu-rank-" + std::to_string(rank) + ".json");
            file << p.str();
        } else
            std::cerr << p.str();
    }
    if (rank == 0)
        std::cout << std::setprecision(17) << "{\"backend\":\"mpi_cuda_tuning\",\"n\":" << o.n
                  << ",\"steps\":" << o.steps << ",\"lx\":" << o.length[0]
                  << ",\"ly\":" << o.length[1] << ",\"lz\":" << o.length[2] << ",\"dt\":" << dt
                  << ",\"time\":" << dt * o.steps << ",\"ranks\":" << ranks << ",\"gpus\":" << ranks
                  << ",\"block_x\":" << BlockX << ",\"depth\":" << DEPTH
                  << ",\"device_total_bytes\":" << total_bytes
                  << ",\"device_free_before\":" << free_bytes
                  << ",\"field_bytes_per_gpu\":" << 3 * bytes
                  << ",\"nodes\":" << nodes << ",\"layout\":\"" << layout << "\",\"mode\":\""
                  << mode << "\",\"transport\":\"" << (device_mpi ? "device" : "host")
                  << "\",\"reduction\":\"" << (device_reduce ? "device" : "host")
                  << "\",\"seconds\":" << seconds << ",\"final_error\":" << errors[0]
                  << ",\"max_error\":" << errors[1] << ",\"modal_error\":" << errors[2]
                  << ",\"verification_error\":" << errors[3] << ",\"verified\":" << verify
                  << ",\"dims\":[" << dims[0] << "," << dims[1] << "," << dims[2] << "]}\n";
    gp.emit(rank);
    hp_time.cleanup_start = wall_now();
    CUDA(cudaEventDestroy(ready));
    CUDA(cudaStreamDestroy(compute));
    CUDA(cudaStreamDestroy(transfer));
    MPI_Comm_free(&comm);
}

int main(int argc, char **argv) {
    auto &hp_time = host_profile();
    double mark = wall_now();
    MPI_Init(&argc, &argv);
    hp_time.record("mpi_init", mark);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    try {
        std::string layout = "block", mode = "overlap", transport = "host", reduction = "device";
        int block_x = BX;
        bool verify = false, profile = false;
        std::vector<char *> args;
        args.push_back(argv[0]);
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (key == "--layout" || key == "--mode" || key == "--verify" ||
                key == "--profile" || key == "--transport" || key == "--reduce" ||
                key == "--block-x") {
                if (++i == argc)
                    throw std::runtime_error("missing argument");
                std::string val = argv[i];
                if (key == "--layout")
                    layout = val;
                else if (key == "--mode")
                    mode = val;
                else if (key == "--transport")
                    transport = val;
                else if (key == "--reduce")
                    reduction = val;
                else if (key == "--block-x")
                    block_x = std::stoi(val);
                else if (key == "--verify")
                    verify = val == "1";
                else
                    profile = val == "1";
            } else
                args.push_back(argv[i]);
        }
        if (layout != "slab" && layout != "block")
            throw std::runtime_error("layout");
        if (mode != "blocking" && mode != "split" && mode != "overlap")
            throw std::runtime_error("mode");
        if (transport != "host" && transport != "device")
            throw std::runtime_error("transport must be host or device");
        if (reduction != "host" && reduction != "device")
            throw std::runtime_error("reduce must be host or device");
        Options o = parse(args.size(), args.data());
        if (block_x == 32)
            solve<32>(o, layout, mode, transport == "device", verify, profile,
                      reduction == "device", rank, ranks);
        else if (block_x == 64)
            solve<64>(o, layout, mode, transport == "device", verify, profile,
                      reduction == "device", rank, ranks);
        else
            throw std::runtime_error("block-x must be 32 or 64");
    } catch (const std::exception &e) {
        std::cerr << "rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    hp_time.record("cleanup", hp_time.cleanup_start);
    mark = wall_now();
    MPI_Finalize();
    hp_time.record("mpi_finalize", mark);
    hp_time.record("program_total", hp_time.epoch);
    hp_time.emit(rank);
    return 0;
}
