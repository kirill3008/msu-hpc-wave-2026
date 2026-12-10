#pragma once
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

struct Options {
    int n = 128, steps = 20;
    std::array<double, 3> length{{1, 1, 1}};
    double cfl = 0.5, dt = 0;
};

Options parse(int argc, char **argv) {
    Options o;
    for (int a = 1; a < argc; ++a) {
        std::string key = argv[a];
        if (a + 1 == argc)
            throw std::runtime_error("missing value for " + key);
        std::string value = argv[++a];
        size_t used = 0;
        double v = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(v))
            throw std::runtime_error("invalid number");
        if (key == "--n" || key == "--steps") {
            if (v != std::floor(v) || v < 1 || v > 1000000)
                throw std::runtime_error("invalid integer");
            if (key == "--n")
                o.n = static_cast<int>(v);
            else
                o.steps = static_cast<int>(v);
        } else if (key == "--lx")
            o.length[0] = v;
        else if (key == "--ly")
            o.length[1] = v;
        else if (key == "--lz")
            o.length[2] = v;
        else if (key == "--cfl")
            o.cfl = v;
        else if (key == "--dt") {
            if (v <= 0)
                throw std::runtime_error("dt must be positive");
            o.dt = v;
        } else
            throw std::runtime_error("unknown option " + key);
    }
    if (o.n < 3 || o.cfl <= 0 || o.cfl > 1)
        throw std::runtime_error("require n >= 3 and 0 < cfl <= 1");
    for (double l : o.length)
        if (l <= 0)
            throw std::runtime_error("lengths must be positive");
    return o;
}

void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

#define CUDA(call) check((call), #call)

struct Buffer {
    double *data = nullptr;

    explicit Buffer(size_t count) {
        CUDA(cudaMalloc(reinterpret_cast<void **>(&data), count * sizeof(double)));
    }

    ~Buffer() {
        if (data)
            cudaFree(data);
    }

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

constexpr int BLOCK = 256;
