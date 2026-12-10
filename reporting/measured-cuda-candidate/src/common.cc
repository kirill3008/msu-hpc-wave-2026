#include "common.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

DoubleBuffer allocate_buffer(size_t n) {
    if (n > std::numeric_limits<size_t>::max() / sizeof(double))
        throw std::runtime_error("array size overflow");
    // Память не обнуляется здесь: её инициализируют потоки вычислительной версии.
    // Это сохраняет порядок первых обращений к страницам на NUMA-системе.
    auto *data = static_cast<double *>(std::malloc(n * sizeof(double)));
    if (!data)
        throw std::bad_alloc();
    return DoubleBuffer(data, &std::free);
}

Options parse(int argc, char **argv, bool allow_exchange) {
    Options o;
    for (int a = 1; a < argc; ++a) {
        std::string key = argv[a];
        if (a + 1 == argc)
            throw std::runtime_error("missing value for " + key);
        std::string value = argv[++a];
        if (allow_exchange && key == "--exchange") {
            if (value != "derived" && value != "packed")
                throw std::runtime_error("exchange must be derived or packed");
            o.exchange = value == "packed" ? Exchange::Packed : Exchange::Derived;
            continue;
        }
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

Coefficients coefficients(const Options &o) {
    const double pi = std::acos(-1.0);
    Coefficients c;
    auto &invh2 = c.invh2;
    double sum = 0;
    double &omega2 = c.omega2, &lambda = c.lambda;
    for (int d = 0; d < 3; ++d) {
        double h = o.length[d] / (o.n - 1);
        invh2[d] = 1 / (h * h);
        sum += invh2[d];
        omega2 += pi * pi / (o.length[d] * o.length[d]);
        lambda += 4 * invh2[d] * std::pow(std::sin(pi / (2 * (o.n - 1))), 2);
    }
    double dt = o.dt > 0 ? o.dt : o.cfl / std::sqrt(sum);
    if (!std::isfinite(sum) || !std::isfinite(omega2) || !std::isfinite(dt) || dt <= 0 ||
        dt * dt * sum > 1 + 1e-14)
        throw std::runtime_error(
            "non-finite parameters or unstable time step: dt^2 sum(1/h^2) must be <= 1");
    c.dt = dt;
    return c;
}

std::array<std::vector<double>, 3> sine_table(const Options &o, const Grid &d) {
    const double pi = std::acos(-1.0);
    std::array<std::vector<double>, 3> sine;
    for (int a = 0; a < 3; ++a) {
        sine[a].resize(d.count[a]);
        for (int i = 0; i < d.count[a]; ++i)
            sine[a][i] = std::sin(pi * d.global_index(a, i) / (o.n - 1));
    }
    return sine;
}

void print_result(const Options &o, const Grid &d, double dt, int threads, double seconds,
                  const double errors[3], bool distributed) {
    if (d.rank == 0) {
        std::cout << std::setprecision(17) << "{\"n\":" << o.n << ",\"steps\":" << o.steps
                  << ",\"lx\":" << o.length[0] << ",\"ly\":" << o.length[1]
                  << ",\"lz\":" << o.length[2] << ",\"dt\":" << dt << ",\"time\":" << o.steps * dt
                  << ",\"ranks\":" << d.ranks << ",\"threads\":" << threads << ",\"dims\":["
                  << d.dims[0] << ',' << d.dims[1] << ',' << d.dims[2] << ']' << ",\"exchange\":\""
                  << (distributed ? (o.exchange == Exchange::Packed ? "packed" : "derived")
                                  : "none")
                  << '"' << ",\"seconds\":" << seconds << ",\"final_error\":" << errors[0]
                  << ",\"max_error\":" << errors[1] << ",\"modal_error\":" << errors[2] << "}\n";
    }
}
