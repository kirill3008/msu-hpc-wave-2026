#pragma once
#include "profile.h"
#include <utility>

struct GpuInterval {
    std::string name;
    cudaEvent_t begin, end;
};

struct GpuProfile {
    cudaEvent_t epoch = nullptr;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> pool;
    bool enabled = true;
    std::vector<GpuInterval> intervals;

    explicit GpuProfile(int steps) {
        const char *setting = std::getenv("WAVE_GPU_EVENTS");
        const std::string mode = setting ? setting : "prealloc";
        if (mode != "dynamic" && mode != "prealloc" && mode != "off")
            throw std::runtime_error("WAVE_GPU_EVENTS must be dynamic, prealloc or off");
        enabled = mode != "off";
        if (!enabled) return;
        if (mode == "prealloc") {
            // События выделяются до начала замера решения, не внутри каждого шага.
            pool.resize(size_t(steps) * 12 + 8);
            intervals.reserve(pool.size());
            for (auto &events : pool) {
                CUDA(cudaEventCreate(&events.first));
                CUDA(cudaEventCreate(&events.second));
            }
        }
        CUDA(cudaEventCreate(&epoch));
        CUDA(cudaEventRecord(epoch));
        CUDA(cudaEventSynchronize(epoch));
    }

    size_t begin(const char *name, cudaStream_t stream = 0) {
        if (!enabled) return 0;
        GpuInterval v;
        v.name = name;
        if (pool.empty()) {
            CUDA(cudaEventCreate(&v.begin));
            CUDA(cudaEventCreate(&v.end));
        } else {
            if (intervals.size() >= pool.size())
                throw std::runtime_error("CUDA event pool exhausted");
            v.begin = pool[intervals.size()].first;
            v.end = pool[intervals.size()].second;
        }
        CUDA(cudaEventRecord(v.begin, stream));
        intervals.push_back(v);
        return intervals.size() - 1;
    }

    void end(size_t index, cudaStream_t stream = 0) {
        if (enabled) CUDA(cudaEventRecord(intervals[index].end, stream));
    }

    void emit(int rank) {
        if (enabled) CUDA(cudaDeviceSynchronize());
        std::ostringstream s;
        s << std::setprecision(17) << "GPU_PROFILE {\"rank\":" << rank << ",\"gpu\":[";
        for (size_t i = 0; i < intervals.size(); ++i) {
            float begin_ms, end_ms;
            CUDA(cudaEventElapsedTime(&begin_ms, epoch, intervals[i].begin));
            CUDA(cudaEventElapsedTime(&end_ms, epoch, intervals[i].end));
            if (i) s << ',';
            s << "{\"name\":\"" << intervals[i].name << "\",\"start\":" << begin_ms / 1000.
              << ",\"end\":" << end_ms / 1000. << '}';
        }
        s << "]}\n";
        const std::string line = s.str();
        const char *directory = std::getenv("WAVE_PROFILE_DIR");
        if (directory) {
            std::ofstream file(std::string(directory) + "/gpu-rank-" +
                               std::to_string(rank) + ".json");
            file << line.substr(line.find('{'));
            return;
        }
        ssize_t ignored = ::write(STDERR_FILENO, line.data(), line.size());
        (void)ignored;
    }

    ~GpuProfile() {
        if (pool.empty()) {
            for (auto &v : intervals) {
                cudaEventDestroy(v.begin);
                cudaEventDestroy(v.end);
            }
        } else {
            for (auto &events : pool) {
                cudaEventDestroy(events.first);
                cudaEventDestroy(events.second);
            }
        }
        if (epoch) cudaEventDestroy(epoch);
    }
};
