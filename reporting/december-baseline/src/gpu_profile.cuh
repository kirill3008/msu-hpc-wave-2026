#pragma once
#include "profile.h"

struct GpuInterval {
    std::string name;
    cudaEvent_t begin, end;
};

struct GpuProfile {
    cudaEvent_t epoch;
    std::vector<GpuInterval> intervals;

    GpuProfile() {
        CUDA(cudaEventCreate(&epoch));
        CUDA(cudaEventRecord(epoch));
        CUDA(cudaEventSynchronize(epoch));
    }

    size_t begin(const char *name, cudaStream_t stream = 0) {
        GpuInterval v;
        v.name = name;
        CUDA(cudaEventCreate(&v.begin));
        CUDA(cudaEventCreate(&v.end));
        CUDA(cudaEventRecord(v.begin, stream));
        intervals.push_back(v);
        return intervals.size() - 1;
    }

    void end(size_t index, cudaStream_t stream = 0) {
        CUDA(cudaEventRecord(intervals[index].end, stream));
    }

    void emit(int rank) {
        CUDA(cudaDeviceSynchronize());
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
        for (auto &v : intervals) {
            cudaEventDestroy(v.begin);
            cudaEventDestroy(v.end);
        }
        cudaEventDestroy(epoch);
    }
};
