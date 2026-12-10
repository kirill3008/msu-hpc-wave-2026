#pragma once
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

inline double wall_now() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct HostInterval {
    std::string name;
    double start, end;
};

struct HostProfile {
    double epoch = wall_now();
    double cleanup_start = 0;
    std::vector<HostInterval> intervals;

    void record(const char *name, double begin) {
        intervals.push_back({name, begin - epoch, wall_now() - epoch});
    }

    void emit(int rank) {
        std::ostringstream s;
        s << std::setprecision(17) << "PROFILE {\"rank\":" << rank << ",\"host\":[";
        for (size_t i = 0; i < intervals.size(); ++i) {
            if (i) s << ',';
            const auto &v = intervals[i];
            s << "{\"name\":\"" << v.name << "\",\"start\":" << v.start
              << ",\"end\":" << v.end << '}';
        }
        s << "]}\n";
        const std::string line = s.str();
        // One write avoids interleaving individual JSON tokens between MPI ranks.
        const char *directory = std::getenv("WAVE_PROFILE_DIR");
        if (directory) {
            std::ofstream file(std::string(directory) + "/host-rank-" +
                               std::to_string(rank) + ".json");
            file << line.substr(line.find('{'));
            return;
        }
        ssize_t ignored = ::write(STDERR_FILENO, line.data(), line.size());
        (void)ignored;
    }
};

inline HostProfile &host_profile() {
    static HostProfile profile;
    return profile;
}
