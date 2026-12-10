#include "../src/cuda_common.cuh"
#include "../src/warp_reduce.cuh"
#include <algorithm>
#include <iostream>
#include <vector>

int main() {
    try {
        std::vector<double> input(6 * REDUCE_STRIDE);
        for (size_t q = 0; q < input.size(); ++q)
            input[q] = double((q * 7919) % 100003) / 100003;
        // Максимумы в разных регионах и на краях полос, включая бесконечность.
        input[REDUCE_STRIDE - 1] = 2;
        input[4 * REDUCE_STRIDE + 33] = 3;
        input[6 * REDUCE_STRIDE - 1] = INFINITY;
        double expected[3] = {0, 0, 0}, got[3];
        for (int region = 0; region < 2; ++region)
            for (int metric = 0; metric < 3; ++metric)
                for (int q = 0; q < REDUCE_STRIDE; ++q)
                    expected[metric] = std::max(expected[metric],
                        input[(region * 3 + metric) * REDUCE_STRIDE + q]);
        Buffer data(input.size()), scratch(3 * FINAL_WARPS), result(3);
        CUDA(cudaMemcpy(data.data, input.data(), input.size() * sizeof(double),
                        cudaMemcpyHostToDevice));
        reduce_partials<<<dim3(FINAL_WARPS, 3), 32>>>(data.data, scratch.data);
        reduce_final<<<3, 32>>>(scratch.data, result.data);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(got, result.data, sizeof(got), cudaMemcpyDeviceToHost));
        for (int m = 0; m < 3; ++m)
            if (got[m] != expected[m]) throw std::runtime_error("reduction mismatch");
        std::cout << "PASS: GPU reduction matches independent CPU maximum\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
