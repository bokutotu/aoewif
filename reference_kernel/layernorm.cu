#include <stdint.h>
#include <cuda/ptx>

extern "C" __global__ void layernorm(float const* input, float const* gamma, float const* beta, float* output, uint32_t rows, uint32_t features, float epsilon) {
    uint32_t const row = blockIdx.x;
    if ((row < rows)) {
        uint32_t const thread = threadIdx.x;
        uint32_t const lane = (thread % 32);
        uint32_t const warp = (thread / 32);
        size_t const offset = (static_cast<size_t>(row) * features);
        __shared__ __align__(8) uint64_t barrier[1];
        __shared__ float partialSums[8];
        __shared__ float mean[1];
        __shared__ float inverseStddev[1];
        uint32_t const barrierAddress = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
        if ((thread == 0)) {
            asm volatile(
                "mbarrier.init.shared.b64 [%0], 8;\n"
                :
                : "r"(barrierAddress)
                : "memory"
            );
        }
        __syncthreads();
        float sum = 0.0f;
        for (size_t column = thread; (column < features); (column = (column + 256))) {
            (sum = (sum + input[(offset + column)]));
        }
        for (uint32_t distance = 16; (distance != 0); (distance = (distance / 2))) {
            (sum = (sum + __shfl_down_sync(4294967295, sum, distance)));
        }
        if ((lane == 0)) {
            (partialSums[warp] = sum);
            uint64_t state;
            asm volatile(
                "mbarrier.arrive.shared.b64 %0, [%1];\n"
                : "=l"(state)
                : "r"(barrierAddress)
                : "memory"
            );
            if ((thread == 0)) {
                uint32_t complete = 0;
                for (; (complete == 0); ) {
                    asm volatile(
                        "{\n"
                        "  .reg .pred ready;\n"
                        "  mbarrier.test_wait.shared.b64 ready, [%1], %2;\n"
                        "  selp.u32 %0, 1, 0, ready;\n"
                        "}\n"
                        : "=r"(complete)
                        : "r"(barrierAddress), "l"(state)
                        : "memory"
                    );
                }
                float total = 0.0f;
                for (uint32_t sourceWarp = 0; (sourceWarp < 8); (sourceWarp = (sourceWarp + 1))) {
                    (total = (total + partialSums[sourceWarp]));
                }
                (mean[0] = (total / static_cast<float>(features)));
            }
        }
        __syncthreads();
        float squaredDifferenceSum = 0.0f;
        for (size_t column = thread; (column < features); (column = (column + 256))) {
            float const difference = (input[(offset + column)] - mean[0]);
            (squaredDifferenceSum = (squaredDifferenceSum + (difference * difference)));
        }
        for (uint32_t distance = 16; (distance != 0); (distance = (distance / 2))) {
            (squaredDifferenceSum = (squaredDifferenceSum + __shfl_down_sync(4294967295, squaredDifferenceSum, distance)));
        }
        if ((lane == 0)) {
            (partialSums[warp] = squaredDifferenceSum);
            uint64_t state;
            asm volatile(
                "mbarrier.arrive.shared.b64 %0, [%1];\n"
                : "=l"(state)
                : "r"(barrierAddress)
                : "memory"
            );
            if ((thread == 0)) {
                uint32_t complete = 0;
                for (; (complete == 0); ) {
                    asm volatile(
                        "{\n"
                        "  .reg .pred ready;\n"
                        "  mbarrier.test_wait.shared.b64 ready, [%1], %2;\n"
                        "  selp.u32 %0, 1, 0, ready;\n"
                        "}\n"
                        : "=r"(complete)
                        : "r"(barrierAddress), "l"(state)
                        : "memory"
                    );
                }
                float totalSquaredDifference = 0.0f;
                for (uint32_t sourceWarp = 0; (sourceWarp < 8); (sourceWarp = (sourceWarp + 1))) {
                    (totalSquaredDifference = (totalSquaredDifference + partialSums[sourceWarp]));
                }
                float const variance = (totalSquaredDifference / static_cast<float>(features));
                (inverseStddev[0] = rsqrtf((variance + epsilon)));
            }
        }
        __syncthreads();
        if ((thread == 0)) {
            asm volatile(
                "mbarrier.inval.shared.b64 [%0];\n"
                :
                : "r"(barrierAddress)
                : "memory"
            );
        }
        for (size_t column = thread; (column < features); (column = (column + 256))) {
            float const normalized = ((input[(offset + column)] - mean[0]) * inverseStddev[0]);
            (output[(offset + column)] = ((normalized * gamma[column]) + beta[column]));
        }
    }
}
