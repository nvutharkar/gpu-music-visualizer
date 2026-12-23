#include "gpufft/gpufft.h"
#include "m0/cuda_check.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

uint32_t bit_reverse(uint32_t x, int bits) {
    uint32_t r = 0;
    for (int i = 0; i < bits; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

} // namespace

// Builds twiddle (n/2), bit-reversal (n), and Hann window (n) tables on the host
// and uploads them to device memory.
void gpufft_upload_tables(GpuFftPlan* plan) {
    const int n = plan->n;
    const int log2n = plan->log2n;

    std::vector<float2> twiddle(static_cast<size_t>(n / 2));
    for (int k = 0; k < n / 2; ++k) {
        double angle = -kTwoPi * static_cast<double>(k) / static_cast<double>(n);
        twiddle[static_cast<size_t>(k)] =
            make_float2(static_cast<float>(std::cos(angle)),
                        static_cast<float>(std::sin(angle)));
    }

    std::vector<uint32_t> bitrev(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        bitrev[static_cast<size_t>(i)] = bit_reverse(static_cast<uint32_t>(i), log2n);
    }

    std::vector<float> window(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        double angle = kTwoPi * static_cast<double>(i) / static_cast<double>(n);
        window[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(angle)));
    }

    CUDA_CHECK(cudaMalloc(&plan->d_twiddle, static_cast<size_t>(n / 2) * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&plan->d_bitrev, static_cast<size_t>(n) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&plan->d_window, static_cast<size_t>(n) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(plan->d_twiddle, twiddle.data(),
                          static_cast<size_t>(n / 2) * sizeof(float2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(plan->d_bitrev, bitrev.data(),
                          static_cast<size_t>(n) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(plan->d_window, window.data(),
                          static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice));
}
