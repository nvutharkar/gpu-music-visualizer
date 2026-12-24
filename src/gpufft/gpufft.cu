#include "gpufft/gpufft.h"
#include "gpufft/kernels_fft.cuh"
#include "m0/cuda_check.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>

// Defined in tables.cu
void gpufft_upload_tables(GpuFftPlan* plan);

namespace {

// Helper bit-reversal permutation for plain in-place gpufft_forward().
// (Not part of your TODO — you write k_window_bitrev and k_fft_stage.)
__global__ void k_bitrev_inplace(float2* data, const uint32_t* bitrev, int n, int log2n, int batch) {
    size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(batch) * static_cast<size_t>(n);
    if (t >= total) return;

    size_t b = t >> log2n;
    uint32_t i = static_cast<uint32_t>(t & static_cast<size_t>(n - 1));
    uint32_t j = bitrev[i];
    if (i < j) {
        size_t base = b << log2n;
        float2 tmp = data[base + i];
        data[base + i] = data[base + j];
        data[base + j] = tmp;
    }
}

int compute_log2(int n) {
    int lg = 0;
    while ((1 << lg) < n) ++lg;
    return lg;
}

} // namespace

GpuFftPlan* gpufft_create(int n, int maxBatch, GpuFftVariant variant) {
    if (n <= 0 || (n & (n - 1)) != 0 || maxBatch <= 0) {
        std::fprintf(stderr, "gpufft_create: invalid n=%d or maxBatch=%d\n", n, maxBatch);
        std::exit(1);
    }
    if (variant == GPUFFT_SHARED && n > 4096) {
        std::fprintf(stderr, "gpufft_create: GPUFFT_SHARED requires n <= 4096 (got %d)\n", n);
        std::exit(1);
    }

    auto* plan = new GpuFftPlan{};
    plan->n = n;
    plan->log2n = compute_log2(n);
    plan->maxBatch = maxBatch;
    plan->variant = variant;

    gpufft_upload_tables(plan);

    const size_t workBytes = static_cast<size_t>(maxBatch) * static_cast<size_t>(n) * sizeof(float2);
    CUDA_CHECK(cudaMalloc(&plan->d_work, workBytes));
    return plan;
}

void gpufft_destroy(GpuFftPlan* plan) {
    if (!plan) return;
    if (plan->d_twiddle) CUDA_CHECK(cudaFree(plan->d_twiddle));
    if (plan->d_bitrev) CUDA_CHECK(cudaFree(plan->d_bitrev));
    if (plan->d_window) CUDA_CHECK(cudaFree(plan->d_window));
    if (plan->d_work) CUDA_CHECK(cudaFree(plan->d_work));
    delete plan;
}

void gpufft_stft(GpuFftPlan* plan, const float* d_audio, int hop, int batch, cudaStream_t stream) {
    assert(plan && d_audio && batch > 0 && batch <= plan->maxBatch);

    constexpr int kBlock = 256;
    const size_t totalSamples = static_cast<size_t>(batch) * static_cast<size_t>(plan->n);
    const int loadGrid = static_cast<int>((totalSamples + kBlock - 1) / kBlock);

    k_window_bitrev<<<loadGrid, kBlock, 0, stream>>>(
        d_audio, plan->d_window, plan->d_bitrev, plan->d_work, plan->n, hop, batch);
    CUDA_CHECK(cudaGetLastError());

    const size_t totalButterflies = static_cast<size_t>(batch) * static_cast<size_t>(plan->n / 2);
    const int stageGrid = static_cast<int>((totalButterflies + kBlock - 1) / kBlock);

    for (int s = 0; s < plan->log2n; ++s) {
        k_fft_stage<<<stageGrid, kBlock, 0, stream>>>(
            plan->d_work, plan->d_twiddle, plan->n, plan->log2n, s, batch);
        CUDA_CHECK(cudaGetLastError());
    }
}

void gpufft_forward(GpuFftPlan* plan, float2* d_data, int batch, cudaStream_t stream) {
    assert(plan && d_data && batch > 0 && batch <= plan->maxBatch);

    if (plan->variant == GPUFFT_SHARED) {
        const int block = (plan->n / 2 < 512) ? (plan->n / 2) : 512;
        const size_t shmemBytes = static_cast<size_t>(plan->n) * sizeof(float2);
        k_fft_shared<<<batch, block, shmemBytes, stream>>>(
            d_data, plan->d_twiddle, plan->d_bitrev, plan->n, plan->log2n);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int kBlock = 256;
    const size_t totalSamples = static_cast<size_t>(batch) * static_cast<size_t>(plan->n);
    const int permGrid = static_cast<int>((totalSamples + kBlock - 1) / kBlock);

    k_bitrev_inplace<<<permGrid, kBlock, 0, stream>>>(
        d_data, plan->d_bitrev, plan->n, plan->log2n, batch);
    CUDA_CHECK(cudaGetLastError());

    const size_t totalButterflies = static_cast<size_t>(batch) * static_cast<size_t>(plan->n / 2);
    const int stageGrid = static_cast<int>((totalButterflies + kBlock - 1) / kBlock);

    for (int s = 0; s < plan->log2n; ++s) {
        k_fft_stage<<<stageGrid, kBlock, 0, stream>>>(
            d_data, plan->d_twiddle, plan->n, plan->log2n, s, batch);
        CUDA_CHECK(cudaGetLastError());
    }
}
