#pragma once

#include <cuda_runtime.h>
#include <cstdint>

enum GpuFftVariant {
    GPUFFT_STAGE = 0,
    GPUFFT_SHARED = 1   // Not implemented in M3 (later milestone M5)
};

struct GpuFftPlan {
    int n = 0;
    int log2n = 0;
    int maxBatch = 0;
    GpuFftVariant variant = GPUFFT_STAGE;
    float2* d_twiddle = nullptr;    // n / 2 entries
    uint32_t* d_bitrev = nullptr;   // n entries
    float* d_window = nullptr;      // n entries (Hann window)
    float2* d_work = nullptr;       // maxBatch * n entries
};

GpuFftPlan* gpufft_create(int n, int maxBatch, GpuFftVariant variant);
void        gpufft_destroy(GpuFftPlan* plan);

// Short-time transform: window b (0 <= b < batch) starts at d_audio[b * hop].
// d_audio must hold n + (batch - 1) * hop samples.
// Result: batch * n complex values in plan->d_work.
// Asynchronous on `stream`; caller synchronises.
void gpufft_stft(GpuFftPlan* plan, const float* d_audio, int hop, int batch, cudaStream_t stream);

// Plain batched complex FFT, in place on device pointer d_data (batch * n float2s).
// Used for unit tests and benchmarks. Asynchronous on `stream`; caller synchronises.
void gpufft_forward(GpuFftPlan* plan, float2* d_data, int batch, cudaStream_t stream);
