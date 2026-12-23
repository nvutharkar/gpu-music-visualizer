#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Load + Hann window + bit-reversal scatter kernel for batched STFT.
//
// Each transform b (0 <= b < batch) reads n real samples starting at audio[b * hop],
// multiplies by window[i], and stores (sample * window[i], 0.0f) at the bit-reversed
// position inside transform b's slice of `out`:
//     out[b * n + bitrev[i]] = make_float2(audio[b * hop + i] * window[i], 0.0f)
__global__ void k_window_bitrev(const float* audio, const float* window, const uint32_t* bitrev,
                                float2* out, int n, int hop, int batch) {
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(batch) * static_cast<size_t>(n);
    if (t >= total) return;

    const size_t nSize = static_cast<size_t>(n);
    const size_t b = t / nSize;
    const size_t i = t - b * nSize;

    const float sample = audio[b * static_cast<size_t>(hop) + i];
    const float windowed = sample * window[i];
    out[b * nSize + bitrev[i]] = make_float2(windowed, 0.0f);
}

// One Cooley-Tukey butterfly stage across all transforms in a batch.
// One thread per butterfly: total butterflies = batch * (n / 2).
// All sizes are powers of two, so bit shifts and masks replace integer division/modulo.
__global__ void k_fft_stage(float2* data, const float2* twiddle, int n, int log2n,
                            int s, int batch) {
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t halfN = static_cast<size_t>(n >> 1);
    const size_t total = static_cast<size_t>(batch) * halfN;
    if (t >= total) return;

    const size_t b = t >> (log2n - 1);          // transform index in batch
    const size_t j = t & (halfN - 1);           // butterfly index within transform b
    const size_t half = size_t{1} << s;         // distance between butterfly partners
    const size_t group = j >> s;                // group of 2*half elements
    const size_t k = j & (half - 1);            // offset inside that group

    const size_t i0 = (b << log2n) + (group << (s + 1)) + k;
    const size_t i1 = i0 + half;
    const size_t twStride = size_t{1} << (log2n - 1 - s);

    const float2 w = twiddle[k * twStride];
    const float2 u = data[i0];
    const float2 x1 = data[i1];

    // Complex multiply: v = w * x1
    const float2 v = make_float2(w.x * x1.x - w.y * x1.y,
                                 w.x * x1.y + w.y * x1.x);

    data[i0] = make_float2(u.x + v.x, u.y + v.y);
    data[i1] = make_float2(u.x - v.x, u.y - v.y);
}
