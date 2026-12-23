#include "analysis/analyzer.h"
#include "analysis/kernels_post.cuh"
#include "gpufft/gpufft.h"
#include "m0/cuda_check.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

struct GpuAnalyzerState {
    AnalysisConfig cfg;
    int sampleRate = 48000;
    bool bandMapValid = false;
    float norm = 1.0f;
    float attackCoef = 1.0f;
    float releaseCoef = 1.0f;
    int maxSpan = 0;

    cudaStream_t stream = nullptr;
    GpuFftPlan* planL = nullptr;
    GpuFftPlan* planR = nullptr;

    // Pinned host staging buffers for fast async H2D uploads.
    float* h_audioL = nullptr;
    float* h_audioR = nullptr;

    // Device buffers.
    float* d_audioL = nullptr;
    float* d_audioR = nullptr;
    int*   d_binStart = nullptr;
    float* d_state = nullptr;
    float* d_prevCol = nullptr;
    float* d_onsetState = nullptr;

    // Device output scratch buffers for readback mode (--readback).
    float* d_columns = nullptr;
    float* d_bands = nullptr;
    float* d_features = nullptr;
};

void launch_on_stream(GpuAnalyzerState* s, const AudioRing& ring, const FrameInput& in,
                      const AnalysisTargets& devOut, cudaStream_t stream) {
    const int n = s->cfg.fftSize;
    const int hop = s->cfg.hop;
    const int hops = std::clamp(in.hops, 1, s->cfg.maxHops);
    const int numBands = s->cfg.numBands;
    const int spanLen = n + (hops - 1) * hop;
    const size_t spanBytes = static_cast<size_t>(spanLen) * sizeof(float);

    if (!s->bandMapValid) {
        if (devOut.columns) CUDA_CHECK(cudaMemsetAsync(devOut.columns, 0, static_cast<size_t>(hops * numBands) * sizeof(float), stream));
        if (devOut.bands) CUDA_CHECK(cudaMemsetAsync(devOut.bands, 0, static_cast<size_t>(numBands) * sizeof(float), stream));
        if (devOut.features) CUDA_CHECK(cudaMemsetAsync(devOut.features, 0, 8 * sizeof(float), stream));
        return;
    }

    // 1. Copy contiguous audio span from AudioRing into pinned host buffers.
    bool okL = ring.readSpan(0, in.endFrame, spanLen, s->h_audioL);
    bool okR = ring.readSpan(1, in.endFrame, spanLen, s->h_audioR);
    if (!okL) std::memset(s->h_audioL, 0, spanBytes);
    if (!okR) std::memset(s->h_audioR, 0, spanBytes);

    // 2. Async H2D upload of raw audio only (a few KB per frame).
    CUDA_CHECK(cudaMemcpyAsync(s->d_audioL, s->h_audioL, spanBytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(s->d_audioR, s->h_audioR, spanBytes, cudaMemcpyHostToDevice, stream));

    // 3. Batched STFT on both channels (fused window + bit-reversal + stage butterflies).
    gpufft_stft(s->planL, s->d_audioL, hop, hops, stream);
    gpufft_stft(s->planR, s->d_audioR, hop, hops, stream);

    // 4. Magnitude -> dB -> log-frequency bands -> per-hop attack/release smoothing.
    constexpr int kBlock = 128;
    const int grid = (numBands + kBlock - 1) / kBlock;
    k_post<<<grid, kBlock, 0, stream>>>(
        s->planL->d_work, s->planR->d_work, n, hops,
        s->d_binStart, numBands,
        s->norm, s->cfg.minDb, s->cfg.maxDb,
        s->attackCoef, s->releaseCoef,
        s->d_state, devOut.columns, devOut.bands);
    CUDA_CHECK(cudaGetLastError());

    // 5. Reduce bands + newest time-domain window to the 8 scene features.
    if (devOut.features && devOut.columns && devOut.bands) {
        k_features<<<1, 1, 0, stream>>>(
            devOut.columns, devOut.bands, s->d_audioL, s->d_audioR,
            n, hop, hops, numBands, s->releaseCoef,
            s->d_prevCol, s->d_onsetState, devOut.features);
        CUDA_CHECK(cudaGetLastError());
    }
}

void gpu_analyzer_run_readback(void* selfPtr, const AudioRing& ring, const FrameInput& in,
                               const AnalysisTargets& out) {
    auto* s = static_cast<GpuAnalyzerState*>(selfPtr);
    const int hops = std::clamp(in.hops, 1, s->cfg.maxHops);
    const int numBands = s->cfg.numBands;

    AnalysisTargets devOut{s->d_columns, s->d_bands, s->d_features};
    launch_on_stream(s, ring, in, devOut, s->stream);

    // Explicit D2H readback path (--readback): synchronous copy forces CPU to wait for GPU.
    if (out.columns) {
        CUDA_CHECK(cudaMemcpyAsync(out.columns, s->d_columns,
                                   static_cast<size_t>(hops * numBands) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s->stream));
    }
    if (out.bands) {
        CUDA_CHECK(cudaMemcpyAsync(out.bands, s->d_bands,
                                   static_cast<size_t>(numBands) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s->stream));
    }
    if (out.features) {
        CUDA_CHECK(cudaMemcpyAsync(out.features, s->d_features,
                                   8 * sizeof(float),
                                   cudaMemcpyDeviceToHost, s->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(s->stream));
}

void gpu_analyzer_destroy(void* selfPtr) {
    auto* s = static_cast<GpuAnalyzerState*>(selfPtr);
    if (!s) return;

    if (s->planL) gpufft_destroy(s->planL);
    if (s->planR) gpufft_destroy(s->planR);
    if (s->h_audioL) CUDA_CHECK(cudaFreeHost(s->h_audioL));
    if (s->h_audioR) CUDA_CHECK(cudaFreeHost(s->h_audioR));
    if (s->d_audioL) CUDA_CHECK(cudaFree(s->d_audioL));
    if (s->d_audioR) CUDA_CHECK(cudaFree(s->d_audioR));
    if (s->d_binStart) CUDA_CHECK(cudaFree(s->d_binStart));
    if (s->d_state) CUDA_CHECK(cudaFree(s->d_state));
    if (s->d_prevCol) CUDA_CHECK(cudaFree(s->d_prevCol));
    if (s->d_onsetState) CUDA_CHECK(cudaFree(s->d_onsetState));
    if (s->d_columns) CUDA_CHECK(cudaFree(s->d_columns));
    if (s->d_bands) CUDA_CHECK(cudaFree(s->d_bands));
    if (s->d_features) CUDA_CHECK(cudaFree(s->d_features));
    if (s->stream) CUDA_CHECK(cudaStreamDestroy(s->stream));
    delete s;
}

} // namespace

Analyzer gpu_analyzer_create(const AnalysisConfig& cfg, int sampleRate) {
    auto* s = new GpuAnalyzerState{};
    s->cfg = cfg;
    s->sampleRate = sampleRate;
    s->maxSpan = cfg.fftSize + (cfg.maxHops - 1) * cfg.hop;

    CUDA_CHECK(cudaStreamCreate(&s->stream));
    s->planL = gpufft_create(cfg.fftSize, cfg.maxHops, GPUFFT_STAGE);
    s->planR = gpufft_create(cfg.fftSize, cfg.maxHops, GPUFFT_STAGE);

    const float nyquist = static_cast<float>(sampleRate) * 0.5f;
    const float fMax = std::min(cfg.fMax, nyquist);
    BandMap bands = band_map_create(cfg.fftSize, sampleRate, cfg.numBands, cfg.fMin, fMax);
    s->bandMapValid = (static_cast<int>(bands.binStart.size()) == cfg.numBands + 1);

    // Match cpu_analyzer.cpp coherent-gain normalization exactly.
    double winSum = 0.0;
    for (int i = 0; i < cfg.fftSize; ++i) {
        double w = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(cfg.fftSize)));
        winSum += static_cast<double>(static_cast<float>(w));
    }
    s->norm = static_cast<float>(4.0 / (winSum * winSum));

    double hopSec = static_cast<double>(cfg.hop) / static_cast<double>(sampleRate);
    s->attackCoef = static_cast<float>(1.0 - std::exp(-hopSec / cfg.attackSec));
    s->releaseCoef = static_cast<float>(1.0 - std::exp(-hopSec / cfg.releaseSec));

    const size_t spanBytes = static_cast<size_t>(s->maxSpan) * sizeof(float);
    CUDA_CHECK(cudaMallocHost(&s->h_audioL, spanBytes));
    CUDA_CHECK(cudaMallocHost(&s->h_audioR, spanBytes));
    CUDA_CHECK(cudaMalloc(&s->d_audioL, spanBytes));
    CUDA_CHECK(cudaMalloc(&s->d_audioR, spanBytes));

    if (s->bandMapValid) {
        const size_t edgeBytes = static_cast<size_t>(cfg.numBands + 1) * sizeof(int);
        CUDA_CHECK(cudaMalloc(&s->d_binStart, edgeBytes));
        CUDA_CHECK(cudaMemcpy(s->d_binStart, bands.binStart.data(), edgeBytes, cudaMemcpyHostToDevice));
    }

    const size_t bandBytes = static_cast<size_t>(cfg.numBands) * sizeof(float);
    const size_t colBytes = static_cast<size_t>(cfg.maxHops * cfg.numBands) * sizeof(float);
    CUDA_CHECK(cudaMalloc(&s->d_state, bandBytes));
    CUDA_CHECK(cudaMalloc(&s->d_prevCol, bandBytes));
    CUDA_CHECK(cudaMalloc(&s->d_onsetState, sizeof(float)));
    CUDA_CHECK(cudaMemset(s->d_state, 0, bandBytes));
    CUDA_CHECK(cudaMemset(s->d_prevCol, 0, bandBytes));
    CUDA_CHECK(cudaMemset(s->d_onsetState, 0, sizeof(float)));

    CUDA_CHECK(cudaMalloc(&s->d_columns, colBytes));
    CUDA_CHECK(cudaMalloc(&s->d_bands, bandBytes));
    CUDA_CHECK(cudaMalloc(&s->d_features, 8 * sizeof(float)));

    Analyzer a{};
    a.self = s;
    a.run = gpu_analyzer_run_readback;
    a.destroy = gpu_analyzer_destroy;
    return a;
}

void gpu_analyzer_launch_device(Analyzer& a, const AudioRing& ring, const FrameInput& in,
                                const AnalysisTargets& devOut, void* cudaStreamPtr) {
    auto* s = static_cast<GpuAnalyzerState*>(a.self);
    auto stream = reinterpret_cast<cudaStream_t>(cudaStreamPtr);
    launch_on_stream(s, ring, in, devOut, stream ? stream : s->stream);
}
