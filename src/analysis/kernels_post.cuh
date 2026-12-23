#pragma once

#include <cuda_runtime.h>
#include <cmath>

// Post-processes batched FFT spectra for L and R channels into smoothed log-frequency bands.
// One thread per band (b = 0 .. numBands - 1). Each thread loops sequentially over h = 0 .. hops - 1
// so attack/release smoothing carries properly across hops and across frames in state[b].
//
// specL / specR: each holds hops * n complex values (output of gpufft_stft).
// outColumns   : hops * numBands floats in [0, 1], column-major (oldest hop first).
// outBands     : numBands floats in [0, 1], smoothed state after the newest hop.
__global__ void k_post(const float2* specL, const float2* specR, int n, int hops,
                       const int* binStart, int numBands,
                       float norm, float minDb, float maxDb,
                       float attackCoef, float releaseCoef,
                       float* state, float* outColumns, float* outBands) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= numBands) return;

    const int k0 = binStart[b];
    int k1 = binStart[b + 1];
    if (k1 <= k0) k1 = k0 + 1;
    const double invBins = 1.0 / static_cast<double>(k1 - k0);
    const float invDbSpan = 1.0f / (maxDb - minDb);

    float y = state[b];

    for (int h = 0; h < hops; ++h) {
        const size_t base = static_cast<size_t>(h) * static_cast<size_t>(n);
        double powerSum = 0.0;
        for (int k = k0; k < k1; ++k) {
            const float2 cL = specL[base + static_cast<size_t>(k)];
            const float2 cR = specR[base + static_cast<size_t>(k)];
            const double pL = static_cast<double>(cL.x) * cL.x + static_cast<double>(cL.y) * cL.y;
            const double pR = static_cast<double>(cR.x) * cR.x + static_cast<double>(cR.y) * cR.y;
            powerSum += 0.5 * (pL + pR);
        }

        const double meanPower = powerSum * invBins;
        const float db = static_cast<float>(10.0 * log10(meanPower * static_cast<double>(norm) + 1e-12));
        float x = (db - minDb) * invDbSpan;
        if (x < 0.0f) x = 0.0f;
        if (x > 1.0f) x = 1.0f;

        const float coef = (x > y) ? attackCoef : releaseCoef;
        y += coef * (x - y);

        if (outColumns) {
            outColumns[static_cast<size_t>(h) * static_cast<size_t>(numBands) + static_cast<size_t>(b)] = y;
        }
    }

    state[b] = y;
    if (outBands) {
        outBands[b] = y;
    }
}

// Single-thread reduction producing the 8 scene features on the GPU (no host round-trip):
//   {bass, lowMid, highMid, treble, rms, flux, onsetPulse, 0.0f}
// Matches cpu_analyzer.cpp's exact per-hop flux and onset smoothing logic.
__global__ void k_features(const float* columns, const float* bands,
                           const float* audioL, const float* audioR,
                           int n, int hop, int hops, int numBands,
                           float releaseCoef,
                           float* prevCol, float* onsetState, float* outFeatures) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    float lastFlux = 0.0f;
    float onset = *onsetState;

    for (int h = 0; h < hops; ++h) {
        const float* col = columns + static_cast<size_t>(h) * static_cast<size_t>(numBands);
        float flux = 0.0f;
        for (int b = 0; b < numBands; ++b) {
            const float y = col[b];
            const float delta = y - prevCol[b];
            if (delta > 0.0f) flux += delta;
            prevCol[b] = y;
        }
        lastFlux = flux;
        const float scaled = (flux * 0.25f < 1.0f) ? (flux * 0.25f) : 1.0f;
        const float decayed = onset * (1.0f - releaseCoef);
        onset = (decayed > scaled) ? decayed : scaled;
    }
    *onsetState = onset;

    // Time-domain RMS over newest FFT window (mono mix)
    const int tailOffset = (hops - 1) * hop;
    float rmsAccum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float m = 0.5f * (audioL[tailOffset + i] + audioR[tailOffset + i]);
        rmsAccum += m * m;
    }
    const float rms = sqrtf(rmsAccum / static_cast<float>(n));

    const int q = numBands / 4;
    auto avgRange = [&](int a, int b) -> float {
        if (b <= a) return 0.0f;
        float sum = 0.0f;
        for (int i = a; i < b; ++i) sum += bands[i];
        return sum / static_cast<float>(b - a);
    };

    outFeatures[0] = avgRange(0, q);
    outFeatures[1] = avgRange(q, 2 * q);
    outFeatures[2] = avgRange(2 * q, 3 * q);
    outFeatures[3] = avgRange(3 * q, numBands);
    outFeatures[4] = rms;
    outFeatures[5] = lastFlux;
    outFeatures[6] = onset;
    outFeatures[7] = 0.0f;
}
