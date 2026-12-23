#include "analysis/analyzer.h"
#include "fft_cpu/fft_scalar.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

struct CpuAnalyzerState {
    AnalysisConfig cfg;
    int sampleRate = 48000;
    FftPlanCpu plan;
    BandMap bands;
    std::vector<float> window;
    float norm = 1.0f;
    float attackCoef = 1.0f;
    float releaseCoef = 1.0f;

    // Preallocated scratch buffers (no allocation per frame).
    std::vector<float> audioL;
    std::vector<float> audioR;
    std::vector<Complex> specL;
    std::vector<Complex> specR;
    std::vector<float> state;       // smoothed band values carried across frames
    std::vector<float> prevCol;     // previous hop column for spectral flux
    float onsetState = 0.0f;
    bool bandMapValid = false;
};

void cpu_analyzer_run(void* selfPtr, const AudioRing& ring, const FrameInput& in,
                      const AnalysisTargets& out) {
    auto* s = static_cast<CpuAnalyzerState*>(selfPtr);
    const int n = s->cfg.fftSize;
    const int hop = s->cfg.hop;
    const int hops = std::clamp(in.hops, 1, s->cfg.maxHops);
    const int numBands = s->cfg.numBands;
    const int spanLen = n + (hops - 1) * hop;

    // Zero outputs if band map stub hasn't been implemented yet.
    if (!s->bandMapValid) {
        if (out.columns) std::memset(out.columns, 0, static_cast<size_t>(hops * numBands) * sizeof(float));
        if (out.bands) std::memset(out.bands, 0, static_cast<size_t>(numBands) * sizeof(float));
        if (out.features) std::memset(out.features, 0, 8 * sizeof(float));
        return;
    }

    // Read contiguous span per channel. On missing/silence span, treat as zeros.
    bool okL = ring.readSpan(0, in.endFrame, spanLen, s->audioL.data());
    bool okR = ring.readSpan(1, in.endFrame, spanLen, s->audioR.data());
    if (!okL) std::memset(s->audioL.data(), 0, static_cast<size_t>(spanLen) * sizeof(float));
    if (!okR) std::memset(s->audioR.data(), 0, static_cast<size_t>(spanLen) * sizeof(float));

    const float invDbSpan = 1.0f / (s->cfg.maxDb - s->cfg.minDb);
    float lastFlux = 0.0f;
    float rmsAccum = 0.0f;

    for (int h = 0; h < hops; ++h) {
        const int offset = h * hop;

        // Window both channels into complex scratch buffers.
        for (int i = 0; i < n; ++i) {
            float w = s->window[static_cast<size_t>(i)];
            s->specL[static_cast<size_t>(i)] = Complex{s->audioL[static_cast<size_t>(offset + i)] * w, 0.0f};
            s->specR[static_cast<size_t>(i)] = Complex{s->audioR[static_cast<size_t>(offset + i)] * w, 0.0f};
        }

        fft_forward(s->plan, s->specL.data());
        fft_forward(s->plan, s->specR.data());

        float* col = out.columns ? (out.columns + static_cast<size_t>(h) * numBands) : nullptr;
        float flux = 0.0f;

        for (int b = 0; b < numBands; ++b) {
            int k0 = s->bands.binStart[static_cast<size_t>(b)];
            int k1 = s->bands.binStart[static_cast<size_t>(b + 1)];
            if (k1 <= k0) k1 = k0 + 1;

            double powerSum = 0.0;
            for (int k = k0; k < k1; ++k) {
                const Complex cL = s->specL[static_cast<size_t>(k)];
                const Complex cR = s->specR[static_cast<size_t>(k)];
                double pL = static_cast<double>(cL.re) * cL.re + static_cast<double>(cL.im) * cL.im;
                double pR = static_cast<double>(cR.re) * cR.re + static_cast<double>(cR.im) * cR.im;
                powerSum += 0.5 * (pL + pR);
            }
            double meanPower = powerSum / static_cast<double>(k1 - k0);
            float db = static_cast<float>(10.0 * std::log10(meanPower * s->norm + 1e-12));
            float x = std::clamp((db - s->cfg.minDb) * invDbSpan, 0.0f, 1.0f);

            float y = s->state[static_cast<size_t>(b)];
            float coef = (x > y) ? s->attackCoef : s->releaseCoef;
            y += coef * (x - y);
            s->state[static_cast<size_t>(b)] = y;

            if (col) col[b] = y;

            float delta = y - s->prevCol[static_cast<size_t>(b)];
            if (delta > 0.0f) flux += delta;
            s->prevCol[static_cast<size_t>(b)] = y;
        }

        lastFlux = flux;
        s->onsetState = std::max(s->onsetState * (1.0f - s->releaseCoef),
                                 std::min(flux * 0.25f, 1.0f));
    }

    // Time-domain RMS over newest FFT window (mono mix)
    const int tailOffset = (hops - 1) * hop;
    for (int i = 0; i < n; ++i) {
        float m = 0.5f * (s->audioL[static_cast<size_t>(tailOffset + i)] +
                          s->audioR[static_cast<size_t>(tailOffset + i)]);
        rmsAccum += m * m;
    }
    float rms = std::sqrt(rmsAccum / static_cast<float>(n));

    if (out.bands) {
        std::memcpy(out.bands, s->state.data(), static_cast<size_t>(numBands) * sizeof(float));
    }

    if (out.features) {
        int q = numBands / 4;
        auto avgRange = [&](int a, int b) {
            if (b <= a) return 0.0f;
            float sum = 0.0f;
            for (int i = a; i < b; ++i) sum += s->state[static_cast<size_t>(i)];
            return sum / static_cast<float>(b - a);
        };
        out.features[0] = avgRange(0, q);
        out.features[1] = avgRange(q, 2 * q);
        out.features[2] = avgRange(2 * q, 3 * q);
        out.features[3] = avgRange(3 * q, numBands);
        out.features[4] = rms;
        out.features[5] = lastFlux;
        out.features[6] = s->onsetState;
        out.features[7] = 0.0f;
    }
}

void cpu_analyzer_destroy(void* selfPtr) {
    delete static_cast<CpuAnalyzerState*>(selfPtr);
}

} // namespace

Analyzer cpu_analyzer_create(const AnalysisConfig& cfg, int sampleRate) {
    auto* s = new CpuAnalyzerState{};
    s->cfg = cfg;
    s->sampleRate = sampleRate;
    s->plan = fft_plan_create(cfg.fftSize);

    float nyquist = static_cast<float>(sampleRate) * 0.5f;
    float fMax = std::min(cfg.fMax, nyquist);
    s->bands = band_map_create(cfg.fftSize, sampleRate, cfg.numBands, cfg.fMin, fMax);
    s->bandMapValid = (static_cast<int>(s->bands.binStart.size()) == cfg.numBands + 1);

    // Hann window and coherent-gain normalisation so a full-scale sine reads ~0 dB.
    s->window.resize(static_cast<size_t>(cfg.fftSize));
    double winSum = 0.0;
    for (int i = 0; i < cfg.fftSize; ++i) {
        float w = static_cast<float>(
            0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(cfg.fftSize))));
        s->window[static_cast<size_t>(i)] = w;
        winSum += static_cast<double>(w);
    }
    s->norm = static_cast<float>(4.0 / (winSum * winSum));

    // Smoothing defined in audio seconds, converted per hop.
    double hopSec = static_cast<double>(cfg.hop) / static_cast<double>(sampleRate);
    s->attackCoef = static_cast<float>(1.0 - std::exp(-hopSec / cfg.attackSec));
    s->releaseCoef = static_cast<float>(1.0 - std::exp(-hopSec / cfg.releaseSec));

    const int maxSpan = cfg.fftSize + (cfg.maxHops - 1) * cfg.hop;
    s->audioL.assign(static_cast<size_t>(maxSpan), 0.0f);
    s->audioR.assign(static_cast<size_t>(maxSpan), 0.0f);
    s->specL.assign(static_cast<size_t>(cfg.fftSize), Complex{0.0f, 0.0f});
    s->specR.assign(static_cast<size_t>(cfg.fftSize), Complex{0.0f, 0.0f});
    s->state.assign(static_cast<size_t>(cfg.numBands), 0.0f);
    s->prevCol.assign(static_cast<size_t>(cfg.numBands), 0.0f);

    Analyzer a{};
    a.self = s;
    a.run = cpu_analyzer_run;
    a.destroy = cpu_analyzer_destroy;
    return a;
}
