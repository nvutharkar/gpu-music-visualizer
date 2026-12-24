#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "analysis/analyzer.h"
#include "audio/audio_ring.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

namespace {
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr int kSampleRate = 48000;
} // namespace

TEST_CASE("M10 log sweep draws a straight diagonal on the spectrogram") {
    constexpr double durationSec = 2.0;
    constexpr int totalFrames = static_cast<int>(kSampleRate * durationSec);
    constexpr double f0 = 40.0;
    constexpr double f1 = 16000.0;
    const double k = std::log(f1 / f0) / durationSec;

    auto ring = std::make_unique<AudioRing>();
    ring->sampleRate = kSampleRate;
    std::vector<float> stereo(static_cast<size_t>(totalFrames) * 2);
    for (int i = 0; i < totalFrames; ++i) {
        double t = static_cast<double>(i) / kSampleRate;
        double phase = kTwoPi * f0 * (std::exp(k * t) - 1.0) / k;
        float s = static_cast<float>(0.8 * std::sin(phase));
        stereo[i * 2] = s;
        stereo[i * 2 + 1] = s;
    }
    ring->write(stereo.data(), totalFrames, 2);

    AnalysisConfig cfg{};
    Analyzer gpu = gpu_analyzer_create(cfg, kSampleRate);
    constexpr int kHops = 16;
    std::vector<float> cols(static_cast<size_t>(kHops * cfg.numBands));
    std::vector<float> bands(static_cast<size_t>(cfg.numBands));
    float feat[8]{};

    std::vector<double> xs, ys;
    int idx = 0;
    for (uint64_t end = cfg.fftSize; end <= static_cast<uint64_t>(totalFrames);
         end += static_cast<uint64_t>(cfg.hop * kHops)) {
        FrameInput fi{end, kHops};
        AnalysisTargets out{cols.data(), bands.data(), feat};
        gpu.run(gpu.self, *ring, fi, out);

        int peakBand = 0;
        float peakVal = -1.0f;
        for (int b = 0; b < cfg.numBands; ++b) {
            if (bands[b] > peakVal) {
                peakVal = bands[b];
                peakBand = b;
            }
        }
        // Skip edge transients and the sub-resolution region (< ~250 Hz) where a
        // single 2048-pt FFT at 48 kHz forces 1-bin-wide linear spacing (band ~10+).
        if (idx >= 2 && peakVal > 0.6f && peakBand >= 12) {
            xs.push_back(static_cast<double>(idx));
            ys.push_back(static_cast<double>(peakBand));
        }
        ++idx;
    }
    gpu.destroy(gpu.self);

    REQUIRE(xs.size() >= 20);
    // Compute Pearson correlation r^2 (straight diagonal => r^2 close to 1.0)
    double meanX = 0.0, meanY = 0.0;
    for (size_t i = 0; i < xs.size(); ++i) {
        meanX += xs[i];
        meanY += ys[i];
    }
    meanX /= static_cast<double>(xs.size());
    meanY /= static_cast<double>(ys.size());
    double num = 0.0, denX = 0.0, denY = 0.0;
    for (size_t i = 0; i < xs.size(); ++i) {
        double dx = xs[i] - meanX;
        double dy = ys[i] - meanY;
        num += dx * dy;
        denX += dx * dx;
        denY += dy * dy;
    }
    double r2 = (num * num) / (denX * denY);
    std::printf("  M10 sweep linearity: r^2 = %.5f (peak band %.0f -> %.0f)\n",
                r2, ys.front(), ys.back());
    CHECK(r2 > 0.98);
    CHECK(ys.back() > ys.front() + 50.0);
}

TEST_CASE("M11 120 BPM click track over 60 s triggers exactly 120 onset pulses") {
    constexpr int kSeconds = 60;
    constexpr int kClicksPerSec = 2;              // 120 BPM
    constexpr int kFramesPerClick = kSampleRate / kClicksPerSec;
    constexpr int kExpectedClicks = kSeconds * kClicksPerSec;  // 120

    auto ring = std::make_unique<AudioRing>();
    ring->sampleRate = kSampleRate;

    AnalysisConfig cfg{};
    Analyzer gpu = gpu_analyzer_create(cfg, kSampleRate);
    constexpr int kHops = 5;   // ~150 Hz frame rate at 48 kHz / hop 64 (~6.67 ms/frame)
    constexpr int kStepFrames = kHops * 64;

    std::vector<float> chunk(static_cast<size_t>(kStepFrames) * 2);
    std::vector<float> cols(static_cast<size_t>(kHops * cfg.numBands));
    std::vector<float> bands(static_cast<size_t>(cfg.numBands));
    float feat[8]{};

    int pulseCount = 0;
    bool armed = true;
    constexpr float kOnsetHigh = 0.55f;
    constexpr float kOnsetLow = 0.25f;

    uint64_t totalWritten = 0;
    const uint64_t targetFrames = static_cast<uint64_t>(kSeconds) * static_cast<uint64_t>(kSampleRate);
    while (totalWritten < targetFrames) {
        for (int i = 0; i < kStepFrames; ++i) {
            uint64_t absIdx = totalWritten + static_cast<uint64_t>(i);
            // Offset clicks by half a beat so click #0 lands after the initial 2048-sample fill.
            uint64_t posInBeat = (absIdx + static_cast<uint64_t>(kFramesPerClick / 2)) %
                                 static_cast<uint64_t>(kFramesPerClick);
            float s = 0.0f;
            if (posInBeat < 240) {  // crisp 5 ms broadband click
                double t = static_cast<double>(posInBeat) / kSampleRate;
                double env = std::exp(-t * 400.0);
                s = static_cast<float>(0.9 * env *
                    (std::sin(kTwoPi * 120.0 * t) + std::sin(kTwoPi * 1800.0 * t) +
                     std::sin(kTwoPi * 4800.0 * t)) / 3.0);
            }
            chunk[i * 2] = s;
            chunk[i * 2 + 1] = s;
        }
        ring->write(chunk.data(), kStepFrames, 2);
        totalWritten += static_cast<uint64_t>(kStepFrames);

        if (totalWritten < static_cast<uint64_t>(cfg.fftSize)) continue;

        FrameInput fi{totalWritten, kHops};
        AnalysisTargets out{cols.data(), bands.data(), feat};
        gpu.run(gpu.self, *ring, fi, out);

        // Schmitt-trigger hysteresis (prevents chatter/double triggers on one click).
        float onset = feat[6];
        if (armed && onset >= kOnsetHigh) {
            ++pulseCount;
            armed = false;
        } else if (!armed && onset <= kOnsetLow) {
            armed = true;
        }
    }

    gpu.destroy(gpu.self);
    std::printf("  M11 120 BPM click track: detected %d pulses (expected %d)\n",
                pulseCount, kExpectedClicks);
    CHECK(pulseCount == kExpectedClicks);
}
