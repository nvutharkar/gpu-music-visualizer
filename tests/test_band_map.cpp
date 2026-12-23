#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "analysis/analyzer.h"
#include "analysis/band_map.h"
#include "audio/audio_ring.h"

#include <cmath>
#include <memory>
#include <vector>

namespace {
constexpr double kTwoPi = 6.283185307179586476925286766559;
}

TEST_CASE("BandMap edges are strictly increasing and cover [fMin, fMax]") {
    constexpr int fftSize = 2048;
    constexpr int sampleRate = 48000;
    constexpr int numBands = 96;
    constexpr float fMin = 30.0f;
    constexpr float fMax = 18000.0f;

    BandMap map = band_map_create(fftSize, sampleRate, numBands, fMin, fMax);
    REQUIRE(map.numBands == numBands);
    REQUIRE(map.binStart.size() == static_cast<size_t>(numBands + 1));

    CHECK(map.binStart.front() >= 1);
    CHECK(map.binStart.back() <= fftSize / 2);

    for (int b = 0; b < numBands; ++b) {
        CAPTURE(b);
        CHECK(map.binStart[b + 1] > map.binStart[b]);
    }

    // Check coverage of [fMin, fMax] within +/- 1 bin (plus low-freq forced spacing)
    float df = static_cast<float>(sampleRate) / static_cast<float>(fftSize);
    CHECK(map.binStart.front() * df <= fMin + df * 1.5f);
    CHECK(map.binStart.back() * df >= fMax - df * 1.5f);
}

TEST_CASE("CpuAnalyzer lights 1 kHz band and allows adjacent bands only above -40 dB") {
    constexpr int sampleRate = 48000;
    AnalysisConfig cfg{};
    cfg.fftSize = 2048;
    cfg.hop = 64;
    cfg.numBands = 96;
    cfg.minDb = -80.0f;
    cfg.maxDb = 0.0f;
    cfg.fMin = 30.0f;
    cfg.fMax = 18000.0f;

    BandMap map = band_map_create(cfg.fftSize, sampleRate, cfg.numBands, cfg.fMin, cfg.fMax);
    REQUIRE(map.binStart.size() == static_cast<size_t>(cfg.numBands + 1));

    // Feed 0.25 s of full-scale 1 kHz sine into AudioRing so smoothing settles.
    auto ring = std::make_unique<AudioRing>();
    ring->sampleRate = sampleRate;
    constexpr int totalFrames = 12000;
    std::vector<float> stereo(totalFrames * 2);
    for (int i = 0; i < totalFrames; ++i) {
        float s = static_cast<float>(std::sin(kTwoPi * 1000.0 * i / sampleRate));
        stereo[i * 2] = s;
        stereo[i * 2 + 1] = s;
    }
    ring->write(stereo.data(), totalFrames, 2);

    Analyzer a = cpu_analyzer_create(cfg, sampleRate);
    std::vector<float> cols(static_cast<size_t>(cfg.maxHops * cfg.numBands), 0.0f);
    std::vector<float> bands(static_cast<size_t>(cfg.numBands), 0.0f);
    float features[8]{};

    // Run several chunks so the attack smoother settles.
    for (uint64_t end = 2048; end <= totalFrames; end += cfg.hop * 8) {
        FrameInput fi{end, 8};
        AnalysisTargets out{cols.data(), bands.data(), features};
        a.run(a.self, *ring, fi, out);
    }
    a.destroy(a.self);

    // Locate the band containing 1 kHz.
    const int k1k = static_cast<int>(std::lround(1000.0 * cfg.fftSize / sampleRate));
    int band1k = -1;
    for (int b = 0; b < cfg.numBands; ++b) {
        if (k1k >= map.binStart[b] && k1k < map.binStart[b + 1]) {
            band1k = b;
            break;
        }
    }
    REQUIRE(band1k >= 0);

    // -40 dB on [-80, 0] -> [0, 1] scale is 0.5
    const float thresh = (-40.0f - cfg.minDb) / (cfg.maxDb - cfg.minDb);

    CAPTURE(band1k);
    CAPTURE(bands[band1k]);
    CHECK(bands[band1k] > thresh);

    // Per user test change: allow bands immediately adjacent to band1k to light up too.
    for (int b = 0; b < cfg.numBands; ++b) {
        if (b >= band1k - 1 && b <= band1k + 1) continue;
        CAPTURE(b);
        CAPTURE(bands[b]);
        CHECK(bands[b] <= thresh);
    }
}
