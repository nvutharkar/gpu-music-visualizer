#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "miniaudio.h"
#include "analysis/analyzer.h"
#include "audio/audio_ring.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr int kSampleRate = 48000;
constexpr int kDurationFrames = 48000;  // 1.0 s per test WAV

std::vector<float> make_log_sweep() {
    std::vector<float> stereo(static_cast<size_t>(kDurationFrames) * 2);
    const double f0 = 20.0;
    const double f1 = 20000.0;
    const double T = static_cast<double>(kDurationFrames) / kSampleRate;
    const double k = std::log(f1 / f0) / T;
    for (int i = 0; i < kDurationFrames; ++i) {
        double t = static_cast<double>(i) / kSampleRate;
        double phase = kTwoPi * f0 * (std::exp(k * t) - 1.0) / k;
        float s = static_cast<float>(0.8 * std::sin(phase));
        stereo[i * 2] = s;
        stereo[i * 2 + 1] = s * 0.9f;
    }
    return stereo;
}

std::vector<float> make_multitone_chord() {
    std::vector<float> stereo(static_cast<size_t>(kDurationFrames) * 2);
    for (int i = 0; i < kDurationFrames; ++i) {
        double t = static_cast<double>(i) / kSampleRate;
        float l = static_cast<float>(0.22 * (std::sin(kTwoPi * 110.0 * t) +
                                             std::sin(kTwoPi * 440.0 * t) +
                                             std::sin(kTwoPi * 1760.0 * t) +
                                             std::sin(kTwoPi * 7040.0 * t)));
        float r = static_cast<float>(0.22 * (std::sin(kTwoPi * 110.0 * t + 0.5) +
                                             std::sin(kTwoPi * 554.37 * t) +
                                             std::sin(kTwoPi * 2217.46 * t) +
                                             std::sin(kTwoPi * 6000.0 * t)));
        stereo[i * 2] = l;
        stereo[i * 2 + 1] = r;
    }
    return stereo;
}

std::vector<float> make_pulsed_transients() {
    std::vector<float> stereo(static_cast<size_t>(kDurationFrames) * 2, 0.0f);
    for (int i = 0; i < kDurationFrames; ++i) {
        int local = i % 12000;  // 4 hits per second
        double t = static_cast<double>(local) / kSampleRate;
        double env = std::exp(-t * 25.0);
        float s = static_cast<float>(env * (0.6 * std::sin(kTwoPi * 80.0 * t) +
                                            0.3 * std::sin(kTwoPi * 3200.0 * t)));
        stereo[i * 2] = s;
        stereo[i * 2 + 1] = s;
    }
    return stereo;
}

bool write_and_reload_wav(const char* path, const std::vector<float>& stereo,
                          std::vector<float>& outStereo) {
    ma_encoder_config cfg = ma_encoder_config_init(ma_encoding_format_wav, ma_format_f32, 2, kSampleRate);
    ma_encoder enc{};
    if (ma_encoder_init_file(path, &cfg, &enc) != MA_SUCCESS) return false;
    ma_uint64 written = 0;
    ma_encoder_write_pcm_frames(&enc, stereo.data(), stereo.size() / 2, &written);
    ma_encoder_uninit(&enc);

    ma_decoder_config dcfg = ma_decoder_config_init(ma_format_f32, 2, kSampleRate);
    ma_decoder dec{};
    if (ma_decoder_init_file(path, &dcfg, &dec) != MA_SUCCESS) return false;
    outStereo.resize(stereo.size());
    ma_uint64 read = 0;
    ma_decoder_read_pcm_frames(&dec, outStereo.data(), stereo.size() / 2, &read);
    ma_decoder_uninit(&dec);
    return (read == stereo.size() / 2);
}

void check_signal_matches(const char* name, const char* wavPath,
                          const std::vector<float>& generated) {
    std::vector<float> loaded;
    REQUIRE(write_and_reload_wav(wavPath, generated, loaded));

    auto ring = std::make_unique<AudioRing>();
    ring->sampleRate = kSampleRate;
    ring->write(loaded.data(), static_cast<int>(loaded.size() / 2), 2);

    AnalysisConfig cfg{};
    Analyzer cpu = cpu_analyzer_create(cfg, kSampleRate);
    Analyzer gpu = gpu_analyzer_create(cfg, kSampleRate);

    constexpr int kHopsPerFrame = 8;
    std::vector<float> cpuCols(static_cast<size_t>(kHopsPerFrame * cfg.numBands));
    std::vector<float> gpuCols(static_cast<size_t>(kHopsPerFrame * cfg.numBands));
    std::vector<float> cpuBands(static_cast<size_t>(cfg.numBands));
    std::vector<float> gpuBands(static_cast<size_t>(cfg.numBands));
    float cpuFeat[8]{}, gpuFeat[8]{};

    float maxColDiff = 0.0f;
    float maxBandDiff = 0.0f;
    float maxFeatDiff = 0.0f;

    for (uint64_t end = static_cast<uint64_t>(cfg.fftSize);
         end <= static_cast<uint64_t>(kDurationFrames);
         end += static_cast<uint64_t>(cfg.hop * kHopsPerFrame)) {
        FrameInput fi{end, kHopsPerFrame};
        AnalysisTargets cOut{cpuCols.data(), cpuBands.data(), cpuFeat};
        AnalysisTargets gOut{gpuCols.data(), gpuBands.data(), gpuFeat};
        cpu.run(cpu.self, *ring, fi, cOut);
        gpu.run(gpu.self, *ring, fi, gOut);

        for (size_t i = 0; i < cpuCols.size(); ++i) {
            float d = std::fabs(cpuCols[i] - gpuCols[i]);
            if (d > maxColDiff) maxColDiff = d;
        }
        for (size_t i = 0; i < cpuBands.size(); ++i) {
            float d = std::fabs(cpuBands[i] - gpuBands[i]);
            if (d > maxBandDiff) maxBandDiff = d;
        }
        for (int i = 0; i < 8; ++i) {
            float d = std::fabs(cpuFeat[i] - gpuFeat[i]);
            if (d > maxFeatDiff) maxFeatDiff = d;
        }
    }

    cpu.destroy(cpu.self);
    gpu.destroy(gpu.self);
    std::remove(wavPath);

    std::printf("  %-18s max_col=%.6f  max_band=%.6f  max_feat=%.6f\n",
                name, maxColDiff, maxBandDiff, maxFeatDiff);

    CAPTURE(name);
    CAPTURE(maxColDiff);
    CAPTURE(maxBandDiff);
    CAPTURE(maxFeatDiff);
    CHECK(maxColDiff < 0.01f);
    CHECK(maxBandDiff < 0.01f);
    CHECK(maxFeatDiff < 0.01f);
}

} // namespace

TEST_CASE("CPU and GPU analyzers match within 0.01 on three test WAVs") {
    check_signal_matches("log_sweep", "m8_sweep.wav", make_log_sweep());
    check_signal_matches("multitone_chord", "m8_chord.wav", make_multitone_chord());
    check_signal_matches("pulsed_transients", "m8_pulses.wav", make_pulsed_transients());
}
