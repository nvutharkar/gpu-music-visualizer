#include "analysis/analyzer.h"
#include "audio/audio_ring.h"
#include "m0/cuda_check.h"
#include "render/gl_context.h"
#include "render/interop.h"
#include "render/scene.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

struct Stats {
    double meanMs = 0.0;
    double p50Ms = 0.0;
    double p99Ms = 0.0;
};

Stats compute_stats(std::vector<double>& samples) {
    Stats st{};
    if (samples.empty()) return st;
    double sum = 0.0;
    for (double v : samples) sum += v;
    st.meanMs = sum / static_cast<double>(samples.size());
    std::sort(samples.begin(), samples.end());
    st.p50Ms = samples[samples.size() / 2];
    size_t idx99 = static_cast<size_t>(std::floor(0.99 * static_cast<double>(samples.size() - 1)));
    st.p99Ms = samples[idx99];
    return st;
}

void fill_synthetic_ring(AudioRing& ring, int sampleRate) {
    ring.sampleRate = sampleRate;
    constexpr int kFrames = 48000;
    std::vector<float> stereo(static_cast<size_t>(kFrames) * 2);
    for (int i = 0; i < kFrames; ++i) {
        double t = static_cast<double>(i) / sampleRate;
        float s = static_cast<float>(0.35 * std::sin(kTwoPi * 90.0 * t) +
                                     0.25 * std::sin(kTwoPi * 440.0 * t) +
                                     0.20 * std::sin(kTwoPi * 2400.0 * t));
        stereo[i * 2] = s;
        stereo[i * 2 + 1] = s;
    }
    ring.write(stereo.data(), kFrames, 2);
}

void run_case(FILE* csv, GlContext& gl, const AudioRing& ring, const AnalysisConfig& cfg,
              int hops, int warmup, int frames, bool useInterop) {
    Analyzer analyzer = gpu_analyzer_create(cfg, ring.sampleRate);

    std::vector<float> hostCols(static_cast<size_t>(cfg.maxHops * cfg.numBands), 0.0f);
    std::vector<float> hostBands(static_cast<size_t>(cfg.numBands), 0.0f);
    std::vector<float> hostFeat(8, 0.0f);

    GLuint bandsBuf = 0, featBuf = 0;
    InteropBuffer iCols{}, iBands{}, iFeat{};
    cudaStream_t stream = nullptr;

    if (useInterop) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        iCols = interop_create(static_cast<size_t>(cfg.maxHops * cfg.numBands) * sizeof(float));
        iBands = interop_create(static_cast<size_t>(cfg.numBands) * sizeof(float));
        iFeat = interop_create(8 * sizeof(float));
        bandsBuf = iBands.glBuffer;
        featBuf = iFeat.glBuffer;
    } else {
        glCreateBuffers(1, &bandsBuf);
        glNamedBufferStorage(bandsBuf, static_cast<GLsizeiptr>(cfg.numBands * sizeof(float)),
                             nullptr, GL_DYNAMIC_STORAGE_BIT);
        glCreateBuffers(1, &featBuf);
        glNamedBufferStorage(featBuf, static_cast<GLsizeiptr>(8 * sizeof(float)),
                             nullptr, GL_DYNAMIC_STORAGE_BIT);
    }

    auto step_frame = [&](uint64_t endFrame) {
        FrameInput fi{endFrame, hops};
        if (useInterop) {
            MappedTargets mt = interop_map(iCols, iBands, iFeat, stream);
            gpu_analyzer_launch_device(analyzer, ring, fi, mt.t, stream);
            interop_unmap(iCols, iBands, iFeat, stream);
        } else {
            AnalysisTargets out{hostCols.data(), hostBands.data(), hostFeat.data()};
            analyzer.run(analyzer.self, ring, fi, out);
            glNamedBufferSubData(bandsBuf, 0, static_cast<GLsizeiptr>(cfg.numBands * sizeof(float)),
                                 hostBands.data());
            glNamedBufferSubData(featBuf, 0, static_cast<GLsizeiptr>(8 * sizeof(float)),
                                 hostFeat.data());
        }

        glClearColor(0.03f, 0.03f, 0.05f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        FrameData fd{};
        fd.bandsBuffer = bandsBuf;
        fd.featuresBuffer = featBuf;
        fd.numBands = cfg.numBands;
        fd.width = gl.width;
        fd.height = gl.height;
        kSceneBars.draw(fd);
        glFinish();
    };

    // Warm-up (exclude first CUDA/GL setup cost).
    for (int w = 0; w < warmup; ++w) {
        step_frame(48000);
    }

    std::vector<double> times;
    times.reserve(static_cast<size_t>(frames));
    for (int f = 0; f < frames; ++f) {
        auto t0 = std::chrono::steady_clock::now();
        step_frame(48000);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    Stats st = compute_stats(times);
    const char* modeName = useInterop ? "interop" : "readback";
    std::printf("  hops=%2d  %-9s  mean=%.4f ms  p50=%.4f ms  p99=%.4f ms\n",
                hops, modeName, st.meanMs, st.p50Ms, st.p99Ms);
    if (csv) {
        std::fprintf(csv, "%s,%d,%d,%.6f,%.6f,%.6f\n",
                     modeName, hops, frames, st.meanMs, st.p50Ms, st.p99Ms);
    }

    int glErrs = 0;
    while (glGetError() != GL_NO_ERROR) ++glErrs;
    if (glErrs > 0) {
        std::fprintf(stderr, "Warning: %d GL errors in mode=%s hops=%d\n", glErrs, modeName, hops);
    }

    if (useInterop) {
        interop_destroy(iCols);
        interop_destroy(iBands);
        interop_destroy(iFeat);
        CUDA_CHECK(cudaStreamDestroy(stream));
    } else {
        glDeleteBuffers(1, &bandsBuf);
        glDeleteBuffers(1, &featBuf);
    }
    analyzer.destroy(analyzer.self);
}

} // namespace

int main(int argc, char** argv) {
    int frames = 500;
    int warmup = 30;
    const char* csvPath = "bench_pipeline.csv";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames = std::max(10, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            csvPath = argv[++i];
        }
    }

    GlContext gl{};
    if (!gl_context_init(gl, 1280, 720, "bench_pipeline", /*vsync=*/false, false)) {
        return 1;
    }
    kSceneBars.init();

    auto ring = std::make_unique<AudioRing>();
    fill_synthetic_ring(*ring, 48000);

    FILE* csv = std::fopen(csvPath, "w");
    if (csv) {
        std::fprintf(csv, "mode,hops,frames,mean_ms,p50_ms,p99_ms\n");
    }

    std::printf("Pipeline benchmark (vsync=off, warmup=%d, frames=%d, glFinish per frame):\n",
                warmup, frames);

    AnalysisConfig cfg{};
    const int hopCounts[] = {4, 16, 32};
    for (int hops : hopCounts) {
        run_case(csv, gl, *ring, cfg, hops, warmup, frames, /*useInterop=*/false);
        run_case(csv, gl, *ring, cfg, hops, warmup, frames, /*useInterop=*/true);
    }

    if (csv) {
        std::fclose(csv);
        std::printf("Wrote %s\n", csvPath);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    kSceneBars.shutdown();
    gl_context_shutdown(gl);
    return 0;
}
