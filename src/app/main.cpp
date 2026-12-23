#include "analysis/analyzer.h"
#include "audio/audio_ring.h"
#include "audio/capture.h"
#include "m0/cuda_check.h"
#include "render/gl_context.h"
#include "render/interop.h"
#include "render/scene.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

enum class RunMode {
    Interop,
    Readback,
    Cpu,
};

int main(int argc, char** argv) {
    bool useMic = false;
    bool vsync = true;
    bool allowNonNvidia = false;
    RunMode mode = RunMode::Interop;
    int maxFrames = 0;   // 0 = run until window closed

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mic") == 0) {
            useMic = true;
        } else if (std::strcmp(argv[i], "--no-vsync") == 0) {
            vsync = false;
        } else if (std::strcmp(argv[i], "--allow-non-nvidia") == 0) {
            allowNonNvidia = true;
        } else if (std::strcmp(argv[i], "--cpu") == 0) {
            mode = RunMode::Cpu;
        } else if (std::strcmp(argv[i], "--readback") == 0) {
            mode = RunMode::Readback;
        } else if (std::strcmp(argv[i], "--interop") == 0) {
            mode = RunMode::Interop;
        } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            maxFrames = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr,
                         "Usage: %s [--interop | --readback | --cpu] [--mic] [--no-vsync] "
                         "[--allow-non-nvidia] [--frames N]\n",
                         argv[0]);
            return 1;
        }
    }

    const char* title = "GPU Music Visualizer (CUDA-GL Interop)";
    const char* modeLabel = "GPU interop (zero readback)";
    if (mode == RunMode::Readback) {
        title = "GPU Music Visualizer (CUDA --readback)";
        modeLabel = "GPU readback (--readback)";
    } else if (mode == RunMode::Cpu) {
        title = "GPU Music Visualizer (CPU)";
        modeLabel = "CPU (--cpu)";
    }

    GlContext gl{};
    if (!gl_context_init(gl, 1280, 720, title, vsync, allowNonNvidia)) {
        return 1;
    }

    auto ring = std::make_unique<AudioRing>();
    AudioCapture cap{};
    if (!audio_capture_init(cap, *ring, useMic)) {
        gl_context_shutdown(gl);
        return 1;
    }
    std::printf("Audio: %s (%d Hz, %d ch)\n", cap.deviceName, cap.sampleRate, cap.nativeChannels);
    std::printf("Analyzer: %s\n", modeLabel);

    AnalysisConfig cfg{};
    Analyzer analyzer = (mode == RunMode::Cpu)
        ? cpu_analyzer_create(cfg, cap.sampleRate)
        : gpu_analyzer_create(cfg, cap.sampleRate);

    // Host staging buffers (only used in --cpu and --readback modes).
    std::vector<float> columns;
    std::vector<float> bands;
    std::vector<float> features;
    GLuint bandsBuf = 0;
    GLuint featuresBuf = 0;

    // Interop buffers (only used in default interop mode: data stays on GPU!).
    InteropBuffer interopCols{};
    InteropBuffer interopBands{};
    InteropBuffer interopFeat{};
    cudaStream_t interopStream = nullptr;

    if (mode == RunMode::Interop) {
        CUDA_CHECK(cudaStreamCreate(&interopStream));
        interopCols = interop_create(static_cast<size_t>(cfg.maxHops * cfg.numBands) * sizeof(float));
        interopBands = interop_create(static_cast<size_t>(cfg.numBands) * sizeof(float));
        interopFeat = interop_create(static_cast<size_t>(8) * sizeof(float));
        bandsBuf = interopBands.glBuffer;
        featuresBuf = interopFeat.glBuffer;
    } else {
        columns.assign(static_cast<size_t>(cfg.maxHops * cfg.numBands), 0.0f);
        bands.assign(static_cast<size_t>(cfg.numBands), 0.0f);
        features.assign(8, 0.0f);

        glCreateBuffers(1, &bandsBuf);
        glNamedBufferStorage(bandsBuf, static_cast<GLsizeiptr>(cfg.numBands * sizeof(float)),
                             nullptr, GL_DYNAMIC_STORAGE_BIT);

        glCreateBuffers(1, &featuresBuf);
        glNamedBufferStorage(featuresBuf, static_cast<GLsizeiptr>(8 * sizeof(float)),
                             nullptr, GL_DYNAMIC_STORAGE_BIT);
    }

    kSceneBars.init();

    if (!audio_capture_start(cap)) {
        kSceneBars.shutdown();
        if (mode == RunMode::Interop) {
            interop_destroy(interopCols);
            interop_destroy(interopBands);
            interop_destroy(interopFeat);
            CUDA_CHECK(cudaStreamDestroy(interopStream));
        } else {
            glDeleteBuffers(1, &bandsBuf);
            glDeleteBuffers(1, &featuresBuf);
        }
        analyzer.destroy(analyzer.self);
        audio_capture_shutdown(cap);
        gl_context_shutdown(gl);
        return 1;
    }

    uint64_t lastEndFrame = 0;
    int frameCount = 0;
    int glErrorCount = 0;
    const auto tStart = std::chrono::steady_clock::now();

    while (!glfwWindowShouldClose(gl.window)) {
        glfwPollEvents();
        glfwGetFramebufferSize(gl.window, &gl.width, &gl.height);
        glViewport(0, 0, gl.width, gl.height);

        // FrameScheduler: determine new hops since last frame, cap at maxHops (never queue!).
        const uint64_t fw = ring->framesWritten.load(std::memory_order_acquire);
        int hops = 1;
        uint64_t endFrame = fw;
        if (fw > lastEndFrame) {
            uint64_t delta = fw - lastEndFrame;
            hops = static_cast<int>(delta / static_cast<uint64_t>(cfg.hop));
            hops = std::clamp(hops, 1, cfg.maxHops);
        }
        lastEndFrame = endFrame;

        FrameInput fi{endFrame, hops};
        if (mode == RunMode::Interop) {
            // Map -> launch CUDA kernels into GL buffers -> unmap -> ONLY THEN draw with OpenGL.
            MappedTargets mapped = interop_map(interopCols, interopBands, interopFeat, interopStream);
            gpu_analyzer_launch_device(analyzer, *ring, fi, mapped.t, interopStream);
            interop_unmap(interopCols, interopBands, interopFeat, interopStream);
        } else {
            AnalysisTargets targets{columns.data(), bands.data(), features.data()};
            analyzer.run(analyzer.self, *ring, fi, targets);
            glNamedBufferSubData(bandsBuf, 0, static_cast<GLsizeiptr>(cfg.numBands * sizeof(float)),
                                 bands.data());
            glNamedBufferSubData(featuresBuf, 0, static_cast<GLsizeiptr>(8 * sizeof(float)),
                                 features.data());
        }

        glClearColor(0.03f, 0.03f, 0.05f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        FrameData fd{};
        fd.bandsBuffer = bandsBuf;
        fd.featuresBuffer = featuresBuf;
        fd.numBands = cfg.numBands;
        fd.width = gl.width;
        fd.height = gl.height;
        fd.timeSec = std::chrono::duration<float>(std::chrono::steady_clock::now() - tStart).count();
        kSceneBars.draw(fd);

        glfwSwapBuffers(gl.window);

        while (glGetError() != GL_NO_ERROR) {
            ++glErrorCount;
        }

        ++frameCount;
        if (maxFrames > 0 && frameCount >= maxFrames) {
            break;
        }
    }

    if (mode != RunMode::Cpu) {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }
    std::printf("Frames rendered: %d, GL errors: %d\n", frameCount, glErrorCount);

    audio_capture_stop(cap);
    audio_capture_shutdown(cap);
    kSceneBars.shutdown();
    if (mode == RunMode::Interop) {
        interop_destroy(interopCols);
        interop_destroy(interopBands);
        interop_destroy(interopFeat);
        CUDA_CHECK(cudaStreamDestroy(interopStream));
    } else {
        glDeleteBuffers(1, &bandsBuf);
        glDeleteBuffers(1, &featuresBuf);
    }
    analyzer.destroy(analyzer.self);
    gl_context_shutdown(gl);
    return (glErrorCount == 0) ? 0 : 1;
}
