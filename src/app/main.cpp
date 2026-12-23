#include "analysis/analyzer.h"
#include "audio/audio_ring.h"
#include "audio/capture.h"
#include "render/gl_context.h"
#include "render/scene.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

int main(int argc, char** argv) {
    bool useMic = false;
    bool vsync = true;
    bool allowNonNvidia = false;
    int maxFrames = 0;   // 0 = run until window closed

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mic") == 0) {
            useMic = true;
        } else if (std::strcmp(argv[i], "--no-vsync") == 0) {
            vsync = false;
        } else if (std::strcmp(argv[i], "--allow-non-nvidia") == 0) {
            allowNonNvidia = true;
        } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            maxFrames = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr,
                         "Usage: %s [--mic] [--no-vsync] [--allow-non-nvidia] [--frames N]\n",
                         argv[0]);
            return 1;
        }
    }

    GlContext gl{};
    if (!gl_context_init(gl, 1280, 720, "GPU Music Visualizer (M7 CPU path)", vsync, allowNonNvidia)) {
        return 1;
    }

    auto ring = std::make_unique<AudioRing>();
    AudioCapture cap{};
    if (!audio_capture_init(cap, *ring, useMic)) {
        gl_context_shutdown(gl);
        return 1;
    }
    std::printf("Audio: %s (%d Hz, %d ch)\n", cap.deviceName, cap.sampleRate, cap.nativeChannels);

    AnalysisConfig cfg{};
    Analyzer analyzer = cpu_analyzer_create(cfg, cap.sampleRate);

    // Preallocated host output buffers (no allocation per frame).
    std::vector<float> columns(static_cast<size_t>(cfg.maxHops * cfg.numBands), 0.0f);
    std::vector<float> bands(static_cast<size_t>(cfg.numBands), 0.0f);
    std::vector<float> features(8, 0.0f);

    GLuint bandsBuf = 0;
    glCreateBuffers(1, &bandsBuf);
    glNamedBufferStorage(bandsBuf, static_cast<GLsizeiptr>(cfg.numBands * sizeof(float)),
                         nullptr, GL_DYNAMIC_STORAGE_BIT);

    GLuint featuresBuf = 0;
    glCreateBuffers(1, &featuresBuf);
    glNamedBufferStorage(featuresBuf, static_cast<GLsizeiptr>(8 * sizeof(float)),
                         nullptr, GL_DYNAMIC_STORAGE_BIT);

    kSceneBars.init();

    if (!audio_capture_start(cap)) {
        kSceneBars.shutdown();
        glDeleteBuffers(1, &bandsBuf);
        glDeleteBuffers(1, &featuresBuf);
        analyzer.destroy(analyzer.self);
        audio_capture_shutdown(cap);
        gl_context_shutdown(gl);
        return 1;
    }

    uint64_t lastEndFrame = 0;
    int frameCount = 0;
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
        AnalysisTargets targets{columns.data(), bands.data(), features.data()};
        analyzer.run(analyzer.self, *ring, fi, targets);

        glNamedBufferSubData(bandsBuf, 0, static_cast<GLsizeiptr>(cfg.numBands * sizeof(float)),
                             bands.data());
        glNamedBufferSubData(featuresBuf, 0, static_cast<GLsizeiptr>(8 * sizeof(float)),
                             features.data());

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
        ++frameCount;
        if (maxFrames > 0 && frameCount >= maxFrames) {
            break;
        }
    }

    audio_capture_stop(cap);
    audio_capture_shutdown(cap);
    kSceneBars.shutdown();
    glDeleteBuffers(1, &bandsBuf);
    glDeleteBuffers(1, &featuresBuf);
    analyzer.destroy(analyzer.self);
    gl_context_shutdown(gl);
    return 0;
}
