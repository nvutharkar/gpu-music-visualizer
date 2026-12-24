#include "analysis/analyzer.h"
#include "audio/audio_ring.h"
#include "audio/capture.h"
#include "m0/cuda_check.h"
#include "particles/particle_params.h"
#include "particles/particle_system.h"
#include "render/gl_context.h"
#include "render/interop.h"
#include "render/orbit_camera.h"
#include "render/scene.h"
#include "render/scene_particles.h"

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

constexpr int kSpecHistory = 1024;

enum class RunMode {
    Interop,
    Readback,
    Cpu,
};

struct AppState {
    int activeScene = 0;   // 0=Particles, 1=Bars (debug), 2=Spectrogram, 3=Tunnel
    bool bloomEnabled = true;
    bool enableAudioParticles = true;
    const char* modeLabel = "";
    OrbitCamera camera{};
    int particleCount = 1000000;
};

const char* scene_name(int s) {
    switch (s) {
        case 0: return "3D Particles";
        case 1: return "Bars";
        case 2: return "Spectrogram";
        case 3: return "Tunnel";
        default: return "Unknown";
    }
}

void update_window_title(GLFWwindow* win, const AppState& st) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "GPU Music Visualizer — %s (%d pts, bloom:%s) [%s]  1:Particles 2:Bars 3:Spec 4:Tunnel B:Bloom",
                  scene_name(st.activeScene), st.particleCount,
                  st.bloomEnabled ? "ON" : "OFF", st.modeLabel);
    glfwSetWindowTitle(win, buf);
}

void on_key(GLFWwindow* win, int key, int /*scancode*/, int action, int /*mods*/) {
    if (action != GLFW_PRESS) return;
    auto* st = static_cast<AppState*>(glfwGetWindowUserPointer(win));
    if (!st) return;

    if (key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(win, GLFW_TRUE);
    } else if (key == GLFW_KEY_1) {
        st->activeScene = 0;
        update_window_title(win, *st);
    } else if (key == GLFW_KEY_2) {
        st->activeScene = 1;
        update_window_title(win, *st);
    } else if (key == GLFW_KEY_3) {
        st->activeScene = 2;
        update_window_title(win, *st);
    } else if (key == GLFW_KEY_4) {
        st->activeScene = 3;
        update_window_title(win, *st);
    } else if (key == GLFW_KEY_B) {
        st->bloomEnabled = !st->bloomEnabled;
        update_window_title(win, *st);
    }
}

void on_mouse_button(GLFWwindow* win, int button, int action, int /*mods*/) {
    if (button != GLFW_MOUSE_BUTTON_LEFT) return;
    auto* st = static_cast<AppState*>(glfwGetWindowUserPointer(win));
    if (!st) return;
    double x = 0.0, y = 0.0;
    glfwGetCursorPos(win, &x, &y);
    st->camera.on_mouse_button(action == GLFW_PRESS, x, y);
}

void on_cursor_pos(GLFWwindow* win, double x, double y) {
    auto* st = static_cast<AppState*>(glfwGetWindowUserPointer(win));
    if (!st) return;
    st->camera.on_cursor_pos(x, y);
}

void on_scroll(GLFWwindow* win, double /*xOffset*/, double yOffset) {
    auto* st = static_cast<AppState*>(glfwGetWindowUserPointer(win));
    if (!st) return;
    st->camera.on_scroll(yOffset);
}

void upload_spectrogram_ring(GLuint specTex, int numBands, int& head, int hops,
                             GLuint pboOrZero, const float* hostColsOrNull) {
    if (hops <= 0) return;
    if (pboOrZero != 0) glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pboOrZero);

    int first = std::min(hops, kSpecHistory - head);
    const void* src0 = pboOrZero ? reinterpret_cast<const void*>(0)
                                 : static_cast<const void*>(hostColsOrNull);
    glTextureSubImage2D(specTex, 0, 0, head, numBands, first, GL_RED, GL_FLOAT, src0);

    int remain = hops - first;
    if (remain > 0) {
        const size_t byteOffset = static_cast<size_t>(first * numBands) * sizeof(float);
        const void* src1 = pboOrZero ? reinterpret_cast<const void*>(byteOffset)
                                     : static_cast<const void*>(hostColsOrNull + first * numBands);
        glTextureSubImage2D(specTex, 0, 0, 0, numBands, remain, GL_RED, GL_FLOAT, src1);
    }

    if (pboOrZero != 0) glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    head = (head + hops) % kSpecHistory;
}

} // namespace

int main(int argc, char** argv) {
    bool useMic = false;
    bool vsync = true;
    bool allowNonNvidia = false;
    bool bloom = true;
    bool particleAudio = true;
    RunMode mode = RunMode::Interop;
    int maxFrames = 0;
    int initialScene = 0;   // Default: 3D Particles
    int particleCount = 1000000;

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
        } else if (std::strcmp(argv[i], "--no-bloom") == 0) {
            bloom = false;
        } else if (std::strcmp(argv[i], "--no-audio-react") == 0) {
            particleAudio = false;
        } else if (std::strcmp(argv[i], "--particles") == 0 && i + 1 < argc) {
            particleCount = std::clamp(std::atoi(argv[++i]), 1000, 10000000);
        } else if (std::strcmp(argv[i], "--scene") == 0 && i + 1 < argc) {
            initialScene = std::clamp(std::atoi(argv[++i]) - 1, 0, 3);
        } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            maxFrames = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr,
                         "Usage: %s [--particles N] [--scene 1|2|3|4] [--no-bloom] "
                         "[--no-audio-react] [--interop | --readback | --cpu] "
                         "[--mic] [--no-vsync] [--frames N]\n",
                         argv[0]);
            return 1;
        }
    }

    const char* modeLabel = "CUDA-GL Interop";
    if (mode == RunMode::Readback) modeLabel = "CUDA --readback";
    else if (mode == RunMode::Cpu) modeLabel = "CPU";

    GlContext gl{};
    if (!gl_context_init(gl, 1280, 720, "GPU Music Visualizer", vsync, allowNonNvidia)) {
        return 1;
    }

    AppState appState{};
    appState.activeScene = initialScene;
    appState.bloomEnabled = bloom;
    appState.enableAudioParticles = particleAudio;
    appState.modeLabel = modeLabel;
    appState.particleCount = particleCount;

    glfwSetWindowUserPointer(gl.window, &appState);
    glfwSetKeyCallback(gl.window, on_key);
    glfwSetMouseButtonCallback(gl.window, on_mouse_button);
    glfwSetCursorPosCallback(gl.window, on_cursor_pos);
    glfwSetScrollCallback(gl.window, on_scroll);
    update_window_title(gl.window, appState);

    auto ring = std::make_unique<AudioRing>();
    AudioCapture cap{};
    if (!audio_capture_init(cap, *ring, useMic)) {
        gl_context_shutdown(gl);
        return 1;
    }
    std::printf("Audio: %s (%d Hz, %d ch)\n", cap.deviceName, cap.sampleRate, cap.nativeChannels);
    std::printf("Analyzer: %s | Particles: %d | Bloom: %s\n",
                modeLabel, particleCount, bloom ? "ON" : "OFF");
    std::printf("Controls: 1=Particles  2=Bars  3=Spectrogram  4=Tunnel  B=Bloom  Drag=Orbit  Scroll=Zoom  Esc=Quit\n");

    AnalysisConfig cfg{};
    Analyzer analyzer = (mode == RunMode::Cpu)
        ? cpu_analyzer_create(cfg, cap.sampleRate)
        : gpu_analyzer_create(cfg, cap.sampleRate);

    // Transposed R32F ring texture: width = numBands, height = kSpecHistory.
    GLuint specTex = 0;
    glCreateTextures(GL_TEXTURE_2D, 1, &specTex);
    glTextureStorage2D(specTex, 1, GL_R32F, cfg.numBands, kSpecHistory);
    glTextureParameteri(specTex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(specTex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(specTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(specTex, GL_TEXTURE_WRAP_T, GL_REPEAT);
    std::vector<float> zeros(static_cast<size_t>(cfg.numBands * kSpecHistory), 0.0f);
    glTextureSubImage2D(specTex, 0, 0, 0, cfg.numBands, kSpecHistory, GL_RED, GL_FLOAT, zeros.data());
    int specHead = 0;

    // 3D particle system (always CUDA on GPU with direct VBO interop — zero CPU copies).
    ParticleParams pParams{};
    GpuParticleSystem gpuParticles{};
    InteropBuffer particleVbo{};
    cudaStream_t sharedStream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&sharedStream));

    {
        std::printf("Generating %d 3D reactive sphere particles...\n", particleCount);
        ParticleSoAHost initial = particles_generate_sphere(particleCount, pParams, 42);
        gpu_particles_create(gpuParticles, initial, pParams);
        particleVbo = interop_create(static_cast<size_t>(particleCount) * sizeof(ParticleVertex));
    }

    // Host staging buffers (only used in --cpu and --readback modes for audio features).
    std::vector<float> columns, bands, features;
    GLuint bandsBuf = 0, featuresBuf = 0;
    InteropBuffer interopCols{}, interopBands{}, interopFeat{};
    float* d_featuresFallback = nullptr;
    float* d_bandsFallback = nullptr;

    if (mode == RunMode::Interop) {
        interopCols = interop_create(static_cast<size_t>(cfg.maxHops * cfg.numBands) * sizeof(float));
        interopBands = interop_create(static_cast<size_t>(cfg.numBands) * sizeof(float));
        interopFeat = interop_create(8 * sizeof(float));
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
        CUDA_CHECK(cudaMalloc(&d_featuresFallback, 8 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_featuresFallback, 0, 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bandsFallback, static_cast<size_t>(cfg.numBands) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_bandsFallback, 0, static_cast<size_t>(cfg.numBands) * sizeof(float)));
    }

    scene_particles_init();
    kSceneBars.init();
    kSceneSpectrogram.init();
    kSceneTunnel.init();

    if (!audio_capture_start(cap)) {
        scene_particles_shutdown();
        kSceneBars.shutdown();
        kSceneSpectrogram.shutdown();
        kSceneTunnel.shutdown();
        interop_destroy(particleVbo);
        gpu_particles_destroy(gpuParticles);
        glDeleteTextures(1, &specTex);
        if (mode == RunMode::Interop) {
            interop_destroy(interopCols);
            interop_destroy(interopBands);
            interop_destroy(interopFeat);
        } else {
            CUDA_CHECK(cudaFree(d_featuresFallback));
            CUDA_CHECK(cudaFree(d_bandsFallback));
            glDeleteBuffers(1, &bandsBuf);
            glDeleteBuffers(1, &featuresBuf);
        }
        CUDA_CHECK(cudaStreamDestroy(sharedStream));
        analyzer.destroy(analyzer.self);
        audio_capture_shutdown(cap);
        gl_context_shutdown(gl);
        return 1;
    }

    uint64_t lastEndFrame = 0;
    int frameCount = 0;
    int glErrorCount = 0;
    std::vector<double> frameMsSamples;
    if (maxFrames > 0) frameMsSamples.reserve(static_cast<size_t>(maxFrames));

    const auto tStart = std::chrono::steady_clock::now();
    auto tPrev = tStart;

    while (!glfwWindowShouldClose(gl.window)) {
        const auto tNow = std::chrono::steady_clock::now();
        float rawDt = std::chrono::duration<float>(tNow - tPrev).count();
        tPrev = tNow;
        float dt = std::clamp(rawDt, 0.0f, pParams.maxDt);

        glfwPollEvents();
        glfwGetFramebufferSize(gl.window, &gl.width, &gl.height);
        glViewport(0, 0, gl.width, gl.height);

        appState.camera.update(dt);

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
            MappedTargets mapped = interop_map(interopCols, interopBands, interopFeat, sharedStream);
            gpu_analyzer_launch_device(analyzer, *ring, fi, mapped.t, sharedStream);

            // Particle update reads BOTH mapped.t.features AND mapped.t.bands DIRECTLY on the GPU
            // (zero CPU copy) and writes ParticleVertex records straight into the OpenGL VBO.
            auto* d_vbo = static_cast<ParticleVertex*>(interop_map_one(particleVbo, sharedStream));
            gpu_particles_step(gpuParticles, dt, mapped.t.features, mapped.t.bands, cfg.numBands,
                               appState.enableAudioParticles, d_vbo, sharedStream);
            interop_unmap_one(particleVbo, sharedStream);
            interop_unmap(interopCols, interopBands, interopFeat, sharedStream);

            upload_spectrogram_ring(specTex, cfg.numBands, specHead, hops, interopCols.glBuffer, nullptr);
        } else {
            AnalysisTargets targets{columns.data(), bands.data(), features.data()};
            analyzer.run(analyzer.self, *ring, fi, targets);
            glNamedBufferSubData(bandsBuf, 0, static_cast<GLsizeiptr>(cfg.numBands * sizeof(float)),
                                 bands.data());
            glNamedBufferSubData(featuresBuf, 0, static_cast<GLsizeiptr>(8 * sizeof(float)),
                                 features.data());
            upload_spectrogram_ring(specTex, cfg.numBands, specHead, hops, 0, columns.data());

            CUDA_CHECK(cudaMemcpyAsync(d_featuresFallback, features.data(), 8 * sizeof(float),
                                       cudaMemcpyHostToDevice, sharedStream));
            CUDA_CHECK(cudaMemcpyAsync(d_bandsFallback, bands.data(),
                                       static_cast<size_t>(cfg.numBands) * sizeof(float),
                                       cudaMemcpyHostToDevice, sharedStream));
            auto* d_vbo = static_cast<ParticleVertex*>(interop_map_one(particleVbo, sharedStream));
            gpu_particles_step(gpuParticles, dt, d_featuresFallback, d_bandsFallback, cfg.numBands,
                               appState.enableAudioParticles, d_vbo, sharedStream);
            interop_unmap_one(particleVbo, sharedStream);
        }

        if (appState.activeScene == 0) {
            ParticleRenderParams pr{};
            pr.vbo = particleVbo.glBuffer;
            pr.count = particleCount;
            pr.width = gl.width;
            pr.height = gl.height;
            pr.bloomEnabled = appState.bloomEnabled;
            pr.bloomThreshold = pParams.bloomThreshold;
            pr.bloomIntensity = pParams.bloomIntensity;
            float aspect = static_cast<float>(gl.width) / static_cast<float>(std::max(gl.height, 1));
            appState.camera.build_view_proj(aspect, pr.viewProj);
            scene_particles_draw(pr);
        } else {
            glClearColor(0.03f, 0.03f, 0.05f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            FrameData fd{};
            fd.bandsBuffer = bandsBuf;
            fd.featuresBuffer = featuresBuf;
            fd.spectrogramTex = specTex;
            fd.spectrogramHead = specHead;
            fd.numBands = cfg.numBands;
            fd.width = gl.width;
            fd.height = gl.height;
            fd.timeSec = std::chrono::duration<float>(tNow - tStart).count();
            if (appState.activeScene == 1) kSceneBars.draw(fd);
            else if (appState.activeScene == 2) kSceneSpectrogram.draw(fd);
            else kSceneTunnel.draw(fd);
        }

        glfwSwapBuffers(gl.window);
        while (glGetError() != GL_NO_ERROR) {
            ++glErrorCount;
        }

        if (maxFrames > 0 && frameCount >= 20) {
            frameMsSamples.push_back(static_cast<double>(rawDt) * 1000.0);
        }
        ++frameCount;
        if (maxFrames > 0 && frameCount >= maxFrames) {
            break;
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    std::printf("Frames rendered: %d, GL errors: %d\n", frameCount, glErrorCount);
    if (!frameMsSamples.empty()) {
        double sum = 0.0;
        for (double v : frameMsSamples) sum += v;
        double mean = sum / static_cast<double>(frameMsSamples.size());
        std::sort(frameMsSamples.begin(), frameMsSamples.end());
        size_t i99 = static_cast<size_t>(std::floor(0.99 * static_cast<double>(frameMsSamples.size() - 1)));
        double p50 = frameMsSamples[frameMsSamples.size() / 2];
        double p99 = frameMsSamples[i99];
        std::printf("Frame time (excl. first 20): mean=%.3f ms (%.1f FPS)  p50=%.3f ms  p99=%.3f ms\n",
                    mean, 1000.0 / std::max(mean, 1e-6), p50, p99);
    }

    audio_capture_stop(cap);
    audio_capture_shutdown(cap);
    scene_particles_shutdown();
    kSceneBars.shutdown();
    kSceneSpectrogram.shutdown();
    kSceneTunnel.shutdown();
    interop_destroy(particleVbo);
    gpu_particles_destroy(gpuParticles);
    glDeleteTextures(1, &specTex);
    if (mode == RunMode::Interop) {
        interop_destroy(interopCols);
        interop_destroy(interopBands);
        interop_destroy(interopFeat);
    } else {
        CUDA_CHECK(cudaFree(d_featuresFallback));
        CUDA_CHECK(cudaFree(d_bandsFallback));
        glDeleteBuffers(1, &bandsBuf);
        glDeleteBuffers(1, &featuresBuf);
    }
    CUDA_CHECK(cudaStreamDestroy(sharedStream));
    analyzer.destroy(analyzer.self);
    gl_context_shutdown(gl);
    return (glErrorCount == 0) ? 0 : 1;
}
