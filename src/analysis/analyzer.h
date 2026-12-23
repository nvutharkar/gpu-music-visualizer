#pragma once

#include "analysis/band_map.h"
#include "audio/audio_ring.h"

#include <cstdint>

struct AnalysisConfig {
    int   fftSize    = 2048;
    int   hop        = 64;        // samples between successive spectrogram columns
    int   channels   = 2;
    int   maxHops    = 32;        // per frame; batch = hops * channels
    int   numBands   = 96;        // log-spaced, 30 Hz .. 18 kHz
    float minDb      = -80.0f;
    float maxDb      = 0.0f;
    float attackSec  = 0.005f;    // smoothing time constants in seconds
    float releaseSec = 0.150f;
    float fMin       = 30.0f;
    float fMax       = 18000.0f;
};

struct FrameInput {
    uint64_t endFrame;            // absolute index one past the newest sample used
    int      hops;                // H: number of new columns this frame (1..maxHops)
};

// Output layout (identical for CPU and GPU back ends):
//   columns : hops * numBands floats in [0,1], column-major, mono mix, oldest hop first
//   bands   : numBands floats in [0,1], smoothed state after the newest hop
//   features: 8 floats {bass, lowMid, highMid, treble, rms, flux, onsetPulse, reserved}
struct AnalysisTargets {
    float* columns;
    float* bands;
    float* features;
};

struct Analyzer {
    void* self = nullptr;
    void (*run)(void* self, const AudioRing& ring, const FrameInput& in,
                const AnalysisTargets& out) = nullptr;
    void (*destroy)(void* self) = nullptr;
};

Analyzer cpu_analyzer_create(const AnalysisConfig& cfg, int sampleRate);
Analyzer gpu_analyzer_create(const AnalysisConfig& cfg, int sampleRate);

// Launches GPU analysis directly into device/interop pointers on the caller's stream.
// No host readback and no stream synchronize (used by M9 CUDA-OpenGL interop).
void gpu_analyzer_launch_device(Analyzer& a, const AudioRing& ring, const FrameInput& in,
                                const AnalysisTargets& devOut, void* cudaStreamPtr);
