#define MA_IMPLEMENTATION
#include "miniaudio.h"

#include "audio/capture.h"

#include <cstdio>
#include <cstring>

struct AudioCaptureState {
    ma_device device{};
    bool initialized = false;
};

// Real-time audio callback: NO allocation, NO locking, NO file I/O, NO printf.
static void on_audio_data(ma_device* device, void* /*output*/, const void* input,
                          ma_uint32 frameCount) {
    auto* ring = static_cast<AudioRing*>(device->pUserData);
    if (!ring || !input || frameCount == 0) return;

    ring->write(static_cast<const float*>(input),
                static_cast<int>(frameCount),
                static_cast<int>(device->capture.channels));
}

bool audio_capture_init(AudioCapture& cap, AudioRing& ring, bool useMic) {
    cap = AudioCapture{};
    cap.ring = &ring;
    cap.isLoopback = !useMic;

    auto* state = new AudioCaptureState{};

    ma_device_type type = useMic ? ma_device_type_capture : ma_device_type_loopback;
    ma_device_config cfg = ma_device_config_init(type);
    cfg.capture.format = ma_format_f32;
    cfg.capture.channels = 0;   // Use device native channel count
    cfg.sampleRate = 0;         // Use device native sample rate
    cfg.dataCallback = on_audio_data;
    cfg.pUserData = &ring;

    ma_result res = ma_device_init(nullptr, &cfg, &state->device);
    if (res != MA_SUCCESS) {
        std::fprintf(stderr, "miniaudio ma_device_init failed (code %d: %s)\n",
                     static_cast<int>(res), ma_result_description(res));
        delete state;
        return false;
    }

    state->initialized = true;
    cap.state = state;
    cap.sampleRate = static_cast<int>(state->device.sampleRate);
    cap.nativeChannels = static_cast<int>(state->device.capture.channels);
    std::strncpy(cap.deviceName, state->device.capture.name, sizeof(cap.deviceName) - 1);

    // Publish sampleRate once before capture starts.
    ring.sampleRate = cap.sampleRate;
    return true;
}

bool audio_capture_start(AudioCapture& cap) {
    if (!cap.state || !cap.state->initialized) return false;
    ma_result res = ma_device_start(&cap.state->device);
    if (res != MA_SUCCESS) {
        std::fprintf(stderr, "miniaudio ma_device_start failed (code %d: %s)\n",
                     static_cast<int>(res), ma_result_description(res));
        return false;
    }
    return true;
}

void audio_capture_stop(AudioCapture& cap) {
    if (!cap.state || !cap.state->initialized) return;
    ma_device_stop(&cap.state->device);
}

void audio_capture_shutdown(AudioCapture& cap) {
    if (!cap.state) return;
    if (cap.state->initialized) {
        ma_device_uninit(&cap.state->device);
        cap.state->initialized = false;
    }
    delete cap.state;
    cap.state = nullptr;
}
