#pragma once

#include "audio/audio_ring.h"

struct AudioCaptureState;

struct AudioCapture {
    AudioCaptureState* state = nullptr;
    AudioRing* ring = nullptr;
    int sampleRate = 0;
    int nativeChannels = 0;
    char deviceName[256]{};
    bool isLoopback = true;
};

// Opens the default playback device (WASAPI loopback) or microphone (`useMic = true`)
// at its native sample rate and channel count. Sets `ring.sampleRate` before starting.
bool audio_capture_init(AudioCapture& cap, AudioRing& ring, bool useMic);
bool audio_capture_start(AudioCapture& cap);
void audio_capture_stop(AudioCapture& cap);
void audio_capture_shutdown(AudioCapture& cap);
