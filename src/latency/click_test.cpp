#include "miniaudio.h"
#include "latency/click_test.h"
#include "latency/probe.h"

#include <cmath>
#include <cstdio>

struct ClickTestState {
    ma_device device{};
    bool initialized = false;
};

// Playback callback: lock-free, allocation-free click generator (1 click per second).
static void on_click_output(ma_device* device, void* output, const void* /*input*/,
                            ma_uint32 frameCount) {
    auto* ct = static_cast<ClickTest*>(device->pUserData);
    auto* out = static_cast<float*>(output);
    const ma_uint32 ch = device->playback.channels;
    const uint64_t sr = static_cast<uint64_t>(ct->sampleRate);
    const uint64_t clickLen = sr / 500;  // crisp 2 ms click burst
    uint64_t pos = ct->samplePos.load(std::memory_order_relaxed);
    bool emitted = false;

    for (ma_uint32 i = 0; i < frameCount; ++i) {
        uint64_t phase = pos % sr;
        float s = 0.0f;
        if (phase < clickLen) {
            if (phase == 0) emitted = true;
            double t = static_cast<double>(phase) / static_cast<double>(sr);
            double env = 1.0 - static_cast<double>(phase) / static_cast<double>(clickLen);
            s = static_cast<float>(0.85 * env * std::sin(6.28318530718 * 2500.0 * t));
        }
        for (ma_uint32 c = 0; c < ch; ++c) {
            out[i * ch + c] = s;
        }
        ++pos;
    }

    ct->samplePos.store(pos, std::memory_order_relaxed);
    if (emitted) {
        ct->lastClickPlayQpc.store(latency_qpc_now(), std::memory_order_release);
        ct->clicksPlayed.fetch_add(1, std::memory_order_relaxed);
    }
}

bool click_test_start(ClickTest& ct) {
    auto* st = new ClickTestState{};
    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format = ma_format_f32;
    cfg.playback.channels = 0;   // native channels
    cfg.sampleRate = 0;          // native sample rate
    cfg.dataCallback = on_click_output;
    cfg.pUserData = &ct;

    ma_result res = ma_device_init(nullptr, &cfg, &st->device);
    if (res != MA_SUCCESS) {
        std::fprintf(stderr, "click_test: ma_device_init failed (%s)\n", ma_result_description(res));
        delete st;
        return false;
    }
    ct.sampleRate = static_cast<int>(st->device.sampleRate);
    ct.state = st;
    st->initialized = true;

    res = ma_device_start(&st->device);
    if (res != MA_SUCCESS) {
        std::fprintf(stderr, "click_test: ma_device_start failed (%s)\n", ma_result_description(res));
        click_test_stop(ct);
        return false;
    }
    std::printf("Click/flash latency test active (1 click/s at %d Hz). "
                "Film screen + speaker at 240 fps for sound-to-photon ground truth.\n",
                ct.sampleRate);
    return true;
}

void click_test_stop(ClickTest& ct) {
    if (!ct.state) return;
    if (ct.state->initialized) {
        ma_device_stop(&ct.state->device);
        ma_device_uninit(&ct.state->device);
        ct.state->initialized = false;
    }
    delete ct.state;
    ct.state = nullptr;
}
