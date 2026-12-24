#pragma once

#include <atomic>
#include <cstdint>

struct ClickTestState;

// Built-in click/flash latency test (--latency-test):
// Plays a crisp 2 ms click once per second on the default playback device.
// Main thread flashes the screen white when the live loopback signal detects the click,
// enabling both internal capture-to-swap timing and external 240 fps phone camera measurement.
struct ClickTest {
    ClickTestState* state = nullptr;
    std::atomic<uint64_t> samplePos{0};
    std::atomic<int64_t>  lastClickPlayQpc{0};
    std::atomic<int>      clicksPlayed{0};
    int sampleRate = 48000;
};

bool click_test_start(ClickTest& ct);
void click_test_stop(ClickTest& ct);
