#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "audio/audio_ring.h"

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

TEST_CASE("AudioRing basic stereo write and readSpan") {
    auto ring = std::make_unique<AudioRing>();

    // Interleaved stereo: L = i, R = -i
    constexpr int frames = 128;
    std::vector<float> interleaved(frames * 2);
    for (int i = 0; i < frames; ++i) {
        interleaved[i * 2] = static_cast<float>(i);
        interleaved[i * 2 + 1] = -static_cast<float>(i);
    }

    ring->write(interleaved.data(), frames, 2);
    CHECK(ring->framesWritten.load() == frames);

    std::vector<float> outL(64), outR(64);
    REQUIRE(ring->readSpan(0, 100, 64, outL.data()));
    REQUIRE(ring->readSpan(1, 100, 64, outR.data()));

    for (int i = 0; i < 64; ++i) {
        float expected = static_cast<float>(36 + i);
        CHECK(outL[i] == expected);
        CHECK(outR[i] == -expected);
    }
}

TEST_CASE("AudioRing mono input duplicates to both channels") {
    auto ring = std::make_unique<AudioRing>();
    float mono[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    ring->write(mono, 4, 1);

    float l[4]{}, r[4]{};
    REQUIRE(ring->readSpan(0, 4, 4, l));
    REQUIRE(ring->readSpan(1, 4, 4, r));
    for (int i = 0; i < 4; ++i) {
        CHECK(l[i] == mono[i]);
        CHECK(r[i] == mono[i]);
    }
}

TEST_CASE("AudioRing rejects invalid, unwritten, and overwritten spans") {
    auto ring = std::make_unique<AudioRing>();
    std::vector<float> buf(512, 0.0f);

    // Nothing written yet
    CHECK_FALSE(ring->readSpan(0, 16, 16, buf.data()));
    CHECK_FALSE(ring->readSpan(0, 4, 8, buf.data()));   // endFrame < count
    CHECK_FALSE(ring->readSpan(2, 16, 4, buf.data()));  // invalid channel
    CHECK_FALSE(ring->readSpan(0, 16, 0, buf.data()));  // count == 0

    // Write past capacity so early frames are overwritten
    const uint32_t total = AudioRing::kCapacity + 1024;
    std::vector<float> chunk(512 * 2, 1.0f);
    for (uint32_t written = 0; written < total; written += 512) {
        ring->write(chunk.data(), 512, 2);
    }

    // Frame 0..512 is long overwritten
    CHECK_FALSE(ring->readSpan(0, 512, 512, buf.data()));
    // Requesting beyond framesWritten fails
    CHECK_FALSE(ring->readSpan(0, ring->framesWritten.load() + 1, 16, buf.data()));
    // Recent span succeeds
    CHECK(ring->readSpan(0, ring->framesWritten.load(), 16, buf.data()));
}

TEST_CASE("AudioRing wrap-around boundary read is exact") {
    auto ring = std::make_unique<AudioRing>();
    constexpr int chunkFrames = 1024;
    std::vector<float> chunk(chunkFrames * 2);

    uint64_t total = 0;
    const uint64_t target = static_cast<uint64_t>(AudioRing::kCapacity) + 256;
    while (total < target) {
        for (int i = 0; i < chunkFrames; ++i) {
            float v = static_cast<float>(total + static_cast<uint64_t>(i));
            chunk[i * 2] = v;
            chunk[i * 2 + 1] = -v;
        }
        ring->write(chunk.data(), chunkFrames, 2);
        total += chunkFrames;
    }

    // Read 512 frames straddling the exact kCapacity wrap boundary
    const uint64_t endFrame = static_cast<uint64_t>(AudioRing::kCapacity) + 256;
    std::vector<float> outL(512), outR(512);
    REQUIRE(ring->readSpan(0, endFrame, 512, outL.data()));
    REQUIRE(ring->readSpan(1, endFrame, 512, outR.data()));

    for (int i = 0; i < 512; ++i) {
        float expected = static_cast<float>(endFrame - 512 + static_cast<uint64_t>(i));
        CHECK(outL[i] == expected);
        CHECK(outR[i] == -expected);
    }
}

TEST_CASE("AudioRing two-thread stress test detects no torn reads") {
    auto ring = std::make_unique<AudioRing>();
    std::atomic<bool> done{false};
    std::atomic<int> validReads{0};
    std::atomic<int> corruptReads{0};

    constexpr int kChunk = 256;
    constexpr int kTotalChunks = 4000;  // 1,024,000 frames (~4x ring capacity)

    std::thread writer([&]() {
        std::vector<float> buf(kChunk * 2);
        uint64_t seq = 0;
        for (int c = 0; c < kTotalChunks; ++c) {
            for (int i = 0; i < kChunk; ++i) {
                // Keep values well inside exact float32 integer range
                float v = static_cast<float>((seq + static_cast<uint64_t>(i)) & 0xFFFFFu);
                buf[i * 2] = v;
                buf[i * 2 + 1] = v + 1.0f;
            }
            ring->write(buf.data(), kChunk, 2);
            seq += kChunk;
        }
        done.store(true, std::memory_order_release);
    });

    std::thread reader([&]() {
        constexpr int kReadLen = 2048;
        std::vector<float> outL(kReadLen);
        while (!done.load(std::memory_order_acquire)) {
            uint64_t endFrame = ring->framesWritten.load(std::memory_order_acquire);
            if (endFrame < kReadLen) continue;
            if (ring->readSpan(0, endFrame, kReadLen, outL.data())) {
                uint64_t startSeq = endFrame - kReadLen;
                bool ok = true;
                for (int i = 0; i < kReadLen; ++i) {
                    float expected = static_cast<float>((startSeq + static_cast<uint64_t>(i)) & 0xFFFFFu);
                    if (outL[i] != expected) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    validReads.fetch_add(1, std::memory_order_relaxed);
                } else {
                    corruptReads.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    });

    writer.join();
    reader.join();

    CHECK(corruptReads.load() == 0);
    CHECK(validReads.load() > 0);
}
