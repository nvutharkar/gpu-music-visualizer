#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// Lock-free single-producer, single-consumer audio ring buffer.
// Note: sizeof(AudioRing) is ~2 MB, so allocate it statically or on the heap, not on the stack.
// One writer (capture callback), one reader (render thread). Reader never blocks the writer.
struct AudioRing {
    static constexpr uint32_t kCapacity = 1u << 18;   // frames per channel (~5.4 s at 48 kHz)
    static constexpr uint32_t kMask = kCapacity - 1u;
    static constexpr int      kChannels = 2;

    float                 data[kChannels][kCapacity]{};
    std::atomic<uint64_t> framesWritten{0};           // absolute frame counter
    std::atomic<int64_t>  lastWriteQpc{0};            // QPC tick at end of the last write
    int                   sampleRate = 48000;         // set once before capture starts

    static int64_t query_qpc() noexcept {
#ifdef _WIN32
        LARGE_INTEGER li{};
        QueryPerformanceCounter(&li);
        return li.QuadPart;
#else
        return 0;
#endif
    }

    // Capture thread. De-interleaves into data[], then publishes framesWritten (release).
    // Never allocates, never locks, never performs I/O.
    void write(const float* interleaved, int frames, int srcChannels) noexcept {
        if (!interleaved || frames <= 0 || srcChannels <= 0) return;

        uint64_t pos = framesWritten.load(std::memory_order_relaxed);

        // If a single callback somehow exceeds kCapacity, only copy the newest kCapacity frames
        // while still advancing the absolute frame counter by the full frame count.
        int startOffset = 0;
        int toCopy = frames;
        if (frames > static_cast<int>(kCapacity)) {
            startOffset = frames - static_cast<int>(kCapacity);
            toCopy = static_cast<int>(kCapacity);
        }

        const uint64_t writeStart = pos + static_cast<uint64_t>(startOffset);
        const float* src = interleaved + static_cast<size_t>(startOffset) * srcChannels;

        for (int i = 0; i < toCopy; ++i) {
            uint32_t idx = static_cast<uint32_t>((writeStart + static_cast<uint64_t>(i)) & kMask);
            float l = src[static_cast<size_t>(i) * srcChannels];
            float r = (srcChannels >= 2) ? src[static_cast<size_t>(i) * srcChannels + 1] : l;
            data[0][idx] = l;
            data[1][idx] = r;
        }

        lastWriteQpc.store(query_qpc(), std::memory_order_relaxed);
        framesWritten.store(pos + static_cast<uint64_t>(frames), std::memory_order_release);
    }

    // Render thread. Copies `count` frames of channel `ch` ending at absolute frame `endFrame`.
    // Returns false if that span has already been overwritten or is not yet written.
    bool readSpan(int ch, uint64_t endFrame, int count, float* dst) const noexcept {
        if (!dst || ch < 0 || ch >= kChannels || count <= 0 ||
            count > static_cast<int>(kCapacity)) {
            return false;
        }
        if (endFrame < static_cast<uint64_t>(count)) {
            return false;
        }

        const uint64_t startFrame = endFrame - static_cast<uint64_t>(count);

        // 1. Check that the span exists and has not already been overwritten.
        const uint64_t w1 = framesWritten.load(std::memory_order_acquire);
        if (endFrame > w1 || (w1 - startFrame) > kCapacity) {
            return false;
        }

        // 2. Optimistically copy samples (1 or 2 contiguous chunks across wrap boundary).
        const uint32_t startIdx = static_cast<uint32_t>(startFrame & kMask);
        const uint32_t firstPart = kCapacity - startIdx;
        if (static_cast<uint32_t>(count) <= firstPart) {
            std::memcpy(dst, &data[ch][startIdx], static_cast<size_t>(count) * sizeof(float));
        } else {
            const uint32_t secondPart = static_cast<uint32_t>(count) - firstPart;
            std::memcpy(dst, &data[ch][startIdx], firstPart * sizeof(float));
            std::memcpy(dst + firstPart, &data[ch][0], secondPart * sizeof(float));
        }

        // 3. Validate that the writer did not lap `startFrame` during the copy.
        // The acquire fence prevents reordering the data[] reads past the w2 load.
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t w2 = framesWritten.load(std::memory_order_relaxed);
        if ((w2 - startFrame) > kCapacity) {
            return false;
        }

        return true;
    }
};
