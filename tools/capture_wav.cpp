#include "miniaudio.h"

#include "audio/audio_ring.h"
#include "audio/capture.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

// Captures live system audio (WASAPI loopback) or microphone for N seconds
// and writes the result to a stereo float32 WAV file.
// Handles silence without hanging: when WASAPI loopback delivers no packets,
// elapsed wall-clock time is padded with zeros.
int main(int argc, char** argv) {
    bool useMic = false;
    double seconds = 5.0;
    const char* outPath = "capture_5s.wav";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mic") == 0) {
            useMic = true;
        } else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            seconds = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outPath = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--mic] [--seconds N] [--out path.wav]\n", argv[0]);
            return 1;
        }
    }

    if (seconds <= 0.0) {
        std::fprintf(stderr, "seconds must be positive\n");
        return 1;
    }

    auto ring = std::make_unique<AudioRing>();
    AudioCapture cap{};
    if (!audio_capture_init(cap, *ring, useMic)) {
        return 1;
    }

    std::printf("Mode: %s\n", useMic ? "microphone" : "WASAPI loopback");
    std::printf("Device: %s\n", cap.deviceName);
    std::printf("Native format: %d Hz, %d ch\n", cap.sampleRate, cap.nativeChannels);

    ma_encoder_config encCfg = ma_encoder_config_init(
        ma_encoding_format_wav, ma_format_f32, 2, static_cast<ma_uint32>(cap.sampleRate));
    ma_encoder encoder{};
    ma_result res = ma_encoder_init_file(outPath, &encCfg, &encoder);
    if (res != MA_SUCCESS) {
        std::fprintf(stderr, "Failed to open %s for writing: %s\n",
                     outPath, ma_result_description(res));
        audio_capture_shutdown(cap);
        return 1;
    }

    if (!audio_capture_start(cap)) {
        ma_encoder_uninit(&encoder);
        audio_capture_shutdown(cap);
        return 1;
    }

    std::printf("Recording %.1f s to %s ...\n", seconds, outPath);

    const uint64_t targetFrames = static_cast<uint64_t>(seconds * cap.sampleRate);
    uint64_t readCursor = 0;
    uint64_t capturedFrames = 0;
    uint64_t silenceFrames = 0;
    uint64_t writtenFrames = 0;

    std::vector<float> tmpL(4096), tmpR(4096), interleaved(4096 * 2);
    const auto startTime = std::chrono::steady_clock::now();

    while (writtenFrames < targetFrames) {
        const uint64_t fw = ring->framesWritten.load(std::memory_order_acquire);

        // If the writer somehow lapped our cursor, jump forward to avoid reading invalid data.
        if (fw > readCursor && (fw - readCursor) > AudioRing::kCapacity) {
            readCursor = fw - AudioRing::kCapacity / 2;
        }

        if (fw > readCursor) {
            uint64_t avail = fw - readCursor;
            while (avail > 0 && writtenFrames < targetFrames) {
                uint64_t chunk = (avail < 4096) ? avail : 4096;
                if (writtenFrames + chunk > targetFrames) {
                    chunk = targetFrames - writtenFrames;
                }
                const uint64_t endFrame = readCursor + chunk;
                if (ring->readSpan(0, endFrame, static_cast<int>(chunk), tmpL.data()) &&
                    ring->readSpan(1, endFrame, static_cast<int>(chunk), tmpR.data())) {
                    for (uint64_t i = 0; i < chunk; ++i) {
                        interleaved[i * 2] = tmpL[i];
                        interleaved[i * 2 + 1] = tmpR[i];
                    }
                    ma_uint64 framesOut = 0;
                    ma_encoder_write_pcm_frames(&encoder, interleaved.data(), chunk, &framesOut);
                    readCursor += chunk;
                    capturedFrames += chunk;
                    writtenFrames += chunk;
                    avail -= chunk;
                } else {
                    // Writer lapped mid-copy; drop ahead to newest data next iteration.
                    readCursor = ring->framesWritten.load(std::memory_order_acquire);
                    break;
                }
            }
        } else {
            // No packets arrived yet (normal during WASAPI loopback silence!).
            // Advance using wall-clock time and pad with zeros so we never hang.
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
            const uint64_t expectedFrames = static_cast<uint64_t>(elapsed * cap.sampleRate);
            if (expectedFrames > writtenFrames + 2400) {
                uint64_t pad = expectedFrames - writtenFrames - 2400;
                if (pad > 4096) pad = 4096;
                if (writtenFrames + pad > targetFrames) {
                    pad = targetFrames - writtenFrames;
                }
                std::memset(interleaved.data(), 0, static_cast<size_t>(pad) * 2 * sizeof(float));
                ma_uint64 framesOut = 0;
                ma_encoder_write_pcm_frames(&encoder, interleaved.data(), pad, &framesOut);
                silenceFrames += pad;
                writtenFrames += pad;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        // Safety exit if wall clock has elapsed past duration + small grace period
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
        if (elapsed >= seconds + 0.5) {
            break;
        }
    }

    // Pad any remaining tail frames to hit exact requested duration
    while (writtenFrames < targetFrames) {
        uint64_t pad = targetFrames - writtenFrames;
        if (pad > 4096) pad = 4096;
        std::memset(interleaved.data(), 0, static_cast<size_t>(pad) * 2 * sizeof(float));
        ma_uint64 framesOut = 0;
        ma_encoder_write_pcm_frames(&encoder, interleaved.data(), pad, &framesOut);
        silenceFrames += pad;
        writtenFrames += pad;
    }

    audio_capture_stop(cap);
    audio_capture_shutdown(cap);
    ma_encoder_uninit(&encoder);

    std::printf("Done: wrote %llu frames (%llu captured, %llu silence-padded) to %s\n",
                static_cast<unsigned long long>(writtenFrames),
                static_cast<unsigned long long>(capturedFrames),
                static_cast<unsigned long long>(silenceFrames),
                outPath);
    return 0;
}
