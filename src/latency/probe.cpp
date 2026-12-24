#include "latency/probe.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cmath>
#include <vector>

int64_t latency_qpc_now() noexcept {
#ifdef _WIN32
    LARGE_INTEGER li{};
    QueryPerformanceCounter(&li);
    return li.QuadPart;
#else
    return 0;
#endif
}

double latency_qpc_freq() noexcept {
#ifdef _WIN32
    static double freq = []() {
        LARGE_INTEGER li{};
        QueryPerformanceFrequency(&li);
        return static_cast<double>(li.QuadPart);
    }();
    return freq;
#else
    return 1.0;
#endif
}

void LatencyProbe::record(const FrameTrace& t) {
    history[head] = t;
    head = (head + 1) % kHistory;
    if (count < kHistory) ++count;
}

namespace {

void print_stat_row(FILE* out, const char* label, std::vector<double>& ms) {
    if (ms.empty()) {
        std::fprintf(out, "  %-28s  (no valid samples)\n", label);
        return;
    }
    double sum = 0.0;
    for (double v : ms) sum += v;
    const double mean = sum / static_cast<double>(ms.size());
    std::sort(ms.begin(), ms.end());
    const double p50 = ms[ms.size() / 2];
    const size_t i99 = static_cast<size_t>(std::floor(0.99 * static_cast<double>(ms.size() - 1)));
    const double p99 = ms[i99];
    std::fprintf(out, "  %-28s  mean=%7.3f ms  p50=%7.3f ms  p99=%7.3f ms  (n=%zu)\n",
                 label, mean, p50, p99, ms.size());
}

} // namespace

void LatencyProbe::summarize(FILE* out) const {
    if (count == 0) {
        std::fprintf(out, "Latency trace: no frames recorded.\n");
        return;
    }

    const double qpcToMs = 1000.0 / latency_qpc_freq();

    std::vector<double> capToStart;
    std::vector<double> startToUpload;
    std::vector<double> uploadToGpu;
    std::vector<double> gpuToDraw;
    std::vector<double> drawToSwap;
    std::vector<double> startToSwap;
    std::vector<double> capToSwap;

    capToStart.reserve(static_cast<size_t>(count));
    startToUpload.reserve(static_cast<size_t>(count));
    uploadToGpu.reserve(static_cast<size_t>(count));
    gpuToDraw.reserve(static_cast<size_t>(count));
    drawToSwap.reserve(static_cast<size_t>(count));
    startToSwap.reserve(static_cast<size_t>(count));
    capToSwap.reserve(static_cast<size_t>(count));

    for (int i = 0; i < count; ++i) {
        const FrameTrace& t = history[i];
        auto dtMs = [&](Stage a, Stage b) {
            return static_cast<double>(t.qpc[b] - t.qpc[a]) * qpcToMs;
        };

        // Capture timestamp is only meaningful when audio packets are actively arriving
        // (during silence, WASAPI sends no packets so lastWriteQpc stops advancing).
        if (t.qpc[ST_CAPTURE] > 0) {
            double c2s = dtMs(ST_CAPTURE, ST_FRAME_START);
            double c2w = dtMs(ST_CAPTURE, ST_SWAP_RETURNED);
            if (c2s >= 0.0 && c2s < 500.0) capToStart.push_back(c2s);
            if (c2w >= 0.0 && c2w < 500.0) capToSwap.push_back(c2w);
        }

        if (t.qpc[ST_FRAME_START] > 0 && t.qpc[ST_UPLOADED] >= t.qpc[ST_FRAME_START]) {
            startToUpload.push_back(dtMs(ST_FRAME_START, ST_UPLOADED));
        }
        if (t.qpc[ST_UPLOADED] > 0 && t.qpc[ST_GPU_DONE] >= t.qpc[ST_UPLOADED]) {
            uploadToGpu.push_back(dtMs(ST_UPLOADED, ST_GPU_DONE));
        }
        if (t.qpc[ST_GPU_DONE] > 0 && t.qpc[ST_DRAW_SUBMITTED] >= t.qpc[ST_GPU_DONE]) {
            gpuToDraw.push_back(dtMs(ST_GPU_DONE, ST_DRAW_SUBMITTED));
        }
        if (t.qpc[ST_DRAW_SUBMITTED] > 0 && t.qpc[ST_SWAP_RETURNED] >= t.qpc[ST_DRAW_SUBMITTED]) {
            drawToSwap.push_back(dtMs(ST_DRAW_SUBMITTED, ST_SWAP_RETURNED));
        }
        if (t.qpc[ST_FRAME_START] > 0 && t.qpc[ST_SWAP_RETURNED] >= t.qpc[ST_FRAME_START]) {
            startToSwap.push_back(dtMs(ST_FRAME_START, ST_SWAP_RETURNED));
        }
    }

    std::fprintf(out, "\nLatency breakdown (--trace, %d frames, ms):\n", count);
    print_stat_row(out, "capture -> frame_start", capToStart);
    print_stat_row(out, "frame_start -> scheduled", startToUpload);
    print_stat_row(out, "scheduled -> gpu_done", uploadToGpu);
    print_stat_row(out, "gpu_done -> draw_submitted", gpuToDraw);
    print_stat_row(out, "draw_submitted -> swap_done", drawToSwap);
    print_stat_row(out, "TOTAL frame_start -> swap", startToSwap);
    print_stat_row(out, "TOTAL capture -> swap", capToSwap);
}
