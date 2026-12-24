#pragma once

#include <cstdint>
#include <cstdio>

enum Stage {
    ST_CAPTURE = 0,
    ST_FRAME_START,
    ST_UPLOADED,
    ST_GPU_DONE,
    ST_DRAW_SUBMITTED,
    ST_SWAP_RETURNED,
    ST_COUNT
};

struct FrameTrace {
    int64_t  qpc[ST_COUNT]{};
    uint64_t endFrame = 0;
    int      hops = 0;
};

struct LatencyProbe {
    static constexpr int kHistory = 4096;
    FrameTrace history[kHistory]{};
    int        head = 0;
    int        count = 0;

    void record(const FrameTrace& t);
    void summarize(FILE* out) const;   // per-stage mean / p50 / p99 in ms
};

int64_t latency_qpc_now() noexcept;
double  latency_qpc_freq() noexcept;
