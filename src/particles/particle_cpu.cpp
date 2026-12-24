#include "particles/particle_cpu.h"

#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

void cpu_particles_step(ParticleSoAHost& state, const ParticleParams& params,
                        const ParticleFrameInput& in,
                        const float* bands, int numBands,
                        ParticleVertex* outVbo, int numThreads) {
    const int n = state.count;
    if (n <= 0) return;

    if (numThreads <= 0) {
        numThreads = static_cast<int>(std::thread::hardware_concurrency());
        if (numThreads < 1) numThreads = 4;
    }
    numThreads = std::min(numThreads, n);

    ParticleFrameInput clamped = in;
    if (clamped.dt < 0.0f) clamped.dt = 0.0f;
    if (clamped.dt > params.maxDt) clamped.dt = params.maxDt;

    auto worker = [&](int begin, int end) {
        for (int i = begin; i < end; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const float hx = state.homeX[idx];
            const float hy = state.homeY[idx];
            const float hz = state.homeZ[idx];

            float bandVal = 0.0f;
            if (clamped.enableAudio && bands && numBands > 0) {
                const float hr = std::sqrt(hx * hx + hy * hy + hz * hz + 1e-5f);
                const float lat = std::fabs(hy / hr);
                int bIdx = static_cast<int>(lat * static_cast<float>(numBands - 1));
                if (bIdx < 0) bIdx = 0;
                if (bIdx >= numBands) bIdx = numBands - 1;
                bandVal = bands[bIdx];
            }

            float px = state.posX[idx], py = state.posY[idx], pz = state.posZ[idx];
            float vx = state.velX[idx], vy = state.velY[idx], vz = state.velZ[idx];
            ParticleVertex v{};
            step_one_particle(px, py, pz, vx, vy, vz,
                              hx, hy, hz, state.seed[idx], bandVal,
                              params, clamped, v);

            // Store un-shaken physics position so tremor doesn't accumulate into velocity drift.
            state.posX[idx] = px + vx * clamped.dt;
            state.posY[idx] = py + vy * clamped.dt;
            state.posZ[idx] = pz + vz * clamped.dt;
            state.velX[idx] = vx;
            state.velY[idx] = vy;
            state.velZ[idx] = vz;
            if (outVbo) outVbo[idx] = v;
        }
    };

    if (numThreads == 1 || n < 4096) {
        worker(0, n);
        return;
    }

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(numThreads));
    const int chunk = (n + numThreads - 1) / numThreads;
    for (int t = 0; t < numThreads; ++t) {
        int begin = t * chunk;
        int end = std::min(begin + chunk, n);
        if (begin < end) {
            threads.emplace_back(worker, begin, end);
        }
    }
    for (auto& th : threads) th.join();
}
