#include "m0/cuda_check.h"
#include "particles/particle_cpu.h"
#include "particles/particle_params.h"
#include "particles/particle_system.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int kNumBands = 96;

double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size();
    return (m % 2 == 1) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
}

double p99_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(std::floor(0.99 * static_cast<double>(v.size() - 1)));
    return v[idx];
}

void fill_test_bands(std::vector<float>& bands) {
    bands.resize(kNumBands);
    for (int i = 0; i < kNumBands; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(kNumBands - 1);
        bands[static_cast<size_t>(i)] = 0.25f + 0.55f * (0.5f + 0.5f * std::sin(t * 14.0f));
    }
}

void run_one_step_accuracy_check(const ParticleParams& params) {
    constexpr int N = 100000;
    ParticleSoAHost initial = particles_generate_sphere(N, params, 123);
    ParticleSoAHost cpuState = initial;

    std::vector<float> h_bands;
    fill_test_bands(h_bands);
    float h_features[8] = {0.75f, 0.60f, 0.55f, 0.70f, 0.45f, 0.90f, 0.85f, 0.0f};
    constexpr float dt = 1.0f / 60.0f;

    ParticleFrameInput in{};
    in.dt = dt;
    in.time = dt;
    in.bass = h_features[0];
    in.mids = 0.5f * (h_features[1] + h_features[2]);
    in.highs = h_features[3];
    in.rms = h_features[4];
    in.shockRadius[0] = 0.12f;
    in.shockStrength[0] = std::min(1.35f, 0.75f + 0.75f * h_features[0]);
    in.beatBurst = 0.95f;
    in.palettePhase = params.paletteDrift * dt + params.beatPaletteStep;
    in.enableAudio = 1;

    cpu_particles_step(cpuState, params, in, h_bands.data(), kNumBands, nullptr, 0);

    GpuParticleSystem gpu{};
    gpu_particles_create(gpu, initial, params);
    float* d_features = nullptr;
    float* d_bands = nullptr;
    CUDA_CHECK(cudaMalloc(&d_features, 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bands, static_cast<size_t>(kNumBands) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_features, h_features, 8 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bands, h_bands.data(), static_cast<size_t>(kNumBands) * sizeof(float), cudaMemcpyHostToDevice));
    ParticleVertex* d_vbo = nullptr;
    CUDA_CHECK(cudaMalloc(&d_vbo, static_cast<size_t>(N) * sizeof(ParticleVertex)));

    gpu_particles_step(gpu, dt, d_features, d_bands, kNumBands, true, d_vbo, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gx, gy, gz;
    gpu_particles_readback_pos(gpu, gx, gy, gz);

    float maxPosErr = 0.0f;
    int nanCount = 0;
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(gx[i]) || !std::isfinite(gy[i]) || !std::isfinite(gz[i])) {
            ++nanCount;
            continue;
        }
        float dx = gx[i] - cpuState.posX[i];
        float dy = gy[i] - cpuState.posY[i];
        float dz = gz[i] - cpuState.posZ[i];
        float err = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (err > maxPosErr) maxPosErr = err;
    }

    for (int f = 0; f < 600; ++f) {
        gpu_particles_step(gpu, dt, d_features, d_bands, kNumBands, true, d_vbo, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    gpu_particles_readback_pos(gpu, gx, gy, gz);
    int stabilityNaNs = 0;
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(gx[i]) || !std::isfinite(gy[i]) || !std::isfinite(gz[i])) {
            ++stabilityNaNs;
        }
    }

    CUDA_CHECK(cudaFree(d_vbo));
    CUDA_CHECK(cudaFree(d_bands));
    CUDA_CHECK(cudaFree(d_features));
    gpu_particles_destroy(gpu);

    std::printf("Accuracy check (1-step, N=%d): max_pos_err=%.6e  nan_count=%d  600-step_nans=%d\n",
                N, maxPosErr, nanCount, stabilityNaNs);
}

} // namespace

int main(int argc, char** argv) {
    const char* csvPath = "bench_particles.csv";
    int reps = 50;
    int warmup = 5;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            csvPath = argv[++i];
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::max(5, std::atoi(argv[++i]));
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int numThreads = static_cast<int>(std::thread::hardware_concurrency());
    if (numThreads < 1) numThreads = 4;

    std::printf("GPU: %s (sm_%d%d) | CPU threads: %d | reps=%d warmup=%d\n",
                prop.name, prop.major, prop.minor, numThreads, reps, warmup);

    ParticleParams params{};
    run_one_step_accuracy_check(params);

    FILE* csv = std::fopen(csvPath, "w");
    if (!csv) {
        std::perror("fopen csv");
        return 1;
    }
    std::fprintf(csv, "count,impl,threads,reps,median_ms,p99_ms\n");

    const int counts[] = {10000, 100000, 1000000, 4000000};
    std::vector<float> h_bands;
    fill_test_bands(h_bands);
    const float h_features[8] = {0.65f, 0.55f, 0.50f, 0.60f, 0.40f, 0.50f, 0.35f, 0.0f};
    constexpr float dt = 1.0f / 60.0f;

    cudaStream_t stream = nullptr;
    cudaEvent_t evStart = nullptr, evStop = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));

    float* d_features = nullptr;
    float* d_bands = nullptr;
    CUDA_CHECK(cudaMalloc(&d_features, 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bands, static_cast<size_t>(kNumBands) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_features, h_features, 8 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bands, h_bands.data(), static_cast<size_t>(kNumBands) * sizeof(float), cudaMemcpyHostToDevice));

    std::printf("\n%-10s  %-14s  %10s  %10s  %10s\n",
                "Particles", "Impl", "Median ms", "p99 ms", "Speedup");

    for (int n : counts) {
        const int curReps = (n >= 4000000) ? std::min(reps, 15) : reps;
        ParticleSoAHost initial = particles_generate_sphere(n, params, 42);

        ParticleSoAHost cpuState = initial;
        std::vector<ParticleVertex> cpuVbo(static_cast<size_t>(n));
        ParticleFrameInput in{};
        in.dt = dt;
        in.bass = h_features[0];
        in.mids = 0.5f * (h_features[1] + h_features[2]);
        in.highs = h_features[3];
        in.rms = h_features[4];
        in.enableAudio = 1;
        in.shockRadius[0] = 2.2f;
        in.shockStrength[0] = 0.8f;

        for (int w = 0; w < warmup; ++w) {
            cpu_particles_step(cpuState, params, in, h_bands.data(), kNumBands, cpuVbo.data(), numThreads);
        }
        std::vector<double> cpuTimes;
        cpuTimes.reserve(static_cast<size_t>(curReps));
        for (int r = 0; r < curReps; ++r) {
            in.time += dt;
            auto t0 = std::chrono::steady_clock::now();
            cpu_particles_step(cpuState, params, in, h_bands.data(), kNumBands, cpuVbo.data(), numThreads);
            auto t1 = std::chrono::steady_clock::now();
            cpuTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        double cpuMed = median_ms(cpuTimes);
        double cpuP99 = p99_ms(cpuTimes);
        std::fprintf(csv, "%d,cpu_mt,%d,%d,%.6f,%.6f\n", n, numThreads, curReps, cpuMed, cpuP99);

        GpuParticleSystem gpu{};
        gpu_particles_create(gpu, initial, params);
        ParticleVertex* d_vbo = nullptr;
        CUDA_CHECK(cudaMalloc(&d_vbo, static_cast<size_t>(n) * sizeof(ParticleVertex)));

        for (int w = 0; w < warmup; ++w) {
            gpu_particles_step(gpu, dt, d_features, d_bands, kNumBands, true, d_vbo, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<double> gpuTimes;
        gpuTimes.reserve(static_cast<size_t>(curReps));
        for (int r = 0; r < curReps; ++r) {
            CUDA_CHECK(cudaEventRecord(evStart, stream));
            gpu_particles_step(gpu, dt, d_features, d_bands, kNumBands, true, d_vbo, stream);
            CUDA_CHECK(cudaEventRecord(evStop, stream));
            CUDA_CHECK(cudaEventSynchronize(evStop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
            gpuTimes.push_back(static_cast<double>(ms));
        }
        double gpuMed = median_ms(gpuTimes);
        double gpuP99 = p99_ms(gpuTimes);
        std::fprintf(csv, "%d,gpu_cuda,0,%d,%.6f,%.6f\n", n, curReps, gpuMed, gpuP99);

        std::printf("%-10d  cpu_mt (%2dt)    %10.4f  %10.4f  %9s\n",
                    n, numThreads, cpuMed, cpuP99, "-");
        std::printf("%-10d  gpu_cuda        %10.4f  %10.4f  %8.1fx\n",
                    n, gpuMed, gpuP99, cpuMed / std::max(gpuMed, 1e-6));

        CUDA_CHECK(cudaFree(d_vbo));
        gpu_particles_destroy(gpu);
        std::fflush(csv);
    }

    CUDA_CHECK(cudaFree(d_bands));
    CUDA_CHECK(cudaFree(d_features));
    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::fclose(csv);

    std::printf("\nWrote %s\n", csvPath);
    return 0;
}
