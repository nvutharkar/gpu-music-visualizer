#include "fft_cpu/fft_pffft.h"
#include "fft_cpu/fft_scalar.h"
#include "gpufft/gpufft.h"
#include "m0/cuda_check.h"

#include <cufft.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUFFT_CHECK(expr)                                                                      \
    do {                                                                                       \
        cufftResult r__ = (expr);                                                              \
        if (r__ != CUFFT_SUCCESS) {                                                            \
            std::fprintf(stderr, "cuFFT error at %s:%d: %s (code %d)\n", __FILE__, __LINE__,   \
                         #expr, static_cast<int>(r__));                                        \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

namespace {

double median_ms(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    const size_t m = samples.size();
    if (m == 0) return 0.0;
    if (m % 2 == 1) return samples[m / 2];
    return 0.5 * (samples[m / 2 - 1] + samples[m / 2]);
}

void write_row(FILE* csv, const char* impl, const char* mode, int n, int batch, int reps,
               double medTotalMs) {
    double perFftUs = (medTotalMs * 1000.0) / static_cast<double>(batch);
    std::fprintf(csv, "%s,%s,%d,%d,%d,%.6f,%.6f\n",
                 impl, mode, n, batch, reps, medTotalMs, perFftUs);
}

int pick_reps(int n, int batch, int defaultReps) {
    double work = static_cast<double>(n) * static_cast<double>(batch);
    if (work > 16.0 * 1024.0 * 1024.0) return std::min(defaultReps, 10);
    if (work > 4.0 * 1024.0 * 1024.0) return std::min(defaultReps, 20);
    return defaultReps;
}

} // namespace

int main(int argc, char** argv) {
    const char* outPath = "bench_fft.csv";
    int defaultReps = 50;
    int warmup = 5;
    bool quick = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outPath = argv[++i];
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            defaultReps = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
            defaultReps = 10;
            warmup = 2;
        } else {
            std::fprintf(stderr, "Usage: %s [--out path.csv] [--reps N] [--quick]\n", argv[0]);
            return 1;
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int rtVer = 0, drvVer = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&rtVer));
    CUDA_CHECK(cudaDriverGetVersion(&drvVer));

    std::fprintf(stderr, "GPU: %s (sm_%d%d), CUDA runtime %d.%d, driver %d.%d\n",
                 prop.name, prop.major, prop.minor,
                 rtVer / 1000, (rtVer % 100) / 10,
                 drvVer / 1000, (drvVer % 100) / 10);
    std::fprintf(stderr, "Writing CSV to %s (reps=%d, warmup=%d, quick=%s)\n",
                 outPath, defaultReps, warmup, quick ? "yes" : "no");

    FILE* csv = std::fopen(outPath, "w");
    if (!csv) {
        std::perror("fopen csv");
        return 1;
    }
    std::fprintf(csv, "impl,mode,n,batch,reps,median_total_ms,median_per_fft_us\n");

    const std::vector<int> sizes = quick
        ? std::vector<int>{256, 1024, 4096}
        : std::vector<int>{256, 1024, 2048, 4096, 16384, 65536};
    const std::vector<int> batches = quick
        ? std::vector<int>{1, 16, 64, 256}
        : std::vector<int>{1, 4, 16, 64, 256, 1024, 4096};

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t evStart = nullptr, evStop = nullptr;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));

    for (int n : sizes) {
        FftPlanCpu scalarPlan = fft_plan_create(n);
        PffftPlan pffftPlan = pffft_plan_create(n);

        for (int batch : batches) {
            const size_t total = static_cast<size_t>(batch) * static_cast<size_t>(n);
            const size_t bytes = total * sizeof(float2);
            // Cap single buffer at 256 MB so VRAM stays comfortably below 8 GB.
            if (bytes > (256ull << 20)) continue;

            const int reps = pick_reps(n, batch, defaultReps);
            std::vector<double> times;
            times.reserve(static_cast<size_t>(reps));

            // Pinned host buffer for realistic async H2D/D2H transfers.
            float2* h_in = nullptr;
            float2* h_out = nullptr;
            CUDA_CHECK(cudaMallocHost(&h_in, bytes));
            CUDA_CHECK(cudaMallocHost(&h_out, bytes));
            for (size_t i = 0; i < total; ++i) {
                h_in[i] = make_float2(dist(rng), dist(rng));
            }

            // ---- 1. CPU Scalar FFT ----
            // Skip huge scalar runs (> 8M points total) to keep benchmark runtime reasonable.
            if (total <= (8ull << 20) || quick) {
                std::vector<Complex> buf(total);
                for (int w = 0; w < warmup; ++w) {
                    std::memcpy(buf.data(), h_in, bytes);
                    for (int b = 0; b < batch; ++b) {
                        fft_forward(scalarPlan, buf.data() + static_cast<size_t>(b) * n);
                    }
                }
                times.clear();
                for (int r = 0; r < reps; ++r) {
                    std::memcpy(buf.data(), h_in, bytes);
                    auto t0 = std::chrono::steady_clock::now();
                    for (int b = 0; b < batch; ++b) {
                        fft_forward(scalarPlan, buf.data() + static_cast<size_t>(b) * n);
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                write_row(csv, "cpu_scalar", "compute", n, batch, reps, median_ms(times));
            }

            // ---- 2. CPU PFFFT (SIMD baseline) ----
            {
                std::vector<Complex> buf(total);
                for (int w = 0; w < warmup; ++w) {
                    std::memcpy(buf.data(), h_in, bytes);
                    for (int b = 0; b < batch; ++b) {
                        pffft_forward(pffftPlan, buf.data() + static_cast<size_t>(b) * n);
                    }
                }
                times.clear();
                for (int r = 0; r < reps; ++r) {
                    std::memcpy(buf.data(), h_in, bytes);
                    auto t0 = std::chrono::steady_clock::now();
                    for (int b = 0; b < batch; ++b) {
                        pffft_forward(pffftPlan, buf.data() + static_cast<size_t>(b) * n);
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                write_row(csv, "cpu_pffft", "compute", n, batch, reps, median_ms(times));
            }

            // Device buffer shared by GPU stage and cuFFT.
            float2* d_data = nullptr;
            CUDA_CHECK(cudaMalloc(&d_data, bytes));
            CUDA_CHECK(cudaMemcpy(d_data, h_in, bytes, cudaMemcpyHostToDevice));

            // ---- 3. GPUFFT_STAGE (own CUDA FFT) ----
            {
                GpuFftPlan* gpuPlan = gpufft_create(n, batch, GPUFFT_STAGE);

                // Warm-up (excludes context creation and first launch cost)
                for (int w = 0; w < warmup; ++w) {
                    gpufft_forward(gpuPlan, d_data, batch, stream);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));

                // Compute-only (CUDA events on stream)
                times.clear();
                for (int r = 0; r < reps; ++r) {
                    CUDA_CHECK(cudaEventRecord(evStart, stream));
                    gpufft_forward(gpuPlan, d_data, batch, stream);
                    CUDA_CHECK(cudaEventRecord(evStop, stream));
                    CUDA_CHECK(cudaEventSynchronize(evStop));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
                    times.push_back(static_cast<double>(ms));
                }
                write_row(csv, "gpu_stage", "compute", n, batch, reps, median_ms(times));

                // Including H2D + compute + D2H transfers (wall-clock bracketed by sync)
                times.clear();
                for (int r = 0; r < reps; ++r) {
                    auto t0 = std::chrono::steady_clock::now();
                    CUDA_CHECK(cudaMemcpyAsync(d_data, h_in, bytes, cudaMemcpyHostToDevice, stream));
                    gpufft_forward(gpuPlan, d_data, batch, stream);
                    CUDA_CHECK(cudaMemcpyAsync(h_out, d_data, bytes, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    auto t1 = std::chrono::steady_clock::now();
                    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                write_row(csv, "gpu_stage", "with_transfer", n, batch, reps, median_ms(times));

                gpufft_destroy(gpuPlan);
            }

            // ---- 3b. GPUFFT_SHARED (shared-memory CUDA FFT, n <= 4096) ----
            if (n <= 4096) {
                GpuFftPlan* shPlan = gpufft_create(n, batch, GPUFFT_SHARED);

                for (int w = 0; w < warmup; ++w) {
                    gpufft_forward(shPlan, d_data, batch, stream);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));

                times.clear();
                for (int r = 0; r < reps; ++r) {
                    CUDA_CHECK(cudaEventRecord(evStart, stream));
                    gpufft_forward(shPlan, d_data, batch, stream);
                    CUDA_CHECK(cudaEventRecord(evStop, stream));
                    CUDA_CHECK(cudaEventSynchronize(evStop));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
                    times.push_back(static_cast<double>(ms));
                }
                write_row(csv, "gpu_shared", "compute", n, batch, reps, median_ms(times));

                times.clear();
                for (int r = 0; r < reps; ++r) {
                    auto t0 = std::chrono::steady_clock::now();
                    CUDA_CHECK(cudaMemcpyAsync(d_data, h_in, bytes, cudaMemcpyHostToDevice, stream));
                    gpufft_forward(shPlan, d_data, batch, stream);
                    CUDA_CHECK(cudaMemcpyAsync(h_out, d_data, bytes, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    auto t1 = std::chrono::steady_clock::now();
                    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                write_row(csv, "gpu_shared", "with_transfer", n, batch, reps, median_ms(times));

                gpufft_destroy(shPlan);
            }

            // ---- 4. cuFFT (vendor reference upper bound) ----
            {
                cufftHandle handle{};
                int nArr[1] = {n};
                CUFFT_CHECK(cufftPlanMany(&handle, 1, nArr,
                                          nullptr, 1, n,
                                          nullptr, 1, n,
                                          CUFFT_C2C, batch));
                CUFFT_CHECK(cufftSetStream(handle, stream));

                // Warm-up
                for (int w = 0; w < warmup; ++w) {
                    CUFFT_CHECK(cufftExecC2C(handle, d_data, d_data, CUFFT_FORWARD));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));

                // Compute-only
                times.clear();
                for (int r = 0; r < reps; ++r) {
                    CUDA_CHECK(cudaEventRecord(evStart, stream));
                    CUFFT_CHECK(cufftExecC2C(handle, d_data, d_data, CUFFT_FORWARD));
                    CUDA_CHECK(cudaEventRecord(evStop, stream));
                    CUDA_CHECK(cudaEventSynchronize(evStop));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
                    times.push_back(static_cast<double>(ms));
                }
                write_row(csv, "cufft", "compute", n, batch, reps, median_ms(times));

                // Including H2D + compute + D2H transfers
                times.clear();
                for (int r = 0; r < reps; ++r) {
                    auto t0 = std::chrono::steady_clock::now();
                    CUDA_CHECK(cudaMemcpyAsync(d_data, h_in, bytes, cudaMemcpyHostToDevice, stream));
                    CUFFT_CHECK(cufftExecC2C(handle, d_data, d_data, CUFFT_FORWARD));
                    CUDA_CHECK(cudaMemcpyAsync(h_out, d_data, bytes, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    auto t1 = std::chrono::steady_clock::now();
                    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                write_row(csv, "cufft", "with_transfer", n, batch, reps, median_ms(times));

                CUFFT_CHECK(cufftDestroy(handle));
            }

            CUDA_CHECK(cudaFree(d_data));
            CUDA_CHECK(cudaFreeHost(h_in));
            CUDA_CHECK(cudaFreeHost(h_out));
            std::fflush(csv);
        }

        pffft_plan_destroy(pffftPlan);
    }

    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::fclose(csv);

    std::fprintf(stderr, "Done: wrote %s\n", outPath);
    return 0;
}
