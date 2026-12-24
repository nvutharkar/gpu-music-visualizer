#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "fft_cpu/fft_pffft.h"
#include "gpufft/gpufft.h"
#include "m0/cuda_check.h"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

double rel_l2_error(const float2* got, const Complex* ref, size_t n) {
    double diffSq = 0.0;
    double refSq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dr = static_cast<double>(got[i].x) - static_cast<double>(ref[i].re);
        double di = static_cast<double>(got[i].y) - static_cast<double>(ref[i].im);
        double rr = static_cast<double>(ref[i].re);
        double ri = static_cast<double>(ref[i].im);
        diffSq += dr * dr + di * di;
        refSq += rr * rr + ri * ri;
    }
    double denom = std::sqrt(refSq);
    if (denom < 1e-12) denom = 1e-12;
    return std::sqrt(diffSq) / denom;
}

} // namespace

TEST_CASE("GPUFFT_STAGE forward matches CPU reference across sizes and batches") {
    const int sizes[] = {256, 1024, 2048, 4096, 16384, 65536};
    const int batches[] = {1, 7, 64, 1000};

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int n : sizes) {
        PffftPlan cpuPlan = pffft_plan_create(n);

        for (int batch : batches) {
            const size_t total = static_cast<size_t>(batch) * static_cast<size_t>(n);
            std::vector<float2> hostIn(total);
            for (size_t i = 0; i < total; ++i) {
                hostIn[i] = make_float2(dist(rng), dist(rng));
            }

            // Compute GPU batched FFT
            GpuFftPlan* gpuPlan = gpufft_create(n, batch, GPUFFT_STAGE);
            float2* d_data = nullptr;
            CUDA_CHECK(cudaMalloc(&d_data, total * sizeof(float2)));
            CUDA_CHECK(cudaMemcpy(d_data, hostIn.data(), total * sizeof(float2), cudaMemcpyHostToDevice));
            gpufft_forward(gpuPlan, d_data, batch, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float2> hostOut(total);
            CUDA_CHECK(cudaMemcpy(hostOut.data(), d_data, total * sizeof(float2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(d_data));
            gpufft_destroy(gpuPlan);

            // Spot-check first, middle, and last batch element (ensures no cross-batch interference).
            const int checkIdx[] = {0, batch / 2, batch - 1};
            double maxErr = 0.0;
            std::vector<Complex> cpuBuf(static_cast<size_t>(n));
            for (int b : checkIdx) {
                const size_t off = static_cast<size_t>(b) * static_cast<size_t>(n);
                for (int i = 0; i < n; ++i) {
                    cpuBuf[static_cast<size_t>(i)] = Complex{hostIn[off + i].x, hostIn[off + i].y};
                }
                pffft_forward(cpuPlan, cpuBuf.data());
                double err = rel_l2_error(hostOut.data() + off, cpuBuf.data(), static_cast<size_t>(n));
                if (err > maxErr) maxErr = err;
            }

            CAPTURE(n);
            CAPTURE(batch);
            CAPTURE(maxErr);
            CHECK(maxErr < 1e-4);
        }

        pffft_plan_destroy(cpuPlan);
    }
}

TEST_CASE("GPUFFT_SHARED forward matches CPU reference for N <= 4096") {
    const int sizes[] = {256, 1024, 2048, 4096};
    const int batches[] = {1, 7, 64, 1000};

    std::mt19937 rng(54321);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int n : sizes) {
        PffftPlan cpuPlan = pffft_plan_create(n);

        for (int batch : batches) {
            const size_t total = static_cast<size_t>(batch) * static_cast<size_t>(n);
            std::vector<float2> hostIn(total);
            for (size_t i = 0; i < total; ++i) {
                hostIn[i] = make_float2(dist(rng), dist(rng));
            }

            GpuFftPlan* gpuPlan = gpufft_create(n, batch, GPUFFT_SHARED);
            float2* d_data = nullptr;
            CUDA_CHECK(cudaMalloc(&d_data, total * sizeof(float2)));
            CUDA_CHECK(cudaMemcpy(d_data, hostIn.data(), total * sizeof(float2), cudaMemcpyHostToDevice));
            gpufft_forward(gpuPlan, d_data, batch, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float2> hostOut(total);
            CUDA_CHECK(cudaMemcpy(hostOut.data(), d_data, total * sizeof(float2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(d_data));
            gpufft_destroy(gpuPlan);

            const int checkIdx[] = {0, batch / 2, batch - 1};
            double maxErr = 0.0;
            std::vector<Complex> cpuBuf(static_cast<size_t>(n));
            for (int b : checkIdx) {
                const size_t off = static_cast<size_t>(b) * static_cast<size_t>(n);
                for (int i = 0; i < n; ++i) {
                    cpuBuf[static_cast<size_t>(i)] = Complex{hostIn[off + i].x, hostIn[off + i].y};
                }
                pffft_forward(cpuPlan, cpuBuf.data());
                double err = rel_l2_error(hostOut.data() + off, cpuBuf.data(), static_cast<size_t>(n));
                if (err > maxErr) maxErr = err;
            }

            CAPTURE(n);
            CAPTURE(batch);
            CAPTURE(maxErr);
            CHECK(maxErr < 1e-4);
        }

        pffft_plan_destroy(cpuPlan);
    }
}

TEST_CASE("GPUFFT_STAGE gpufft_stft windows start at exact hop offsets with Hann window") {
    constexpr int n = 256;
    constexpr int hop = 64;
    constexpr int batch = 7;
    const int audioLen = n + (batch - 1) * hop;

    // Ramp signal makes any wrong hop offset immediately obvious.
    std::vector<float> audio(static_cast<size_t>(audioLen));
    for (int i = 0; i < audioLen; ++i) {
        audio[static_cast<size_t>(i)] = static_cast<float>(i) / static_cast<float>(audioLen);
    }

    GpuFftPlan* gpuPlan = gpufft_create(n, batch, GPUFFT_STAGE);
    float* d_audio = nullptr;
    CUDA_CHECK(cudaMalloc(&d_audio, static_cast<size_t>(audioLen) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_audio, audio.data(), static_cast<size_t>(audioLen) * sizeof(float),
                          cudaMemcpyHostToDevice));
    gpufft_stft(gpuPlan, d_audio, hop, batch, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float2> gpuOut(static_cast<size_t>(batch * n));
    CUDA_CHECK(cudaMemcpy(gpuOut.data(), gpuPlan->d_work,
                          static_cast<size_t>(batch * n) * sizeof(float2), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_audio));
    gpufft_destroy(gpuPlan);

    PffftPlan cpuPlan = pffft_plan_create(n);
    std::vector<Complex> cpuBuf(n);
    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < n; ++i) {
            float w = static_cast<float>(0.5 * (1.0 - std::cos(kTwoPi * i / n)));
            cpuBuf[static_cast<size_t>(i)] = Complex{audio[static_cast<size_t>(b * hop + i)] * w, 0.0f};
        }
        pffft_forward(cpuPlan, cpuBuf.data());
        double err = rel_l2_error(gpuOut.data() + static_cast<size_t>(b * n), cpuBuf.data(), n);
        CAPTURE(b);
        CAPTURE(err);
        CHECK(err < 1e-4);
    }
    pffft_plan_destroy(cpuPlan);
}
