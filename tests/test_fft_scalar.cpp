#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "fft_cpu/dft_reference.h"
#include "fft_cpu/fft_scalar.h"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

float complex_mag(Complex c) {
    return std::sqrt(c.re * c.re + c.im * c.im);
}

// Relative L2 error: ||a - b||_2 / max(||b||_2, 1e-12)
// Well-behaved even when individual reference bins are mathematically zero.
double relative_l2_error(const std::vector<Complex>& got, const std::vector<Complex>& ref) {
    double diffSq = 0.0;
    double refSq = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double dr = static_cast<double>(got[i].re) - static_cast<double>(ref[i].re);
        double di = static_cast<double>(got[i].im) - static_cast<double>(ref[i].im);
        double rr = static_cast<double>(ref[i].re);
        double ri = static_cast<double>(ref[i].im);
        diffSq += dr * dr + di * di;
        refSq += rr * rr + ri * ri;
    }
    double denom = std::sqrt(refSq);
    if (denom < 1e-12) denom = 1e-12;
    return std::sqrt(diffSq) / denom;
}

std::vector<Complex> make_random_signal(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<Complex> x(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        x[static_cast<size_t>(i)] = Complex{dist(rng), dist(rng)};
    }
    return x;
}

} // namespace

TEST_CASE("Reference DFT sanity check (impulse and single bin)") {
    constexpr int n = 16;

    // Impulse -> flat spectrum of magnitude 1
    std::vector<Complex> impulse(n, Complex{0.0f, 0.0f});
    impulse[0].re = 1.0f;
    auto spec = dft_reference(impulse.data(), n);
    for (int k = 0; k < n; ++k) {
        CHECK(std::fabs(spec[k].re - 1.0f) < 1e-5f);
        CHECK(std::fabs(spec[k].im) < 1e-5f);
    }

    // Pure cosine at bin 3 -> peaks at bins 3 and 13 with magnitude n/2
    std::vector<Complex> cosine(n, Complex{0.0f, 0.0f});
    for (int t = 0; t < n; ++t) {
        cosine[t].re = static_cast<float>(std::cos(kTwoPi * 3.0 * t / n));
    }
    auto cspec = dft_reference(cosine.data(), n);
    CHECK(std::fabs(complex_mag(cspec[3]) - n * 0.5f) < 1e-4f);
    CHECK(std::fabs(complex_mag(cspec[n - 3]) - n * 0.5f) < 1e-4f);
}

TEST_CASE("Scalar FFT matches reference DFT (N = 8..4096)") {
    for (int n = 8; n <= 4096; n *= 2) {
        auto input = make_random_signal(n, static_cast<uint32_t>(1000 + n));
        auto ref = dft_reference(input.data(), n);

        FftPlanCpu plan = fft_plan_create(n);
        auto got = input;
        fft_forward(plan, got.data());

        double err = relative_l2_error(got, ref);
        CAPTURE(n);
        CAPTURE(err);
        CHECK(err < 1e-4);
    }
}

TEST_CASE("Scalar FFT impulse produces flat spectrum (N = 8..65536)") {
    for (int n = 8; n <= 65536; n *= 2) {
        std::vector<Complex> x(static_cast<size_t>(n), Complex{0.0f, 0.0f});
        x[0].re = 1.0f;

        FftPlanCpu plan = fft_plan_create(n);
        fft_forward(plan, x.data());

        float maxErr = 0.0f;
        for (int k = 0; k < n; ++k) {
            float er = std::fabs(x[k].re - 1.0f);
            float ei = std::fabs(x[k].im);
            if (er > maxErr) maxErr = er;
            if (ei > maxErr) maxErr = ei;
        }
        CAPTURE(n);
        CAPTURE(maxErr);
        CHECK(maxErr < 1e-4f);
    }
}

TEST_CASE("Scalar FFT sine at bin k peaks at bin k (N = 8..65536)") {
    for (int n = 8; n <= 65536; n *= 2) {
        const int targetBin = (n >= 16) ? 3 : 1;
        std::vector<Complex> x(static_cast<size_t>(n), Complex{0.0f, 0.0f});
        for (int t = 0; t < n; ++t) {
            x[static_cast<size_t>(t)].re =
                static_cast<float>(std::sin(kTwoPi * targetBin * t / n));
        }

        FftPlanCpu plan = fft_plan_create(n);
        fft_forward(plan, x.data());

        int peakBin = 0;
        float peakMag = -1.0f;
        for (int k = 0; k <= n / 2; ++k) {
            float m = complex_mag(x[k]);
            if (m > peakMag) {
                peakMag = m;
                peakBin = k;
            }
        }
        CAPTURE(n);
        CAPTURE(targetBin);
        CAPTURE(peakBin);
        CAPTURE(peakMag);
        CHECK(peakBin == targetBin);
        CHECK(std::fabs(peakMag - static_cast<float>(n) * 0.5f) / (static_cast<float>(n) * 0.5f) < 1e-4f);
    }
}

TEST_CASE("Scalar FFT satisfies Parseval's theorem (N = 8..65536)") {
    for (int n = 8; n <= 65536; n *= 2) {
        auto x = make_random_signal(n, static_cast<uint32_t>(2000 + n));
        double timeEnergy = 0.0;
        for (int i = 0; i < n; ++i) {
            timeEnergy += static_cast<double>(x[i].re) * x[i].re +
                          static_cast<double>(x[i].im) * x[i].im;
        }

        FftPlanCpu plan = fft_plan_create(n);
        fft_forward(plan, x.data());

        double freqEnergy = 0.0;
        for (int k = 0; k < n; ++k) {
            freqEnergy += static_cast<double>(x[k].re) * x[k].re +
                          static_cast<double>(x[k].im) * x[k].im;
        }
        freqEnergy /= static_cast<double>(n);

        double relErr = std::fabs(freqEnergy - timeEnergy) / timeEnergy;
        CAPTURE(n);
        CAPTURE(relErr);
        CHECK(relErr < 1e-3);
    }
}

TEST_CASE("Scalar FFT linearity (N = 8..4096)") {
    for (int n = 8; n <= 4096; n *= 2) {
        auto a = make_random_signal(n, static_cast<uint32_t>(3000 + n));
        auto b = make_random_signal(n, static_cast<uint32_t>(4000 + n));
        std::vector<Complex> sum(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            sum[i] = Complex{2.0f * a[i].re - 0.5f * b[i].re,
                             2.0f * a[i].im - 0.5f * b[i].im};
        }

        FftPlanCpu plan = fft_plan_create(n);
        fft_forward(plan, a.data());
        fft_forward(plan, b.data());
        fft_forward(plan, sum.data());

        std::vector<Complex> expected(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            expected[k] = Complex{2.0f * a[k].re - 0.5f * b[k].re,
                                  2.0f * a[k].im - 0.5f * b[k].im};
        }

        double err = relative_l2_error(sum, expected);
        CAPTURE(n);
        CAPTURE(err);
        CHECK(err < 1e-4);
    }
}
