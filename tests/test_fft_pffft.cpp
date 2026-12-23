#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "fft_cpu/dft_reference.h"
#include "fft_cpu/fft_pffft.h"
#include "fft_cpu/fft_scalar.h"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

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

TEST_CASE("PFFFT matches double-precision reference DFT (N = 32..4096)") {
    for (int n = 32; n <= 4096; n *= 2) {
        auto input = make_random_signal(n, static_cast<uint32_t>(5000 + n));
        auto ref = dft_reference(input.data(), n);

        PffftPlan plan = pffft_plan_create(n);
        auto got = input;
        pffft_forward(plan, got.data());
        pffft_plan_destroy(plan);

        double err = relative_l2_error(got, ref);
        CAPTURE(n);
        CAPTURE(err);
        CHECK(err < 1e-4);
    }
}

TEST_CASE("PFFFT matches scalar CPU FFT (N = 32..65536)") {
    for (int n = 32; n <= 65536; n *= 2) {
        auto input = make_random_signal(n, static_cast<uint32_t>(6000 + n));

        PffftPlan pplan = pffft_plan_create(n);
        auto gotPffft = input;
        pffft_forward(pplan, gotPffft.data());
        pffft_plan_destroy(pplan);

        FftPlanCpu splan = fft_plan_create(n);
        auto gotScalar = input;
        fft_forward(splan, gotScalar.data());

        double err = relative_l2_error(gotScalar, gotPffft);
        CAPTURE(n);
        CAPTURE(err);
        CHECK(err < 1e-4);
    }
}
