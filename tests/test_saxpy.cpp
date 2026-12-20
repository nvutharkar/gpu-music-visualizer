#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "m0/saxpy.h"

#include <cmath>
#include <vector>

TEST_CASE("GPU info reports an NVIDIA GPU") {
    GpuInfo info = m0_query_gpu();
    CHECK(info.name[0] != '\0');
    CHECK(info.major >= 5);
    CHECK(info.runtimeVersion > 0);
}

TEST_CASE("SAXPY matches CPU reference across sizes") {
    const int sizes[] = {1, 7, 255, 256, 257, 4096, 100000};
    constexpr float a = -1.75f;

    for (int n : sizes) {
        std::vector<float> x(n);
        std::vector<float> y(n);
        std::vector<float> expected(n);

        for (int i = 0; i < n; ++i) {
            x[i] = static_cast<float>((i % 37) - 18) * 0.25f;
            y[i] = static_cast<float>((i % 19) - 9) * 0.5f;
            expected[i] = a * x[i] + y[i];
        }

        m0_saxpy_gpu(a, x.data(), y.data(), n);

        float maxErr = 0.0f;
        for (int i = 0; i < n; ++i) {
            float err = std::fabs(y[i] - expected[i]);
            if (err > maxErr) maxErr = err;
        }
        CHECK(maxErr < 1e-5f);
    }
}
