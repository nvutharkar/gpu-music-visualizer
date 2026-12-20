#include "m0/saxpy.h"

#include <cmath>
#include <cstdio>
#include <vector>

static void print_cuda_version(const char* label, int ver) {
    std::printf("%s: %d.%d\n", label, ver / 1000, (ver % 100) / 10);
}

int main() {
    GpuInfo info = m0_query_gpu();
    std::printf("GPU: %s (sm_%d%d)\n", info.name, info.major, info.minor);
    print_cuda_version("CUDA Runtime", info.runtimeVersion);
    print_cuda_version("CUDA Driver ", info.driverVersion);

    constexpr int n = 100000;
    constexpr float a = 2.5f;
    std::vector<float> x(n);
    std::vector<float> y(n);
    std::vector<float> expected(n);

    for (int i = 0; i < n; ++i) {
        x[i] = static_cast<float>(i) * 0.01f;
        y[i] = static_cast<float>(n - i) * 0.005f;
        expected[i] = a * x[i] + y[i];
    }

    m0_saxpy_gpu(a, x.data(), y.data(), n);

    float maxAbsErr = 0.0f;
    float maxRelErr = 0.0f;
    for (int i = 0; i < n; ++i) {
        float absErr = std::fabs(y[i] - expected[i]);
        float relErr = absErr / (std::fabs(expected[i]) > 1.0f ? std::fabs(expected[i]) : 1.0f);
        if (absErr > maxAbsErr) maxAbsErr = absErr;
        if (relErr > maxRelErr) maxRelErr = relErr;
    }

    std::printf("SAXPY (n=%d, a=%.1f): max abs error = %.6g, max rel error = %.6g\n",
                n, a, maxAbsErr, maxRelErr);
    return (maxRelErr < 1e-5f) ? 0 : 1;
}
