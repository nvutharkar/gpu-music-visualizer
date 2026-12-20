#pragma once

struct GpuInfo {
    char name[256];
    int major;
    int minor;
    int runtimeVersion;
    int driverVersion;
};

GpuInfo m0_query_gpu();

// Computes y[i] = a * x[i] + y[i] on the GPU and copies the result back into y.
void m0_saxpy_gpu(float a, const float* x, float* y, int n);
