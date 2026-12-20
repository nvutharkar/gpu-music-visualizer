#include "m0/saxpy.h"
#include "m0/cuda_check.h"

#include <cstring>

namespace {

__global__ void k_saxpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

} // namespace

GpuInfo m0_query_gpu() {
    GpuInfo info{};
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::strncpy(info.name, prop.name, sizeof(info.name) - 1);
    info.major = prop.major;
    info.minor = prop.minor;
    CUDA_CHECK(cudaRuntimeGetVersion(&info.runtimeVersion));
    CUDA_CHECK(cudaDriverGetVersion(&info.driverVersion));
    return info;
}

void m0_saxpy_gpu(float a, const float* x, float* y, int n) {
    if (n <= 0) return;

    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    float* d_x = nullptr;
    float* d_y = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y, bytes, cudaMemcpyHostToDevice));

    constexpr int kBlockSize = 256;
    const int gridSize = (n + kBlockSize - 1) / kBlockSize;
    k_saxpy<<<gridSize, kBlockSize>>>(a, d_x, d_y, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(y, d_y, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
}
