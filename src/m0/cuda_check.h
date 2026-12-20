#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Checks every CUDA runtime call and prints file/line/message on failure.
#define CUDA_CHECK(expr)                                                                       \
    do {                                                                                       \
        cudaError_t err__ = (expr);                                                            \
        if (err__ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__, __LINE__,         \
                         #expr, cudaGetErrorString(err__));                                    \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)
