#pragma once

#include "fft_cpu/fft_scalar.h"

#include <vector>

// Naive O(N^2) forward DFT computed in double precision (for unit tests only).
// X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i*k*n / N)
std::vector<Complex> dft_reference(const Complex* input, int n);
