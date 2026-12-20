#pragma once

#include <cstdint>
#include <vector>

struct Complex {
    float re;
    float im;
};

struct FftPlanCpu {
    int n = 0;
    int log2n = 0;
    std::vector<uint32_t> bitrev;   // n entries
    std::vector<Complex> twiddle;   // n/2 entries: exp(-2*pi*i*k / n)
};

// Precomputes bit-reversal indices and twiddle factors. `n` must be a power of two.
FftPlanCpu fft_plan_create(int n);

// In-place, unnormalised forward radix-2 complex FFT.
void fft_forward(const FftPlanCpu& p, Complex* data);
