#pragma once

#include "fft_cpu/fft_scalar.h"

struct PFFFT_Setup;

struct PffftPlan {
    int n = 0;
    PFFFT_Setup* setup = nullptr;
    float* work = nullptr;
    float* aligned = nullptr;
};

// Creates a complex single-precision PFFFT plan for size n (supports powers of two >= 32).
PffftPlan pffft_plan_create(int n);
void pffft_plan_destroy(PffftPlan& p);

// In-place, unnormalised forward complex FFT matching the scalar FFT interface.
void pffft_forward(const PffftPlan& p, Complex* data);
