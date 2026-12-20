#include "fft_cpu/fft_scalar.h"

#include <cassert>
#include <cmath>

FftPlanCpu fft_plan_create(int n) {
    assert(n > 0 && (n & (n - 1)) == 0 && "FFT size n must be a power of two");

    FftPlanCpu p{};
    p.n = n;

    // TODO (M1 - YOU WRITE THIS):
    // 1. Compute p.log2n (how many times you can halve n before reaching 1).
    // 2. Allocate and fill p.bitrev (size n): bit-reverse the log2n-bit index i.
    // 3. Allocate and fill p.twiddle (size n / 2):
    //      twiddle[k] = exp(-2*pi*i*k / n) = (cos(-2*pi*k/n), sin(-2*pi*k/n))
    //    Use double precision while computing cos/sin, then cast to float.
    //    (Using double avoids rounding drift at large N like 65536.)

    (void)p;
    return p;
}

void fft_forward(const FftPlanCpu& p, Complex* data) {
    assert(data != nullptr);

    // TODO (M1 - YOU WRITE THIS):
    // 1. Bit-reversal permutation: swap data[i] and data[p.bitrev[i]]
    //    (be careful NOT to swap each pair twice!).
    // 2. Iterative Cooley-Tukey butterfly stages for s = 0 .. p.log2n - 1:
    //    - Compute the half-size (distance between butterfly partners) for stage s.
    //    - Compute the twiddle stride for stage s.
    //    - For each group and each k inside the group:
    //        load u = data[i0] and v = twiddle * data[i1] (complex multiply!),
    //        then store data[i0] = u + v and data[i1] = u - v.
    //
    // Note: The output is unnormalised (do NOT divide by n here).

    (void)p;
    (void)data;
}
