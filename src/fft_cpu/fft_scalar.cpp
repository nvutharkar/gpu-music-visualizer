#include "fft_cpu/fft_scalar.h"

#include <cassert>
#include <cmath>
#include <utility>

namespace {
constexpr double kTwoPi = 6.283185307179586476925286766559;
}

FftPlanCpu fft_plan_create(int n) {
    assert(n > 0 && (n & (n - 1)) == 0 && "FFT size n must be a power of two");

    FftPlanCpu p{};
    p.n = n;
    p.log2n = 0;
    while ((1 << p.log2n) < n) {
        ++p.log2n;
    }

    // Bit-reversal lookup table: reverse the lowest log2n bits of each index i.
    p.bitrev.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        uint32_t x = static_cast<uint32_t>(i);
        uint32_t r = 0;
        for (int bit = 0; bit < p.log2n; ++bit) {
            r = (r << 1) | (x & 1u);
            x >>= 1;
        }
        p.bitrev[static_cast<size_t>(i)] = r;
    }

    // Twiddle factors: exp(-2*pi*i*k / n), computed in double for accuracy at large N.
    p.twiddle.resize(static_cast<size_t>(n / 2));
    for (int k = 0; k < n / 2; ++k) {
        double angle = -kTwoPi * static_cast<double>(k) / static_cast<double>(n);
        p.twiddle[static_cast<size_t>(k)] = Complex{
            static_cast<float>(std::cos(angle)),
            static_cast<float>(std::sin(angle)),
        };
    }

    return p;
}

void fft_forward(const FftPlanCpu& p, Complex* data) {
    assert(data != nullptr);

    // 1. In-place bit-reversal permutation.
    // Checking i < j guarantees each pair is swapped exactly once.
    for (int i = 0; i < p.n; ++i) {
        uint32_t j = p.bitrev[static_cast<size_t>(i)];
        if (static_cast<uint32_t>(i) < j) {
            std::swap(data[i], data[j]);
        }
    }

    // 2. Iterative Cooley-Tukey butterfly stages (unnormalised).
    for (int s = 0; s < p.log2n; ++s) {
        const int half = 1 << s;                    // distance between butterfly partners
        const int len = half << 1;                  // size of each merged sub-DFT
        const int twStride = p.n >> (s + 1);        // stride through the n/2 twiddle table

        for (int base = 0; base < p.n; base += len) {
            for (int k = 0; k < half; ++k) {
                const int i0 = base + k;
                const int i1 = i0 + half;
                const Complex w = p.twiddle[static_cast<size_t>(k * twStride)];
                const Complex u = data[i0];
                const Complex x1 = data[i1];

                // Complex multiply: v = w * x1
                const Complex v{
                    w.re * x1.re - w.im * x1.im,
                    w.re * x1.im + w.im * x1.re,
                };

                data[i0] = Complex{u.re + v.re, u.im + v.im};
                data[i1] = Complex{u.re - v.re, u.im - v.im};
            }
        }
    }
}
