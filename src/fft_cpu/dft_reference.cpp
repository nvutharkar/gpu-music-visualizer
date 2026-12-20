#include "fft_cpu/dft_reference.h"

#include <cmath>

std::vector<Complex> dft_reference(const Complex* input, int n) {
    constexpr double kTwoPi = 6.283185307179586476925286766559;

    std::vector<Complex> out(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) {
        double sumRe = 0.0;
        double sumIm = 0.0;
        for (int t = 0; t < n; ++t) {
            double angle = -kTwoPi * static_cast<double>(k) * static_cast<double>(t) /
                           static_cast<double>(n);
            double c = std::cos(angle);
            double s = std::sin(angle);
            double xr = static_cast<double>(input[t].re);
            double xi = static_cast<double>(input[t].im);
            sumRe += xr * c - xi * s;
            sumIm += xr * s + xi * c;
        }
        out[static_cast<size_t>(k)] = Complex{static_cast<float>(sumRe), static_cast<float>(sumIm)};
    }
    return out;
}
