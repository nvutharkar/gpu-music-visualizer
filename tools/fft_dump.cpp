#include "fft_cpu/fft_scalar.h"

#include <cstdint>
#include <cstdio>
#include <vector>

// Binary CLI helper used by tools/check_fft_numpy.py:
//   input  file: int32_t n, followed by n Complex (float32 re, float32 im)
//   output file: n Complex (float32 re, float32 im)
int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }

    FILE* fin = std::fopen(argv[1], "rb");
    if (!fin) {
        std::perror("fopen input");
        return 1;
    }

    int32_t n = 0;
    if (std::fread(&n, sizeof(n), 1, fin) != 1 || n <= 0 || (n & (n - 1)) != 0) {
        std::fprintf(stderr, "Invalid FFT size n=%d\n", n);
        std::fclose(fin);
        return 1;
    }

    std::vector<Complex> data(static_cast<size_t>(n));
    if (std::fread(data.data(), sizeof(Complex), static_cast<size_t>(n), fin) !=
        static_cast<size_t>(n)) {
        std::fprintf(stderr, "Failed to read %d complex samples\n", n);
        std::fclose(fin);
        return 1;
    }
    std::fclose(fin);

    FftPlanCpu plan = fft_plan_create(n);
    fft_forward(plan, data.data());

    FILE* fout = std::fopen(argv[2], "wb");
    if (!fout) {
        std::perror("fopen output");
        return 1;
    }
    if (std::fwrite(data.data(), sizeof(Complex), static_cast<size_t>(n), fout) !=
        static_cast<size_t>(n)) {
        std::fprintf(stderr, "Failed to write %d complex samples\n", n);
        std::fclose(fout);
        return 1;
    }
    std::fclose(fout);
    return 0;
}
