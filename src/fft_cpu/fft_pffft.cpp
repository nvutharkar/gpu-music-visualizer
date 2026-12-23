#include "fft_cpu/fft_pffft.h"

#include "pffft/pffft.h"

#include <cassert>
#include <cstdint>
#include <cstring>

PffftPlan pffft_plan_create(int n) {
    assert(n >= 32 && (n & (n - 1)) == 0 && "PFFFT requires power-of-two n >= 32");

    PffftPlan p{};
    p.n = n;
    p.setup = pffft_new_setup(n, PFFFT_COMPLEX);
    assert(p.setup != nullptr && "pffft_new_setup failed");

    const size_t bytes = static_cast<size_t>(2 * n) * sizeof(float);
    p.work = static_cast<float*>(pffft_aligned_malloc(bytes));
    p.aligned = static_cast<float*>(pffft_aligned_malloc(bytes));
    assert(p.work != nullptr && p.aligned != nullptr);
    return p;
}

void pffft_plan_destroy(PffftPlan& p) {
    if (p.setup) {
        pffft_destroy_setup(p.setup);
        p.setup = nullptr;
    }
    if (p.work) {
        pffft_aligned_free(p.work);
        p.work = nullptr;
    }
    if (p.aligned) {
        pffft_aligned_free(p.aligned);
        p.aligned = nullptr;
    }
    p.n = 0;
}

void pffft_forward(const PffftPlan& p, Complex* data) {
    assert(p.setup != nullptr && data != nullptr);

    const size_t bytes = static_cast<size_t>(2 * p.n) * sizeof(float);
    const bool isAligned = (reinterpret_cast<uintptr_t>(data) & 31u) == 0u;
    if (isAligned) {
        auto* fdata = reinterpret_cast<float*>(data);
        pffft_transform_ordered(p.setup, fdata, fdata, p.work, PFFFT_FORWARD);
    } else {
        std::memcpy(p.aligned, data, bytes);
        pffft_transform_ordered(p.setup, p.aligned, p.aligned, p.work, PFFFT_FORWARD);
        std::memcpy(data, p.aligned, bytes);
    }
}
