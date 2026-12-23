#include "analysis/band_map.h"

#include <algorithm>
#include <cassert>
#include <cmath>

BandMap band_map_create(int fftSize, int sampleRate, int numBands, float fMin, float fMax) {
    assert(fftSize > 0 && sampleRate > 0 && numBands > 0);
    assert(fMin > 0.0f && fMax > fMin && fMax <= static_cast<float>(sampleRate) * 0.5f);

    const int maxBin = fftSize / 2;
    const double df = static_cast<double>(sampleRate) / static_cast<double>(fftSize);
    const double ratio = static_cast<double>(fMax) / static_cast<double>(fMin);

    BandMap map{};
    map.numBands = numBands;
    map.binStart.resize(static_cast<size_t>(numBands + 1));

    // Compute log-spaced band edges in FFT bin units (skip DC bin 0).
    for (int i = 0; i <= numBands; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(numBands);
        double freq = static_cast<double>(fMin) * std::pow(ratio, t);
        int bin = static_cast<int>(std::lround(freq / df));
        map.binStart[static_cast<size_t>(i)] = std::clamp(bin, 1, maxBin);
    }

    // Forward pass: enforce strictly increasing edges so every band has at least 1 bin.
    for (int i = 1; i <= numBands; ++i) {
        if (map.binStart[static_cast<size_t>(i)] <= map.binStart[static_cast<size_t>(i - 1)]) {
            map.binStart[static_cast<size_t>(i)] = map.binStart[static_cast<size_t>(i - 1)] + 1;
        }
    }

    // Backward clamp: if low-frequency nudging pushed the upper edge past Nyquist, pull back.
    if (map.binStart[static_cast<size_t>(numBands)] > maxBin) {
        map.binStart[static_cast<size_t>(numBands)] = maxBin;
        for (int i = numBands - 1; i >= 0; --i) {
            if (map.binStart[static_cast<size_t>(i)] >= map.binStart[static_cast<size_t>(i + 1)]) {
                map.binStart[static_cast<size_t>(i)] = map.binStart[static_cast<size_t>(i + 1)] - 1;
            }
        }
    }

    return map;
}
