#pragma once

#include <vector>

// Band i covers FFT bins [binStart[i], binStart[i + 1]).
struct BandMap {
    int numBands = 0;
    std::vector<int> binStart;   // numBands + 1 entries, strictly increasing
};

// Creates `numBands` log-spaced frequency bands spanning [fMin, fMax] Hz.
BandMap band_map_create(int fftSize, int sampleRate, int numBands, float fMin, float fMax);
