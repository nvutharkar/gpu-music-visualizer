# GPU Music Visualizer

A real-time Windows music visualizer built in C++20, CUDA, and OpenGL 4.5. It captures live system audio via WASAPI loopback (or a microphone with `--mic`), analyzes it with a custom radix-2 complex FFT on both CPU and CUDA, and benchmarks honestly against **PFFFT (AVX2 SIMD CPU)** and **NVIDIA cuFFT** — reporting both where the GPU wins and where the CPU wins.

> **Status:** Milestones **M0, M1, M2, M3, M4, M6, and M7** are implemented. Milestones **M5** (shared-memory CUDA FFT) and **M8–M14** (CUDA analysis path, zero-readback CUDA–OpenGL interop, spectrogram/tunnel scenes, latency probe) are next. See [DESIGN.md](DESIGN.md) for the full plan.

---

## What's Built So Far

- **Live Audio Capture (M6):** `miniaudio` WASAPI loopback / mic capture at the device's native sample rate and channel count into a lock-free SPSC `AudioRing` (no allocations or mutexes in the audio callback; optimistic read with `acquire` fence + lap validation; silence-safe WAV dump utility `capture_wav`).
- **Custom CPU FFT & Baselines (M1, M2):**
  - Double-precision $O(N^2)$ reference DFT (tests up to $N = 4096$).
  - Iterative radix-2 Cooley–Tukey CPU FFT (`src/fft_cpu/fft_scalar.cpp`), cross-checked against the reference DFT and NumPy `complex128` for $N = 8192\text{–}65536$ (`rel_L2 ≈ 1.4e-7–1.6e-7`).
  - `PFFFT` wrapper with runtime AVX2 SIMD dispatch (`SSE1 + x86_64_v3 /arch:AVX2`).
- **Custom CUDA FFT Library (M3):** `gpufft` static library with `k_window_bitrev` (fused Hann window + bit-reversal scatter) and `k_fft_stage` (one thread per butterfly, power-of-two bit shifts/masks, global-memory stage-per-launch variant). Verified against PFFFT for $N = 256\text{–}65536$, `batch = 1, 7, 64, 1000`, and STFT hop-offset ramp tests.
- **OpenGL 4.5 Visualizer (M7):** GLFW + glad window forced onto the discrete NVIDIA GPU via `NvOptimusEnablement`, `CpuAnalyzer` (log-frequency bands, Hann coherent-gain normalization, time-constant smoothing in seconds), and instanced bar rendering (`shaders/bars.vert`, `shaders/bars.frag`).
- **Benchmark & Plots (M4):** `bench_fft` sweeps FFT size $\times$ batch size across scalar CPU, PFFFT, `gpu_stage`, and `cuFFT` — both compute-only (CUDA events) and including pinned-memory H2D + D2H transfers (`cudaStreamSynchronize`), after warm-up runs.

---

## FFT Benchmark Results

Measured on:
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`)
- **Driver / CUDA:** Driver `616.92`, CUDA Toolkit `13.4` (`V13.4.59`)
- **Toolchain:** Visual Studio 2022 `17.14.47` (MSVC `19.44.35230.0`), CMake `4.4.4`, Ninja `1.13.2`, `Release` build
- **Method:** Median of 50 iterations after 5 warm-up runs (20 iterations when `N * batch` is large). Full data in [bench_fft.csv](bench_fft.csv).

### `N = 2048` (median µs per FFT — lower is faster)

| Batch | `cpu_scalar` | `cpu_pffft` (AVX2) | `gpu_stage` (compute) | `gpu_stage` (+transfer) | `cufft` (compute) | `cufft` (+transfer) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.50 | **1.60** | 97.63 | 82.65 | 6.14 | 47.05 |
| 4 | 13.40 | **1.58** | 15.61 | 25.61 | 2.02 | 16.98 |
| 16 | 13.49 | **1.33** | 3.99 | 12.52 | 0.44 | 5.77 |
| 64 | 15.46 | **1.35** | 1.62 | 5.06 | 0.14 | 4.07 |
| 256 | 14.92 | 1.98 | **0.46** | 3.36 | **0.06** | 2.84 |
| 1024 | 15.69 | 2.00 | **0.37** | 3.13 | **0.05** | 2.68 |
| 4096 | 15.50 | 2.14 | **2.74** | 4.82 | **0.17** | 2.75 |

### Key Takeaways

1. **Single small FFTs belong on the CPU.** At `N = 2048, batch = 1`, AVX2 `PFFFT` (`1.60 µs`) beats `gpu_stage` (`97.63 µs`) by ~61× and even beats `cuFFT` (`6.14 µs`) by ~3.8× because kernel launch overhead dominates before any real math happens.
2. **Batching amortizes launch overhead.** Compute-only crossover where `gpu_stage` beats AVX2 `PFFFT`:
   - `N = 256`: batch `1024` (`0.072` vs `0.210 µs`)
   - `N = 1024`: batch `256` (`0.508` vs `0.816 µs`)
   - `N = 2048`: batch `256` (`0.463` vs `1.975 µs`)
   - `N = 4096`: batch `64` (`1.632` vs `4.938 µs`)
   - `N = 16384`: batch `16` (`8.536` vs `18.631 µs`)
   - `N = 65536`: batch `4` (`33.912` vs `105.825 µs`)
3. **Cache cliff motivates shared memory (M5).** At `N = 2048, batch = 4096` (`64 MB` complex data), `gpu_stage` slows down from `0.37 µs` to `2.74 µs` as the working set spills out of the RTX 4060's 24 MB L2 cache across 11 global-memory stages.
4. **Transfers motivate CUDA–OpenGL interop (M9).** With full H2D + D2H copies included, neither GPU path beats AVX2 `PFFFT` at `N ≤ 4096` — the real-time visualizer must keep spectra on the GPU instead of reading them back to the CPU.

![FFT time per transform vs batch size](docs/bench_fft_curves.png)

![Speedup heatmap: gpu_stage vs PFFFT](docs/bench_fft_crossover_stage.png)

![Speedup heatmap: cuFFT vs PFFFT](docs/bench_fft_crossover_cufft.png)

---

## Build & Run (Windows)

Prerequisites: Visual Studio 2022 (`Desktop development with C++`), CUDA Toolkit 13.4+, CMake 3.24+, Ninja, and Python 3 with `numpy` and `matplotlib`. Exact versions are recorded in [third_party/VERSIONS.md](third_party/VERSIONS.md).

Open **x64 Native Tools Command Prompt for VS 2022**:

```cmd
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Run the visualizer (play music in any app, run from the repo root so it finds `shaders/`):

```cmd
build\viz.exe
```

Useful flags:
- `build\viz.exe --mic` — capture from microphone instead of system loopback
- `build\viz.exe --no-vsync` — disable vsync
- `build\capture_wav.exe --seconds 5 --out build\capture_5s.wav` — dump 5 s of loopback audio to WAV

---

## Tests & Reproducing Benchmarks

```cmd
ctest --test-dir build --output-on-failure
python tools\check_fft_numpy.py

build\bench_fft.exe --out bench_fft.csv
python tools\plot_bench.py bench_fft.csv docs
```

**Current test status:**
- **Passing:** `test_saxpy`, `test_fft_scalar`, `test_fft_pffft`, `test_audio_ring`, `test_gpufft`, and `tools/check_fft_numpy.py`
- **Known test note (`test_band_map`):** at `48000 Hz / 2048` (`23.4375 Hz/bin`), a pure `1000 Hz` tone lands at bin `42.67` (between bins), so a Hann window's `-31.5 dB` first sidelobe spreads across ±3 bins (bands `39, 40, 44` read `0.557–0.742` vs the `0.5` = `-40 dB` check). The band containing 1 kHz (`band 42`, `1007.8 Hz`) reads `0.992`.

---

## Planned Next Milestones

- **M5:** Shared-memory CUDA FFT (`GPUFFT_SHARED`, one block per transform for $N \le 4096$)
- **M8:** `GpuAnalyzer` with `--readback` fallback and CPU-vs-GPU equivalence test
- **M9:** Zero-copy CUDA–OpenGL interop (registered GL buffers, no D2H readback)
- **M10–M11:** Scrolling spectrogram ring texture, spectral-flux onset pulse, tunnel scene
- **M12–M14:** Per-stage latency probe, click/flash test, 240 fps camera latency measurement, demo video
