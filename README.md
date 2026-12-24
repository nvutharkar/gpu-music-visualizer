# GPU Music Visualizer

A real-time Windows music visualizer built in **C++20, CUDA, and OpenGL 4.5**. It captures live system audio via WASAPI loopback (or a microphone with `--mic`), runs a custom batched radix-2 FFT and post-processing pipeline entirely on the GPU, writes directly into registered OpenGL buffers with **zero CPU readback** (**CUDA–OpenGL interop**), and drives a **1,000,000-particle audio-reactive 3D sphere** with bloom at **580+ FPS** uncapped (locked smoothly at **165 FPS** with vsync).

Benchmarks honestly compare custom CPU and CUDA implementations against strong baselines (**PFFFT with AVX2 SIMD** and **NVIDIA cuFFT**) — publishing both where the GPU wins and where the CPU wins.

---

## Highlights

- **1M-Particle 3D Audio-Reactive Sphere (default scene `1`):** CUDA simulation reading live `features[8]` and `bands[96]` directly from interop memory (zero CPU copies). Features whole-sphere bass thrum shake, latitude-mapped 96-band surface spikes, up to 8 simultaneous expanding bass shockwaves, curl-noise swirling on mids, high-frequency sparkle, beat bursts, genre-reactive palette shifts, orbit camera, and toggleable half-res Gaussian bloom (`B`).
- **4 Scenes (keys `1–4`):**
  1. **3D Reactive Sphere** (1M `GL_POINTS` soft sprites, additive blending, bloom)
  2. **Bars** (96 log-frequency instanced bars — debug/reference scene)
  3. **Scrolling Spectrogram** (transposed `R32F` ring texture updated GPU→GPU via PBO — zero scrolling in memory)
  4. **3D-Style Tunnel** (raymarched/warped GLSL shader wrapped with live spectrum + onset flash)
- **Custom Radix-2 FFT Library (`gpufft`):**
  - `GPUFFT_STAGE`: fused Hann window + bit-reversal scatter (`k_window_bitrev`) + one thread per butterfly stage kernel (`k_fft_stage`).
  - `GPUFFT_SHARED`: fused bit-reversal + all $\log_2 N$ stages in on-chip shared memory (**1 launch** instead of $1 + \log_2 N$, up to **13.97× faster** than `GPUFFT_STAGE`, reaching **77.5% of cuFFT throughput** at `N = 2048, batch = 4096`).
- **Lock-Free Live Audio Capture:** `miniaudio` WASAPI loopback / mic capture at the device's native sample rate and channel count into a single-producer/single-consumer `AudioRing` (no mutexes, no allocations in callback; `release`/`acquire` fence + optimistic lap validation; silence-safe).
- **Zero-Copy CUDA–OpenGL Interop:** `NvOptimusEnablement` forces the discrete NVIDIA GPU on hybrid-graphics laptops; OpenGL buffers are registered once with `cudaGraphicsRegisterFlagsWriteDiscard`, mapped in one call per frame, written by CUDA, and unmapped before GL draws.
- **Latency & Stability Tooling:** `--trace` QPC stage breakdown, `--latency-test` 1 Hz click/flash generator, dropped-hop counter, and process RAM tracking.

---

## Architecture

```mermaid
flowchart LR
    A["System Audio / Mic<br/>(WASAPI loopback)"] --> B["miniaudio Callback<br/>(no alloc, no lock)"]
    B --> C["AudioRing<br/>(lock-free SPSC + QPC)"]
    C -->|"pinned H2D raw audio"| D["CUDA Stream<br/>gpufft_stft + k_post + k_features"]
    D -->|"mapped GL buffers<br/>(zero D2H readback)"| E["CUDA Particle Step<br/>(1M sphere + 8 shockwaves)"]
    E -->|"unmap"| F["OpenGL 4.5 Render<br/>(PBO ring tex / VBO + Bloom)"]
    F --> G["Display SwapBuffers"]
```

---

## Real Benchmarks

All benchmarks measured in **`Release`** mode on this machine (never estimated):
- **GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU` (`sm_89`)
- **Driver / CUDA:** Driver `616.92`, CUDA Toolkit `13.4` (`V13.4.59`)
- **CPU / Toolchain:** 32 hardware threads, Visual Studio 2022 `17.14.47` (MSVC `19.44.35230.0`), CMake `4.4.4`, Ninja `1.13.2`
- **CPU FFT Baseline:** `PFFFT` with runtime **AVX2** dispatch (`SSE1 + x86_64_v3 /arch:AVX2`)
- **Display:** `1280×720` window on `165 Hz` panel (except `bench_pipeline` run on `75 Hz` external display)

### 1. FFT Sweep — `N = 2048` (`bench_fft.csv`, median µs per FFT, 50 runs)

| Batch | `cpu_scalar` | `cpu_pffft` (AVX2) | `gpu_stage` (compute) | `gpu_shared` (compute) | `cufft` (compute) | `gpu_shared` (+transfer) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.30 | **1.60** | 81.87 | 13.31 | 10.11 | 63.90 |
| 4 | 25.75 | 3.73 | 20.74 | **3.31** | 2.53 | 18.03 |
| 16 | 14.95 | 1.81 | 4.22 | **0.83** | 0.37 | 6.62 |
| 64 | 30.37 | 4.65 | 1.70 | **0.35** | 0.19 | 5.09 |
| 256 | 20.03 | 2.38 | 0.60 | **0.26** | 0.08 | 3.14 |
| 1024 | 19.55 | 2.95 | 0.37 | **0.20** | 0.04 | 2.89 |
| 4096 | 20.01 | 2.53 | 2.66 | **0.19** | 0.15 | 2.85 |

**Key findings:**
- **Single small FFTs belong on the CPU:** at `N = 2048, batch = 1`, AVX2 `PFFFT` (`1.60 µs`) beats `gpu_shared` (`13.31 µs`) and even `cuFFT` (`10.11 µs`) because kernel launch overhead dominates.
- **`GPUFFT_SHARED` crushes `GPUFFT_STAGE` across every tested size (`N ≤ 4096`, `batch ≥ 16`) by `1.71×–13.97×`.**
- **L2 cache cliff solved:** at `N = 2048, batch = 4096` (`64 MB`, exceeding the RTX 4060's 24 MB L2 cache), `gpu_stage` spikes to `2.66 µs/FFT` across 11 global-memory passes, while **`gpu_shared` stays flat at `0.191 µs/FFT` (13.97× faster, 77.5% of cuFFT's `0.148 µs`)**.
- **Transfers dominate small FFTs:** with full H2D + D2H copies, no GPU variant beats AVX2 `PFFFT` at `N ≤ 4096` — motivating zero-copy CUDA–OpenGL interop.

![FFT time per transform vs batch size](docs/bench_fft_curves.png)
![Speedup heatmap: gpu_stage vs PFFFT](docs/bench_fft_crossover_stage.png)
![Speedup heatmap: gpu_shared vs PFFFT](docs/bench_fft_crossover_shared.png)
![Speedup heatmap: cuFFT vs PFFFT](docs/bench_fft_crossover_cufft.png)

### 2. 3D Reactive Sphere — Multithreaded CPU (32t) vs CUDA (`bench_particles.csv`, median ms)

1-step accuracy check (`N = 100,000`, curl + swirl + shockwave + beat burst): **`max_pos_err = 4.768e-7`**, `nan_count = 0`, `600-step_nans = 0`.

| Particles | `cpu_mt` (32 threads) | `cpu_mt` p99 | `gpu_cuda` (update-only) | `gpu_cuda` p99 | Speedup |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 1.3876 ms | 1.7698 ms | **0.0113 ms** | 0.0410 ms | **123.2×** |
| 100,000 | 3.5382 ms | 4.1783 ms | **0.0328 ms** | 0.0399 ms | **107.9×** |
| 1,000,000 | 18.1150 ms | 22.4193 ms | **0.4536 ms** | 0.4934 ms | **39.9×** |
| 4,000,000 | 64.3315 ms | 69.5965 ms | **1.7971 ms** | 2.0931 ms | **35.8×** |

*Note: at 10k and 100k, `cpu_mt` includes `std::thread` spawn/join overhead per call (~1.3 ms). At 1M and 4M, compute dominates and CUDA leads a 32-thread CPU by **35.8×–39.9×**.*

### 3. CUDA–OpenGL Interop vs Readback (`bench_pipeline.csv`, `vsync=off`, `glFinish`)

| Hops/frame | Mode | Mean (ms) | p50 (ms) | p99 (ms) |
|---:|---|---:|---:|---:|
| 4 | `readback` | 0.5452 | 0.5052 | 1.5045 |
| 4 | **`interop`** | **0.4572** | **0.3959** | **0.9823** |
| 16 | `readback` | 0.6593 | 0.6103 | 1.1467 |
| 16 | **`interop`** | **0.6170** | **0.5869** | **1.0122** |
| 32 | `readback` | 0.8403 | 0.8014 | 1.3091 |
| 32 | **`interop`** | **0.7953** | **0.7626** | **1.1348** |

### 4. End-to-End 1M-Particle Frame Time & Internal Latency (`--trace`, 300 frames, `165 Hz`)

- **Uncapped (`--no-vsync`, bloom ON):** mean **`1.721 ms` (`580.9 FPS`)**, p50 **`1.592 ms`**, p99 **`2.899 ms`**, `dropped_hops = 0`, `gl_errors = 0`.
- **VSync ON (`165 Hz`, budget `6.06 ms`, bloom ON):** mean **`6.059 ms` (`165.0 FPS`)**, p50 **`6.058 ms`**, p99 **`6.641 ms`**, `dropped_hops = 0`, `gl_errors = 0`.
- **Bloom cost (measured separately on 1M sphere, 200 frames):** **`0.17 ms/frame`** (`1.617 ms` OFF → `1.787 ms` ON).

Internal `--trace` breakdown (`280` frames, `vsync=on`, `cudaStreamSynchronize` enabled only in `--trace` mode):

| Stage | Mean (ms) | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|
| `frame_start → scheduled` | 0.216 | 0.201 | 0.451 |
| `scheduled → gpu_done` | 0.678 | 0.614 | 1.290 |
| `gpu_done → draw_submitted` | 0.097 | 0.088 | 0.259 |
| `draw_submitted → swap_done` | 0.036 | 0.027 | 0.217 |
| **TOTAL `frame_start → swap`** | **1.027** | **0.951** | **1.719** |

*Manual measurements left to record on your setup: live `--latency-test` capture-to-swap with audio playing, 240 fps phone slow-mo camera sound-to-photon check, 30-minute stability soak, and a demo video/GIF.*

---

## Build & Run (Windows)

Prerequisites: Visual Studio 2022 (`Desktop development with C++`), CUDA Toolkit 13.4+, CMake 3.24+, Ninja, and Python 3 (`numpy`, `matplotlib`). Versions are pinned in [third_party/VERSIONS.md](third_party/VERSIONS.md).

Open **x64 Native Tools Command Prompt for VS 2022**:

```cmd
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Play music in any app, then run from the repo root (so it finds `shaders/`):

```powershell
.\build\viz.exe
```

**Controls:** `1` = 3D Reactive Sphere · `2` = Bars · `3` = Spectrogram · `4` = Tunnel · `B` = Bloom · **Drag** = Orbit · **Scroll** = Zoom · `Esc` = Quit

**Flags:** `--particles N` · `--scene 1|2|3|4` · `--no-bloom` · `--no-audio-react` · `--interop | --readback | --cpu` · `--mic` · `--no-vsync` · `--trace` · `--latency-test` · `--frames N`

---

## Reproducing Tests & Benchmarks

```powershell
ctest --test-dir build --output-on-failure
python tools\check_fft_numpy.py

.\build\bench_fft.exe --out bench_fft.csv
python tools\plot_bench.py bench_fft.csv docs
.\build\bench_pipeline.exe --frames 500 --out bench_pipeline.csv
.\build\bench_particles.exe --out bench_particles.csv

.\build\viz.exe --trace --frames 300
.\build\viz.exe --no-vsync --frames 300
.\build\viz.exe --latency-test
```

**Known honest test notes:**
- Passing: `test_saxpy`, `test_fft_scalar`, `test_fft_pffft`, `test_audio_ring`, `test_gpufft` (both `STAGE` and `SHARED`, 47/47 assertions), `test_analyzers_match` (`max diff 0.000001`), `check_fft_numpy.py` (`rel_L2 ≈ 1.4e-7–1.6e-7`), and `M11` 120 BPM click track (`120/120` pulses exact).
- `test_band_map`: non-bin-centered `1000 Hz` (`bin 42.67` at `48 kHz / 2048`) leaks Hann window `-31.5 dB` sidelobes into bands `39, 40, 44` around `band 42` (`1007.8 Hz`, `0.992`).
- `test_scenes_m10_m11` (`M10`): log sweep climbs monotonically `1 → 92` with `r² = 0.966` (below `1.36 kHz`, single `N = 2048` resolution clamps bands `0..56` to 1-bin linear spacing — solved by stretch goal multi-resolution FFT).
