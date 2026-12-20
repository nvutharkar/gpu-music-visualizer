# GPU Music Visualizer — DESIGN

A visualizer that captures whatever the PC is playing, runs a hand-written batched FFT in CUDA, and renders from GPU memory without copying results back to the CPU, with an honest benchmark of where the GPU does and does not beat the CPU.

## Assumptions

- Development machine: Lenovo Legion laptop, Windows 11, NVIDIA RTX-class GPU with current drivers, hybrid graphics (integrated GPU drives the internal panel unless a dGPU-only mode is enabled). High-refresh internal display (144 Hz or 165 Hz); the plan calls this "refresh rate" and never hard-codes it.
- "Live audio" means system audio (music playing in Spotify, a browser, etc.) captured through WASAPI loopback. Microphone capture is the same code path with a different device type and is exposed as a flag.
- CUDA is the compute API, as requested. The project is NVIDIA-only by design; a CPU analysis path exists as the correctness reference and fallback.
- You know C well and C++ less well. CUDA kernels are C. Host code uses a small C++ subset: structs, free functions, `std::atomic`, `std::vector` only outside per-frame paths, no inheritance, no exceptions.
- Implementation will be done mostly by cheaper models from this document, one milestone at a time.
- Library and toolkit versions are not pinned here. Use the newest CUDA Toolkit that supports your GPU and the Visual Studio 2022 compiler, and record versions in `third_party/VERSIONS.md`.
- A fact to accept before starting: **a single audio-sized FFT (1,024–4,096 points) is faster on the CPU than on the GPU.** A SIMD CPU FFT of that size takes a few microseconds; launching a GPU kernel costs more than that before any arithmetic happens. The project is designed around this instead of hiding it (see Hard Part 1), and that is what makes it credible to an NVIDIA interviewer.

---

## 1. Scope

### Done means (resume-ready v1)

1. `gpufft`: a small static library containing a batched radix-2 complex FFT written in CUDA (two kernel variants), with a C-style API and tests against a double-precision reference DFT.
2. `bench_fft`: a benchmark that sweeps FFT size and batch size across five implementations (own scalar CPU, PFFFT SIMD CPU, own GPU stage-per-launch, own GPU shared-memory, cuFFT) and reports compute-only and including-transfer times, producing a CSV and a speedup/crossover plot.
3. `viz`: a real-time application that captures system audio, computes a short-time Fourier transform every frame as one GPU batch (multiple overlapping windows × channels), post-processes on the GPU (magnitude, dB, log-frequency bands, time smoothing), writes results directly into OpenGL buffers through CUDA–OpenGL interop, and renders three scenes: log-frequency bars with peak hold, a scrolling spectrogram, and one full-screen shader scene driven by band energies and an onset pulse.
4. Frame rate locked to the display refresh rate with p99 frame time below one refresh interval; an uncapped mode to report raw throughput.
5. End-to-end latency instrumentation: per-stage internal timestamps, a built-in click/flash test mode, and one external measurement with a phone's 240 fps slow-motion camera.
6. README with the benchmark plots, the latency breakdown table, the method for each number, and a demo video.

### Explicitly cut from v1

- Non-power-of-two FFT sizes, real-to-complex optimisation (v1 does a complex FFT with zero imaginary input), multi-GPU.
- Vulkan or Direct3D renderers. Linux/macOS.
- Beat tracking with tempo estimation (v1 has a simple spectral-flux onset pulse only).
- Preset systems, UI panels, audio file playback inside the app (play music in any other app).
- AMD/Intel GPU compute paths.

### Stretch goals (in priority order)

1. Real-to-complex FFT (half the work) and radix-4 stages, each with a measured speedup.
2. Multi-resolution analysis: 512/2048/8192-point transforms in the same frame, combined into one constant-Q-like display.
3. GPU particle scene (10⁶ particles advected by spectrum-driven forces, simulated in CUDA, drawn as points from the same interop buffer).
4. Shader hot-reload and a small ImGui overlay for parameters and live timing graphs.
5. NVIDIA Nsight/NVTX ranges around each stage, with a profiler screenshot in the README.

---

## 2. Tech stack

| Choice | Reason |
|---|---|
| C++20 host code, CUDA C++ kernels | CUDA is the request and the NVIDIA-relevant skill; kernels are plain C-style functions. |
| MSVC (VS 2022) + CUDA Toolkit | CUDA on Windows requires the MSVC host compiler. |
| CMake (`project(... LANGUAGES CXX CUDA)`) + Ninja | First-class CUDA language support; one build description for libraries, app, tests, benchmarks. |
| miniaudio (single header) | WASAPI loopback capture through a plain callback; no audio framework. |
| OpenGL 4.5 core + GLFW + glad | Simplest API with official CUDA interop; direct-state-access calls keep rendering code short. |
| Own radix-2 FFT (CPU and CUDA) | The FFT is the core logic of the project, so it must be code you wrote and can whiteboard. |
| cuFFT (benchmark and tests only) | The vendor-tuned upper bound to compare against; never used in the shipped real-time path. |
| PFFFT (benchmark and CPU path) | A strong SIMD CPU baseline with a permissive licence, so the GPU is not compared against a strawman. |
| doctest | Single-header unit tests. |
| stb_image_write | PNG output for spectrogram dumps in tests and the README. |
| Python + NumPy/Matplotlib (tools only) | Benchmark plots; NumPy FFT as an extra cross-check. |

Rejected: **OpenGL compute shaders** (portable and would work, but CUDA is the stated preference and the skill NVIDIA teams ask about), **Vulkan** (weeks of setup unrelated to the project's point), **Direct3D 11 interop** (works, but more boilerplate than OpenGL for the same result), **FFTW** (GPL and awkward to build on Windows), **using cuFFT in the real-time path** (it would be faster, and nothing would be left to explain; it is the reference instead).

---

## 3. Architecture

```
                         CAPTURE THREAD (miniaudio / WASAPI loopback)
   system audio ──► callback(frames) ──► AudioRing.write()          [lock-free, no allocation]
                                              │  also publishes (totalFrames, QPC) atomically
                                              ▼
 ┌──────────────────────────── RENDER THREAD (main) ─ once per display frame ───────────────────┐
 │ 1 FrameScheduler: how many new hops H since last frame? (cap at maxBatch; if behind, skip    │
 │                    forward to newest audio rather than queueing)                             │
 │ 2 AudioRing.readSpan → pinned host buffer (contiguous span: N + (H-1)*hop samples/channel)   │
 │ 3 cudaMemcpyAsync host → device                                                              │
 │ 4 GPU analysis (one CUDA stream, all asynchronous):                                          │
 │      k_window_bitrev  : gather H×C overlapping windows, apply Hann, bit-reverse order        │
 │      FFT              : log2(N) butterfly stages (stage or shared-memory variant)            │
 │      k_post           : |X| → dB → log-frequency bands → attack/release smoothing            │
 │                         → writes into MAPPED OpenGL buffers (bands, spectrogram columns)     │
 │ 5 cudaGraphicsUnmapResources                                                                 │
 │ 6 Renderer: glTextureSubImage2D from PBO into ring texture (GPU→GPU), draw active Scene      │
 │ 7 SwapBuffers; LatencyProbe records stage timestamps                                         │
 └──────────────────────────────────────────────────────────────────────────────────────────────┘

 Data never returns to host memory in the real-time path (step 4 → 6 stays on the GPU).
```

Modules and ownership:

| Module | Owns | Depends on |
|---|---|---|
| `audio/` | Capture device, `AudioRing`, capture timestamps | miniaudio |
| `fft_cpu/` | Scalar radix-2 FFT, PFFFT wrapper, reference DFT | — |
| `gpufft/` | CUDA FFT plans, kernels, twiddle and bit-reversal tables | CUDA |
| `analysis/` | `Analyzer` interface with two back ends (`CpuAnalyzer`, `GpuAnalyzer`), window, band map, smoothing | `fft_cpu`, `gpufft` |
| `render/` | GL context, shaders, buffers/textures, CUDA–GL registration, scenes | GLFW, glad, CUDA (interop only) |
| `latency/` | Stage timestamps, statistics, click/flash test mode | — |
| `app/` | Wiring, command-line flags, frame loop | all |

Both analyzers produce the same output layout, so the CPU path is a drop-in reference: tests compare them, and `--cpu` runs the whole app without CUDA.

---

## 4. File and folder layout

```
gpu-visualizer/
├── CMakeLists.txt
├── README.md
├── DESIGN.md
├── src/
│   ├── audio/
│   │   ├── capture.h/.cpp            (miniaudio loopback or mic)
│   │   └── audio_ring.h              (lock-free sample ring)
│   ├── fft_cpu/
│   │   ├── fft_scalar.h/.cpp         (own radix-2)
│   │   ├── fft_pffft.h/.cpp          (wrapper)
│   │   └── dft_reference.h/.cpp      (O(N²), double precision; tests only)
│   ├── gpufft/
│   │   ├── gpufft.h                  (public C-style API)
│   │   ├── gpufft.cu                 (plan management, kernel launches)
│   │   ├── kernels_fft.cuh           (stage + shared-memory kernels)
│   │   └── tables.cu                 (twiddles, bit-reversal, Hann window)
│   ├── analysis/
│   │   ├── analyzer.h                (config, output layout, common interface)
│   │   ├── band_map.h/.cpp           (log-frequency bin edges)
│   │   ├── cpu_analyzer.cpp
│   │   ├── gpu_analyzer.cu
│   │   └── kernels_post.cuh          (magnitude/dB/bands/smoothing)
│   ├── render/
│   │   ├── gl_context.h/.cpp         (GLFW window, vsync, Optimus export)
│   │   ├── interop.h/.cpp            (cudaGraphics register/map/unmap)
│   │   ├── shader.h/.cpp
│   │   ├── scene.h                   (Scene struct of function pointers)
│   │   ├── scene_bars.cpp
│   │   ├── scene_spectrogram.cpp
│   │   └── scene_tunnel.cpp
│   ├── latency/
│   │   ├── probe.h/.cpp
│   │   └── click_test.h/.cpp
│   └── app/main.cpp
├── shaders/                          (bars.vert/.frag, spectrogram.frag, tunnel.frag, fullscreen.vert)
├── tests/
│   ├── test_fft_scalar.cpp
│   ├── test_gpufft.cpp
│   ├── test_band_map.cpp
│   ├── test_analyzers_match.cpp
│   └── test_audio_ring.cpp
├── bench/
│   ├── bench_fft.cpp
│   └── bench_pipeline.cpp            (frame-stage timings, interop vs readback)
├── tools/
│   ├── plot_bench.py
│   └── gen_test_audio.py             (sweeps, clicks, multi-tone WAVs)
├── third_party/                      (miniaudio.h, doctest.h, stb_image_write.h, pffft/, glad/, VERSIONS.md)
└── docs/                             (plots, latency photos, demo GIF)
```

---

## 5. Core data structures and interfaces

### 5.1 Audio ring

```cpp
// src/audio/audio_ring.h
// One writer (capture callback), one reader (render thread). Reader never blocks the writer.
struct AudioRing {
    static constexpr uint32_t kCapacity = 1u << 18;        // frames per channel (~5.4 s at 48 kHz)
    static constexpr int      kChannels = 2;

    float                 data[kChannels][kCapacity];
    std::atomic<uint64_t> framesWritten{0};                // absolute frame counter
    std::atomic<int64_t>  lastWriteQpc{0};                 // QPC at end of the last write
    int                   sampleRate = 48000;              // set once before capture starts

    // Capture thread. De-interleaves into data[], then publishes framesWritten (release).
    void write(const float* interleaved, int frames, int srcChannels) noexcept;

    // Render thread. Copies `count` frames of channel `ch` ending at absolute frame `endFrame`.
    // Returns false if that span has already been overwritten or is not yet written.
    bool readSpan(int ch, uint64_t endFrame, int count, float* dst) const noexcept;
};
```

`readSpan` copies, then re-reads `framesWritten` and fails if the writer has lapped the span during the copy (same idea as a seqlock: optimistic read, then validate).

### 5.2 CPU FFT

```cpp
// src/fft_cpu/fft_scalar.h
struct Complex { float re, im; };

struct FftPlanCpu {
    int n, log2n;
    std::vector<uint32_t> bitrev;     // n entries
    std::vector<Complex>  twiddle;    // n/2 entries: exp(-2πi k / n)
};
FftPlanCpu fft_plan_create(int n);                           // n must be a power of two
void       fft_forward(const FftPlanCpu& p, Complex* data);  // in place, unnormalised
```

### 5.3 GPU FFT library

```cpp
// src/gpufft/gpufft.h
enum GpuFftVariant { GPUFFT_STAGE = 0, GPUFFT_SHARED = 1 };   // SHARED requires n <= 4096

struct GpuFftPlan {            // opaque to callers; fields listed for the implementer
    int n, log2n, maxBatch;
    GpuFftVariant variant;
    float2*   d_twiddle;       // n/2
    uint32_t* d_bitrev;        // n
    float*    d_window;        // n (Hann)
    float2*   d_work;          // maxBatch * n
};

GpuFftPlan* gpufft_create(int n, int maxBatch, GpuFftVariant variant);
void        gpufft_destroy(GpuFftPlan* plan);

// Short-time transform: window b (0 <= b < batch) starts at d_audio[b * hop].
// d_audio must hold n + (batch-1)*hop samples. Result: batch * n complex values in plan->d_work.
// Asynchronous on `stream`; caller synchronises.
void gpufft_stft(GpuFftPlan* plan, const float* d_audio, int hop, int batch, cudaStream_t stream);

// Plain batched complex FFT, in place, for tests and benchmarks.
void gpufft_forward(GpuFftPlan* plan, float2* d_data, int batch, cudaStream_t stream);
```

Kernel signatures:

```cpp
// src/gpufft/kernels_fft.cuh
// Load: out[b*n + bitrev[i]] = (audio[b*hop + i] * window[i], 0)
__global__ void k_window_bitrev(const float* audio, const float* window, const uint32_t* bitrev,
                                float2* out, int n, int hop, int batch);

// One butterfly stage for all transforms. One thread per butterfly: batch * n/2 threads.
//   half = 2^s (distance between butterfly partners), twStride = n / (2*half)
//   t = global thread index;  b = t / (n/2);  j = t % (n/2)
//   group = j / half;  k = j % half           (use shifts/masks: all powers of two)
//   i0 = b*n + group*2*half + k;  i1 = i0 + half
//   w  = twiddle[k * twStride]
//   u = data[i0]; v = w * data[i1];  data[i0] = u + v;  data[i1] = u - v
__global__ void k_fft_stage(float2* data, const float2* twiddle, int n, int log2n, int s, int batch);

// Whole transform for one batch element per thread block, in shared memory (n <= 4096).
// Block copies its n values into shared memory, runs all log2n stages with __syncthreads()
// between stages, copies back. gridDim.x = batch.
__global__ void k_fft_shared(float2* data, const float2* twiddle, int n, int log2n);
```

### 5.4 Analysis

```cpp
// src/analysis/analyzer.h
struct AnalysisConfig {
    int   fftSize     = 2048;
    int   hop         = 64;         // samples between successive spectrogram columns
    int   channels    = 2;
    int   maxHops     = 32;         // per frame; batch = hops * channels
    int   numBands    = 96;         // log-spaced, 30 Hz .. 18 kHz
    float minDb       = -80.0f;
    float maxDb       = 0.0f;
    float attackSec   = 0.005f;     // smoothing time constants in seconds, not per-frame factors
    float releaseSec  = 0.150f;
};

struct BandMap {                    // band i covers FFT bins [binStart[i], binStart[i+1])
    int numBands;
    std::vector<int> binStart;      // numBands + 1 entries, strictly increasing
};
BandMap band_map_create(int fftSize, int sampleRate, int numBands, float fMin, float fMax);

struct FrameInput {
    uint64_t endFrame;              // absolute index one past the newest sample used
    int      hops;                  // H: number of new columns this frame (1..maxHops)
};

// Output layout (identical for CPU and GPU back ends):
//   columns : hops * numBands floats in [0,1], column-major, mono mix (L+R)/2, oldest hop first
//   bands   : numBands floats in [0,1], smoothed state after the newest hop
//   features: 8 floats {bass, lowMid, highMid, treble, rms, flux, onsetPulse, reserved}
struct AnalysisTargets {            // host pointers (CPU) or mapped device pointers (GPU)
    float* columns;
    float* bands;
    float* features;
};

struct Analyzer {                   // "interface" as a struct of function pointers + state
    void* self;
    void (*run)(void* self, const AudioRing& ring, const FrameInput& in, const AnalysisTargets& out);
    void (*destroy)(void* self);
};
Analyzer cpu_analyzer_create(const AnalysisConfig& cfg, int sampleRate);
Analyzer gpu_analyzer_create(const AnalysisConfig& cfg, int sampleRate);
```

```cpp
// src/analysis/kernels_post.cuh
// One thread per band. Each thread loops over the H hops in time order so that the
// attack/release smoother is applied sequentially: state[b] carries across frames.
//   power = mean over bins in band of |X|^2, averaged over channels
//   db    = 10*log10(power * norm + 1e-12);  x = saturate((db - minDb) / (maxDb - minDb))
//   coef  = (x > y) ? attackCoef : releaseCoef;  y += coef * (x - y)     // per hop
__global__ void k_post(const float2* spec, int n, int hops, int channels,
                       const int* binStart, int numBands,
                       float norm, float minDb, float maxDb, float attackCoef, float releaseCoef,
                       float* state, float* outColumns, float* outBands);

// Reduces bands to the 8 scene features; flux = sum of positive band increases between hops.
__global__ void k_features(const float* columns, int hops, int numBands,
                           float* prevColumn, float* outFeatures);
```

`attackCoef = 1 − exp(−hopSeconds / attackSec)`: smoothing is defined per hop of audio time, so visuals behave identically at 60 fps and 165 fps.

### 5.5 Rendering and interop

```cpp
// src/render/interop.h
struct InteropBuffer {
    GLuint                 glBuffer;      // created with glCreateBuffers + glNamedBufferStorage
    cudaGraphicsResource*  resource;      // from cudaGraphicsGLRegisterBuffer(..., WriteDiscard)
    size_t                 bytes;
};
InteropBuffer interop_create(size_t bytes);
void          interop_destroy(InteropBuffer& b);

struct MappedTargets { AnalysisTargets t; };
// Maps all three buffers in one call on `stream` and returns device pointers.
MappedTargets interop_map(InteropBuffer& columns, InteropBuffer& bands, InteropBuffer& features,
                          cudaStream_t stream);
void          interop_unmap(InteropBuffer& columns, InteropBuffer& bands, InteropBuffer& features,
                            cudaStream_t stream);
```

```cpp
// src/render/scene.h
struct FrameData {
    GLuint bandsBuffer;          // bound as a shader storage buffer: float bands[numBands]
    GLuint featuresBuffer;       // shader storage buffer: float features[8]
    GLuint spectrogramTex;       // R32F, width = history columns, height = numBands, used as a ring
    int    spectrogramHead;      // column index of the newest data
    int    numBands, width, height;
    float  timeSec;
};
struct Scene {
    const char* name;
    void (*init)(void);
    void (*draw)(const FrameData& f);
    void (*shutdown)(void);
};
extern const Scene kSceneBars, kSceneSpectrogram, kSceneTunnel;
```

Spectrogram update each frame: the `columns` interop buffer is bound as a pixel-unpack buffer and `glTextureSubImage2D` copies the H new columns into the ring texture at `spectrogramHead` (two calls when wrapping). This is a GPU-to-GPU copy. The fragment shader offsets its lookup by `spectrogramHead` so nothing is ever scrolled in memory.

```cpp
// src/render/gl_context.cpp — forces the NVIDIA GPU on hybrid-graphics laptops
extern "C" { __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001; }
```

### 5.6 Latency probe

```cpp
// src/latency/probe.h
enum Stage { ST_CAPTURE, ST_FRAME_START, ST_UPLOADED, ST_GPU_DONE, ST_DRAW_SUBMITTED, ST_SWAP_RETURNED, ST_COUNT };

struct FrameTrace { int64_t qpc[ST_COUNT]; uint64_t endFrame; int hops; };

struct LatencyProbe {
    static constexpr int kHistory = 4096;
    FrameTrace history[kHistory];
    int        head = 0;
    void record(const FrameTrace& t);
    void summarize(FILE* out) const;       // per-stage mean / p50 / p99 in ms
};
```

`ST_CAPTURE` is the capture time of the newest sample in the frame's window, derived from `(framesWritten, lastWriteQpc)`. `ST_GPU_DONE` comes from a `cudaStreamSynchronize` placed only in `--trace` mode, since synchronising every frame would itself change the timing.

---

## 6. The hard parts

### Hard part 1 — Making the GPU earn its place, and saying so honestly

**Problem.** One 2,048-point FFT per frame is roughly 20,000 multiply-adds. A CPU does that in microseconds. A GPU pays for a host-to-device copy, a kernel launch (several microseconds each, and a stage-per-launch FFT needs eleven), and scheduling before doing any work. A naive "FFT on the GPU" visualizer is slower than its CPU version, and an NVIDIA interviewer will know that.

**Approach.** Three decisions:

1. **Batch.** Every frame computes all hops that arrived since the previous frame, for both channels, as a single batched transform. With hop = 64 at 48 kHz and a 144 Hz display that is ~5 columns × 2 channels per frame; the config scales to hop = 8 and N = 16,384 (hundreds of transforms per frame) for the dense mode. Batching amortises launch overhead across transforms, which is the main GPU lesson of the project.
2. **Keep results on the GPU.** Post-processing runs in CUDA and writes into buffers OpenGL already owns. The CPU path must compute and then upload a texture every frame; the GPU path uploads only raw audio (a few kilobytes) and never reads back.
3. **Publish the crossover.** `bench_fft` sweeps N × batch and plots where each GPU variant overtakes PFFFT, with and without transfer time. The README states plainly: "for one small FFT the CPU wins by [X]×; the GPU wins beyond a batch of [B] at N = [N]; whole-song offline spectrogram ([K] transforms) is [Y]× faster on the GPU." Reporting the losing region is the selling point.

**Rejected.**
- *One FFT per frame on the GPU with a headline speedup against a naive CPU FFT*: the common student version; the comparison is not fair and does not survive questioning.
- *Moving the FFT to the CPU and using the GPU only for rendering*: the pragmatic production answer for small workloads, and worth saying in an interview, but it removes the CUDA content this project exists to demonstrate.

### Hard part 2 — Writing a correct, reasonably fast FFT kernel

**Problem.** The iterative radix-2 FFT has log₂N stages; each stage's butterflies are independent of each other but depend on the previous stage. Indexing errors produce output that looks plausible and is wrong. Performance depends on memory access pattern and launch count.

**Approach.** Build it in three steps, each verified against the previous one:

1. **Scalar CPU version** (bit-reversal permutation, then stages). Verified against an O(N²) double-precision DFT. This is the algorithm you learn and can write on a whiteboard.
2. **`GPUFFT_STAGE`**: the same loops with the two inner loops replaced by one thread per butterfly; one kernel launch per stage; data in global memory. Easy to prove correct because it maps one-to-one onto the CPU code. The input load kernel does windowing and bit-reversal in a single pass (a scatter), so there is no separate permutation step.
3. **`GPUFFT_SHARED`**: one thread block per transform; the block copies its N values into shared memory (N ≤ 4,096 → 32 KB, inside the default 48 KB limit), runs all stages with `__syncthreads()` between them, and writes back. One launch instead of log₂N, and all butterfly traffic stays in on-chip memory.

Twiddle factors come from a precomputed table (computing `sin`/`cos` per butterfly is slow and less accurate). Compare both variants to cuFFT and report the ratio; expect cuFFT to win, and be ready to explain why (higher radix, real-input transforms, tuned memory layouts).

**Rejected.**
- *Recursive FFT*: no recursion on the GPU, and poor memory behaviour on the CPU.
- *Starting with radix-4 or split-radix*: fewer stages and faster, but much easier to get wrong; listed as a stretch optimisation with a measured gain.
- *One thread per output bin computing a full DFT sum*: trivially parallel and O(N²); only defensible for tiny N.

### Hard part 3 — Zero-copy CUDA–OpenGL interop on a hybrid-graphics laptop

**Problem.** CUDA and OpenGL have separate views of GPU memory. Sharing requires registering GL buffers with CUDA and mapping them around each use, with strict ordering (a buffer must not be used by GL while mapped). On a laptop with integrated + NVIDIA graphics, Windows may create the OpenGL context on the integrated GPU, in which case registration fails or silently falls back to copies.

**Approach.**
- Export `NvOptimusEnablement` (shown in §5.5) and verify at start-up that `glGetString(GL_RENDERER)` names the NVIDIA GPU; exit with a clear message otherwise.
- Register each buffer once at start-up with the write-discard flag. Per frame: map all three in one call → launch kernels → unmap → only then issue GL calls that touch them.
- Build the pipeline first with an explicit readback path (device → host → `glNamedBufferSubData`) and keep it behind `--readback`. It is the debugging fallback and the baseline for the "interop saves [X] ms per frame" measurement.
- If your Legion offers a dGPU-only (MUX) display mode, run final benchmarks in it and say so; in hybrid mode each finished frame is copied to the integrated GPU for display, which adds latency you do not control.

**Rejected.**
- *Readback every frame as the main design*: simplest, but it stalls the pipeline (a synchronous device-to-host copy forces the CPU to wait for the GPU) and discards the main advantage.
- *Registering a texture directly (`cudaGraphicsGLRegisterImage`) and writing it through a CUDA array*: workable, but buffer registration gives plain device pointers that kernels write like any array, which is simpler to teach and debug.

### Hard part 4 — Low and *measured* audio-to-screen latency

**Problem.** Latency accumulates from stages that are easy to overlook: loopback capture delivers audio in packets (typically 10 ms); an analysis window of N samples responds to an event only as it moves into the window (a 2,048-sample window is 43 ms long); frames wait for vsync; the display adds its own delay. Queues between stages can silently grow and add unbounded delay.

**Approach.**
- **No queue of work.** Each frame analyses the newest audio available. If rendering falls behind, older hops are dropped (capped at `maxHops`), never queued.
- **Two window sizes by purpose.** The spectrum display uses N = 2,048 for frequency resolution. The onset pulse that drives flashes uses spectral flux between consecutive hops (64 samples = 1.3 ms apart), so transient response is governed by the hop, not the full window.
- **Measure three ways and label each.**
  1. *Internal stage trace* (`--trace`): per-frame QPC timestamps for the stages in §5.6, giving a breakdown table.
  2. *Click test* (`--latency-test`): the app plays a click once per second through the default output and flashes the screen white on the first frame whose newest hop contains it. Internal number: capture timestamp of the click → swap returned.
  3. *External ground truth*: film the screen with a phone at 240 fps with the speaker audible; the offset between the click on the audio track and the first white frame is the perceived audio-to-photon delay, resolution about ±4 ms. Report the median of 10 clicks.
- State the definition next to each number: "capture-to-swap" (software) versus "sound-to-photon" (camera).

**Rejected.**
- *Quoting frame time as latency*: frame time is one component of five.
- *Disabling vsync as the default*: reduces latency slightly, causes tearing, and makes the frame rate figure meaningless; offered as `--no-vsync` and reported separately.
- *Running analysis on a third thread at a fixed rate*: decouples analysis from display but adds a hand-off and up to one extra frame of delay; with a GPU pipeline measured in fractions of a millisecond there is nothing to gain.

---

## 7. Milestones

| # | Step | Pass/fail check |
|---|---|---|
| M0 | Toolchain: CMake project with CUDA language enabled; a SAXPY kernel; print GPU name and CUDA version; doctest wired up. | Program prints the NVIDIA GPU and correct SAXPY results; `ctest` green. |
| M1 | Reference DFT and scalar CPU FFT. | For N = 8…65,536: max relative error vs reference < 1e-4; impulse → flat spectrum; sine at bin k → peak at bin k; Parseval holds within 1e-3. |
| M2 | PFFFT wrapper with the same interface. | Matches scalar FFT within 1e-4 on random input. |
| M3 | `GPUFFT_STAGE`: tables, load kernel, stage kernel, `gpufft_forward` and `gpufft_stft`. | Matches CPU FFT within 1e-4 for N = 256…65,536 and batch = 1, 7, 64, 1,000; STFT windows start at the right offsets (test with a ramp signal). |
| M4 | `bench_fft` with CPU scalar, PFFFT, GPU stage, cuFFT; CSV output; `plot_bench.py`. | Plots generated; timings stable within ±5% across three runs; GPU timings bracketed by synchronisation and exclude the first (warm-up) call. |
| M5 | `GPUFFT_SHARED` variant added to tests and benchmark. | Same correctness tests pass; faster than the stage variant for N ≤ 4,096 at batch ≥ 16 (if not, find out why before continuing). |
| M6 | Loopback capture into `AudioRing`; utility that dumps 5 s to WAV. | The WAV plays back as the captured music without clicks; capture handles the device's native sample rate and channel count; silence (nothing playing) does not hang the app. |
| M7 | GLFW/OpenGL window on the NVIDIA GPU; `CpuAnalyzer`; bars scene. | Bars follow music; `GL_RENDERER` shows NVIDIA; a 1 kHz test tone lights the band containing 1 kHz and no other above −40 dB. |
| M8 | `GpuAnalyzer` with readback path (`--readback`). | `test_analyzers_match`: CPU and GPU outputs differ by < 0.01 (on the 0–1 scale) on three test WAVs; app looks identical in both modes. |
| M9 | CUDA–OpenGL interop: registered buffers, map/unmap, no host round trip. | Visual output identical to M8; `bench_pipeline` shows per-frame time for interop vs readback; no CUDA or GL errors over 10 minutes. |
| M10 | Spectrogram ring texture + scene; smoothing defined in seconds. | A 20 Hz–20 kHz log sweep draws a straight diagonal line; scroll speed and decay look the same at 60 Hz and at full refresh rate. |
| M11 | Features kernel, onset pulse, tunnel scene, scene switching (keys 1–3). | A 120 BPM click track produces exactly one pulse per click, no doubles, over 60 s. |
| M12 | Latency probe, `--trace`, `--latency-test`, phone measurement. | Latency table in README with all three methods; internal click-test figure and camera figure differ by an amount you can explain (output device latency + display). |
| M13 | Frame statistics (fps, p50/p99 frame time, dropped hops), uncapped mode, 30-minute stability run. | p99 frame time < one refresh interval with vsync on; no growth in memory or dropped-hop count over 30 minutes. |
| M14 | README, plots, demo video, architecture diagram. | A reader can reproduce every number with a listed command. |

---

## 8. Testing and measurement

### Correctness

- **FFT**: reference DFT comparison; analytic cases (impulse, DC, single bin, two-tone); linearity (FFT(a+b) = FFT(a)+FFT(b)); Parseval; GPU vs CPU element-wise error; GPU vs cuFFT.
- **Batching**: batch elements must not interfere (transform batch of distinct signals, compare each with its single transform); odd batch sizes; batch = maxBatch.
- **STFT framing**: ramp input verifies each window's start offset and the Hann window values.
- **Band map**: edges strictly increasing, cover [fMin, fMax], every band has at least one bin.
- **Analyzer equivalence**: CPU and GPU back ends on recorded WAVs.
- **End-to-end image tests**: feed synthetic audio through the analyzer offline, dump the spectrogram as PNG, and assert peak positions (sweep is a line; two tones are two rows).
- **Audio ring**: two-thread stress; reader validation rejects lapped spans.
- **Error checking**: every CUDA call checked through a macro that reports file/line; an OpenGL debug callback enabled in debug builds.

### Numbers for the README

| Metric | How measured |
|---|---|
| FFT time per transform vs N and batch, five implementations | `bench_fft`, median of 50 runs after warm-up, compute-only and with transfers. |
| Crossover batch size where GPU beats PFFFT, per N | From the sweep; shown as a line on the speedup heat map. |
| Own GPU FFT vs cuFFT ratio | Same sweep. |
| Whole-song spectrogram (4 minutes, hop 64, N = 4,096): CPU vs GPU seconds | `bench_fft --file song.wav`. |
| Per-frame stage times (upload, GPU analysis, draw, swap) | `bench_pipeline` / `--trace`, mean and p99. |
| Interop vs readback per-frame cost | `bench_pipeline`. |
| Frame rate: vsync (p50/p99 frame time) and uncapped fps | In-app statistics over 5 minutes at 1080p and native resolution. |
| Latency: capture-to-swap (internal), click-test (internal), sound-to-photon (camera) | §6 Hard Part 4. |
| GPU utilisation and memory | `nvidia-smi` during a run. |

State GPU model, driver version, CUDA version, display mode (hybrid or dGPU-only), resolution and refresh rate beside every table.

---

## 9. Pitfalls

1. **Timing asynchronous GPU work.** Kernel launches return immediately. A timer stopped without `cudaStreamSynchronize` (or CUDA events) measures only launch overhead and yields absurd speedups.
2. **Including the first call.** The first kernel launch pays for context creation and code loading. Warm up, then measure.
3. **Comparing against a weak CPU baseline** (unoptimised build, recursive FFT, or `std::complex` in debug mode). Use Release and PFFFT.
4. **OpenGL context on the integrated GPU.** Symptom: interop registration fails or performance is poor. Check the renderer string.
5. **Loopback capture stalls during silence.** WASAPI loopback delivers no packets when nothing is rendering. Advance time from the wall clock and treat missing data as zeros, or the visuals freeze on the last frame.
6. **Assuming 48 kHz stereo float.** Loopback uses the output device's mix format. Read the real rate and channel count from the device and derive band edges from it.
7. **Using a mapped buffer from OpenGL**, or forgetting to unmap. Undefined behaviour that often appears to work on one driver.
8. **Shared-memory overflow** when N > 4,096 in the shared variant. Validate in `gpufft_create`.
9. **Integer division and modulo in kernels.** All sizes are powers of two; use shifts and masks. Watch for 32-bit overflow in `b * n` at large batches.
10. **Bit-reversal table built for the wrong N**, or applied twice.
11. **Forgetting normalisation.** Divide magnitude by the window's coherent gain (sum of window values) so a full-scale sine reads 0 dB; otherwise levels change with N.
12. **`log10(0)`** producing −inf/NaN that propagates through smoothing. Add a small floor.
13. **Per-frame smoothing constants.** A decay of "0.9 per frame" is twice as fast at 144 Hz as at 72 Hz. Define time constants in seconds and apply per hop.
14. **Letting work queue up** when a frame is slow, so latency grows without bound.
15. **Linear frequency axis.** Half the screen ends up above 12 kHz where music has little energy. Use log-spaced bands.
16. **Vsync hiding or faking performance.** "144 fps" under vsync says only that frames take less than 6.9 ms. Report frame-time percentiles and the uncapped figure.
17. **Per-frame allocations** (`std::vector` resize, `cudaMalloc`, texture reallocation). Allocate everything at start-up.
18. **Blocking the capture callback** with a mutex shared with the render thread.

---

## 10. Handoff

### Give to the strongest model

- `kernels_fft.cuh`: stage kernel indexing and the shared-memory kernel (synchronisation points, thread-to-butterfly assignment).
- `gpu_analyzer.cu` and `interop.cpp`: stream ordering, map/unmap lifecycle, pinned-memory upload.
- `k_post` (sequential smoothing inside a parallel kernel, normalisation, band reduction).
- `bench_fft.cpp` methodology: synchronisation, warm-up, fair inclusion of transfers, statistical treatment.
- `AudioRing::readSpan` validation logic and the silence handling in capture.
- Latency probe design and the click test (deciding exactly which timestamp belongs to which sample).
- Final review of all CUDA code for missing error checks and unsynchronised timing.

### Routine; give to a cheaper model

- CMake and third-party setup, doctest scaffolding.
- Reference DFT, scalar CPU FFT, PFFFT wrapper, band map.
- miniaudio capture wrapper, WAV dump utility, `gen_test_audio.py`.
- GLFW/glad window, shader loader, the three scenes and their GLSL.
- `CpuAnalyzer` (it follows the output layout in §5.4 exactly).
- Plot scripts, statistics printing, README.

Instruction to give every implementing model: "Implement milestone M*n* from DESIGN.md. Keep the interfaces in §5. Check every CUDA return code. Finish by running the milestone's pass/fail check and reporting the measured result."

---

## 11. Learning guide

### Concepts to understand

1. **The DFT and FFT**: what a frequency bin is; bin spacing = sampleRate / N; why radix-2 Cooley–Tukey is O(N log N); bit-reversal; the butterfly; twiddle factors.
2. **STFT**: windowing and why (spectral leakage), Hann window, hop size, overlap, the time–frequency resolution trade-off.
3. **dB scale, log-frequency perception**, band energy, spectral flux as an onset measure.
4. **GPU execution model**: threads, blocks, grids; global vs shared memory; `__syncthreads()`; why launch overhead and memory traffic dominate small problems; occupancy in broad terms.
5. **Host–device transfers**: pageable vs pinned memory, asynchronous copies, streams, why readback stalls the pipeline.
6. **Asynchronous timing**: what a kernel launch returns; how to time GPU work correctly.
7. **CUDA–OpenGL interop**: registration, map/unmap, ownership rules.
8. **Rendering basics**: vertex/fragment shaders, textures, shader storage buffers, instancing, vsync and the swap chain.
9. **Lock-free hand-off** between the capture thread and the render thread; optimistic read with validation.
10. **Latency budgeting**: packet period, window length, frame interval, display; internal vs external measurement.
11. **Amdahl's law and crossover analysis**: when parallel hardware helps and when overhead dominates.
12. **Hybrid graphics** (integrated + discrete GPU) and its effect on context creation and presentation.

### Likely interview questions

- Explain how your FFT kernel maps butterflies to threads. Why is a stage safe to run in parallel?
- For one 2,048-point FFT, is your GPU version faster than the CPU? Why not? Where is the crossover and what determines it?
- Why is cuFFT faster than yours? What would you do next to close the gap?
- What is the difference between your two kernel variants, and why does shared memory help?
- How did you time GPU code? What mistakes are easy to make?
- What does pinned memory do? What is a CUDA stream?
- How do the FFT results get to the screen? What does "zero-copy" mean here, and how much did it save?
- What is your end-to-end latency and how did you measure it? What dominates it? How would you reduce it?
- What happens if a frame takes too long? Does latency accumulate?
- Why a Hann window? What happens without a window?
- Your visuals are driven by a 43 ms window; how do you get responsive beat flashes?
- How do you know the GPU output is correct?
- What would change for a 4K display or a much larger FFT workload?

---

## 12. Resume angle

**What makes it stand out.** Typical student visualizers use a library FFT on the CPU and draw bars. The ones that mention a GPU usually move one small FFT there and claim a speedup that does not hold up. This project has a hand-written batched CUDA FFT in two variants, compared against both a SIMD CPU library and cuFFT across a size × batch sweep, with the crossover point published; a pipeline whose data stays in GPU memory from analysis through rendering; and latency measured with a camera, not inferred from frame rate. For NVIDIA specifically, it shows you understand *when* a GPU helps, which is the thing they probe.

**Draft bullets** (replace bracketed values with measured ones):

- Built a real-time audio visualizer in C++/CUDA/OpenGL that captures system audio (WASAPI loopback), computes batched STFTs on the GPU and renders at [144] fps (p99 frame time [X] ms) with [Y] ms measured sound-to-photon latency.
- Implemented a batched radix-2 FFT in CUDA (global-memory and shared-memory variants); benchmarked against PFFFT (SIMD CPU) and cuFFT across N = 2⁸–2¹⁶ and batch 1–4,096, identifying the CPU/GPU crossover at batch [B] and reaching [Z]× over CPU on a [K]-transform workload ([R]% of cuFFT throughput).
- Eliminated per-frame GPU→CPU readback using CUDA–OpenGL interop, cutting per-frame pipeline time from [A] ms to [B] ms; validated GPU output against a CPU reference path to within [1e-4] relative error.
