cmake_minimum_required(VERSION 3.24)
project(GpuMusicVisualizer LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "native")
endif()

enable_testing()

find_package(CUDAToolkit REQUIRED)

# ---- Third-party libraries ----
# PFFFT (SIMD CPU FFT baseline for M2 and M4)
set(PFFFT_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(PFFFT_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(PFFFT_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
set(INSTALL_PFFFT          OFF CACHE BOOL "" FORCE)
set(PFFFT_USE_TYPE_DOUBLE  OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/pffft)

# GLFW 3.4 (window & OpenGL 4.5 context for M7)
set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL        OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/glfw)

# glad (OpenGL 4.5 Core loader)
add_library(glad STATIC
    third_party/glad/src/glad.c
)
target_include_directories(glad PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/glad/include
)

# ---- M0: toolchain verification library (SAXPY + device info) ----
add_library(m0_saxpy STATIC
    src/m0/saxpy.cu
)
target_include_directories(m0_saxpy PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

add_executable(m0_info
    src/m0/main.cpp
)
target_link_libraries(m0_info PRIVATE m0_saxpy)

add_executable(test_saxpy
    tests/test_saxpy.cpp
)
target_include_directories(test_saxpy PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(test_saxpy PRIVATE m0_saxpy)
add_test(NAME test_saxpy COMMAND test_saxpy)

# ---- M1 + M2: CPU FFT library (reference DFT + your scalar FFT + PFFFT wrapper) ----
add_library(fft_cpu STATIC
    src/fft_cpu/dft_reference.cpp
    src/fft_cpu/fft_scalar.cpp
    src/fft_cpu/fft_pffft.cpp
)
target_include_directories(fft_cpu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pffft/include
)
target_link_libraries(fft_cpu PUBLIC PFFFT::PFFFT)

add_executable(test_fft_scalar
    tests/test_fft_scalar.cpp
)
target_include_directories(test_fft_scalar PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(test_fft_scalar PRIVATE fft_cpu)
add_test(NAME test_fft_scalar COMMAND test_fft_scalar)

add_executable(test_fft_pffft
    tests/test_fft_pffft.cpp
)
target_include_directories(test_fft_pffft PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(test_fft_pffft PRIVATE fft_cpu)
add_test(NAME test_fft_pffft COMMAND test_fft_pffft)

add_executable(fft_dump
    tools/fft_dump.cpp
)
target_link_libraries(fft_dump PRIVATE fft_cpu)

# ---- M6: Audio capture library (lock-free AudioRing + miniaudio loopback/mic) ----
add_library(audio_lib STATIC
    src/audio/capture.cpp
)
target_include_directories(audio_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

add_executable(test_audio_ring
    tests/test_audio_ring.cpp
)
target_include_directories(test_audio_ring PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(test_audio_ring PRIVATE audio_lib)
add_test(NAME test_audio_ring COMMAND test_audio_ring)

add_executable(capture_wav
    tools/capture_wav.cpp
)
target_link_libraries(capture_wav PRIVATE audio_lib)

# ---- M3: GPU FFT static library (tables + your k_window_bitrev & k_fft_stage) ----
add_library(gpufft STATIC
    src/gpufft/tables.cu
    src/gpufft/gpufft.cu
)
target_include_directories(gpufft PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(gpufft PUBLIC CUDA::cudart)

add_executable(test_gpufft
    tests/test_gpufft.cpp
)
target_include_directories(test_gpufft PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(test_gpufft PRIVATE gpufft fft_cpu)
add_test(NAME test_gpufft COMMAND test_gpufft)

# ---- M7 + M8: Analysis (CPU + GPU readback) + OpenGL 4.5 bars visualizer ----
add_library(analysis_lib STATIC
    src/analysis/band_map.cpp
    src/analysis/cpu_analyzer.cpp
    src/analysis/gpu_analyzer.cu
)
target_include_directories(analysis_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(analysis_lib PUBLIC fft_cpu audio_lib gpufft)

add_library(render_lib STATIC
    src/render/gl_context.cpp
    src/render/shader.cpp
    src/render/scene_bars.cpp
    src/render/scene_spectrogram.cpp
    src/render/scene_tunnel.cpp
    src/render/scene_particles.cpp
    src/render/interop.cpp
    src/latency/probe.cpp
    src/latency/click_test.cpp
)
target_include_directories(render_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(render_lib PUBLIC glad glfw gpufft audio_lib)

# ---- 3D Particle System (CUDA simulation + multithreaded CPU comparison) ----
add_library(particles_lib STATIC
    src/particles/particle_system.cu
    src/particles/particle_cpu.cpp
)
target_include_directories(particles_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(particles_lib PUBLIC CUDA::cudart)

add_executable(viz
    src/app/main.cpp
)
target_link_libraries(viz PRIVATE analysis_lib render_lib particles_lib)

add_executable(test_band_map
    tests/test_band_map.cpp
)
target_include_directories(test_band_map PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(test_band_map PRIVATE analysis_lib)
add_test(NAME test_band_map COMMAND test_band_map)

add_executable(test_analyzers_match
    tests/test_analyzers_match.cpp
)
target_include_directories(test_analyzers_match PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(test_analyzers_match PRIVATE analysis_lib)
add_test(NAME test_analyzers_match COMMAND test_analyzers_match)

add_executable(test_scenes_m10_m11
    tests/test_scenes_m10_m11.cpp
)
target_include_directories(test_scenes_m10_m11 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(test_scenes_m10_m11 PRIVATE analysis_lib)
add_test(NAME test_scenes_m10_m11 COMMAND test_scenes_m10_m11)

# ---- M4: FFT benchmark (scalar CPU, PFFFT, GPU stage, cuFFT) ----
add_executable(bench_fft
    bench/bench_fft.cpp
)
target_include_directories(bench_fft PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(bench_fft PRIVATE gpufft fft_cpu CUDA::cufft)

# ---- M9: Pipeline benchmark (CUDA-GL interop vs readback) ----
add_executable(bench_pipeline
    bench/bench_pipeline.cpp
)
target_link_libraries(bench_pipeline PRIVATE analysis_lib render_lib)

# ---- 3D Particle benchmark (multithreaded CPU vs CUDA, 10k..4M) ----
add_executable(bench_particles
    bench/bench_particles.cpp
)
target_link_libraries(bench_particles PRIVATE particles_lib)
