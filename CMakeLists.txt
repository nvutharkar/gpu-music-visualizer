cmake_minimum_required(VERSION 3.24)
project(GpuMusicVisualizer LANGUAGES CXX CUDA)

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

# M0 toolchain verification library (SAXPY kernel + device info)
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

# M1 CPU FFT library (reference DFT + your scalar radix-2 FFT)
add_library(fft_cpu STATIC
    src/fft_cpu/dft_reference.cpp
    src/fft_cpu/fft_scalar.cpp
)
target_include_directories(fft_cpu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

add_executable(test_fft_scalar
    tests/test_fft_scalar.cpp
)
target_include_directories(test_fft_scalar PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(test_fft_scalar PRIVATE fft_cpu)

add_test(NAME test_fft_scalar COMMAND test_fft_scalar)

# Helper binary for cross-checking N > 4096 against NumPy
add_executable(fft_dump
    tools/fft_dump.cpp
)
target_link_libraries(fft_dump PRIVATE fft_cpu)
