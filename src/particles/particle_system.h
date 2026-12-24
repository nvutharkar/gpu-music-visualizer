#pragma once

#include "particles/particle_params.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

// Host-side SoA layout shared by both the sphere initializer and the multithreaded CPU version.
struct ParticleSoAHost {
    int count = 0;
    std::vector<float> posX, posY, posZ;
    std::vector<float> velX, velY, velZ;
    std::vector<float> homeX, homeY, homeZ;
    std::vector<float> seed;
};

// Deterministic 3D audio-reactive sphere generator (crisp outer shell + throbbing core + halo).
ParticleSoAHost particles_generate_sphere(int count, const ParticleParams& params, uint32_t rngSeed = 42);

// GPU-resident particle system (SoA physics buffers + GPU audio state).
// Writes final ParticleVertex records directly into a caller-supplied device/interop VBO pointer.
struct GpuParticleSystem {
    int count = 0;
    ParticleParams params{};

    float* d_posX = nullptr;
    float* d_posY = nullptr;
    float* d_posZ = nullptr;
    float* d_velX = nullptr;
    float* d_velY = nullptr;
    float* d_velZ = nullptr;
    float* d_homeX = nullptr;
    float* d_homeY = nullptr;
    float* d_homeZ = nullptr;
    float* d_seed = nullptr;

    ParticleAudioState* d_audioState = nullptr;
};

void gpu_particles_create(GpuParticleSystem& sys, const ParticleSoAHost& initial,
                          const ParticleParams& params);
void gpu_particles_destroy(GpuParticleSystem& sys);

// Advances particles by `dt` (clamped to params.maxDt) directly on `stream`.
// Reads BOTH `d_features[8]` AND `d_bands[numBands]` directly from GPU memory (zero CPU copies!).
void gpu_particles_step(GpuParticleSystem& sys, float dt,
                        const float* d_features, const float* d_bands, int numBands,
                        bool enableAudio, ParticleVertex* d_outVbo, cudaStream_t stream);

// Copies current GPU particle positions back to host (used ONLY by unit/accuracy tests).
void gpu_particles_readback_pos(const GpuParticleSystem& sys,
                                std::vector<float>& x, std::vector<float>& y, std::vector<float>& z);
