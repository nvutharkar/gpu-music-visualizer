#pragma once

#include "particles/particle_system.h"

// Multithreaded CPU implementation running the exact same step_one_particle() math
// for fair benchmarking and 1-step CPU-vs-GPU correctness checks.
void cpu_particles_step(ParticleSoAHost& state, const ParticleParams& params,
                        const ParticleFrameInput& in,
                        const float* bands, int numBands,
                        ParticleVertex* outVbo, int numThreads = 0);
