#include "particles/particle_system.h"
#include "m0/cuda_check.h"

#include <cmath>
#include <random>

namespace {

constexpr float kTwoPi = 6.28318530718f;

// 1-thread GPU kernel reading Analyzer's d_features[8] directly in device memory
// to update the 8 shockwaves, beat burst, and palette phase without any CPU readback.
__global__ void k_update_audio_state(ParticleAudioState* st, const float* d_features,
                                     ParticleParams params, float dt, int enableAudio) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    st->simTime += dt;
    st->palettePhase += params.paletteDrift * dt;
    if (st->bassCooldown > 0.0f) st->bassCooldown -= dt;

    for (int s = 0; s < ParticleParams::kMaxShockwaves; ++s) {
        if (st->shockStrength[s] > 0.005f) {
            st->shockRadius[s] += params.shockSpeed * dt;
            st->shockStrength[s] *= expf(-params.shockDecay * dt);
        } else {
            st->shockStrength[s] = 0.0f;
        }
    }

    st->beatBurst *= expf(-6.2f * dt);

    if (!enableAudio || !d_features) return;

    const float bass = d_features[0];
    const float onset = d_features[6];

    // Rising-edge bass onset spawns a spherical shockwave (cooldown avoids double rings).
    const float bassDelta = bass - st->prevBass;
    if (bassDelta > params.bassOnsetThresh && bass > 0.25f && st->bassCooldown <= 0.0f) {
        const int h = st->shockHead;
        st->shockRadius[h] = 0.12f;
        st->shockStrength[h] = fminf(1.35f, 0.75f + 0.75f * bass);
        st->shockHead = (h + 1) % ParticleParams::kMaxShockwaves;
        st->bassCooldown = params.bassCooldownSec;
    }

    // Broadband beat onset fires an outward burst and shifts the color palette.
    if (onset > 0.42f && st->prevOnset <= 0.42f) {
        st->beatBurst = fminf(1.15f, st->beatBurst + 0.95f);
        st->palettePhase += params.beatPaletteStep;
    }

    st->prevBass = bass;
    st->prevOnset = onset;
}

__global__ void k_step_particles(int count,
                                 float* posX, float* posY, float* posZ,
                                 float* velX, float* velY, float* velZ,
                                 const float* homeX, const float* homeY, const float* homeZ,
                                 const float* seed,
                                 const ParticleAudioState* st,
                                 const float* d_features,
                                 const float* d_bands,
                                 int numBands,
                                 ParticleParams params,
                                 float dt,
                                 int enableAudio,
                                 ParticleVertex* outVbo) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    ParticleFrameInput in{};
    in.dt = dt;
    in.time = st->simTime;
    in.enableAudio = (enableAudio && d_features != nullptr) ? 1 : 0;
    if (in.enableAudio) {
        in.bass = d_features[0];
        in.mids = 0.5f * (d_features[1] + d_features[2]);
        in.highs = d_features[3];
        in.rms = d_features[4];
    }
    in.beatBurst = st->beatBurst;
    in.palettePhase = st->palettePhase;
    for (int s = 0; s < ParticleParams::kMaxShockwaves; ++s) {
        in.shockRadius[s] = st->shockRadius[s];
        in.shockStrength[s] = st->shockStrength[s];
    }

    const float hx = homeX[i], hy = homeY[i], hz = homeZ[i];

    // Map each particle's latitude on the sphere (0 = equator/bass, 1 = poles/highs)
    // directly to the live 96-band spectrum sitting in GPU memory.
    float bandVal = 0.0f;
    if (in.enableAudio && d_bands && numBands > 0) {
        const float hr = sqrtf(hx * hx + hy * hy + hz * hz + 1e-5f);
        const float lat = fabsf(hy / hr);
        int bIdx = static_cast<int>(lat * static_cast<float>(numBands - 1));
        if (bIdx < 0) bIdx = 0;
        if (bIdx >= numBands) bIdx = numBands - 1;
        bandVal = d_bands[bIdx];
    }

    float px = posX[i], py = posY[i], pz = posZ[i];
    float vx = velX[i], vy = velY[i], vz = velZ[i];
    ParticleVertex v{};

    step_one_particle(px, py, pz, vx, vy, vz,
                      hx, hy, hz, seed[i], bandVal,
                      params, in, v);

    // Store physics position (WITHOUT transient shake!) back into SoA buffers
    // so bass tremor never accumulates into velocity drift.
    posX[i] = px + vx * dt;
    posY[i] = py + vy * dt;
    posZ[i] = pz + vz * dt;
    velX[i] = vx;
    velY[i] = vy;
    velZ[i] = vz;

    // Guard physics state against NaN/Inf.
    if (!(posX[i] == posX[i]) || !(posY[i] == posY[i]) || !(posZ[i] == posZ[i])) {
        posX[i] = hx; posY[i] = hy; posZ[i] = hz;
        velX[i] = 0.0f; velY[i] = 0.0f; velZ[i] = 0.0f;
    }

    if (outVbo) {
        outVbo[i] = v;
    }
}

void alloc_and_upload(float** dst, const std::vector<float>& src) {
    const size_t bytes = src.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(dst, bytes));
    CUDA_CHECK(cudaMemcpy(*dst, src.data(), bytes, cudaMemcpyHostToDevice));
}

} // namespace

ParticleSoAHost particles_generate_sphere(int count, const ParticleParams& params, uint32_t rngSeed) {
    ParticleSoAHost h{};
    h.count = count;
    h.posX.resize(static_cast<size_t>(count));
    h.posY.resize(static_cast<size_t>(count));
    h.posZ.resize(static_cast<size_t>(count));
    h.velX.assign(static_cast<size_t>(count), 0.0f);
    h.velY.assign(static_cast<size_t>(count), 0.0f);
    h.velZ.assign(static_cast<size_t>(count), 0.0f);
    h.homeX.resize(static_cast<size_t>(count));
    h.homeY.resize(static_cast<size_t>(count));
    h.homeZ.resize(static_cast<size_t>(count));
    h.seed.resize(static_cast<size_t>(count));

    std::mt19937 rng(rngSeed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    const float R = params.sphereRadius;

    for (int i = 0; i < count; ++i) {
        // Uniform random direction on the unit sphere (no polar bunching).
        const float cosT = 2.0f * u01(rng) - 1.0f;
        const float sinT = std::sqrt(std::max(0.0f, 1.0f - cosT * cosT));
        const float phi = kTwoPi * u01(rng);
        const float dx = sinT * std::cos(phi);
        const float dy = cosT;
        const float dz = sinT * std::sin(phi);

        const float pick = u01(rng);
        float r = R;
        if (pick < 0.72f) {
            // Crisp main hollow shell: natural rim brightness gives an unmistakable 3D orb.
            r = R * (1.0f + 0.055f * gauss(rng));
        } else if (pick < 0.90f) {
            // Glowing inner bass-throbbing core.
            r = R * 0.42f * std::pow(u01(rng), 0.48f);
        } else {
            // Sparse outer atmospheric corona that lights up with shockwaves and sparkles.
            r = R * (1.12f + 0.36f * std::pow(u01(rng), 0.9f));
        }

        const size_t idx = static_cast<size_t>(i);
        h.posX[idx] = dx * r;  h.posY[idx] = dy * r;  h.posZ[idx] = dz * r;
        h.homeX[idx] = dx * r; h.homeY[idx] = dy * r; h.homeZ[idx] = dz * r;
        h.seed[idx] = u01(rng);
    }

    return h;
}

void gpu_particles_create(GpuParticleSystem& sys, const ParticleSoAHost& initial,
                          const ParticleParams& params) {
    sys = GpuParticleSystem{};
    sys.count = initial.count;
    sys.params = params;

    alloc_and_upload(&sys.d_posX, initial.posX);
    alloc_and_upload(&sys.d_posY, initial.posY);
    alloc_and_upload(&sys.d_posZ, initial.posZ);
    alloc_and_upload(&sys.d_velX, initial.velX);
    alloc_and_upload(&sys.d_velY, initial.velY);
    alloc_and_upload(&sys.d_velZ, initial.velZ);
    alloc_and_upload(&sys.d_homeX, initial.homeX);
    alloc_and_upload(&sys.d_homeY, initial.homeY);
    alloc_and_upload(&sys.d_homeZ, initial.homeZ);
    alloc_and_upload(&sys.d_seed, initial.seed);

    CUDA_CHECK(cudaMalloc(&sys.d_audioState, sizeof(ParticleAudioState)));
    CUDA_CHECK(cudaMemset(sys.d_audioState, 0, sizeof(ParticleAudioState)));
}

void gpu_particles_destroy(GpuParticleSystem& sys) {
    if (sys.d_posX) CUDA_CHECK(cudaFree(sys.d_posX));
    if (sys.d_posY) CUDA_CHECK(cudaFree(sys.d_posY));
    if (sys.d_posZ) CUDA_CHECK(cudaFree(sys.d_posZ));
    if (sys.d_velX) CUDA_CHECK(cudaFree(sys.d_velX));
    if (sys.d_velY) CUDA_CHECK(cudaFree(sys.d_velY));
    if (sys.d_velZ) CUDA_CHECK(cudaFree(sys.d_velZ));
    if (sys.d_homeX) CUDA_CHECK(cudaFree(sys.d_homeX));
    if (sys.d_homeY) CUDA_CHECK(cudaFree(sys.d_homeY));
    if (sys.d_homeZ) CUDA_CHECK(cudaFree(sys.d_homeZ));
    if (sys.d_seed) CUDA_CHECK(cudaFree(sys.d_seed));
    if (sys.d_audioState) CUDA_CHECK(cudaFree(sys.d_audioState));
    sys = GpuParticleSystem{};
}

void gpu_particles_step(GpuParticleSystem& sys, float dt,
                        const float* d_features, const float* d_bands, int numBands,
                        bool enableAudio, ParticleVertex* d_outVbo, cudaStream_t stream) {
    if (sys.count <= 0) return;

    if (dt < 0.0f) dt = 0.0f;
    if (dt > sys.params.maxDt) dt = sys.params.maxDt;

    k_update_audio_state<<<1, 1, 0, stream>>>(
        sys.d_audioState, d_features, sys.params, dt, enableAudio ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());

    constexpr int kBlock = 256;
    const int grid = (sys.count + kBlock - 1) / kBlock;
    k_step_particles<<<grid, kBlock, 0, stream>>>(
        sys.count,
        sys.d_posX, sys.d_posY, sys.d_posZ,
        sys.d_velX, sys.d_velY, sys.d_velZ,
        sys.d_homeX, sys.d_homeY, sys.d_homeZ,
        sys.d_seed,
        sys.d_audioState,
        d_features,
        d_bands,
        numBands,
        sys.params,
        dt,
        enableAudio ? 1 : 0,
        d_outVbo);
    CUDA_CHECK(cudaGetLastError());
}

void gpu_particles_readback_pos(const GpuParticleSystem& sys,
                                std::vector<float>& x, std::vector<float>& y, std::vector<float>& z) {
    const size_t n = static_cast<size_t>(sys.count);
    x.resize(n); y.resize(n); z.resize(n);
    CUDA_CHECK(cudaMemcpy(x.data(), sys.d_posX, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), sys.d_posY, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(z.data(), sys.d_posZ, n * sizeof(float), cudaMemcpyDeviceToHost));
}
