#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define PV_HD __host__ __device__ __forceinline__
#else
#define PV_HD inline
#endif

// Interleaved OpenGL vertex written directly by CUDA via interop (32 bytes per particle).
// Keeping pos+size and RGBA color together lets GL draw all particles in one VBO bind.
struct alignas(16) ParticleVertex {
    float x, y, z, size;
    float r, g, b, a;
};

// All simulation and audio-mapping tuning constants live in one struct
// so tweaking the feel never requires hunting across kernels or shaders.
struct ParticleParams {
    static constexpr int kMaxShockwaves = 8;

    // Shape & lifetime
    float sphereRadius     = 4.2f;
    float maxDt            = 1.0f / 30.0f;  // prevent Euler blow-up after stalls/alt-tab
    float maxSpeed         = 26.0f;         // high ceiling so drops feel explosive, still NaN-safe

    // Core forces (semi-implicit Euler)
    float springBase       = 2.15f;         // snappy pull home so beats rebound crisply
    float dragRate         = 2.65f;         // keeps wild bursts tight instead of drifting forever
    float curlFreq         = 0.55f;         // spatial scale of curl-noise eddies
    float curlBase         = 0.14f;         // silky calm drift during silence / ambient intros
    float curlMidGain      = 6.80f;         // dramatic swirling turbulence driven by mids
    float swirlBase        = 0.08f;         // slow idle rotation
    float swirlMidGain     = 2.40f;         // faster plasma spin during energetic sections

    // Direct visual reactivity (zero-lag response on every frame)
    float bassExpand       = 1.55f;         // whole-sphere radial swell on bass
    float bassShakeAmp     = 0.34f;         // high-frequency shake across ALL particles on bass^2
    float bassShakeFreq    = 46.0f;         // rapid thrum oscillation speed (rad/s)
    float bandDisplace     = 2.25f;         // local surface spike displacement from 96-band spectrum
    float rmsEnergyGain    = 1.35f;         // overall loudness scales brightness & intensity

    // Shockwaves & beats
    float shockSpeed       = 10.5f;         // radial expansion speed of bass shockwaves
    float shockWidth       = 0.72f;         // thick, unmistakable glowing wave shell
    float shockForce       = 24.0f;         // strong outward kick applied inside a shockwave shell
    float shockDecay       = 0.72f;         // strength decay per second
    float shockGlow        = 1.85f;         // white-hot crest boost on particles hit by a wave
    float bassOnsetThresh  = 0.065f;        // sensitive rising edge so kick drums pop reliably
    float bassCooldownSec  = 0.17f;         // allows fast EDM/rock kicks without double-spawning
    float beatBurstForce   = 18.0f;         // outward explosion across all particles on beats
    float beatPaletteStep  = 0.16f;         // clear color shift on every strong beat
    float paletteDrift     = 0.018f;        // slow drift in calm tracks

    // Sparkle & rendering brightness (calibrated for 1M additive particles)
    float sparkleThreshold = 0.72f;         // top 28% twinkle sharply with highs
    float sparkleGain      = 3.25f;
    float baseAlpha        = 0.062f;        // low per-particle alpha avoids white blowout
    float basePointSize    = 0.95f;
    float audioPointScale  = 0.95f;
    float bloomThreshold   = 0.62f;
    float bloomIntensity   = 0.92f;
};

// GPU-resident state updated from d_features each frame by a 1-thread kernel.
// Keeping this on the GPU avoids reading audio features back to the CPU.
struct ParticleAudioState {
    float shockRadius[ParticleParams::kMaxShockwaves];
    float shockStrength[ParticleParams::kMaxShockwaves];
    int   shockHead;
    float prevBass;
    float prevOnset;
    float bassCooldown;
    float beatBurst;
    float palettePhase;
    float simTime;
};

// Compact uniform snapshot read identically by every particle thread (and CPU thread).
struct ParticleFrameInput {
    float dt;
    float time;
    float bass;
    float mids;
    float highs;
    float rms;
    float beatBurst;
    float palettePhase;
    int   enableAudio;
    float shockRadius[ParticleParams::kMaxShockwaves];
    float shockStrength[ParticleParams::kMaxShockwaves];
};

// Analytic 3D divergence-free curl noise derived from a trig vector potential.
PV_HD void eval_curl_noise(float px, float py, float pz, float t, float freq,
                           float& outX, float& outY, float& outZ) {
    const float qx = px * freq;
    const float qy = py * freq;
    const float qz = pz * freq;

    const float sx1 = sinf(qx - 0.9f * t), cx1 = cosf(qx - 0.9f * t);
    const float sy1 = sinf(qy + 1.1f * t), cy1 = cosf(qy + 1.1f * t);
    const float sz1 = sinf(qz - 0.7f * t), cz1 = cosf(qz - 0.7f * t);

    const float sy0 = sinf(qy + t),        cy0 = cosf(qy + t);
    const float sz0 = sinf(qz + 0.8f * t), cz0 = cosf(qz + 0.8f * t);
    const float sx0 = sinf(qx + 0.6f * t), cx0 = cosf(qx + 0.6f * t);

    const float dPsiZ_dy = -sx1 * sy1;
    const float dPsiY_dz =  cz0 * cx0;
    const float dPsiX_dz = -sy0 * sz1;
    const float dPsiZ_dx =  cx1 * cy1;
    const float dPsiY_dx = -sz0 * sx0;
    const float dPsiX_dy =  cy0 * cz1;

    outX = (dPsiZ_dy - dPsiY_dz);
    outY = (dPsiX_dz - dPsiZ_dx);
    outZ = (dPsiY_dx - dPsiX_dy);
}

// Energy-reactive palette: cool sapphire/cyan when calm, hot magenta/amber/gold when intense.
PV_HD void eval_palette(float t, float energy, float& r, float& g, float& b) {
    constexpr float kTwoPi = 6.28318530718f;
    // Calm color (oceanic blue-cyan-violet)
    float cr = 0.22f + 0.22f * cosf(kTwoPi * (t + 0.08f));
    float cg = 0.56f + 0.34f * cosf(kTwoPi * (t + 0.28f));
    float cb = 0.92f + 0.08f * cosf(kTwoPi * (t + 0.60f));

    // Intense color (electric cyan -> magenta -> fiery orange/gold)
    float hr = 0.65f + 0.35f * cosf(kTwoPi * (t + 0.00f));
    float hg = 0.35f + 0.42f * cosf(kTwoPi * (t + 0.22f));
    float hb = 0.55f + 0.45f * cosf(kTwoPi * (t + 0.56f));

    const float mixE = fminf(fmaxf(energy, 0.0f), 1.0f);
    r = cr + (hr - cr) * mixE;
    g = cg + (hg - cg) * mixE;
    b = cb + (hb - cb) * mixE;
}

// Shared single-particle update used by BOTH CUDA and multithreaded CPU.
// `bandVal` is the smoothed 0..1 level of the frequency band mapped to this particle's latitude.
PV_HD void step_one_particle(float px, float py, float pz,
                             float& vx, float& vy, float& vz,
                             float hx, float hy, float hz,
                             float seed,
                             float bandVal,
                             const ParticleParams& params,
                             const ParticleFrameInput& in,
                             ParticleVertex& outVert) {
    const float dt = in.dt;
    const float audioOn = in.enableAudio ? 1.0f : 0.0f;
    const float bass  = in.bass * audioOn;
    const float mids  = in.mids * audioOn;
    const float highs = in.highs * audioOn;
    const float rms   = in.rms * audioOn;
    const float burst = in.beatBurst * audioOn;
    const float band  = bandVal * audioOn;

    // Emphasize peaks non-linearly so quiet songs look serene and loud drops explode.
    const float bassPow = bass * bass;
    const float energy = fminf(0.45f * bass + 0.30f * mids + 0.25f * highs + 0.4f * rms, 1.0f);

    // Home radial direction defines each particle's base spot on the sphere.
    const float hr = sqrtf(hx * hx + hy * hy + hz * hz + 1e-5f);
    const float hInvR = 1.0f / hr;
    const float hdx = hx * hInvR;
    const float hdy = hy * hInvR;
    const float hdz = hz * hInvR;

    // Dynamic target radius: whole sphere expands on bass, while local latitudes ripple
    // directly with their mapped frequency band (creates unmistakable ridges per genre!).
    const float bandSpike = band * band * params.bandDisplace;
    const float waveRipple = sinf(atan2f(hdz, hdx) * (4.0f + floorf(mids * 5.0f)) +
                                  in.time * (1.2f + 4.5f * mids)) *
                             (0.10f + 0.55f * mids) * band;
    const float targetScale = 1.0f + (bass * params.bassExpand + bandSpike + waveRipple) * hInvR * 0.45f;
    const float thx = hx * targetScale;
    const float thy = hy * targetScale;
    const float thz = hz * targetScale;

    // 1. Snappy spring toward audio-sculpted sphere target.
    float ax = (thx - px) * params.springBase;
    float ay = (thy - py) * params.springBase;
    float az = (thz - pz) * params.springBase;

    // 2. Divergence-free curl-noise flow scaled strongly by mids (calm drift in silence).
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    eval_curl_noise(px, py, pz, in.time * (0.35f + 1.95f * mids + 0.65f * bass),
                    params.curlFreq, cx, cy, cz);
    const float curlStrength = params.curlBase + params.curlMidGain * (mids * (0.55f + 0.9f * mids));
    ax += cx * curlStrength;
    ay += cy * curlStrength;
    az += cz * curlStrength;

    // 3. Tangential swirl around +Y axis, spun up by mids.
    const float xzLen = sqrtf(px * px + pz * pz + 1e-4f);
    const float swirl = (params.swirlBase + params.swirlMidGain * mids) / (0.6f + 0.4f * xzLen);
    ax += (-pz / xzLen) * swirl;
    az += ( px / xzLen) * swirl;

    // 4. Radial direction (used by beat burst and bass shockwaves).
    const float r = sqrtf(px * px + py * py + pz * pz + 1e-5f);
    const float invR = 1.0f / r;
    const float rx = px * invR;
    const float ry = py * invR;
    const float rz = pz * invR;

    // Beat burst blasts the entire sphere outward momentarily.
    if (burst > 1e-4f) {
        const float bf = params.beatBurstForce * burst * (0.55f + 0.9f * seed);
        ax += rx * bf;
        ay += ry * bf;
        az += rz * bf;
    }

    // Spherical shockwaves expanding from center (up to 8 active simultaneously).
    float shockHeat = 0.0f;
    if (in.enableAudio) {
        const float invW2 = 1.0f / (params.shockWidth * params.shockWidth);
        for (int s = 0; s < ParticleParams::kMaxShockwaves; ++s) {
            const float str = in.shockStrength[s];
            if (str <= 0.005f) continue;
            const float diff = r - in.shockRadius[s];
            const float shell = expf(-diff * diff * invW2) * str;
            if (shell > 0.001f) {
                const float sf = params.shockForce * shell;
                ax += rx * sf;
                ay += ry * sf;
                az += rz * sf;
                shockHeat += shell;
            }
        }
        if (shockHeat > 1.8f) shockHeat = 1.8f;
    }

    // 5. Semi-implicit Euler + exponential drag + speed clamp.
    vx += ax * dt;
    vy += ay * dt;
    vz += az * dt;

    const float damp = expf(-params.dragRate * dt);
    vx *= damp;
    vy *= damp;
    vz *= damp;

    const float spd2 = vx * vx + vy * vy + vz * vz;
    if (spd2 > params.maxSpeed * params.maxSpeed) {
        const float sc = params.maxSpeed / sqrtf(spd2);
        vx *= sc; vy *= sc; vz *= sc;
    }

    px += vx * dt;
    py += vy * dt;
    pz += vz * dt;

    // NaN/Inf safety reset back to home sphere.
    if (!(px == px) || !(py == py) || !(pz == pz) ||
        !(vx == vx) || !(vy == vy) || !(vz == vz)) {
        px = hx; py = hy; pz = hz;
        vx = 0.0f; vy = 0.0f; vz = 0.0f;
    }

    // Bass thrum SHAKE applied to render position ONLY (so physics velocity never accumulates noise!).
    // All 1,000,000 particles physically tremble when a kick or 808 hits.
    float renderX = px;
    float renderY = py;
    float renderZ = pz;
    if (bassPow > 0.02f) {
        const float shakeMag = params.bassShakeAmp * bassPow;
        const float tShake = in.time * params.bassShakeFreq;
        const float ph = seed * 62.83185f;
        const float sx = sinf(tShake + ph);
        const float sy = cosf(tShake * 1.13f + ph * 1.7f);
        const float sz = sinf(tShake * 0.89f + ph * 2.3f);
        // Combine global radial thrum with subtle per-particle tremor
        const float thrum = sinf(tShake * 0.65f) * shakeMag * 1.1f;
        renderX += rx * thrum + sx * shakeMag * 0.65f;
        renderY += ry * thrum + sy * shakeMag * 0.65f;
        renderZ += rz * thrum + sz * shakeMag * 0.65f;
    }

    // Color: shifts clearly with genre energy + latitude band + shockwave crest + high sparkle.
    const float latFrac = fabsf(hdy);
    float cr = 0.0f, cg = 0.0f, cb = 0.0f;
    eval_palette(in.palettePhase + latFrac * 0.36f + band * 0.22f + seed * 0.06f,
                 energy, cr, cg, cb);

    // Inner core pulses hot white-cyan on bass hits.
    const float coreMask = expf(-hr * hr * 0.45f);
    const float coreBoost = coreMask * (0.45f + 1.15f * bass);
    cr += coreBoost * 0.90f;
    cg += coreBoost * 0.96f;
    cb += coreBoost * 1.05f;

    // Local band peak lights up the exact ridges driven by the music.
    const float bandGlow = band * band * 1.05f;
    cr += cr * bandGlow;
    cg += cg * bandGlow * 0.85f;
    cb += cb * bandGlow;

    // Shockwave shell adds an unmistakable white-hot expanding ring across the sphere.
    const float glow = shockHeat * params.shockGlow;
    cr += glow * 0.95f;
    cg += glow * 0.92f;
    cb += glow * 1.05f;

    // Highs trigger electric sparkle on a random subset of particles.
    float sparkle = 0.0f;
    if (in.enableAudio && seed > params.sparkleThreshold) {
        const float tw = 0.5f + 0.5f * sinf(in.time * (14.0f + 22.0f * seed) + seed * 91.3f);
        sparkle = highs * highs * params.sparkleGain * tw * tw;
        cr += sparkle;
        cg += sparkle * 0.98f;
        cb += sparkle * 1.18f;
    }

    const float bright = 0.62f + energy * params.rmsEnergyGain + 0.85f * bassPow + 0.60f * shockHeat;
    outVert.x = renderX;
    outVert.y = renderY;
    outVert.z = renderZ;
    outVert.size = params.basePointSize +
                   params.audioPointScale * (0.28f * coreMask + 0.70f * bassPow +
                                             0.65f * band * band + 0.75f * shockHeat +
                                             0.75f * sparkle);
    outVert.r = cr * bright;
    outVert.g = cg * bright;
    outVert.b = cb * bright;
    outVert.a = params.baseAlpha * (0.78f + 0.65f * coreMask + 0.75f * energy +
                                    0.75f * band * band + 0.95f * shockHeat + 1.0f * sparkle);
}
