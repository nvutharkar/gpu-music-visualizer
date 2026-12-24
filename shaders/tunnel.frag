#version 450 core

in vec2 vUv;
out vec4 fragColor;

layout(std430, binding = 0) readonly buffer BandsBuffer {
    float bands[];
};

layout(std430, binding = 1) readonly buffer FeaturesBuffer {
    float features[];  // {bass, lowMid, highMid, treble, rms, flux, onsetPulse, reserved}
};

uniform vec2 uResolution;
uniform float uTime;
uniform int uNumBands;

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;

float sample_band(float frac) {
    float idx = clamp(frac, 0.0, 1.0) * float(max(uNumBands - 1, 1));
    int i0 = int(floor(idx));
    int i1 = min(i0 + 1, uNumBands - 1);
    return mix(bands[i0], bands[i1], fract(idx));
}

void main() {
    float bass    = features[0];
    float lowMid  = features[1];
    float highMid = features[2];
    float treble  = features[3];
    float rms     = features[4];
    float onset   = features[6];

    vec2 aspect = vec2(uResolution.x / max(uResolution.y, 1.0), 1.0);
    vec2 p = (vUv * 2.0 - 1.0) * aspect;

    // Gentle camera drift + bass kick
    p += vec2(sin(uTime * 0.45), cos(uTime * 0.35)) * (0.025 + 0.04 * bass);

    float r = length(p);
    float angle = atan(p.y, p.x);

    // Subtle twist inside the tunnel (wrapped seamlessly across +/-PI so no left-side seam!)
    float twist = 0.28 * sin(uTime * 0.45) * (0.4 + r * 0.6) + lowMid * 0.35 * (1.0 - smoothstep(0.0, 1.3, r));
    float wrapped = mod(angle + twist + PI, TWO_PI) - PI;
    float symAngle = abs(wrapped) / PI;   // seamless 0..1 symmetric around both sides

    float spec = sample_band(symAngle);

    // Perspective depth coordinate: z grows toward the vanishing point
    float tunnelR = 0.58 + 0.14 * bass + 0.10 * onset;
    float z = tunnelR / max(r, 0.018);
    float speed = uTime * (2.2 + 3.0 * bass + 1.8 * rms);
    float tz = z + speed;

    // Sharp glowing 3D tunnel grid (ribs + traveling rings)
    float ribCos = cos(wrapped * 8.0);
    float ribLine = smoothstep(0.86, 0.995, abs(ribCos));

    float ringWave = abs(sin(tz * 1.45));
    float ringLine = smoothstep(0.88, 0.995, ringWave);
    float subRing = smoothstep(0.95, 0.998, abs(sin(tz * 4.35))) * (0.35 + 0.65 * treble);

    // Perspective depth attenuation (bright mid-ground, fogged far center)
    float nearFade = smoothstep(0.02, 0.16, r);
    float farFog = exp(-0.11 * z);
    float wallMask = nearFade * farFog;

    // Palette
    vec3 cBg     = vec3(0.015, 0.018, 0.05);
    vec3 cCyan   = vec3(0.05, 0.90, 1.00);
    vec3 cBlue   = vec3(0.22, 0.38, 1.00);
    vec3 cPink   = vec3(1.00, 0.18, 0.62);
    vec3 cWhite  = vec3(1.00, 0.94, 0.88);

    vec3 gridCol = mix(cCyan, cBlue, 0.5 + 0.5 * sin(tz * 0.35));
    gridCol = mix(gridCol, cPink, clamp(spec * 1.15 + highMid * 0.4, 0.0, 1.0));

    // Subtle shaded wall tiles so the tunnel reads strongly as 3D geometry
    float tile = 0.06 + 0.10 * (0.5 + 0.5 * sin(tz * 1.45)) * (0.5 + 0.5 * ribCos);
    vec3 col = cBg + gridCol * tile * wallMask * (0.8 + 1.2 * bass);

    // Crisp glowing wireframe ribs + rings
    float wire = ribLine * (0.55 + 1.6 * spec) + ringLine * (0.85 + 1.5 * bass + 0.9 * onset) + subRing * 0.65;
    col += gridCol * wire * wallMask;

    // Live 96-band radial spectrum spikes hugging the foreground ring
    float ringBase = 0.28 + 0.06 * bass;
    float spikeLen = 0.02 + 0.34 * spec;
    float inSpike = smoothstep(ringBase + spikeLen + 0.012, ringBase + spikeLen - 0.008, r) *
                    smoothstep(ringBase - 0.018, ringBase + 0.002, r);
    // Discrete bar notches around the circle (64 radial bars)
    float radialBar = smoothstep(0.32, 0.48, abs(sin(symAngle * 32.0 * PI)));
    vec3 spikeCol = mix(cCyan, cPink, symAngle);
    col += spikeCol * inSpike * radialBar * (0.55 + 1.5 * spec);

    // Crisp inner portal ring
    float portal = exp(-48.0 * abs(r - ringBase));
    col += mix(cCyan, cWhite, clamp(onset * 0.8, 0.0, 1.0)) * portal * (0.9 + 1.3 * bass + 1.5 * onset);

    // Vanishing point glow + beat flash
    float core = exp(-9.0 * r) * (0.28 + 0.85 * bass + 2.0 * onset);
    col += mix(cBlue, cWhite, clamp(0.3 + onset * 0.7, 0.0, 1.0)) * core;

    // Gentle vignette & soft highlight roll-off
    col *= 1.0 - 0.16 * smoothstep(0.95, 1.8, r);
    col = col / (1.0 + col * 0.38);

    fragColor = vec4(col, 1.0);
}
