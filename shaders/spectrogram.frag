#version 450 core

in vec2 vUv;
out vec4 fragColor;

// Stored transposed for zero-cost GPU->GPU PBO updates:
//   x = frequency band (0..numBands-1)
//   y = time column in ring buffer (0..uHistoryLen-1)
uniform sampler2D uSpectrogram;
uniform int uHead;
uniform int uHistoryLen;

vec3 magma_palette(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.02, 0.02, 0.06);
    vec3 c1 = vec3(0.14, 0.06, 0.38);
    vec3 c2 = vec3(0.55, 0.14, 0.52);
    vec3 c3 = vec3(0.95, 0.38, 0.22);
    vec3 c4 = vec3(1.00, 0.88, 0.38);
    vec3 c5 = vec3(1.00, 1.00, 0.96);

    if (t < 0.2) return mix(c0, c1, t / 0.2);
    if (t < 0.4) return mix(c1, c2, (t - 0.2) / 0.2);
    if (t < 0.6) return mix(c2, c3, (t - 0.4) / 0.2);
    if (t < 0.8) return mix(c3, c4, (t - 0.6) / 0.2);
    return mix(c4, c5, (t - 0.8) / 0.2);
}

void main() {
    float headFrac = float(uHead) / float(max(uHistoryLen, 1));
    // Oldest history on the left (vUv.x = 0), newest column on the right (vUv.x = 1).
    float timeCoord = fract(vUv.x + headFrac);
    float val = texture(uSpectrogram, vec2(vUv.y, timeCoord)).r;
    // Slight contrast curve makes quiet harmonics legible while preserving bright peaks.
    float boosted = pow(clamp(val, 0.0, 1.0), 0.85);
    fragColor = vec4(magma_palette(boosted), 1.0);
}
