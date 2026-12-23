#version 450 core

in float vLevel;
in float vHeightFrac;
in float vBandFrac;

out vec4 fragColor;

void main() {
    vec3 lowCol  = vec3(0.10, 0.85, 0.72);
    vec3 midCol  = vec3(0.20, 0.55, 1.00);
    vec3 highCol = vec3(0.95, 0.25, 0.65);

    vec3 base = mix(lowCol, midCol, smoothstep(0.0, 0.55, vBandFrac));
    base = mix(base, highCol, smoothstep(0.45, 1.0, vBandFrac));

    // Subtle vertical brightness ramp and hot tip
    float bright = 0.35 + 0.65 * vHeightFrac;
    vec3 col = base * bright * (0.35 + 0.65 * vLevel);
    col += smoothstep(0.94, 1.0, vHeightFrac) * vLevel * vec3(0.45);

    fragColor = vec4(col, 1.0);
}
