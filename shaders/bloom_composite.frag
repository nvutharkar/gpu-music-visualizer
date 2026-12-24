#version 450 core

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform float uBloomIntensity;
uniform int uEnableBloom;

void main() {
    vec3 hdr = texture(uScene, vUv).rgb;
    if (uEnableBloom != 0) {
        hdr += texture(uBloom, vUv).rgb * uBloomIntensity;
    }

    // Subtle ACES-inspired filmic curve prevents dense galaxy cores from clipping flat white.
    vec3 mapped = (hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14);
    mapped = clamp(mapped, 0.0, 1.0);
    // Gentle sRGB-like lift keeps outer spiral arms rich and readable.
    mapped = pow(mapped, vec3(1.0 / 1.12));
    fragColor = vec4(mapped, 1.0);
}
