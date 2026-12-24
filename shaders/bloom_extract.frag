#version 450 core

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uScene;
uniform float uThreshold;

void main() {
    vec3 c = texture(uScene, vUv).rgb;
    float lum = max(c.r, max(c.g, c.b));
    // Soft knee keeps bloom smooth without harsh popping as bass swells.
    float soft = clamp((lum - uThreshold) / max(uThreshold * 0.5, 0.001), 0.0, 1.0);
    float weight = max(lum - uThreshold, 0.0) + soft * soft * 0.15;
    vec3 outCol = (lum > 1e-4) ? c * (weight / lum) : vec3(0.0);
    fragColor = vec4(outCol, 1.0);
}
