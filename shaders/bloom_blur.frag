#version 450 core

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uImage;
uniform vec2 uDirection;   // (1/w, 0) for horizontal, (0, 1/h) for vertical

void main() {
    // 9-tap separable Gaussian weights (sum = 1.0).
    const float w0 = 0.227027;
    const float w1 = 0.1945946;
    const float w2 = 0.1216216;
    const float w3 = 0.054054;
    const float w4 = 0.016216;

    vec3 sum = texture(uImage, vUv).rgb * w0;
    sum += texture(uImage, vUv + uDirection * 1.0).rgb * w1;
    sum += texture(uImage, vUv - uDirection * 1.0).rgb * w1;
    sum += texture(uImage, vUv + uDirection * 2.0).rgb * w2;
    sum += texture(uImage, vUv - uDirection * 2.0).rgb * w2;
    sum += texture(uImage, vUv + uDirection * 3.0).rgb * w3;
    sum += texture(uImage, vUv - uDirection * 3.0).rgb * w3;
    sum += texture(uImage, vUv + uDirection * 4.0).rgb * w4;
    sum += texture(uImage, vUv - uDirection * 4.0).rgb * w4;

    fragColor = vec4(sum, 1.0);
}
