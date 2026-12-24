#version 450 core

layout(location = 0) in vec4 aPosSize;
layout(location = 1) in vec4 aColor;

uniform mat4 uViewProj;
uniform float uViewportHeight;

out vec4 vColor;

void main() {
    vec4 clip = uViewProj * vec4(aPosSize.xyz, 1.0);
    gl_Position = clip;

    // Perspective-scaled point size so nearby particles feel tangible while distant ones stay crisp.
    float dist = max(clip.w, 0.5);
    float px = aPosSize.w * (uViewportHeight * 0.032) / dist;
    gl_PointSize = clamp(px, 1.25, 11.0);

    // Gently fade particles that get pushed very far behind or right up against the lens.
    float nearFade = smoothstep(0.35, 1.4, clip.w);
    vColor = vec4(aColor.rgb, aColor.a * nearFade);
}
