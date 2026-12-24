#version 450 core

in vec4 vColor;
out vec4 fragColor;

void main() {
    // Soft round sprite falloff inside each GL_POINT square.
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float d2 = dot(p, p);
    if (d2 > 1.0) discard;

    // Sharp luminous core + soft outer halo.
    float sprite = exp(-d2 * 4.2) * (1.0 - d2);
    fragColor = vec4(vColor.rgb * sprite, vColor.a * sprite);
}
