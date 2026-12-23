#version 450 core

layout(std430, binding = 0) readonly buffer BandsBuffer {
    float bands[];
};

uniform int uNumBands;

out float vLevel;
out float vHeightFrac;
out float vBandFrac;

void main() {
    int i = gl_InstanceID;
    float level = clamp(bands[i], 0.0, 1.0);

    // Two triangles forming one bar quad in [0,1] x [0,1]
    const vec2 corners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
        vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
    );
    vec2 c = corners[gl_VertexID];

    float barSlot = 2.0 / float(uNumBands);
    float gap = barSlot * 0.22;
    float x0 = -1.0 + float(i) * barSlot + gap * 0.5;
    float x1 = x0 + barSlot - gap;

    float minH = 0.008;
    float h = max(level * 1.75, minH);
    float y0 = -0.92;
    float y1 = y0 + h;

    float x = mix(x0, x1, c.x);
    float y = mix(y0, y1, c.y);

    vLevel = level;
    vHeightFrac = c.y;
    vBandFrac = float(i) / max(float(uNumBands - 1), 1.0);
    gl_Position = vec4(x, y, 0.0, 1.0);
}
