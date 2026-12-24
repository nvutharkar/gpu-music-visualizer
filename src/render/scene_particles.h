#pragma once

#include <glad/glad.h>

struct ParticleRenderParams {
    GLuint vbo = 0;
    int    count = 0;
    int    width = 1280;
    int    height = 720;
    float  viewProj[16]{};
    bool   bloomEnabled = true;
    float  bloomThreshold = 0.85f;
    float  bloomIntensity = 0.75f;
};

void scene_particles_init();
void scene_particles_draw(const ParticleRenderParams& p);
void scene_particles_shutdown();
