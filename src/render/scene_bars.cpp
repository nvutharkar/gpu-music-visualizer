#include "render/scene.h"
#include "render/shader.h"

#include <cstdio>

namespace {

GLuint g_program = 0;
GLuint g_vao = 0;
GLint  g_locNumBands = -1;

void bars_init() {
    g_program = shader_load_program("shaders/bars.vert", "shaders/bars.frag");
    if (!g_program) {
        std::fprintf(stderr, "bars_init: failed to load shaders/bars.vert + shaders/bars.frag\n");
    } else {
        g_locNumBands = glGetUniformLocation(g_program, "uNumBands");
    }
    glCreateVertexArrays(1, &g_vao);
}

void bars_draw(const FrameData& f) {
    if (!g_program) return;

    glUseProgram(g_program);
    glUniform1i(g_locNumBands, f.numBands);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, f.bandsBuffer);
    glBindVertexArray(g_vao);
    // 6 vertices per bar (2 triangles), one instance per frequency band.
    glDrawArraysInstanced(GL_TRIANGLES, 0, 6, f.numBands);
}

void bars_shutdown() {
    if (g_vao) {
        glDeleteVertexArrays(1, &g_vao);
        g_vao = 0;
    }
    if (g_program) {
        glDeleteProgram(g_program);
        g_program = 0;
    }
}

} // namespace

const Scene kSceneBars = {
    "Bars",
    bars_init,
    bars_draw,
    bars_shutdown,
};
