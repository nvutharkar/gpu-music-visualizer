#include "render/scene.h"
#include "render/shader.h"

#include <cstdio>

namespace {

GLuint g_program = 0;
GLuint g_vao = 0;
GLint  g_locSpec = -1;
GLint  g_locHead = -1;
GLint  g_locHistory = -1;

void spectrogram_init() {
    g_program = shader_load_program("shaders/fullscreen.vert", "shaders/spectrogram.frag");
    if (!g_program) {
        std::fprintf(stderr, "spectrogram_init: failed to load spectrogram shaders\n");
    } else {
        g_locSpec = glGetUniformLocation(g_program, "uSpectrogram");
        g_locHead = glGetUniformLocation(g_program, "uHead");
        g_locHistory = glGetUniformLocation(g_program, "uHistoryLen");
    }
    glCreateVertexArrays(1, &g_vao);
}

void spectrogram_draw(const FrameData& f) {
    if (!g_program || !f.spectrogramTex) return;

    glUseProgram(g_program);
    glBindTextureUnit(0, f.spectrogramTex);
    glUniform1i(g_locSpec, 0);
    glUniform1i(g_locHead, f.spectrogramHead);
    glUniform1i(g_locHistory, 1024);
    glBindVertexArray(g_vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

void spectrogram_shutdown() {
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

const Scene kSceneSpectrogram = {
    "Spectrogram",
    spectrogram_init,
    spectrogram_draw,
    spectrogram_shutdown,
};
