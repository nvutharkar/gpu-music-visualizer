#include "render/scene.h"
#include "render/shader.h"

#include <cstdio>

namespace {

GLuint g_program = 0;
GLuint g_vao = 0;
GLint  g_locRes = -1;
GLint  g_locTime = -1;
GLint  g_locNumBands = -1;

void tunnel_init() {
    g_program = shader_load_program("shaders/fullscreen.vert", "shaders/tunnel.frag");
    if (!g_program) {
        std::fprintf(stderr, "tunnel_init: failed to load tunnel shaders\n");
    } else {
        g_locRes = glGetUniformLocation(g_program, "uResolution");
        g_locTime = glGetUniformLocation(g_program, "uTime");
        g_locNumBands = glGetUniformLocation(g_program, "uNumBands");
    }
    glCreateVertexArrays(1, &g_vao);
}

void tunnel_draw(const FrameData& f) {
    if (!g_program) return;

    glUseProgram(g_program);
    glUniform2f(g_locRes, static_cast<float>(f.width), static_cast<float>(f.height));
    glUniform1f(g_locTime, f.timeSec);
    glUniform1i(g_locNumBands, f.numBands);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, f.bandsBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, f.featuresBuffer);
    glBindVertexArray(g_vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

void tunnel_shutdown() {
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

const Scene kSceneTunnel = {
    "Tunnel",
    tunnel_init,
    tunnel_draw,
    tunnel_shutdown,
};
