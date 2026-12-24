#include "render/scene_particles.h"
#include "render/shader.h"
#include "particles/particle_params.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>

namespace {

GLuint g_partProg = 0;
GLuint g_extractProg = 0;
GLuint g_blurProg = 0;
GLuint g_compProg = 0;

GLuint g_partVao = 0;
GLuint g_boundVbo = 0;
GLuint g_quadVao = 0;

// Uniform locations
GLint g_locVP = -1;
GLint g_locVpH = -1;
GLint g_locExScene = -1;
GLint g_locExThresh = -1;
GLint g_locBlurImg = -1;
GLint g_locBlurDir = -1;
GLint g_locCompScene = -1;
GLint g_locCompBloom = -1;
GLint g_locCompInt = -1;
GLint g_locCompEn = -1;

// Offscreen HDR + half-resolution ping-pong bloom FBOs (rebuilt only on window resize).
GLuint g_sceneFbo = 0, g_sceneTex = 0;
GLuint g_bloomFbo[2]{0, 0}, g_bloomTex[2]{0, 0};
int g_fboW = 0, g_fboH = 0;
int g_bloomW = 0, g_bloomH = 0;

void destroy_fbos() {
    if (g_sceneTex) { glDeleteTextures(1, &g_sceneTex); g_sceneTex = 0; }
    if (g_sceneFbo) { glDeleteFramebuffers(1, &g_sceneFbo); g_sceneFbo = 0; }
    for (int i = 0; i < 2; ++i) {
        if (g_bloomTex[i]) { glDeleteTextures(1, &g_bloomTex[i]); g_bloomTex[i] = 0; }
        if (g_bloomFbo[i]) { glDeleteFramebuffers(1, &g_bloomFbo[i]); g_bloomFbo[i] = 0; }
    }
    g_fboW = g_fboH = g_bloomW = g_bloomH = 0;
}

GLuint make_hdr_tex(int w, int h) {
    GLuint tex = 0;
    glCreateTextures(GL_TEXTURE_2D, 1, &tex);
    glTextureStorage2D(tex, 1, GL_RGBA16F, w, h);
    glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(tex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(tex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return tex;
}

void ensure_fbos(int w, int h) {
    w = std::max(w, 16);
    h = std::max(h, 16);
    if (w == g_fboW && h == g_fboH) return;

    destroy_fbos();
    g_fboW = w;
    g_fboH = h;
    g_bloomW = std::max(w / 2, 8);
    g_bloomH = std::max(h / 2, 8);

    g_sceneTex = make_hdr_tex(g_fboW, g_fboH);
    glCreateFramebuffers(1, &g_sceneFbo);
    glNamedFramebufferTexture(g_sceneFbo, GL_COLOR_ATTACHMENT0, g_sceneTex, 0);

    for (int i = 0; i < 2; ++i) {
        g_bloomTex[i] = make_hdr_tex(g_bloomW, g_bloomH);
        glCreateFramebuffers(1, &g_bloomFbo[i]);
        glNamedFramebufferTexture(g_bloomFbo[i], GL_COLOR_ATTACHMENT0, g_bloomTex[i], 0);
    }
}

void bind_vbo_if_needed(GLuint vbo) {
    if (vbo == g_boundVbo) return;
    g_boundVbo = vbo;
    glVertexArrayVertexBuffer(g_partVao, 0, vbo, 0, sizeof(ParticleVertex));
}

} // namespace

void scene_particles_init() {
    g_partProg = shader_load_program("shaders/particles.vert", "shaders/particles.frag");
    g_extractProg = shader_load_program("shaders/fullscreen.vert", "shaders/bloom_extract.frag");
    g_blurProg = shader_load_program("shaders/fullscreen.vert", "shaders/bloom_blur.frag");
    g_compProg = shader_load_program("shaders/fullscreen.vert", "shaders/bloom_composite.frag");

    if (g_partProg) {
        g_locVP = glGetUniformLocation(g_partProg, "uViewProj");
        g_locVpH = glGetUniformLocation(g_partProg, "uViewportHeight");
    }
    if (g_extractProg) {
        g_locExScene = glGetUniformLocation(g_extractProg, "uScene");
        g_locExThresh = glGetUniformLocation(g_extractProg, "uThreshold");
    }
    if (g_blurProg) {
        g_locBlurImg = glGetUniformLocation(g_blurProg, "uImage");
        g_locBlurDir = glGetUniformLocation(g_blurProg, "uDirection");
    }
    if (g_compProg) {
        g_locCompScene = glGetUniformLocation(g_compProg, "uScene");
        g_locCompBloom = glGetUniformLocation(g_compProg, "uBloom");
        g_locCompInt = glGetUniformLocation(g_compProg, "uBloomIntensity");
        g_locCompEn = glGetUniformLocation(g_compProg, "uEnableBloom");
    }

    // Configure VAO once via OpenGL 4.5 Direct State Access.
    glCreateVertexArrays(1, &g_partVao);
    glEnableVertexArrayAttrib(g_partVao, 0);
    glVertexArrayAttribFormat(g_partVao, 0, 4, GL_FLOAT, GL_FALSE, offsetof(ParticleVertex, x));
    glVertexArrayAttribBinding(g_partVao, 0, 0);

    glEnableVertexArrayAttrib(g_partVao, 1);
    glVertexArrayAttribFormat(g_partVao, 1, 4, GL_FLOAT, GL_FALSE, offsetof(ParticleVertex, r));
    glVertexArrayAttribBinding(g_partVao, 1, 0);

    glCreateVertexArrays(1, &g_quadVao);
    g_boundVbo = 0;
}

void scene_particles_draw(const ParticleRenderParams& p) {
    if (!g_partProg || !g_compProg || !p.vbo || p.count <= 0) return;

    ensure_fbos(p.width, p.height);
    bind_vbo_if_needed(p.vbo);

    // 1. Render additive GL_POINTS into offscreen HDR RGBA16F framebuffer.
    // Additive blending is order-independent, so depth test/sort is unnecessary.
    glBindFramebuffer(GL_FRAMEBUFFER, g_sceneFbo);
    glViewport(0, 0, g_fboW, g_fboH);
    glClearColor(0.008f, 0.010f, 0.022f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glDisable(GL_DEPTH_TEST);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);

    glUseProgram(g_partProg);
    glUniformMatrix4fv(g_locVP, 1, GL_FALSE, p.viewProj);
    glUniform1f(g_locVpH, static_cast<float>(g_fboH));
    glBindVertexArray(g_partVao);
    glDrawArrays(GL_POINTS, 0, p.count);

    glDisable(GL_BLEND);
    glDisable(GL_PROGRAM_POINT_SIZE);

    // 2. Optional half-resolution separable Gaussian bloom pass.
    if (p.bloomEnabled && g_extractProg && g_blurProg) {
        glBindVertexArray(g_quadVao);
        glViewport(0, 0, g_bloomW, g_bloomH);

        glBindFramebuffer(GL_FRAMEBUFFER, g_bloomFbo[0]);
        glUseProgram(g_extractProg);
        glBindTextureUnit(0, g_sceneTex);
        glUniform1i(g_locExScene, 0);
        glUniform1f(g_locExThresh, p.bloomThreshold);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        glUseProgram(g_blurProg);
        glUniform1i(g_locBlurImg, 0);
        const float invW = 1.0f / static_cast<float>(g_bloomW);
        const float invH = 1.0f / static_cast<float>(g_bloomH);
        for (int pass = 0; pass < 2; ++pass) {
            glBindFramebuffer(GL_FRAMEBUFFER, g_bloomFbo[1]);
            glBindTextureUnit(0, g_bloomTex[0]);
            glUniform2f(g_locBlurDir, invW, 0.0f);
            glDrawArrays(GL_TRIANGLES, 0, 3);

            glBindFramebuffer(GL_FRAMEBUFFER, g_bloomFbo[0]);
            glBindTextureUnit(0, g_bloomTex[1]);
            glUniform2f(g_locBlurDir, 0.0f, invH);
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
    }

    // 3. Composite + filmic tone-map onto default framebuffer.
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, p.width, p.height);
    glUseProgram(g_compProg);
    glBindTextureUnit(0, g_sceneTex);
    glBindTextureUnit(1, g_bloomTex[0]);
    glUniform1i(g_locCompScene, 0);
    glUniform1i(g_locCompBloom, 1);
    glUniform1f(g_locCompInt, p.bloomIntensity);
    glUniform1i(g_locCompEn, p.bloomEnabled ? 1 : 0);
    glBindVertexArray(g_quadVao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

void scene_particles_shutdown() {
    destroy_fbos();
    if (g_partVao) { glDeleteVertexArrays(1, &g_partVao); g_partVao = 0; }
    if (g_quadVao) { glDeleteVertexArrays(1, &g_quadVao); g_quadVao = 0; }
    if (g_partProg) { glDeleteProgram(g_partProg); g_partProg = 0; }
    if (g_extractProg) { glDeleteProgram(g_extractProg); g_extractProg = 0; }
    if (g_blurProg) { glDeleteProgram(g_blurProg); g_blurProg = 0; }
    if (g_compProg) { glDeleteProgram(g_compProg); g_compProg = 0; }
    g_boundVbo = 0;
}
