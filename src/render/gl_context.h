#pragma once

struct GLFWwindow;

struct GlContext {
    GLFWwindow* window = nullptr;
    int width = 1280;
    int height = 720;
    int refreshRate = 60;
    bool vsync = true;
    const char* renderer = "";
    const char* glVersion = "";
    bool isNvidia = false;
};

// Creates an OpenGL 4.5 Core window via GLFW + glad.
// Prints GL_RENDERER and fails if it does not report an NVIDIA GPU (unless allowNonNvidia is true).
bool gl_context_init(GlContext& ctx, int width, int height, const char* title,
                     bool vsync, bool allowNonNvidia = false);
void gl_context_shutdown(GlContext& ctx);
