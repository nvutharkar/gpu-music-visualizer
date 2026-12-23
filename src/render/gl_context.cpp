#include "render/gl_context.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <cstdio>
#include <cstring>

// Force the discrete NVIDIA GPU on hybrid-graphics Windows laptops.
#ifdef _WIN32
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}
#endif

#ifndef NDEBUG
static void APIENTRY gl_debug_callback(GLenum /*source*/, GLenum type, GLuint id, GLenum severity,
                                       GLsizei /*length*/, const GLchar* message,
                                       const void* /*userParam*/) {
    if (severity == GL_DEBUG_SEVERITY_NOTIFICATION) return;
    std::fprintf(stderr, "[GL Debug type=0x%x id=%u sev=0x%x] %s\n", type, id, severity, message);
}
#endif

static bool contains_nvidia(const char* s) {
    if (!s) return false;
    return std::strstr(s, "NVIDIA") != nullptr || std::strstr(s, "nvidia") != nullptr ||
           std::strstr(s, "GeForce") != nullptr || std::strstr(s, "RTX") != nullptr;
}

bool gl_context_init(GlContext& ctx, int width, int height, const char* title,
                     bool vsync, bool allowNonNvidia) {
    ctx = GlContext{};
    ctx.vsync = vsync;

    if (!glfwInit()) {
        std::fprintf(stderr, "Failed to initialize GLFW\n");
        return false;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifndef NDEBUG
    glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, GL_TRUE);
#endif

    ctx.window = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!ctx.window) {
        std::fprintf(stderr, "Failed to create OpenGL 4.5 GLFW window\n");
        glfwTerminate();
        return false;
    }

    glfwMakeContextCurrent(ctx.window);
    glfwSwapInterval(vsync ? 1 : 0);

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        std::fprintf(stderr, "Failed to initialize glad OpenGL 4.5 loader\n");
        glfwDestroyWindow(ctx.window);
        ctx.window = nullptr;
        glfwTerminate();
        return false;
    }

#ifndef NDEBUG
    glEnable(GL_DEBUG_OUTPUT);
    glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
    glDebugMessageCallback(gl_debug_callback, nullptr);
#endif

    glfwGetFramebufferSize(ctx.window, &ctx.width, &ctx.height);
    if (GLFWmonitor* mon = glfwGetPrimaryMonitor()) {
        if (const GLFWvidmode* mode = glfwGetVideoMode(mon)) {
            ctx.refreshRate = mode->refreshRate;
        }
    }

    ctx.renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    ctx.glVersion = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    ctx.isNvidia = contains_nvidia(ctx.renderer);

    std::printf("GL_RENDERER : %s\n", ctx.renderer ? ctx.renderer : "(null)");
    std::printf("GL_VERSION  : %s\n", ctx.glVersion ? ctx.glVersion : "(null)");
    std::printf("Display Hz  : %d (vsync=%s)\n", ctx.refreshRate, vsync ? "on" : "off");

    if (!ctx.isNvidia && !allowNonNvidia) {
        std::fprintf(stderr,
                     "Error: OpenGL context is not on an NVIDIA GPU (%s).\n"
                     "Check Windows Graphics Settings or run with --allow-non-nvidia.\n",
                     ctx.renderer ? ctx.renderer : "unknown");
        gl_context_shutdown(ctx);
        return false;
    }

    return true;
}

void gl_context_shutdown(GlContext& ctx) {
    if (ctx.window) {
        glfwDestroyWindow(ctx.window);
        ctx.window = nullptr;
    }
    glfwTerminate();
}
