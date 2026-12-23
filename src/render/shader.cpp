#include "render/shader.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

std::string read_file_text(const char* path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open shader file: %s\n", path);
        return {};
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

GLuint compile_stage(GLenum type, const char* path) {
    std::string src = read_file_text(path);
    if (src.empty()) return 0;

    GLuint shader = glCreateShader(type);
    const char* cstr = src.c_str();
    glShaderSource(shader, 1, &cstr, nullptr);
    glCompileShader(shader);

    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &len);
        std::string log(static_cast<size_t>(len > 0 ? len : 1), '\0');
        glGetShaderInfoLog(shader, len, nullptr, log.data());
        std::fprintf(stderr, "Shader compile error (%s):\n%s\n", path, log.c_str());
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

} // namespace

GLuint shader_load_program(const char* vertPath, const char* fragPath) {
    GLuint vs = compile_stage(GL_VERTEX_SHADER, vertPath);
    if (!vs) return 0;
    GLuint fs = compile_stage(GL_FRAGMENT_SHADER, fragPath);
    if (!fs) {
        glDeleteShader(vs);
        return 0;
    }

    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);

    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
        std::string log(static_cast<size_t>(len > 0 ? len : 1), '\0');
        glGetProgramInfoLog(prog, len, nullptr, log.data());
        std::fprintf(stderr, "Program link error (%s + %s):\n%s\n", vertPath, fragPath, log.c_str());
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}
