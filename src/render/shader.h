#pragma once

#include <glad/glad.h>

// Compiles a vertex + fragment shader pair from files and links them into a GL program.
// Returns 0 on failure and prints the error log to stderr.
GLuint shader_load_program(const char* vertPath, const char* fragPath);
