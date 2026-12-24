#pragma once

#include "analysis/analyzer.h"

#include <glad/glad.h>
#include <cuda_runtime.h>
#include <cstddef>

struct cudaGraphicsResource;

struct InteropBuffer {
    GLuint glBuffer = 0;                   // created with glCreateBuffers + glNamedBufferStorage
    cudaGraphicsResource* resource = nullptr;  // cudaGraphicsGLRegisterBuffer(..., WriteDiscard)
    size_t bytes = 0;
};

// Allocates an OpenGL buffer and registers it with CUDA for write-only kernel access.
InteropBuffer interop_create(size_t bytes);
void          interop_destroy(InteropBuffer& b);

struct MappedTargets {
    AnalysisTargets t{};
};

// Maps all three buffers in one call on `stream` and returns raw device pointers.
// OpenGL must NOT touch these buffers while mapped.
MappedTargets interop_map(InteropBuffer& columns, InteropBuffer& bands, InteropBuffer& features,
                          cudaStream_t stream);

// Unmaps all three buffers in one call on `stream`. Safe for OpenGL to read afterward.
void interop_unmap(InteropBuffer& columns, InteropBuffer& bands, InteropBuffer& features,
                   cudaStream_t stream);

// Single-buffer map/unmap helpers for the 3D particle VBO (GL_ARRAY_BUFFER).
void* interop_map_one(InteropBuffer& buf, cudaStream_t stream);
void  interop_unmap_one(InteropBuffer& buf, cudaStream_t stream);
