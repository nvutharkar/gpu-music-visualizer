#include "render/interop.h"
#include "m0/cuda_check.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <cuda_gl_interop.h>

#include <cassert>

InteropBuffer interop_create(size_t bytes) {
    assert(bytes > 0);
    InteropBuffer b{};
    b.bytes = bytes;

    glCreateBuffers(1, &b.glBuffer);
    // flags=0: written by CUDA via interop, read by OpenGL (no host glNamedBufferSubData needed).
    glNamedBufferStorage(b.glBuffer, static_cast<GLsizeiptr>(bytes), nullptr, 0);

    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&b.resource, b.glBuffer,
                                            cudaGraphicsRegisterFlagsWriteDiscard));
    return b;
}

void interop_destroy(InteropBuffer& b) {
    if (b.resource) {
        CUDA_CHECK(cudaGraphicsUnregisterResource(b.resource));
        b.resource = nullptr;
    }
    if (b.glBuffer) {
        glDeleteBuffers(1, &b.glBuffer);
        b.glBuffer = 0;
    }
    b.bytes = 0;
}

MappedTargets interop_map(InteropBuffer& columns, InteropBuffer& bands, InteropBuffer& features,
                          cudaStream_t stream) {
    cudaGraphicsResource* resources[3] = {
        columns.resource,
        bands.resource,
        features.resource,
    };
    CUDA_CHECK(cudaGraphicsMapResources(3, resources, stream));

    void* ptrCol = nullptr;
    void* ptrBands = nullptr;
    void* ptrFeat = nullptr;
    size_t szCol = 0, szBands = 0, szFeat = 0;

    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&ptrCol, &szCol, columns.resource));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&ptrBands, &szBands, bands.resource));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&ptrFeat, &szFeat, features.resource));

    MappedTargets mt{};
    mt.t.columns = static_cast<float*>(ptrCol);
    mt.t.bands = static_cast<float*>(ptrBands);
    mt.t.features = static_cast<float*>(ptrFeat);
    return mt;
}

void interop_unmap(InteropBuffer& columns, InteropBuffer& bands, InteropBuffer& features,
                   cudaStream_t stream) {
    cudaGraphicsResource* resources[3] = {
        columns.resource,
        bands.resource,
        features.resource,
    };
    CUDA_CHECK(cudaGraphicsUnmapResources(3, resources, stream));
}

void* interop_map_one(InteropBuffer& buf, cudaStream_t stream) {
    CUDA_CHECK(cudaGraphicsMapResources(1, &buf.resource, stream));
    void* ptr = nullptr;
    size_t sz = 0;
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&ptr, &sz, buf.resource));
    return ptr;
}

void interop_unmap_one(InteropBuffer& buf, cudaStream_t stream) {
    CUDA_CHECK(cudaGraphicsUnmapResources(1, &buf.resource, stream));
}
