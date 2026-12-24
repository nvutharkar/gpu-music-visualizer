#pragma once

#include <glad/glad.h>

struct FrameData {
    GLuint bandsBuffer = 0;      // SSBO: float bands[numBands]
    GLuint featuresBuffer = 0;   // SSBO: float features[8]
    GLuint spectrogramTex = 0;   // R32F ring texture (later milestone)
    int    spectrogramHead = 0;
    int    numBands = 96;
    int    width = 1280;
    int    height = 720;
    float  timeSec = 0.0f;
};

struct Scene {
    const char* name;
    void (*init)(void);
    void (*draw)(const FrameData& f);
    void (*shutdown)(void);
};

extern const Scene kSceneBars;
extern const Scene kSceneSpectrogram;
extern const Scene kSceneTunnel;
