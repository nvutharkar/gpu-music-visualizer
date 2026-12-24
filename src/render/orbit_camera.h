#pragma once

#include <algorithm>
#include <cmath>

// Minimal yaw/pitch/distance orbit camera with slow auto-rotate, mouse drag, and scroll zoom.
// Self-contained column-major 4x4 matrix math avoids pulling in GLM for one camera.
struct OrbitCamera {
    float yaw = 0.45f;           // radians around +Y
    float pitch = 0.22f;         // gentle elevation frames the 3D sphere heroically
    float distance = 13.8f;      // leaves breathing room for bass bursts & shockwaves
    float autoRotateSpeed = 0.14f; // rad/s when not dragging
    bool  dragging = false;
    double lastX = 0.0;
    double lastY = 0.0;

    void update(float dt) {
        if (!dragging) {
            yaw += autoRotateSpeed * dt;
        }
    }

    void on_mouse_button(int pressed, double x, double y) {
        dragging = (pressed != 0);
        lastX = x;
        lastY = y;
    }

    void on_cursor_pos(double x, double y) {
        if (!dragging) return;
        const float dx = static_cast<float>(x - lastX);
        const float dy = static_cast<float>(y - lastY);
        lastX = x;
        lastY = y;

        yaw -= dx * 0.0055f;
        pitch = std::clamp(pitch + dy * 0.0055f, -1.48f, 1.48f);
    }

    void on_scroll(double yOffset) {
        // Multiplicative zoom feels uniform both close-up and far away.
        distance *= std::pow(0.90f, static_cast<float>(yOffset));
        distance = std::clamp(distance, 2.5f, 35.0f);
    }

    // Writes column-major view-projection matrix into m[16].
    void build_view_proj(float aspect, float m[16]) const {
        const float cp = std::cos(pitch);
        const float sp = std::sin(pitch);
        const float cy = std::cos(yaw);
        const float sy = std::sin(yaw);

        const float ex = distance * cp * sy;
        const float ey = distance * sp;
        const float ez = distance * cp * cy;

        // Forward (camera -> origin), right, up
        float fx = -ex, fy = -ey, fz = -ez;
        float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
        fx /= fl; fy /= fl; fz /= fl;

        // right = normalize(cross(forward, worldUp(0,1,0)))
        float rx = -fz, ry = 0.0f, rz = fx;
        float rl = std::sqrt(rx * rx + rz * rz);
        if (rl < 1e-5f) { rx = 1.0f; rz = 0.0f; } else { rx /= rl; rz /= rl; }

        // up = cross(right, forward)
        float ux = ry * fz - rz * fy;
        float uy = rz * fx - rx * fz;
        float uz = rx * fy - ry * fx;

        // Column-major view matrix
        float V[16] = {
            rx,  ux, -fx, 0.0f,
            ry,  uy, -fy, 0.0f,
            rz,  uz, -fz, 0.0f,
            -(rx * ex + ry * ey + rz * ez),
            -(ux * ex + uy * ey + uz * ez),
             (fx * ex + fy * ey + fz * ez),
            1.0f
        };

        // Perspective projection (52 deg vertical FOV)
        constexpr float fov = 52.0f * 3.14159265359f / 180.0f;
        const float f = 1.0f / std::tan(fov * 0.5f);
        constexpr float zNear = 0.1f;
        constexpr float zFar = 120.0f;
        const float nf = 1.0f / (zNear - zFar);

        float P[16] = {
            f / std::max(aspect, 0.01f), 0.0f, 0.0f, 0.0f,
            0.0f, f, 0.0f, 0.0f,
            0.0f, 0.0f, (zFar + zNear) * nf, -1.0f,
            0.0f, 0.0f, (2.0f * zFar * zNear) * nf, 0.0f
        };

        // m = P * V (column-major)
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += P[k * 4 + row] * V[col * 4 + k];
                }
                m[col * 4 + row] = sum;
            }
        }
    }
};
