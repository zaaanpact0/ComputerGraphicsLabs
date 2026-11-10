#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
};

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

inline Mesh generate_sphere(float radius = 1.0f, uint32_t stacks = 24, uint32_t slices = 36) {
    Mesh mesh;

    for (uint32_t i = 0; i <= stacks; ++i) {
        const float v = float(i) / float(stacks);
        const float phi = glm::pi<float>() * v;

        for (uint32_t j = 0; j <= slices; ++j) {
            const float u = float(j) / float(slices);
            const float theta = 2.0f * glm::pi<float>() * u;

            glm::vec3 n{
                std::sin(phi) * std::cos(theta),
                std::cos(phi),
                std::sin(phi) * std::sin(theta),
            };

            mesh.vertices.push_back({n * radius, n, {u, v}});
        }
    }

    for (uint32_t i = 0; i < stacks; ++i) {
        for (uint32_t j = 0; j < slices; ++j) {
            uint32_t a = i * (slices + 1) + j;
            uint32_t b = a + 1;
            uint32_t c = a + slices + 1;
            uint32_t d = c + 1;

            mesh.indices.insert(mesh.indices.end(), {a, b, d, a, d, c});
        }
    }

    return mesh;
}