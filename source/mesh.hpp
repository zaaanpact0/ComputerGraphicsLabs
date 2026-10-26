#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
};

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

// stacks поясов, slices долек: при 9 и 12 выходит 98 вершин
inline Mesh generate_sphere(float radius = 1.0f, uint32_t stacks = 9, uint32_t slices = 12) {
    Mesh mesh;

    mesh.vertices.push_back({{0.0f, radius, 0.0f}, {}});

    for (uint32_t i = 1; i < stacks; ++i) {
        // phi - от полюса до полюса, theta - по кругу
        float phi = glm::pi<float>() * float(i) / float(stacks);

        for (uint32_t j = 0; j < slices; ++j) {
            float theta = 2.0f * glm::pi<float>() * float(j) / float(slices);

            glm::vec3 p{
                radius * std::sin(phi) * std::cos(theta),
                radius * std::cos(phi),
                radius * std::sin(phi) * std::sin(theta),
            };
            mesh.vertices.push_back({p, {}});
        }
    }

    mesh.vertices.push_back({{0.0f, -radius, 0.0f}, {}});

    // у сферы нормаль смотрит от центра, то есть это позиция длиной 1
    for (auto& v : mesh.vertices) {
        v.normal = v.position / radius;
    }

    const uint32_t north = 0;
    const uint32_t south = uint32_t(mesh.vertices.size()) - 1;

    // +1: под номером 0 северный полюс
    auto ring = [slices](uint32_t i, uint32_t j) {
        return 1 + (i - 1) * slices + (j % slices);
    };

    // все треугольники против часовой, если смотреть снаружи
    for (uint32_t j = 0; j < slices; ++j) {
        mesh.indices.insert(mesh.indices.end(), {north, ring(1, j + 1), ring(1, j)});
    }

    for (uint32_t i = 1; i < stacks - 1; ++i) {
        for (uint32_t j = 0; j < slices; ++j) {
            uint32_t a = ring(i, j);
            uint32_t b = ring(i, j + 1);
            uint32_t c = ring(i + 1, j);
            uint32_t d = ring(i + 1, j + 1);

            mesh.indices.insert(mesh.indices.end(), {a, b, d});
            mesh.indices.insert(mesh.indices.end(), {a, d, c});
        }
    }

    const uint32_t last = stacks - 1;
    for (uint32_t j = 0; j < slices; ++j) {
        mesh.indices.insert(mesh.indices.end(), {ring(last, j), ring(last, j + 1), south});
    }

    return mesh;
}

// квадрат в плоскости XZ, нормаль вверх
inline Mesh generate_plane(float half_size) {
    const glm::vec3 up{0.0f, 1.0f, 0.0f};
    const float s = half_size;

    Mesh mesh;
    mesh.vertices = {
        {{-s, 0.0f, -s}, up},
        {{ s, 0.0f, -s}, up},
        {{ s, 0.0f,  s}, up},
        {{-s, 0.0f,  s}, up},
    };
    mesh.indices = {0, 3, 2, 0, 2, 1};
    return mesh;
}
