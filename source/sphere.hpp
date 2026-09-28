#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

// Одна вершина: позиция в локальной системе координат фигуры + цвет.
struct Vertex {
    glm::vec3 position;
    glm::vec3 color;
};

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

// UV-сфера.
// stacks - число "поясов" по вертикали (от северного полюса до южного),
// slices - число делений по окружности (как дольки апельсина).
// Вершин получается 2 + (stacks - 1) * slices. При stacks = 9, slices = 12 -> 98.
inline Mesh generate_sphere(float radius = 1.0f, uint32_t stacks = 9, uint32_t slices = 12) {
    Mesh mesh;

    // Северный полюс - одна вершина.
    mesh.vertices.push_back({{0.0f, radius, 0.0f}, {}});

    // Промежуточные кольца. Полюса в них не входят, поэтому i от 1 до stacks - 1.
    for (uint32_t i = 1; i < stacks; ++i) {
        // phi - угол от оси +Y (0 на северном полюсе, pi на южном).
        float phi = glm::pi<float>() * float(i) / float(stacks);

        for (uint32_t j = 0; j < slices; ++j) {
            // theta - угол вокруг оси Y (от 0 до 2*pi).
            float theta = 2.0f * glm::pi<float>() * float(j) / float(slices);

            // Сферические координаты -> декартовы.
            glm::vec3 p{
                radius * std::sin(phi) * std::cos(theta),
                radius * std::cos(phi),
                radius * std::sin(phi) * std::sin(theta),
            };
            mesh.vertices.push_back({p, {}});
        }
    }

    // Южный полюс.
    mesh.vertices.push_back({{0.0f, -radius, 0.0f}, {}});

    // Доп. задание 5: цвет вершины из её локальной позиции.
    // position / radius лежит в [-1, 1], после * 0.5 + 0.5 - в [0, 1], т.е. валидный RGB.
    // Итог: ось X -> красный, Y -> зелёный, Z -> синий.
    for (auto& v : mesh.vertices) {
        v.color = v.position / radius * 0.5f + 0.5f;
    }

    const uint32_t north = 0;
    const uint32_t south = uint32_t(mesh.vertices.size()) - 1;

    // Индекс вершины в кольце i (1..stacks-1), столбце j.
    // j % slices замыкает кольцо: после последней вершины снова идёт первая.
    auto ring = [slices](uint32_t i, uint32_t j) {
        return 1 + (i - 1) * slices + (j % slices);
    };

    // Все треугольники - против часовой стрелки, если смотреть снаружи сферы.

    // Верхняя "шапка": веер треугольников вокруг северного полюса.
    for (uint32_t j = 0; j < slices; ++j) {
        mesh.indices.insert(mesh.indices.end(), {north, ring(1, j + 1), ring(1, j)});
    }

    // Средние пояса: каждый четырёхугольник между кольцами i и i+1 = 2 треугольника.
    for (uint32_t i = 1; i < stacks - 1; ++i) {
        for (uint32_t j = 0; j < slices; ++j) {
            uint32_t a = ring(i, j);         // верх, текущий столбец
            uint32_t b = ring(i, j + 1);     // верх, следующий столбец
            uint32_t c = ring(i + 1, j);     // низ, текущий столбец
            uint32_t d = ring(i + 1, j + 1); // низ, следующий столбец

            mesh.indices.insert(mesh.indices.end(), {a, b, d});
            mesh.indices.insert(mesh.indices.end(), {a, d, c});
        }
    }

    // Нижняя "шапка": веер вокруг южного полюса.
    const uint32_t last = stacks - 1;
    for (uint32_t j = 0; j < slices; ++j) {
        mesh.indices.insert(mesh.indices.end(), {ring(last, j), ring(last, j + 1), south});
    }

    return mesh;
}
