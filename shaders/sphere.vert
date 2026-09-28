#version 450

// set = 0, binding = 0 - uniform buffer, который мы привяжем через descriptor set.
layout(set = 0, binding = 0) uniform UniformData {
    mat4 model;      // положение/поворот/масштаб объекта в мире
    mat4 view;       // камера
    mat4 projection; // перспектива или ортография
    vec4 tint;       // цвет из ImGui::ColorEdit (vec4, а не vec3 - из-за выравнивания std140)
} ubo;

// Совпадает с layout структуры Vertex на C++: сначала позиция, потом цвет.
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;

layout(location = 0) out vec3 frag_color;

void main() {
    // Локальные координаты -> мировые -> координаты камеры -> clip space.
    // Умножение справа налево: сначала model, потом view, потом projection.
    gl_Position = ubo.projection * ubo.view * ubo.model * vec4(in_position, 1.0);

    // Доп. задание 5: цвет вершины умножается на выбранный в интерфейсе.
    frag_color = in_color * ubo.tint.rgb;
}
