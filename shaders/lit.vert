#version 450

// набор 0 - сцена, общий для всех объектов
layout(set = 0, binding = 0) uniform SceneData {
    mat4 view_projection;
    vec4 camera_position;
    vec4 ambient;
    vec4 sun_direction;
    vec4 sun_color;
    uint point_count;
    uint spot_count;
} scene;

// набор 1 - конкретный объект
layout(set = 1, binding = 0) uniform ModelData {
    mat4 model;
    mat4 normal_matrix;
    vec4 albedo;
    vec4 specular;
} object;

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

layout(location = 0) out vec3 world_position;
layout(location = 1) out vec3 world_normal;

void main() {
    vec4 world = object.model * vec4(in_position, 1.0);

    world_position = world.xyz;
    world_normal = mat3(object.normal_matrix) * in_normal;

    gl_Position = scene.view_projection * world;
}
