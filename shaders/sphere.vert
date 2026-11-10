#version 450

layout(set = 0, binding = 0) uniform ModelData {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 tint;
    vec4 camera_position;
    vec4 light_direction;
    vec4 light_color_intensity;
    vec4 ambient_color_intensity;
    vec4 material_specular;
} ubo;

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec3 v_world_position;

void main() {
    vec4 world = ubo.model * vec4(in_position, 1.0);
    gl_Position = ubo.projection * ubo.view * world;
    v_world_position = world.xyz;
    v_world_normal = normalize(transpose(inverse(mat3(ubo.model))) * in_normal);
    v_uv = in_uv;
}
