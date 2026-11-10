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

layout(set = 0, binding = 1) uniform sampler2D albedo_map;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec3 v_world_position;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 albedo = texture(albedo_map, v_uv).rgb * ubo.tint.rgb;
    vec3 N = normalize(v_world_normal);
    vec3 L = normalize(ubo.light_direction.xyz);
    vec3 V = normalize(ubo.camera_position.xyz - v_world_position);
    vec3 H = normalize(L + V);

    float diffuse = max(dot(N, L), 0.0);
    float shininess = max(ubo.material_specular.w, 1.0);
    float specular = diffuse > 0.0 ? pow(max(dot(N, H), 0.0), shininess) : 0.0;
    vec3 ambient_color = albedo * ubo.ambient_color_intensity.rgb
                         * ubo.ambient_color_intensity.w;
    vec3 light_radiance = ubo.light_color_intensity.rgb
                          * ubo.light_color_intensity.w;
    vec3 diffuse_color = albedo * diffuse * light_radiance;
    vec3 specular_color = ubo.material_specular.rgb * specular * light_radiance;
    out_color = vec4(ambient_color + diffuse_color + specular_color, 1.0);
}
