#version 450

layout(set = 0, binding = 0) uniform ModelData {
    mat4 model;
    mat4 view;
    mat4 projection;
    mat4 lightVP;
    vec4 tint;
    vec4 camera_position;
    vec4 light_direction;
    vec4 light_color_intensity;
    vec4 ambient_color_intensity;
    vec4 material_specular;
} ubo;

layout(set = 0, binding = 1) uniform sampler2D albedo_map;
layout(set = 0, binding = 2) uniform sampler2DShadow shadow_map;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec3 v_world_position;

layout(location = 0) out vec4 out_color;

float getShadow(vec3 world_pos) {
    vec4 p = ubo.lightVP * vec4(world_pos, 1.0);
    vec3 q = p.xyz / p.w;
    vec2 uv = q.xy * 0.5 + 0.5;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || q.z <= 0.0 || q.z >= 1.0) {
        return 1.0;
    }

    return texture(shadow_map, vec3(uv, q.z));
}

void main() {
    vec3 albedo = mix(ubo.tint.rgb,
                      texture(albedo_map, v_uv).rgb * ubo.tint.rgb,
                      ubo.tint.a);

    vec3 N = normalize(v_world_normal);
    vec3 L = normalize(ubo.light_direction.xyz);
    vec3 V = normalize(ubo.camera_position.xyz - v_world_position);
    vec3 H = normalize(L + V);

    float diffuse = max(dot(N, L), 0.0);

    float shininess = max(ubo.material_specular.w, 1.0);
    float specular = diffuse > 0.0 ? pow(max(dot(N, H), 0.0), shininess) : 0.0;

    vec3 ambient = albedo * ubo.ambient_color_intensity.rgb * ubo.ambient_color_intensity.w;

    vec3 radiance = ubo.light_color_intensity.rgb * ubo.light_color_intensity.w;

    float visibility = getShadow(v_world_position);

    vec3 lit = (albedo * diffuse + ubo.material_specular.rgb * specular) * radiance * visibility;

    out_color = vec4(ambient + lit, 1.0);
}