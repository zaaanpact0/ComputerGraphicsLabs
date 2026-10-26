#version 450

layout(set = 0, binding = 0) uniform SceneData {
    mat4 view_projection;
    vec4 camera_position;
    vec4 ambient;
    vec4 sun_direction;
    vec4 sun_color;
    uint point_count;
    uint spot_count;
} scene;

struct PointLight {
    vec3 position;
    float intensity;
    vec3 color;
    float padding;
};

struct SpotLight {
    vec3 position;
    float intensity;
    vec3 direction;
    float inner_cos;
    vec3 color;
    float outer_cos;
};

// доп. 2, 3: массивы без размера, сколько источников - знает только CPU
layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

layout(set = 1, binding = 0) uniform ModelData {
    mat4 model;
    mat4 normal_matrix;
    vec4 albedo;
    vec4 specular; // rgb - цвет блика, w - коэффициент блеска
} object;

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 world_normal;

layout(location = 0) out vec4 out_color;

// N - нормаль, V - к камере, L - к источнику, все длины 1
vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 light) {
    float diffuse = max(dot(N, L), 0.0);

    vec3 H = normalize(L + V);
    float specular = diffuse > 0.0 ? pow(max(dot(N, H), 0.0), object.specular.w) : 0.0;

    return (object.albedo.rgb * diffuse + object.specular.rgb * specular) * light;
}

void main() {
    vec3 N = normalize(world_normal);
    vec3 V = normalize(scene.camera_position.xyz - world_position);

    vec3 color = scene.ambient.rgb * object.albedo.rgb;

    // направленный: везде одно направление, без затухания
    color += blinnPhong(N, V, normalize(-scene.sun_direction.xyz), scene.sun_color.rgb);

    for (uint i = 0; i < scene.point_count; ++i) {
        PointLight light = point_lights[i];

        vec3 to_light = light.position - world_position;
        float distance2 = max(dot(to_light, to_light), 0.0001);
        vec3 L = to_light / sqrt(distance2);

        // закон обратных квадратов
        vec3 radiance = light.color * light.intensity / distance2;
        color += blinnPhong(N, V, L, radiance);
    }

    for (uint i = 0; i < scene.spot_count; ++i) {
        SpotLight light = spot_lights[i];

        vec3 to_light = light.position - world_position;
        float distance2 = max(dot(to_light, to_light), 0.0001);
        vec3 L = to_light / sqrt(distance2);

        // косинус угла между осью прожектора и лучом до точки
        float cos_angle = dot(-L, light.direction);

        // внутри inner - 1, снаружи outer - 0, между ними плавно
        float cone;
        if (light.inner_cos > light.outer_cos) {
            cone = clamp((cos_angle - light.outer_cos) / (light.inner_cos - light.outer_cos), 0.0, 1.0);
        } else {
            cone = cos_angle >= light.outer_cos ? 1.0 : 0.0;
        }

        vec3 radiance = light.color * light.intensity * cone / distance2;
        color += blinnPhong(N, V, L, radiance);
    }

    out_color = vec4(color, 1.0);
}
