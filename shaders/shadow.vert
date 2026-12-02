#version 450
layout(set=0,binding=0) uniform ModelData {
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
layout(location=0) in vec3 in_position;
void main(){
 gl_Position=ubo.lightVP*ubo.model*vec4(in_position,1.0);
}
