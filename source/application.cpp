#include "application.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <algorithm>
#include <string>

#include <imgui.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "graphics.hpp"
#include "sphere.hpp"
#include "texture.hpp"

namespace application {

namespace {

constexpr uint32_t max_objects = 8;

struct UniformData {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 projection;
    glm::mat4 lightVP;
    glm::vec4 tint;
    glm::vec4 camera_position;
    glm::vec4 light_direction;
    glm::vec4 light_color_intensity;
    glm::vec4 ambient_color_intensity;
    glm::vec4 material_specular;
};

static_assert(sizeof(UniformData) == 4 * 64 + 6 * 16);

struct SceneObject {
    glm::vec3 position{0.0f};
    glm::vec3 rotation{0.0f};
    glm::vec3 scale{1.0f};
    glm::vec3 color{1.0f};
    glm::vec3 specular_color{1.0f};
    float shininess = 48.0f;

    bool trajectory = false;
    bool playing = true;
    float speed = 1.0f;
    float radius = 2.0f;
    float height = 0.5f;
    float waves = 3.0f;
    float spin = 2.0f;
    float anim_time = 0.0f;
};

struct Camera {
    glm::vec3 target{0.0f};
    float yaw = 90.0f;
    float pitch = 20.0f;
    float distance = 7.0f;

    bool perspective = true;
    float fov = 60.0f;
    float ortho_height = 3.0f;
    float near_plane = 0.1f;
    float far_plane = 100.0f;
};

Mesh sphere_mesh;
graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;
graphics::Buffer dynamic_uniform;
VkDeviceSize uniform_stride = 0;
textures::Texture albedo_texture;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
Mesh floor_mesh;
graphics::Buffer floor_vertex_buffer;
graphics::Buffer floor_index_buffer;

struct DirectionalLight {
    glm::vec3 direction{-0.5f, 0.9f, 0.7f};
    glm::vec3 color{1.0f, 0.98f, 0.93f};
    float intensity = 1.0f;
};

DirectionalLight directional_light;
glm::vec3 ambient_color{1.0f};
float ambient_intensity = 0.17f;
float shadow_area = 12.0f;
float shadow_bias = 1.25f;
float shadow_slope_bias = 1.75f;
constexpr uint32_t shadow_resolution = 2048;
VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_memory = VK_NULL_HANDLE;
VkImageView shadow_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
VkPipelineLayout shadow_pipeline_layout = VK_NULL_HANDLE;
bool shadow_first_frame = true;

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

std::array<SceneObject, max_objects> objects;
uint32_t object_count = 1;

Camera camera;

double last_time = 0.0;
bool first_frame = true;

bool createPipeline() {
    auto& context = graphics::internal::context;

    VkShaderModule vertex_shader = graphics::loadShaderModule("shaders/sphere.vert.spv");
    VkShaderModule fragment_shader = graphics::loadShaderModule("shaders/sphere.frag.spv");

    if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
        if (vertex_shader) {
            vkDestroyShaderModule(context.device, vertex_shader, nullptr);
        }
        if (fragment_shader) {
            vkDestroyShaderModule(context.device, fragment_shader, nullptr);
        }
        return false;
    }

    const VkPipelineShaderStageCreateInfo stages[] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vertex_shader,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = fragment_shader,
            .pName = "main",
        },
    };

    const VkVertexInputBindingDescription vertex_binding = {
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };

    const VkVertexInputAttributeDescription vertex_attributes[] = {
        {
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, position),
        },
        {
            .location = 1,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, normal),
        },
        {
            .location = 2,
            .binding = 0,
            .format = VK_FORMAT_R32G32_SFLOAT,
            .offset = offsetof(Vertex, uv),
        },
    };

    const VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vertex_binding,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = vertex_attributes,
    };

    const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };

    const VkPipelineViewportStateCreateInfo viewport_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };

    const VkPipelineRasterizationStateCreateInfo rasterization = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };

    const VkPipelineMultisampleStateCreateInfo multisample = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };

    const VkPipelineColorBlendAttachmentState blend_attachment = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };

    const VkPipelineColorBlendStateCreateInfo color_blend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &blend_attachment,
    };

    const VkDynamicState dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };

    const VkPipelineDynamicStateCreateInfo dynamic_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dynamic_states,
    };

    const VkGraphicsPipelineCreateInfo pipeline_info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depth_stencil,
        .pColorBlendState = &color_blend,
        .pDynamicState = &dynamic_state,
        .layout = pipeline_layout,
        .renderPass = context.render_pass,
        .subpass = 0,
    };

    const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
                                                      &pipeline_info, nullptr, &pipeline);

    vkDestroyShaderModule(context.device, vertex_shader, nullptr);
    vkDestroyShaderModule(context.device, fragment_shader, nullptr);

    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline\n";
        return false;
    }

    return true;
}

glm::mat4 computeModelMatrix(const SceneObject& object) {
    glm::vec3 position = object.position;
    float spin_angle = 0.0f;

    if (object.trajectory) {
        const float t = object.anim_time;
        position += glm::vec3(object.radius * std::cos(t),
                              object.height * std::sin(object.waves * t),
                              object.radius * std::sin(t));
        spin_angle = object.spin * t;
    }

    glm::mat4 m(1.0f);
    m = glm::translate(m, position);
    m = glm::rotate(m, spin_angle, glm::vec3(0.0f, 1.0f, 0.0f));
    m = glm::rotate(m, glm::radians(object.rotation.z), glm::vec3(0.0f, 0.0f, 1.0f));
    m = glm::rotate(m, glm::radians(object.rotation.y), glm::vec3(0.0f, 1.0f, 0.0f));
    m = glm::rotate(m, glm::radians(object.rotation.x), glm::vec3(1.0f, 0.0f, 0.0f));
    m = glm::scale(m, object.scale);
    return m;
}

glm::vec3 cameraEye() {
    const float yaw = glm::radians(camera.yaw);
    const float pitch = glm::radians(camera.pitch);
    return camera.target + camera.distance * glm::vec3(
        std::cos(pitch) * std::cos(yaw),
        std::sin(pitch),
        std::cos(pitch) * std::sin(yaw));
}

glm::mat4 computeViewMatrix() {
    return glm::lookAt(cameraEye(), camera.target, glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 computeLightVP() {
    glm::vec3 L = directional_light.direction;
    if (glm::length(L) < 0.001f) {
        L = glm::vec3(-0.5f, 0.9f, 0.7f);
    }
    L = glm::normalize(L);

    const glm::vec3 center = camera.target;
    const glm::vec3 eye = center + L * 22.0f;
    const glm::vec3 up = std::abs(glm::dot(L, glm::vec3(0, 1, 0))) > 0.98f
        ? glm::vec3(0, 0, 1)
        : glm::vec3(0, 1, 0);

    glm::mat4 view = glm::lookAt(eye, center, up);
    glm::mat4 proj = glm::ortho(-shadow_area, shadow_area, -shadow_area, shadow_area, 0.1f, 50.0f);
    proj[1][1] *= -1.0f;
    return proj * view;
}

glm::mat4 computeProjectionMatrix() {
    const auto extent = graphics::internal::context.swapchain_extent;
    const float aspect = float(extent.width) / float(extent.height);

    glm::mat4 projection;
    if (camera.perspective) {
        projection = glm::perspective(glm::radians(camera.fov), aspect,
                                      camera.near_plane, camera.far_plane);
    } else {
        const float h = camera.ortho_height;
        projection = glm::ortho(-h * aspect, h * aspect, -h, h,
                                camera.near_plane, camera.far_plane);
    }

    projection[1][1] *= -1.0f;
    return projection;
}

void resetObject(SceneObject& object, uint32_t index) {
    object = SceneObject{};
    object.position.x = 2.5f * float(index);
}

}

bool createShadowMap() {
    auto& c = graphics::internal::context;

    VkImageCreateInfo ii{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .extent = {shadow_resolution, shadow_resolution, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };

    VmaAllocationCreateInfo ai{
        .usage = VMA_MEMORY_USAGE_AUTO,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };

    if (vmaCreateImage(c.allocator, &ii, &ai, &shadow_image, &shadow_memory, nullptr) != VK_SUCCESS) {
        return false;
    }

    VkImageViewCreateInfo vi{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = shadow_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };

    if (vkCreateImageView(c.device, &vi, nullptr, &shadow_view) != VK_SUCCESS) {
        return false;
    }

    VkSamplerCreateInfo si{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS,
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };

    return vkCreateSampler(c.device, &si, nullptr, &shadow_sampler) == VK_SUCCESS;
}

bool createShadowPipeline() {
    auto& c = graphics::internal::context;

    VkShaderModule vs = graphics::loadShaderModule("shaders/shadow.vert.spv");
    if (!vs) {
        return false;
    }

    VkPipelineShaderStageCreateInfo stage{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT,
        .module = vs,
        .pName = "main",
    };

    VkVertexInputBindingDescription binding{
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };

    VkVertexInputAttributeDescription attribute{
        .location = 0,
        .binding = 0,
        .format = VK_FORMAT_R32G32B32_SFLOAT,
        .offset = offsetof(Vertex, position),
    };

    VkPipelineVertexInputStateCreateInfo input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 1,
        .pVertexAttributeDescriptions = &attribute,
    };

    VkPipelineInputAssemblyStateCreateInfo assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };

    VkPipelineViewportStateCreateInfo viewport{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };

    VkPipelineRasterizationStateCreateInfo raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_TRUE,
        .lineWidth = 1.0f,
    };

    VkPipelineMultisampleStateCreateInfo samples{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    VkPipelineDepthStencilStateCreateInfo depth{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };

    VkPipelineColorBlendStateCreateInfo no_color{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 0,
    };

    VkDynamicState states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
    };

    VkPipelineDynamicStateCreateInfo dynamic{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 3,
        .pDynamicStates = states,
    };

    VkPipelineRenderingCreateInfo rendering{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 0,
        .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
    };

    VkPipelineLayoutCreateInfo pli{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &descriptor_set_layout,
    };

    if (vkCreatePipelineLayout(c.device, &pli, nullptr, &shadow_pipeline_layout) != VK_SUCCESS) {
        vkDestroyShaderModule(c.device, vs, nullptr);
        return false;
    }

    VkGraphicsPipelineCreateInfo pi{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering,
        .stageCount = 1,
        .pStages = &stage,
        .pVertexInputState = &input,
        .pInputAssemblyState = &assembly,
        .pViewportState = &viewport,
        .pRasterizationState = &raster,
        .pMultisampleState = &samples,
        .pDepthStencilState = &depth,
        .pColorBlendState = &no_color,
        .pDynamicState = &dynamic,
        .layout = shadow_pipeline_layout,
        .renderPass = VK_NULL_HANDLE,
    };

    const bool ok = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &pi,
                                              nullptr, &shadow_pipeline) == VK_SUCCESS;

    vkDestroyShaderModule(c.device, vs, nullptr);
    return ok;
}

bool initialize() {
    auto& c = graphics::internal::context;

    sphere_mesh = generate_sphere(1.0f, 24, 36);

    floor_mesh.vertices = {
        {{-12.0f, -1.35f, -12.0f}, {0, 1, 0}, {0, 0}},
        {{ 12.0f, -1.35f, -12.0f}, {0, 1, 0}, {1, 0}},
        {{ 12.0f, -1.35f,  12.0f}, {0, 1, 0}, {1, 1}},
        {{-12.0f, -1.35f,  12.0f}, {0, 1, 0}, {0, 1}},
    };
    floor_mesh.indices = {0, 2, 1, 0, 3, 2};

    auto uploadMesh = [](const Mesh& mesh, graphics::Buffer& v, graphics::Buffer& i) {
        return graphics::uploadDeviceBuffer(mesh.vertices.data(),
                                            VkDeviceSize(mesh.vertices.size() * sizeof(Vertex)),
                                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, v)
            && graphics::uploadDeviceBuffer(mesh.indices.data(),
                                            VkDeviceSize(mesh.indices.size() * sizeof(uint32_t)),
                                            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, i);
    };

    if (!uploadMesh(sphere_mesh, vertex_buffer, index_buffer) ||
        !uploadMesh(floor_mesh, floor_vertex_buffer, floor_index_buffer)) {
        return false;
    }

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(c.physical_device, &properties);

    VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
    if (alignment == 0) {
        alignment = 1;
    }
    uniform_stride = (sizeof(UniformData) + alignment - 1) / alignment * alignment;

    if (!graphics::createBuffer(uniform_stride * (max_objects + 1),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, dynamic_uniform)) {
        return false;
    }

    if (!textures::load("textures/earth.png", albedo_texture)) {
        return false;
    }

    if (!createShadowMap()) {
        return false;
    }

    const VkDescriptorSetLayoutBinding bindings[] = {
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 2,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
    };

    VkDescriptorSetLayoutCreateInfo li{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };

    if (vkCreateDescriptorSetLayout(c.device, &li, nullptr, &descriptor_set_layout) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorPoolSize sizes[] = {
        {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1},
        {.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 2},
    };

    VkDescriptorPoolCreateInfo pi{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 2,
        .pPoolSizes = sizes,
    };

    if (vkCreateDescriptorPool(c.device, &pi, nullptr, &descriptor_pool) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetAllocateInfo dai{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &descriptor_set_layout,
    };

    if (vkAllocateDescriptorSets(c.device, &dai, &descriptor_set) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorBufferInfo bi{
        .buffer = dynamic_uniform.buffer,
        .offset = 0,
        .range = sizeof(UniformData),
    };

    VkDescriptorImageInfo albedo{
        .sampler = albedo_texture.sampler,
        .imageView = albedo_texture.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };

    VkDescriptorImageInfo shadow{
        .sampler = shadow_sampler,
        .imageView = shadow_view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    };

    VkWriteDescriptorSet writes[3]{};

    writes[0] = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = descriptor_set,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
        .pBufferInfo = &bi,
    };
    writes[1] = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = descriptor_set,
        .dstBinding = 1,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &albedo,
    };
    writes[2] = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = descriptor_set,
        .dstBinding = 2,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &shadow,
    };

    vkUpdateDescriptorSets(c.device, 3, writes, 0, nullptr);

    VkPipelineLayoutCreateInfo pli{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &descriptor_set_layout,
    };

    if (vkCreatePipelineLayout(c.device, &pli, nullptr, &pipeline_layout) != VK_SUCCESS) {
        return false;
    }

    for (uint32_t i = 0; i < max_objects; ++i) {
        resetObject(objects[i], i);
    }

    return createPipeline() && createShadowPipeline();
}

void shutdown() {
    auto& c = graphics::internal::context;
    vkQueueWaitIdle(c.graphics_queue);

    if (shadow_pipeline) {
        vkDestroyPipeline(c.device, shadow_pipeline, nullptr);
    }
    if (shadow_pipeline_layout) {
        vkDestroyPipelineLayout(c.device, shadow_pipeline_layout, nullptr);
    }
    if (pipeline) {
        vkDestroyPipeline(c.device, pipeline, nullptr);
    }
    if (pipeline_layout) {
        vkDestroyPipelineLayout(c.device, pipeline_layout, nullptr);
    }
    if (descriptor_pool) {
        vkDestroyDescriptorPool(c.device, descriptor_pool, nullptr);
    }
    if (descriptor_set_layout) {
        vkDestroyDescriptorSetLayout(c.device, descriptor_set_layout, nullptr);
    }
    if (shadow_sampler) {
        vkDestroySampler(c.device, shadow_sampler, nullptr);
    }
    if (shadow_view) {
        vkDestroyImageView(c.device, shadow_view, nullptr);
    }
    if (shadow_image) {
        vmaDestroyImage(c.allocator, shadow_image, shadow_memory);
    }

    textures::destroy(albedo_texture);
    graphics::destroyBuffer(dynamic_uniform);
    graphics::destroyBuffer(index_buffer);
    graphics::destroyBuffer(vertex_buffer);
    graphics::destroyBuffer(floor_index_buffer);
    graphics::destroyBuffer(floor_vertex_buffer);
}

void update(double time) {
    const float dt = first_frame ? 0.0f : float(time - last_time);
    last_time = time;
    first_frame = false;

    for (uint32_t i = 0; i < object_count; ++i) {
        SceneObject& object = objects[i];
        if (object.playing) {
            object.anim_time += dt * object.speed;
        }
    }

    ImGui::SetNextWindowSize(ImVec2(380, 600), ImGuiCond_FirstUseEver);
    ImGui::Begin("Scene controls");

    ImGui::Text("Sphere: %zu vertices, %zu triangles",
                sphere_mesh.vertices.size(), sphere_mesh.indices.size() / 3);
    ImGui::Text("%.1f FPS", double(ImGui::GetIO().Framerate));

    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        int projection = camera.perspective ? 0 : 1;
        ImGui::RadioButton("Perspective", &projection, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Orthographic", &projection, 1);
        camera.perspective = (projection == 0);

        if (camera.perspective) {
            ImGui::SliderFloat("FOV", &camera.fov, 20.0f, 120.0f, "%.0f deg");
        } else {
            ImGui::SliderFloat("Ortho height", &camera.ortho_height, 0.5f, 10.0f);
        }
        ImGui::SliderFloat("Near", &camera.near_plane, 0.01f, 5.0f);
        ImGui::SliderFloat("Far", &camera.far_plane, 10.0f, 200.0f);

        ImGui::SliderFloat("Yaw", &camera.yaw, -180.0f, 180.0f, "%.0f deg");
        ImGui::SliderFloat("Pitch", &camera.pitch, -89.0f, 89.0f, "%.0f deg");
        ImGui::SliderFloat("Distance", &camera.distance, 1.0f, 30.0f);
        ImGui::DragFloat3("Target", glm::value_ptr(camera.target), 0.05f);
    }

    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::DragFloat3("Direction", glm::value_ptr(directional_light.direction), 0.01f);
        ImGui::ColorEdit3("Light color", glm::value_ptr(directional_light.color));
        ImGui::SliderFloat("Light intensity", &directional_light.intensity, 0.0f, 5.0f);
    }

    if (ImGui::CollapsingHeader("Ambient light")) {
        ImGui::ColorEdit3("Ambient color", glm::value_ptr(ambient_color));
        ImGui::SliderFloat("Ambient intensity", &ambient_intensity, 0.0f, 2.0f);
    }

    if (ImGui::CollapsingHeader("Shadow mapping", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Shadow area", &shadow_area, 3.0f, 30.0f);
        ImGui::SliderFloat("Depth bias", &shadow_bias, 0.0f, 5.0f);
        ImGui::SliderFloat("Slope bias", &shadow_slope_bias, 0.0f, 5.0f);
        ImGui::TextUnformatted("2048 x 2048 depth map, updated every frame");
    }

    ImGui::SeparatorText("Objects");
    ImGui::Text("Count: %u / %u", object_count, max_objects);
    ImGui::SameLine();

    if (ImGui::Button("Add") && object_count < max_objects) {
        resetObject(objects[object_count], object_count);
        ++object_count;
    }
    ImGui::SameLine();
    if (ImGui::Button("Remove") && object_count > 1) {
        --object_count;
    }

    for (uint32_t i = 0; i < object_count; ++i) {
        SceneObject& object = objects[i];

        ImGui::PushID(int(i));

        char header[32];
        std::snprintf(header, sizeof(header), "Sphere %u", i + 1);

        if (ImGui::CollapsingHeader(header, i == 0 ? ImGuiTreeNodeFlags_DefaultOpen : 0)) {
            ImGui::DragFloat3("Position", glm::value_ptr(object.position), 0.05f);
            ImGui::DragFloat3("Rotation", glm::value_ptr(object.rotation), 1.0f, -360.0f, 360.0f, "%.0f");
            ImGui::DragFloat3("Scale", glm::value_ptr(object.scale), 0.01f, 0.05f, 10.0f);

            ImGui::ColorEdit3("Albedo tint", glm::value_ptr(object.color));
            ImGui::ColorEdit3("Specular color", glm::value_ptr(object.specular_color));
            ImGui::SliderFloat("Shininess", &object.shininess, 1.0f, 256.0f);

            ImGui::Checkbox("Trajectory", &object.trajectory);
            if (object.trajectory) {
                if (ImGui::Button(object.playing ? "Pause" : "Play")) {
                    object.playing = !object.playing;
                }
                ImGui::SameLine();
                if (ImGui::Button("Restart")) {
                    object.anim_time = 0.0f;
                }
                ImGui::SliderFloat("Speed", &object.speed, 0.0f, 5.0f);
                ImGui::SliderFloat("Radius", &object.radius, 0.0f, 5.0f);
                ImGui::SliderFloat("Height", &object.height, 0.0f, 3.0f);
                ImGui::SliderFloat("Waves", &object.waves, 0.0f, 10.0f);
                ImGui::SliderFloat("Spin", &object.spin, -10.0f, 10.0f);
            }
        }

        ImGui::PopID();
    }

    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    auto& c = graphics::internal::context;
    if (!fd.command_buffer) {
        return;
    }

    const glm::mat4 view = computeViewMatrix();
    const glm::mat4 projection = computeProjectionMatrix();
    const glm::mat4 lightVP = computeLightVP();

    glm::vec3 L = directional_light.direction;
    if (glm::length(L) < 0.001f) {
        L = glm::vec3(-0.5f, 0.9f, 0.7f);
    }
    L = glm::normalize(L);

    for (uint32_t i = 0; i <= object_count; ++i) {
        const bool floor = (i == object_count);
        const SceneObject& o = objects[floor ? 0 : i];

        const UniformData data{
            .model = floor ? glm::mat4(1.0f) : computeModelMatrix(o),
            .view = view,
            .projection = projection,
            .lightVP = lightVP,
            .tint = floor ? glm::vec4(0.62f, 0.64f, 0.68f, 0.0f) : glm::vec4(o.color, 1.0f),
            .camera_position = glm::vec4(cameraEye(), 1.0f),
            .light_direction = glm::vec4(L, 0.0f),
            .light_color_intensity = glm::vec4(directional_light.color, directional_light.intensity),
            .ambient_color_intensity = glm::vec4(ambient_color, ambient_intensity),
            .material_specular = floor ? glm::vec4(0.08f, 0.08f, 0.08f, 32.0f)
                                       : glm::vec4(o.specular_color, o.shininess),
        };

        vmaCopyMemoryToAllocation(c.allocator, &data, dynamic_uniform.allocation,
                                  uniform_stride * i, sizeof(data));
    }

    const VkCommandBuffer cmd = fd.command_buffer;

    VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };

    vkBeginCommandBuffer(cmd, &begin);

    VkImageMemoryBarrier to_depth{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = shadow_first_frame ? 0u : VK_ACCESS_SHADER_READ_BIT,
        .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout = shadow_first_frame ? VK_IMAGE_LAYOUT_UNDEFINED
                                        : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = shadow_image,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };

    vkCmdPipelineBarrier(cmd,
        shadow_first_frame ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &to_depth);

    shadow_first_frame = false;

    VkRenderingAttachmentInfo depth_attachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = shadow_view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {1.0f, 0}},
    };

    VkRenderingInfo rendering{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {shadow_resolution, shadow_resolution}},
        .layerCount = 1,
        .colorAttachmentCount = 0,
        .pDepthAttachment = &depth_attachment,
    };

    vkCmdBeginRendering(cmd, &rendering);

    VkViewport shadow_viewport{
        .width = float(shadow_resolution),
        .height = float(shadow_resolution),
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };

    VkRect2D shadow_scissor{{0, 0}, {shadow_resolution, shadow_resolution}};

    vkCmdSetViewport(cmd, 0, 1, &shadow_viewport);
    vkCmdSetScissor(cmd, 0, 1, &shadow_scissor);
    vkCmdSetDepthBias(cmd, shadow_bias, 0.0f, shadow_slope_bias);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);

    auto drawMesh = [&](const graphics::Buffer& vb, const graphics::Buffer& ib,
                        uint32_t index_count, uint32_t index, VkPipelineLayout layout) {
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vb.buffer, &offset);
        vkCmdBindIndexBuffer(cmd, ib.buffer, 0, VK_INDEX_TYPE_UINT32);
        const uint32_t dynamic_offset = uint32_t(uniform_stride * index);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                0, 1, &descriptor_set, 1, &dynamic_offset);
        vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);
    };

    for (uint32_t i = 0; i < object_count; ++i) {
        drawMesh(vertex_buffer, index_buffer, uint32_t(sphere_mesh.indices.size()),
                 i, shadow_pipeline_layout);
    }

    drawMesh(floor_vertex_buffer, floor_index_buffer, uint32_t(floor_mesh.indices.size()),
             object_count, shadow_pipeline_layout);

    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier to_sample{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = shadow_image,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };

    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &to_sample);

    VkClearValue clears[2]{};
    clears[0].color = {{0.08f, 0.08f, 0.10f, 1.0f}};
    clears[1].depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo rpi{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = c.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = {{0, 0}, c.swapchain_extent},
        .clearValueCount = 2,
        .pClearValues = clears,
    };

    vkCmdBeginRenderPass(cmd, &rpi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    VkViewport viewport{
        .width = float(c.swapchain_extent.width),
        .height = float(c.swapchain_extent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };

    VkRect2D scissor{{0, 0}, c.swapchain_extent};

    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    for (uint32_t i = 0; i < object_count; ++i) {
        drawMesh(vertex_buffer, index_buffer, uint32_t(sphere_mesh.indices.size()),
                 i, pipeline_layout);
    }

    drawMesh(floor_vertex_buffer, floor_index_buffer, uint32_t(floor_mesh.indices.size()),
             object_count, pipeline_layout);

    vkCmdEndRenderPass(cmd);

    vkEndCommandBuffer(cmd);
}

}