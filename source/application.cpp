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
    glm::vec4 tint;
    glm::vec4 camera_position;
    glm::vec4 light_direction;
    glm::vec4 light_color_intensity;
    glm::vec4 ambient_color_intensity;
    glm::vec4 material_specular;
};
static_assert(sizeof(UniformData) == 3 * 64 + 6 * 16);

struct SceneObject {
    glm::vec3 position{0.0f};
    glm::vec3 rotation{0.0f};
    glm::vec3 scale{1.0f};
    glm::vec3 color{1.0f};
    glm::vec3 specular_color{0.65f};
    float shininess = 32.0f;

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

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

std::array<SceneObject, max_objects> objects;
uint32_t object_count = 1;

Camera camera;

struct DirectionalLight {
    glm::vec3 direction{-0.5f, 0.9f, 0.7f};
    glm::vec3 color{1.0f, 0.98f, 0.93f};
    float intensity = 1.0f;
};
struct AmbientLight {
    glm::vec3 color{1.0f};
    float intensity = 0.12f;
};
DirectionalLight directional_light;
AmbientLight ambient_light;

double last_time = 0.0;
bool first_frame = true;

bool createPipeline() {
    auto& context = graphics::internal::context;

    VkShaderModule vertex_shader = graphics::loadShaderModule("shaders/sphere.vert.spv");
    VkShaderModule fragment_shader = graphics::loadShaderModule("shaders/sphere.frag.spv");
    if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
        if (vertex_shader)
            vkDestroyShaderModule(context.device, vertex_shader, nullptr);
        if (fragment_shader)
            vkDestroyShaderModule(context.device, fragment_shader, nullptr);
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

glm::mat4 computeViewMatrix() {
    const float yaw = glm::radians(camera.yaw);
    const float pitch = glm::radians(camera.pitch);

    const glm::vec3 eye = camera.target + camera.distance * glm::vec3(std::cos(pitch) * std::cos(yaw),
                                                      std::sin(pitch),
                                                      std::cos(pitch) * std::sin(yaw));

    return glm::lookAt(eye, camera.target, glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::vec3 computeCameraPosition() {
    const float yaw = glm::radians(camera.yaw);
    const float pitch = glm::radians(camera.pitch);
    return camera.target + camera.distance * glm::vec3(
        std::cos(pitch) * std::cos(yaw), std::sin(pitch),
        std::cos(pitch) * std::sin(yaw));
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

} // namespace

bool initialize() {
    auto& c = graphics::internal::context;

    sphere_mesh = generate_sphere(1.0f, 24, 36);
    auto vertex_bytes = VkDeviceSize(sphere_mesh.vertices.size() * sizeof(Vertex));
    auto index_bytes = VkDeviceSize(sphere_mesh.indices.size() * sizeof(uint32_t));

    if (!graphics::uploadDeviceBuffer(sphere_mesh.vertices.data(), vertex_bytes,
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
        !graphics::uploadDeviceBuffer(sphere_mesh.indices.data(), index_bytes,
                                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer))
        return false;

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(c.physical_device, &properties);
    VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
    if (alignment == 0)
        alignment = 1;
    uniform_stride = (sizeof(UniformData) + alignment - 1) / alignment * alignment;

    if (!graphics::createBuffer(uniform_stride * max_objects,
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, dynamic_uniform))
        return false;

    if (!textures::load("textures/earth.png", albedo_texture))
        return false;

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
    };

    VkDescriptorSetLayoutCreateInfo li{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = bindings,
    };
    if (vkCreateDescriptorSetLayout(c.device, &li, nullptr, &descriptor_set_layout) != VK_SUCCESS)
        return false;

    VkDescriptorPoolSize sizes[] = {
        {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1},
        {.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1},
    };
    VkDescriptorPoolCreateInfo pi{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 2,
        .pPoolSizes = sizes,
    };
    if (vkCreateDescriptorPool(c.device, &pi, nullptr, &descriptor_pool) != VK_SUCCESS)
        return false;

    VkDescriptorSetAllocateInfo ai{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &descriptor_set_layout,
    };
    if (vkAllocateDescriptorSets(c.device, &ai, &descriptor_set) != VK_SUCCESS)
        return false;

    VkDescriptorBufferInfo bi{
        .buffer = dynamic_uniform.buffer,
        .offset = 0,
        .range = sizeof(UniformData),
    };
    VkDescriptorImageInfo image_info{
        .sampler = albedo_texture.sampler,
        .imageView = albedo_texture.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };

    VkWriteDescriptorSet writes[2]{};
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
        .pImageInfo = &image_info,
    };
    vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);

    VkPipelineLayoutCreateInfo pli{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &descriptor_set_layout,
    };
    if (vkCreatePipelineLayout(c.device, &pli, nullptr, &pipeline_layout) != VK_SUCCESS)
        return false;

    for (uint32_t i = 0; i < max_objects; ++i)
        resetObject(objects[i], i);

    return createPipeline();
}

void shutdown() {
    auto& c = graphics::internal::context;

    vkQueueWaitIdle(c.graphics_queue);
    if (pipeline)
        vkDestroyPipeline(c.device, pipeline, nullptr);
    if (pipeline_layout)
        vkDestroyPipelineLayout(c.device, pipeline_layout, nullptr);
    if (descriptor_pool)
        vkDestroyDescriptorPool(c.device, descriptor_pool, nullptr);
    if (descriptor_set_layout)
        vkDestroyDescriptorSetLayout(c.device, descriptor_set_layout, nullptr);
    textures::destroy(albedo_texture);
    graphics::destroyBuffer(dynamic_uniform);
    graphics::destroyBuffer(index_buffer);
    graphics::destroyBuffer(vertex_buffer);
}

void update(double time) {
    const float dt = first_frame ? 0.0f : float(time - last_time);
    last_time = time;
    first_frame = false;

    for (uint32_t i = 0; i < object_count; ++i) {
        SceneObject& object = objects[i];
        if (object.trajectory && object.playing) {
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
        ImGui::DragFloat3("Direction", glm::value_ptr(directional_light.direction), 0.02f, -10.0f, 10.0f);
        ImGui::ColorEdit3("Light color", glm::value_ptr(directional_light.color));
        ImGui::SliderFloat("Light intensity", &directional_light.intensity, 0.0f, 5.0f);
    }
    if (ImGui::CollapsingHeader("Ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Ambient color", glm::value_ptr(ambient_light.color));
        ImGui::SliderFloat("Ambient intensity", &ambient_light.intensity, 0.0f, 1.0f);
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
    auto& context = graphics::internal::context;

    if (fd.command_buffer == VK_NULL_HANDLE) {
        return;
    }

    const glm::mat4 view = computeViewMatrix();
    const glm::mat4 projection = computeProjectionMatrix();

    for (uint32_t i = 0; i < object_count; ++i) {
        const SceneObject& object = objects[i];

        const UniformData data = {
            .model = computeModelMatrix(object),
            .view = view,
            .projection = projection,
            .tint = glm::vec4(object.color, 1.0f),
            .camera_position = glm::vec4(computeCameraPosition(), 1.0f),
            .light_direction = glm::vec4(
                glm::length(directional_light.direction) > 0.0001f
                    ? glm::normalize(directional_light.direction)
                    : glm::vec3(0.0f, 1.0f, 0.0f),
                0.0f),
            .light_color_intensity = glm::vec4(directional_light.color, directional_light.intensity),
            .ambient_color_intensity = glm::vec4(ambient_light.color, ambient_light.intensity),
            .material_specular = glm::vec4(object.specular_color, object.shininess),
        };
        if (vmaCopyMemoryToAllocation(context.allocator, &data, dynamic_uniform.allocation,
                                      uniform_stride * i, sizeof(data)) != VK_SUCCESS) {
            std::cerr << "Failed to update dynamic uniform buffer for sphere " << i << "\n";
        }
    }

    const VkCommandBuffer cmd = fd.command_buffer;

    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cmd, &begin_info);

    VkClearValue clear_values[2] = {};
    clear_values[0].color = {{0.08f, 0.08f, 0.10f, 1.0f}};
    clear_values[1].depthStencil = {1.0f, 0};

    const VkRenderPassBeginInfo render_pass_info = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = {.offset = {0, 0}, .extent = context.swapchain_extent},
        .clearValueCount = 2,
        .pClearValues = clear_values,
    };
    vkCmdBeginRenderPass(cmd, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    const VkViewport viewport = {
        .x = 0.0f,
        .y = 0.0f,
        .width = float(context.swapchain_extent.width),
        .height = float(context.swapchain_extent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    const VkRect2D scissor = {.offset = {0, 0}, .extent = context.swapchain_extent};
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer.buffer, &offset);
    vkCmdBindIndexBuffer(cmd, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

    for (uint32_t i = 0; i < object_count; ++i) {
        const uint32_t dynamic_offset = uint32_t(uniform_stride * i);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                0, 1, &descriptor_set, 1, &dynamic_offset);
        vkCmdDrawIndexed(cmd, uint32_t(sphere_mesh.indices.size()), 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

}