#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include <imgui.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "graphics.hpp"
#include "mesh.hpp"

namespace application {

namespace {

constexpr uint32_t max_spheres = 8;
constexpr uint32_t model_set_count = max_spheres + 1; // + пол

// как SceneData в шейдерах (std140)
struct SceneData {
	glm::mat4 view_projection;
	glm::vec4 camera_position;
	glm::vec4 ambient;
	glm::vec4 sun_direction;
	glm::vec4 sun_color;
	uint32_t point_count;
	uint32_t spot_count;
	uint32_t padding[2];
};
static_assert(sizeof(SceneData) == 64 + 4 * 16 + 16, "SceneData must match std140 layout");

// как ModelData в шейдерах (std140)
struct ModelData {
	glm::mat4 model;
	glm::mat4 normal_matrix;
	glm::vec4 albedo;
	glm::vec4 specular;
};
static_assert(sizeof(ModelData) == 2 * 64 + 2 * 16, "ModelData must match std140 layout");

// как PointLight и SpotLight в lit.frag (std430)
struct PointLight {
	glm::vec3 position{0.0f, 1.5f, 0.0f};
	float intensity = 8.0f;
	glm::vec3 color{1.0f};
	float padding = 0.0f;
};
static_assert(sizeof(PointLight) == 32, "PointLight must match std430 layout");

struct SpotLightGpu {
	glm::vec3 position;
	float intensity;
	glm::vec3 direction;
	float inner_cos;
	glm::vec3 color;
	float outer_cos;
};
static_assert(sizeof(SpotLightGpu) == 48, "SpotLight must match std430 layout");

// в интерфейсе углы в градусах, в шейдер уходят косинусы
struct SpotLight {
	glm::vec3 position{0.0f, 5.0f, 0.0f};
	glm::vec3 direction{0.0f, -1.0f, 0.0f};
	glm::vec3 color{1.0f};
	float intensity = 30.0f;
	float inner_angle = 15.0f;
	float outer_angle = 25.0f;
};

struct Material {
	glm::vec3 albedo{0.8f};
	glm::vec3 specular_color{0.5f};
	float shininess = 32.0f;
};

struct SceneObject {
	glm::vec3 position{0.0f};
	glm::vec3 rotation{0.0f};
	glm::vec3 scale{1.0f};
	Material material;

	bool trajectory = false;
	bool playing = true;
	float speed = 1.0f;
	float radius = 2.0f;
	float height = 0.5f;
	float waves = 3.0f;
	float spin = 2.0f;
	float anim_time = 0.0f;

	graphics::Buffer uniform_buffer;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

struct Camera {
	glm::vec3 position{0.0f, 2.0f, 8.0f};
	float yaw = -90.0f;
	float pitch = -12.0f;
	float fov = 60.0f;
	float near_plane = 0.1f;
	float far_plane = 100.0f;

	float move_speed = 4.0f;
	float mouse_sensitivity = 0.15f;
};

// где лежит меш внутри общих буферов вершин и индексов
struct MeshRange {
	uint32_t first_index;
	uint32_t index_count;
	int32_t vertex_offset;
};

// storage-буфер, который растёт, когда источников становится больше
struct LightBuffer {
	graphics::Buffer buffer;
	uint32_t capacity = 0;
	uint32_t binding = 0;
	VkDeviceSize element_size = 0;
};

Mesh sphere_mesh;
MeshRange sphere_range;
MeshRange plane_range;
graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;

VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

VkDescriptorSet scene_set = VK_NULL_HANDLE;
graphics::Buffer scene_buffer;
LightBuffer point_buffer;
LightBuffer spot_buffer;

std::array<SceneObject, max_spheres> spheres;
uint32_t sphere_count = 1;

SceneObject floor_object;
bool show_floor = true;

Camera camera;

glm::vec3 ambient_color{1.0f};
float ambient_intensity = 0.05f;

glm::vec3 sun_direction{-0.4f, -1.0f, -0.3f};
glm::vec3 sun_color{1.0f, 0.95f, 0.85f};
float sun_intensity = 0.3f;

std::vector<PointLight> point_lights;
std::vector<SpotLight> spot_lights;

double last_time = 0.0;
bool first_frame = true;

bool createPipeline() {
	auto& context = graphics::internal::context;

	VkShaderModule vertex_shader = graphics::loadShaderModule("shaders/lit.vert.spv");
	VkShaderModule fragment_shader = graphics::loadShaderModule("shaders/lit.frag.spv");
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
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
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 2,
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

	// задние грани не рисуем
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

void writeBufferDescriptor(VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                           const graphics::Buffer& buffer) {
	const VkDescriptorBufferInfo buffer_info = {
		.buffer = buffer.buffer,
		.offset = 0,
		.range = buffer.size,
	};

	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set,
		.dstBinding = binding,
		.dstArrayElement = 0,
		.descriptorCount = 1,
		.descriptorType = type,
		.pBufferInfo = &buffer_info,
	};

	vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}

// если источников больше, чем влезает, пересоздаём буфер в 2 раза больше
bool reserveLights(LightBuffer& lights, uint32_t count) {
	if (count <= lights.capacity) {
		return true;
	}

	uint32_t capacity = std::max(lights.capacity, 4u);
	while (capacity < count) {
		capacity *= 2;
	}

	// старый буфер уже не используется: prepare() дождался конца прошлого кадра
	graphics::destroyBuffer(lights.buffer);
	if (!graphics::createBuffer(capacity * lights.element_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                            lights.buffer)) {
		lights.capacity = 0;
		return false;
	}

	lights.capacity = capacity;
	writeBufferDescriptor(scene_set, lights.binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, lights.buffer);
	return true;
}

glm::vec3 safeNormalize(glm::vec3 v, glm::vec3 fallback) {
	const float length = glm::length(v);
	return length > 1e-4f ? v / length : fallback;
}

glm::vec3 cameraForward() {
	const float yaw = glm::radians(camera.yaw);
	const float pitch = glm::radians(camera.pitch);
	return {std::cos(pitch) * std::cos(yaw), std::sin(pitch), std::cos(pitch) * std::sin(yaw)};
}

glm::mat4 computeViewProjection() {
	const glm::mat4 view = glm::lookAt(camera.position, camera.position + cameraForward(),
	                                   glm::vec3(0.0f, 1.0f, 0.0f));

	const auto extent = graphics::internal::context.swapchain_extent;
	const float aspect = float(extent.width) / float(extent.height);

	glm::mat4 projection = glm::perspective(glm::radians(camera.fov), aspect,
	                                        camera.near_plane, camera.far_plane);
	// в vulkan ось Y вниз
	projection[1][1] *= -1.0f;

	return projection * view;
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

void writeModelData(const SceneObject& object) {
	const glm::mat4 model = computeModelMatrix(object);

	const ModelData data = {
		.model = model,
		// для нормалей: при неравномерном масштабе просто model их перекосит
		.normal_matrix = glm::transpose(glm::inverse(model)),
		.albedo = glm::vec4(object.material.albedo, 1.0f),
		.specular = glm::vec4(object.material.specular_color, object.material.shininess),
	};

	graphics::writeBuffer(object.uniform_buffer, &data, sizeof(data));
}

void resetSphere(SceneObject& object, uint32_t index) {
	const graphics::Buffer buffer = object.uniform_buffer;
	const VkDescriptorSet set = object.descriptor_set;

	object = SceneObject{};
	object.uniform_buffer = buffer;
	object.descriptor_set = set;

	object.position.x = 2.5f * float(index);
	object.material.albedo = glm::vec3(0.9f, 0.3f, 0.25f);
}

void materialUi(Material& material) {
	ImGui::ColorEdit3("Albedo", glm::value_ptr(material.albedo));
	ImGui::ColorEdit3("Specular", glm::value_ptr(material.specular_color));
	ImGui::SliderFloat("Shininess", &material.shininess, 1.0f, 256.0f, "%.0f",
	                   ImGuiSliderFlags_Logarithmic);
}

void moveCamera(float dt) {
	const ImGuiIO& io = ImGui::GetIO();

	// ПКМ зажата - крутим камеру мышью
	if (!io.WantCaptureMouse && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
		camera.yaw += io.MouseDelta.x * camera.mouse_sensitivity;
		camera.pitch -= io.MouseDelta.y * camera.mouse_sensitivity;
	}
	camera.pitch = std::clamp(camera.pitch, -89.0f, 89.0f);

	if (io.WantCaptureKeyboard) {
		return;
	}

	const glm::vec3 up{0.0f, 1.0f, 0.0f};
	const glm::vec3 forward = cameraForward();
	const glm::vec3 right = glm::normalize(glm::cross(forward, up));

	glm::vec3 move{0.0f};
	if (ImGui::IsKeyDown(ImGuiKey_W)) move += forward;
	if (ImGui::IsKeyDown(ImGuiKey_S)) move -= forward;
	if (ImGui::IsKeyDown(ImGuiKey_D)) move += right;
	if (ImGui::IsKeyDown(ImGuiKey_A)) move -= right;
	if (ImGui::IsKeyDown(ImGuiKey_E)) move += up;
	if (ImGui::IsKeyDown(ImGuiKey_Q)) move -= up;

	if (glm::length(move) > 0.0f) {
		camera.position += glm::normalize(move) * camera.move_speed * dt;
	}
}

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;

	// сфера и пол лежат в одних буферах, друг за другом
	sphere_mesh = generate_sphere(1.0f, 9, 12);
	const Mesh plane_mesh = generate_plane(10.0f);

	sphere_range = {0, uint32_t(sphere_mesh.indices.size()), 0};
	plane_range = {uint32_t(sphere_mesh.indices.size()), uint32_t(plane_mesh.indices.size()),
	               int32_t(sphere_mesh.vertices.size())};

	std::vector<Vertex> vertices = sphere_mesh.vertices;
	vertices.insert(vertices.end(), plane_mesh.vertices.begin(), plane_mesh.vertices.end());

	std::vector<uint32_t> indices = sphere_mesh.indices;
	indices.insert(indices.end(), plane_mesh.indices.begin(), plane_mesh.indices.end());

	const VkDeviceSize vertices_size = vertices.size() * sizeof(Vertex);
	const VkDeviceSize indices_size = indices.size() * sizeof(uint32_t);

	if (!graphics::createBuffer(vertices_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
	    !graphics::writeBuffer(vertex_buffer, vertices.data(), vertices_size)) {
		return false;
	}

	if (!graphics::createBuffer(indices_size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer) ||
	    !graphics::writeBuffer(index_buffer, indices.data(), indices_size)) {
		return false;
	}

	// доп. 1: набор 0 - сцена (uniform + два storage), набор 1 - модель (uniform)
	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 3,
		.pBindings = scene_bindings,
	};

	const VkDescriptorSetLayoutBinding model_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};

	const VkDescriptorSetLayoutCreateInfo model_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &model_binding,
	};

	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
	                                &scene_set_layout) != VK_SUCCESS ||
	    vkCreateDescriptorSetLayout(context.device, &model_layout_info, nullptr,
	                                &model_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layouts\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 + model_set_count},
		{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2},
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1 + model_set_count,
		.poolSizeCount = 2,
		.pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	// набор сцены: один на всех
	const VkDescriptorSetAllocateInfo scene_alloc_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &scene_set_layout,
	};

	if (vkAllocateDescriptorSets(context.device, &scene_alloc_info, &scene_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate scene descriptor set\n";
		return false;
	}

	if (!graphics::createBuffer(sizeof(SceneData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_buffer)) {
		return false;
	}
	writeBufferDescriptor(scene_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, scene_buffer);

	point_buffer.binding = 1;
	point_buffer.element_size = sizeof(PointLight);
	spot_buffer.binding = 2;
	spot_buffer.element_size = sizeof(SpotLightGpu);

	if (!reserveLights(point_buffer, 4) || !reserveLights(spot_buffer, 4)) {
		return false;
	}

	// наборы моделей: по одному на каждую сферу и на пол
	std::array<VkDescriptorSetLayout, model_set_count> layouts;
	layouts.fill(model_set_layout);

	std::array<VkDescriptorSet, model_set_count> sets{};

	const VkDescriptorSetAllocateInfo model_alloc_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = model_set_count,
		.pSetLayouts = layouts.data(),
	};

	if (vkAllocateDescriptorSets(context.device, &model_alloc_info, sets.data()) != VK_SUCCESS) {
		std::cerr << "Failed to allocate model descriptor sets\n";
		return false;
	}

	for (uint32_t i = 0; i < model_set_count; ++i) {
		SceneObject& object = (i < max_spheres) ? spheres[i] : floor_object;

		if (!graphics::createBuffer(sizeof(ModelData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		                            object.uniform_buffer)) {
			return false;
		}
		object.descriptor_set = sets[i];
		writeBufferDescriptor(object.descriptor_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		                      object.uniform_buffer);

		if (i < max_spheres) {
			resetSphere(object, i);
		}
	}

	floor_object.position.y = -1.5f;
	floor_object.material = {.albedo = glm::vec3(0.6f), .specular_color = glm::vec3(0.2f),
	                         .shininess = 16.0f};

	point_lights.push_back({.position = {2.0f, 1.0f, 2.0f}, .intensity = 6.0f,
	                        .color = {1.0f, 0.6f, 0.2f}});
	spot_lights.push_back({.position = {0.0f, 5.0f, 0.0f}, .direction = {0.0f, -1.0f, 0.0f},
	                       .color = {0.4f, 0.6f, 1.0f}});

	const VkDescriptorSetLayout set_layouts[] = {scene_set_layout, model_set_layout};

	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2,
		.pSetLayouts = set_layouts,
	};

	if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}

	return createPipeline();
}

void shutdown() {
	auto& context = graphics::internal::context;

	// ждём, пока GPU закончит
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);

	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);

	for (SceneObject& object : spheres) {
		graphics::destroyBuffer(object.uniform_buffer);
	}
	graphics::destroyBuffer(floor_object.uniform_buffer);

	graphics::destroyBuffer(spot_buffer.buffer);
	graphics::destroyBuffer(point_buffer.buffer);
	graphics::destroyBuffer(scene_buffer);

	graphics::destroyBuffer(index_buffer);
	graphics::destroyBuffer(vertex_buffer);
}

void update(double time) {
	const float dt = first_frame ? 0.0f : float(time - last_time);
	last_time = time;
	first_frame = false;

	moveCamera(dt);

	for (uint32_t i = 0; i < sphere_count; ++i) {
		SceneObject& object = spheres[i];
		if (object.trajectory && object.playing) {
			object.anim_time += dt * object.speed;
		}
	}

	ImGui::SetNextWindowSize(ImVec2(400, 680), ImGuiCond_FirstUseEver);
	ImGui::Begin("Lab 2: Camera and Lighting");

	ImGui::Text("%.1f FPS", double(ImGui::GetIO().Framerate));
	ImGui::TextDisabled("WASD, Q/E - move, hold RMB - look");

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position", glm::value_ptr(camera.position), 0.05f);
		ImGui::SliderFloat("Yaw", &camera.yaw, -180.0f, 180.0f, "%.0f deg");
		ImGui::SliderFloat("Pitch", &camera.pitch, -89.0f, 89.0f, "%.0f deg");
		ImGui::SliderFloat("FOV", &camera.fov, 20.0f, 120.0f, "%.0f deg");
		ImGui::SliderFloat("Move speed", &camera.move_speed, 0.5f, 20.0f);
	}

	if (ImGui::CollapsingHeader("Ambient and directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("ambient");
		ImGui::ColorEdit3("Ambient color", glm::value_ptr(ambient_color));
		ImGui::SliderFloat("Ambient intensity", &ambient_intensity, 0.0f, 1.0f);
		ImGui::PopID();

		ImGui::PushID("sun");
		ImGui::DragFloat3("Direction", glm::value_ptr(sun_direction), 0.01f, -1.0f, 1.0f);
		ImGui::ColorEdit3("Color", glm::value_ptr(sun_color));
		ImGui::SliderFloat("Intensity", &sun_intensity, 0.0f, 5.0f);
		ImGui::PopID();
	}

	// доп. 2
	if (ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("point");
		ImGui::Text("Count: %zu", point_lights.size());
		ImGui::SameLine();
		if (ImGui::Button("Add")) {
			point_lights.push_back({});
		}

		int remove_index = -1;
		for (size_t i = 0; i < point_lights.size(); ++i) {
			PointLight& light = point_lights[i];
			ImGui::PushID(int(i));
			ImGui::SeparatorText(("Point " + std::to_string(i + 1)).c_str());
			ImGui::DragFloat3("Position", glm::value_ptr(light.position), 0.05f);
			ImGui::ColorEdit3("Color", glm::value_ptr(light.color));
			ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 100.0f, "%.1f",
			                   ImGuiSliderFlags_Logarithmic);
			if (ImGui::Button("Remove")) {
				remove_index = int(i);
			}
			ImGui::PopID();
		}
		if (remove_index >= 0) {
			point_lights.erase(point_lights.begin() + remove_index);
		}
		ImGui::PopID();
	}

	// доп. 3
	if (ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("spot");
		ImGui::Text("Count: %zu", spot_lights.size());
		ImGui::SameLine();
		if (ImGui::Button("Add")) {
			spot_lights.push_back({});
		}

		int remove_index = -1;
		for (size_t i = 0; i < spot_lights.size(); ++i) {
			SpotLight& light = spot_lights[i];
			ImGui::PushID(int(i));
			ImGui::SeparatorText(("Spot " + std::to_string(i + 1)).c_str());
			ImGui::DragFloat3("Position", glm::value_ptr(light.position), 0.05f);
			ImGui::DragFloat3("Direction", glm::value_ptr(light.direction), 0.01f, -1.0f, 1.0f);
			ImGui::ColorEdit3("Color", glm::value_ptr(light.color));
			ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 200.0f, "%.1f",
			                   ImGuiSliderFlags_Logarithmic);
			ImGui::SliderFloat("Inner angle", &light.inner_angle, 0.0f, 89.0f, "%.0f deg");
			ImGui::SliderFloat("Outer angle", &light.outer_angle, 0.0f, 89.0f, "%.0f deg");
			if (ImGui::Button("Remove")) {
				remove_index = int(i);
			}
			ImGui::PopID();
		}
		if (remove_index >= 0) {
			spot_lights.erase(spot_lights.begin() + remove_index);
		}
		ImGui::PopID();
	}

	if (ImGui::CollapsingHeader("Floor")) {
		ImGui::PushID("floor");
		ImGui::Checkbox("Show", &show_floor);
		ImGui::DragFloat("Height", &floor_object.position.y, 0.05f);
		materialUi(floor_object.material);
		ImGui::PopID();
	}

	ImGui::SeparatorText("Spheres");
	ImGui::Text("Count: %u / %u", sphere_count, max_spheres);
	ImGui::SameLine();
	if (ImGui::Button("Add") && sphere_count < max_spheres) {
		resetSphere(spheres[sphere_count], sphere_count);
		++sphere_count;
	}
	ImGui::SameLine();
	if (ImGui::Button("Remove") && sphere_count > 1) {
		--sphere_count;
	}

	for (uint32_t i = 0; i < sphere_count; ++i) {
		SceneObject& object = spheres[i];

		ImGui::PushID(int(i));

		char header[32];
		std::snprintf(header, sizeof(header), "Sphere %u", i + 1);

		if (ImGui::CollapsingHeader(header, i == 0 ? ImGuiTreeNodeFlags_DefaultOpen : 0)) {
			ImGui::DragFloat3("Position", glm::value_ptr(object.position), 0.05f);
			ImGui::DragFloat3("Rotation", glm::value_ptr(object.rotation), 1.0f, -360.0f, 360.0f, "%.0f");
			ImGui::DragFloat3("Scale", glm::value_ptr(object.scale), 0.01f, 0.05f, 10.0f);

			materialUi(object.material);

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

	// буферы пишу тут, а не в update: GPU уже закончил прошлый кадр
	if (!reserveLights(point_buffer, uint32_t(point_lights.size())) ||
	    !reserveLights(spot_buffer, uint32_t(spot_lights.size()))) {
		return;
	}

	const SceneData scene = {
		.view_projection = computeViewProjection(),
		.camera_position = glm::vec4(camera.position, 1.0f),
		.ambient = glm::vec4(ambient_color * ambient_intensity, 0.0f),
		.sun_direction = glm::vec4(safeNormalize(sun_direction, {0.0f, -1.0f, 0.0f}), 0.0f),
		.sun_color = glm::vec4(sun_color * sun_intensity, 0.0f),
		.point_count = uint32_t(point_lights.size()),
		.spot_count = uint32_t(spot_lights.size()),
	};
	graphics::writeBuffer(scene_buffer, &scene, sizeof(scene));

	if (!point_lights.empty()) {
		graphics::writeBuffer(point_buffer.buffer, point_lights.data(),
		                      point_lights.size() * sizeof(PointLight));
	}

	std::vector<SpotLightGpu> spot_data;
	for (const SpotLight& light : spot_lights) {
		spot_data.push_back({
			.position = light.position,
			.intensity = light.intensity,
			.direction = safeNormalize(light.direction, {0.0f, -1.0f, 0.0f}),
			.inner_cos = std::cos(glm::radians(light.inner_angle)),
			.color = light.color,
			.outer_cos = std::cos(glm::radians(light.outer_angle)),
		});
	}
	if (!spot_data.empty()) {
		graphics::writeBuffer(spot_buffer.buffer, spot_data.data(),
		                      spot_data.size() * sizeof(SpotLightGpu));
	}

	writeModelData(floor_object);
	for (uint32_t i = 0; i < sphere_count; ++i) {
		writeModelData(spheres[i]);
	}

	const VkCommandBuffer cmd = fd.command_buffer;

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin_info);

	VkClearValue clear_values[2] = {};
	clear_values[0].color = {{0.02f, 0.02f, 0.03f, 1.0f}};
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

	// набор сцены (set = 0) привязываем один раз
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                        0, 1, &scene_set, 0, nullptr);

	// а набор модели (set = 1) - перед каждым объектом
	if (show_floor) {
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        1, 1, &floor_object.descriptor_set, 0, nullptr);
		vkCmdDrawIndexed(cmd, plane_range.index_count, 1, plane_range.first_index,
		                 plane_range.vertex_offset, 0);
	}

	for (uint32_t i = 0; i < sphere_count; ++i) {
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        1, 1, &spheres[i].descriptor_set, 0, nullptr);
		vkCmdDrawIndexed(cmd, sphere_range.index_count, 1, sphere_range.first_index,
		                 sphere_range.vertex_offset, 0);
	}

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

} // namespace application
