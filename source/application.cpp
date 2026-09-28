#include "application.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iostream>

#include <imgui.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "graphics.hpp"
#include "sphere.hpp"

namespace application {

namespace {

// Сколько сфер максимум можно разместить на сцене (доп. задание 6).
constexpr uint32_t max_objects = 8;

// Данные, которые уходят в шейдер. Должны байт-в-байт совпадать с блоком
// UniformData в shaders/sphere.vert (правила выравнивания std140).
struct UniformData {
	glm::mat4 model;
	glm::mat4 view;
	glm::mat4 projection;
	glm::vec4 tint;
};
static_assert(sizeof(UniformData) == 3 * 64 + 16, "UniformData must match std140 layout");

struct SceneObject {
	// --- Параметры из интерфейса (доп. задания 2 и 4) ---
	glm::vec3 position{0.0f};
	glm::vec3 rotation{0.0f}; // углы Эйлера в градусах
	glm::vec3 scale{1.0f};
	glm::vec3 color{1.0f};    // умножается на цвета вершин

	// --- Анимация по траектории (доп. задание 3) ---
	bool trajectory = false; // включено ли движение по траектории
	bool playing = true;     // пауза / воспроизведение
	float speed = 1.0f;      // множитель скорости
	float radius = 2.0f;     // радиус окружности в плоскости XZ
	float height = 0.5f;     // амплитуда волны по Y
	float waves = 3.0f;      // сколько волн вверх-вниз за один оборот
	float spin = 2.0f;       // скорость вращения вокруг своей оси
	float anim_time = 0.0f;  // "время анимации", растёт только когда playing

	// --- Vulkan: у каждого объекта свой uniform-буфер и свой набор дескрипторов (доп. задание 6) ---
	graphics::Buffer uniform_buffer;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

// Камера летает по сфере вокруг начала координат (орбитальная камера).
struct Camera {
	float yaw = 90.0f;      // поворот вокруг оси Y, градусы
	float pitch = 20.0f;    // наклон вверх/вниз, градусы
	float distance = 7.0f;  // расстояние до центра

	bool perspective = true; // доп. задание 1
	float fov = 60.0f;       // вертикальный угол обзора для перспективы, градусы
	float ortho_height = 3.0f; // половина высоты видимой области для ортографии
	float near_plane = 0.1f;
	float far_plane = 100.0f;
};

Mesh sphere_mesh;
graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

std::array<SceneObject, max_objects> objects;
uint32_t object_count = 1;

Camera camera;

double last_time = 0.0;
bool first_frame = true;

// ---------------------------------------------------------------------------
// Графический конвейер: описывает, КАК рисовать (шейдеры, формат вершин,
// растеризация, тест глубины и т.д.). В Vulkan он почти полностью неизменяемый.
// ---------------------------------------------------------------------------
bool createPipeline() {
	auto& context = graphics::internal::context;

	VkShaderModule vertex_shader = graphics::loadShaderModule("shaders/sphere.vert.spv");
	VkShaderModule fragment_shader = graphics::loadShaderModule("shaders/sphere.frag.spv");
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

	// Как читать вершинный буфер: одна вершина = sizeof(Vertex) байт.
	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	// Где внутри вершины лежат атрибуты. location совпадает с layout(location = N) в шейдере.
	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT, // vec3 из float
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, color),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 2,
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	// Каждые 3 индекса = отдельный треугольник.
	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	// Сами viewport и scissor задаются динамически в render(), потому что размер окна меняется.
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	// Отсекаем задние грани: треугольники, которые на экране идут по часовой стрелке.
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

	// Тест глубины: пиксель рисуется, только если он ближе того, что уже нарисовано.
	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	// Без смешивания цветов, просто записываем все 4 канала.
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

	// После создания конвейера шейдерные модули больше не нужны.
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create graphics pipeline\n";
		return false;
	}
	return true;
}

// Матрица модели: T * R * S. Вершина сначала масштабируется, потом поворачивается,
// потом переносится (читаем справа налево).
glm::mat4 computeModelMatrix(const SceneObject& object) {
	glm::vec3 position = object.position;
	float spin_angle = 0.0f;

	if (object.trajectory) {
		const float t = object.anim_time;
		// Траектория: окружность в плоскости XZ + синусоида по Y ("волнистое кольцо").
		position += glm::vec3(object.radius * std::cos(t),
		                      object.height * std::sin(object.waves * t),
		                      object.radius * std::sin(t));
		spin_angle = object.spin * t;
	}

	// glm::translate/rotate/scale умножают СПРАВА: m = m * X.
	// Поэтому итог: T * R_spin * R_z * R_y * R_x * S.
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

	// Позиция камеры в сферических координатах - та же формула, что и для вершин сферы.
	const glm::vec3 eye = camera.distance * glm::vec3(std::cos(pitch) * std::cos(yaw),
	                                                  std::sin(pitch),
	                                                  std::cos(pitch) * std::sin(yaw));

	return glm::lookAt(eye, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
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

	// В Vulkan ось Y в clip space направлена ВНИЗ (в OpenGL - вверх), а GLM
	// изначально писался под OpenGL. Переворачиваем Y, иначе картинка будет вверх ногами.
	projection[1][1] *= -1.0f;
	return projection;
}

void resetObject(SceneObject& object, uint32_t index) {
	// Сохраняем Vulkan-ресурсы, сбрасываем только параметры.
	const graphics::Buffer buffer = object.uniform_buffer;
	const VkDescriptorSet set = object.descriptor_set;

	object = SceneObject{};
	object.uniform_buffer = buffer;
	object.descriptor_set = set;

	// Новые сферы ставим в ряд, чтобы они не рисовались друг в друге.
	object.position.x = 2.5f * float(index);
}

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;

	// --- 1. Геометрия: генерируем сферу и загружаем её в буферы на GPU ---
	sphere_mesh = generate_sphere(1.0f, 9, 12);

	const VkDeviceSize vertices_size = sphere_mesh.vertices.size() * sizeof(Vertex);
	const VkDeviceSize indices_size = sphere_mesh.indices.size() * sizeof(uint32_t);

	if (!graphics::createBuffer(vertices_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
	    !graphics::writeBuffer(vertex_buffer, sphere_mesh.vertices.data(), vertices_size)) {
		return false;
	}

	if (!graphics::createBuffer(indices_size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer) ||
	    !graphics::writeBuffer(index_buffer, sphere_mesh.indices.data(), indices_size)) {
		return false;
	}

	// --- 2. Descriptor set layout: "схема" того, какие ресурсы видит шейдер ---
	// У нас один ресурс: uniform-буфер в binding = 0, используется в вершинном шейдере.
	const VkDescriptorSetLayoutBinding binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
	};

	const VkDescriptorSetLayoutCreateInfo set_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &binding,
	};

	if (vkCreateDescriptorSetLayout(context.device, &set_layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layout\n";
		return false;
	}

	// --- 3. Descriptor pool: память, из которой выделяются наборы дескрипторов ---
	const VkDescriptorPoolSize pool_size = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = max_objects,
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = max_objects,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	// --- 4. Для каждого объекта: свой uniform-буфер + свой набор дескрипторов, указывающий на него ---
	std::array<VkDescriptorSetLayout, max_objects> layouts;
	layouts.fill(descriptor_set_layout);

	std::array<VkDescriptorSet, max_objects> sets{};

	const VkDescriptorSetAllocateInfo alloc_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = max_objects,
		.pSetLayouts = layouts.data(),
	};

	if (vkAllocateDescriptorSets(context.device, &alloc_info, sets.data()) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor sets\n";
		return false;
	}

	for (uint32_t i = 0; i < max_objects; ++i) {
		SceneObject& object = objects[i];

		if (!graphics::createBuffer(sizeof(UniformData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		                            object.uniform_buffer)) {
			return false;
		}
		object.descriptor_set = sets[i];

		// Записываем в набор дескрипторов: "binding 0 = вот этот буфер".
		const VkDescriptorBufferInfo buffer_info = {
			.buffer = object.uniform_buffer.buffer,
			.offset = 0,
			.range = sizeof(UniformData),
		};

		const VkWriteDescriptorSet write = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = object.descriptor_set,
			.dstBinding = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &buffer_info,
		};

		vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);

		resetObject(object, i);
	}

	// --- 5. Pipeline layout: какие наборы дескрипторов ожидает конвейер ---
	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}

	// --- 6. Сам графический конвейер ---
	return createPipeline();
}

void shutdown() {
	auto& context = graphics::internal::context;

	// Ждём, пока GPU закончит работу, иначе удалим то, что он ещё использует.
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);

	// Уничтожение пула освобождает и все выделенные из него наборы дескрипторов.
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);

	for (SceneObject& object : objects) {
		graphics::destroyBuffer(object.uniform_buffer);
	}

	graphics::destroyBuffer(index_buffer);
	graphics::destroyBuffer(vertex_buffer);
}

void update(double time) {
	// Время между кадрами, чтобы скорость анимации не зависела от FPS.
	const float dt = first_frame ? 0.0f : float(time - last_time);
	last_time = time;
	first_frame = false;

	for (uint32_t i = 0; i < object_count; ++i) {
		SceneObject& object = objects[i];
		if (object.trajectory && object.playing) {
			object.anim_time += dt * object.speed;
		}
	}

	// --- Интерфейс ---
	// Стандартный шрифт ImGui не содержит кириллицу, поэтому надписи на английском.
	ImGui::SetNextWindowSize(ImVec2(380, 600), ImGuiCond_FirstUseEver);
	ImGui::Begin("Lab 1: Sphere");

	ImGui::Text("Sphere: %zu vertices, %zu triangles",
	            sphere_mesh.vertices.size(), sphere_mesh.indices.size() / 3);
	ImGui::Text("%.1f FPS", double(ImGui::GetIO().Framerate));

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		// Доп. задание 1: переключение проекции.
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
		// Не даём pitch дойти до 90: тогда направление взгляда совпадёт с up и lookAt сломается.
		ImGui::SliderFloat("Pitch", &camera.pitch, -89.0f, 89.0f, "%.0f deg");
		ImGui::SliderFloat("Distance", &camera.distance, 1.0f, 30.0f);
	}

	// Доп. задание 6: несколько объектов.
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

		// PushID нужен, чтобы у одинаково названных элементов разных объектов были разные ID.
		ImGui::PushID(int(i));

		char header[32];
		std::snprintf(header, sizeof(header), "Sphere %u", i + 1);

		if (ImGui::CollapsingHeader(header, i == 0 ? ImGuiTreeNodeFlags_DefaultOpen : 0)) {
			// Доп. задание 2: позиция, поворот, масштаб.
			ImGui::DragFloat3("Position", glm::value_ptr(object.position), 0.05f);
			ImGui::DragFloat3("Rotation", glm::value_ptr(object.rotation), 1.0f, -360.0f, 360.0f, "%.0f");
			ImGui::DragFloat3("Scale", glm::value_ptr(object.scale), 0.01f, 0.05f, 10.0f);

			// Доп. задания 4 и 5: цвет умножается на процедурные цвета вершин.
			ImGui::ColorEdit3("Color", glm::value_ptr(object.color));

			// Доп. задание 3: анимация.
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

	// --- 1. Обновляем uniform-буферы ---
	// Это делается здесь, а не в update(): render() вызывается после prepare(),
	// который дождался fence, т.е. GPU уже закончил прошлый кадр и не читает эти буферы.
	const glm::mat4 view = computeViewMatrix();
	const glm::mat4 projection = computeProjectionMatrix();

	for (uint32_t i = 0; i < object_count; ++i) {
		const SceneObject& object = objects[i];

		const UniformData data = {
			.model = computeModelMatrix(object),
			.view = view,
			.projection = projection,
			.tint = glm::vec4(object.color, 1.0f),
		};

		graphics::writeBuffer(object.uniform_buffer, &data, sizeof(data));
	}

	// --- 2. Записываем команды в командный буфер ---
	const VkCommandBuffer cmd = fd.command_buffer;

	// Пул создан с RESET_COMMAND_BUFFER_BIT, поэтому begin неявно сбрасывает старые команды.
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin_info);

	// В render pass два вложения: цвет (0) и глубина (1). Оба очищаются при начале.
	VkClearValue clear_values[2] = {};
	clear_values[0].color = {{0.08f, 0.08f, 0.10f, 1.0f}};
	clear_values[1].depthStencil = {1.0f, 0}; // 1.0 = "бесконечно далеко"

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

	// Геометрия у всех сфер общая: один вершинный и один индексный буфер.
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(cmd, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

	// Для каждого объекта подключаем ЕГО набор дескрипторов (его матрицы и цвет) и рисуем.
	for (uint32_t i = 0; i < object_count; ++i) {
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 1, &objects[i].descriptor_set, 0, nullptr);
		vkCmdDrawIndexed(cmd, uint32_t(sphere_mesh.indices.size()), 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

} // namespace application
