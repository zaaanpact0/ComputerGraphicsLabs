#pragma once

#include <cstddef>

#include <vulkan/vulkan_core.h>
#include <vk_mem_alloc.h>

// Наши вспомогательные абстракции поверх Vulkan: то, что будет повторяться из лабы в лабу.
namespace graphics {

// Буфер = сам объект VkBuffer + кусок памяти, который под него выделил VMA.
struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkDeviceSize size = 0;
};

// Создаёт буфер в памяти, в которую CPU может писать (host-visible).
// usage - для чего буфер: вершины, индексы, uniform-данные.
bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out);
void destroyBuffer(Buffer& buffer);

// Копирует данные с CPU в буфер.
bool writeBuffer(const Buffer& buffer, const void* data, size_t size);

// Читает скомпилированный SPIR-V (*.spv) и создаёт из него VkShaderModule.
VkShaderModule loadShaderModule(const char* path);

} // namespace graphics
