#pragma once

#include <cstddef>

#include <vulkan/vulkan_core.h>
#include <vk_mem_alloc.h>

namespace graphics {

struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkDeviceSize size = 0;
};

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out);
void destroyBuffer(Buffer& buffer);

bool uploadDeviceBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out);

bool immediateSubmit(void (*record)(VkCommandBuffer, void*), void* user);


bool writeBuffer(const Buffer& buffer, const void* data, size_t size);

VkShaderModule loadShaderModule(const char* path);

}
