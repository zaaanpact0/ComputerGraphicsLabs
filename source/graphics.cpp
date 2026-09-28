#include "graphics.hpp"

#include <fstream>
#include <iostream>
#include <vector>

#include "graphics_internal.hpp"

namespace graphics {

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out) {
	auto& context = internal::context;

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE, // буфер использует только одна очередь
	};

	// VMA сам выбирает тип памяти. Флаг говорит: CPU будет последовательно писать в эту память
	// (memcpy), поэтому она должна быть видна с CPU (host-visible).
	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &out.buffer, &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create buffer of size " << size << '\n';
		return false;
	}

	out.size = size;
	return true;
}

void destroyBuffer(Buffer& buffer) {
	if (buffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(internal::context.allocator, buffer.buffer, buffer.allocation);
	}
	buffer = {};
}

bool writeBuffer(const Buffer& buffer, const void* data, size_t size) {
	// vmaCopyMemoryToAllocation делает map -> memcpy -> flush -> unmap.
	// flush нужен, если память не HOST_COHERENT: иначе GPU может не увидеть записанное.
	return vmaCopyMemoryToAllocation(internal::context.allocator, data,
	                                 buffer.allocation, 0, size) == VK_SUCCESS;
}

VkShaderModule loadShaderModule(const char* path) {
	// ate = открыть и сразу встать в конец файла, чтобы узнать его размер.
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader file " << path
		          << " (working directory must be the project root)\n";
		return VK_NULL_HANDLE;
	}

	const size_t size = size_t(file.tellg());
	// SPIR-V состоит из 32-битных слов, поэтому читаем в массив uint32_t.
	std::vector<uint32_t> code(size / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(internal::context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module from " << path << '\n';
		return VK_NULL_HANDLE;
	}
	return module;
}

} // namespace graphics
