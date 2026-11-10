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
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };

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
    return vmaCopyMemoryToAllocation(internal::context.allocator, data,
                                     buffer.allocation, 0, size) == VK_SUCCESS;
}

bool immediateSubmit(void (*record)(VkCommandBuffer, void*), void* user) {
    auto& c = internal::context;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = c.graphics_queue_index,
    };
    if (vkCreateCommandPool(c.device, &pci, nullptr, &pool) != VK_SUCCESS)
        return false;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };

    bool ok = vkAllocateCommandBuffers(c.device, &ai, &cmd) == VK_SUCCESS;
    if (ok) {
        VkCommandBufferBeginInfo bi{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        ok = vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
        if (ok) {
            record(cmd, user);
            ok = vkEndCommandBuffer(cmd) == VK_SUCCESS;
        }
        if (ok) {
            VkSubmitInfo si{
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &cmd,
            };
            ok = vkQueueSubmit(c.graphics_queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS;
            if (ok)
                ok = vkQueueWaitIdle(c.graphics_queue) == VK_SUCCESS;
        }
    }
    vkDestroyCommandPool(c.device, pool, nullptr);
    return ok;
}

bool uploadDeviceBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out) {
    Buffer staging{};
    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging))
        return false;
    if (!writeBuffer(staging, data, static_cast<size_t>(size))) {
        destroyBuffer(staging);
        return false;
    }

    auto& c = internal::context;

    VkBufferCreateInfo bi{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VmaAllocationCreateInfo aci{
        .usage = VMA_MEMORY_USAGE_AUTO,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };
    if (vmaCreateBuffer(c.allocator, &bi, &aci, &out.buffer, &out.allocation, nullptr) != VK_SUCCESS) {
        destroyBuffer(staging);
        return false;
    }
    out.size = size;

    struct Transfer {
        VkBuffer src;
        VkBuffer dst;
        VkDeviceSize size;
    } transfer{staging.buffer, out.buffer, size};

    const bool ok = immediateSubmit(
        [](VkCommandBuffer cmd, void* ptr) {
            const auto& t = *static_cast<Transfer*>(ptr);
            VkBufferCopy region{.size = t.size};
            vkCmdCopyBuffer(cmd, t.src, t.dst, 1, &region);
        },
        &transfer);

    destroyBuffer(staging);
    if (!ok)
        destroyBuffer(out);
    return ok;
}

VkShaderModule loadShaderModule(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "Failed to open shader file " << path
                  << " (working directory must be the project root)\n";
        return VK_NULL_HANDLE;
    }

    const size_t size = size_t(file.tellg());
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