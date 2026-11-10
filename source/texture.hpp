#pragma once
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <string>

namespace textures {
struct Texture {
 VkImage image=VK_NULL_HANDLE;
 VmaAllocation memory=VK_NULL_HANDLE;
 VkImageView view=VK_NULL_HANDLE;
 VkSampler sampler=VK_NULL_HANDLE;
};
bool load(const std::string& path,Texture& texture);
void destroy(Texture& texture);
}
