#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include "texture.hpp"
#include "graphics.hpp"
#include "graphics_internal.hpp"
#include <iostream>

namespace textures {

void destroy(Texture& t) {
    auto& c = graphics::internal::context;
    if (t.sampler)
        vkDestroySampler(c.device, t.sampler, nullptr);
    if (t.view)
        vkDestroyImageView(c.device, t.view, nullptr);
    if (t.image)
        vmaDestroyImage(c.allocator, t.image, t.memory);
    t = {};
}

bool load(const std::string& path, Texture& t) {
    int w = 0, h = 0, channels = 0;
    stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels || w <= 0 || h <= 0) {
        std::cerr << "Cannot decode image: " << path << "\n";
        stbi_image_free(pixels);
        return false;
    }

    auto& c = graphics::internal::context;

    VkDeviceSize bytes = VkDeviceSize(w) * VkDeviceSize(h) * 4;

    graphics::Buffer stage{};
    if (!graphics::createBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stage)) {
        stbi_image_free(pixels);
        return false;
    }

    const bool wrote = graphics::writeBuffer(stage, pixels, static_cast<size_t>(bytes));
    stbi_image_free(pixels);
    if (!wrote) {
        graphics::destroyBuffer(stage);
        return false;
    }

    VkImageCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {uint32_t(w), uint32_t(h), 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo ai{
        .usage = VMA_MEMORY_USAGE_AUTO,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };
    if (vmaCreateImage(c.allocator, &info, &ai, &t.image, &t.memory, nullptr) != VK_SUCCESS) {
        graphics::destroyBuffer(stage);
        return false;
    }

    struct Upload {
        VkImage image;
        VkBuffer staging;
        uint32_t width;
        uint32_t height;
    } upload{t.image, stage.buffer, uint32_t(w), uint32_t(h)};

    bool ok = graphics::immediateSubmit(
        [](VkCommandBuffer cmd, void* userdata) {
            auto& a = *static_cast<Upload*>(userdata);

            VkImageMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = a.image,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &barrier);

            VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {a.width, a.height, 1},
            };
            vkCmdCopyBufferToImage(cmd, a.staging, a.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &barrier);
        },
        &upload);

    graphics::destroyBuffer(stage);
    if (!ok) {
        destroy(t);
        return false;
    }

    VkImageViewCreateInfo vi{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = t.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(c.device, &vi, nullptr, &t.view) != VK_SUCCESS) {
        destroy(t);
        return false;
    }

    VkSamplerCreateInfo si{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .maxLod = 0.0f,
    };
    if (vkCreateSampler(c.device, &si, nullptr, &t.sampler) != VK_SUCCESS) {
        destroy(t);
        return false;
    }

    return true;
}

} // namespace textures