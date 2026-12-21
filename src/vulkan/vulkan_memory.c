/**
 * @file vulkan_memory.c
 * @brief Vulkan backend memory management
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

#include <stdlib.h>
#include <string.h>

uint32_t vk_find_memory_type(vk_device_t* dev, uint32_t filter, VkMemoryPropertyFlags props) {
    for (uint32_t i = 0; i < dev->mem_props.memoryTypeCount; i++) {
        if ((filter & (1 << i)) && (dev->mem_props.memoryTypes[i].propertyFlags & props) == props)
            return i;
    }
    return 0;
}

ace_error_t vk_mem_alloc(void* dev, size_t size, void** ptr) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;

    /* 尾部对齐填充：量化权重块（如 Q6_K 210 字节）的内核按 32 位字读取末尾
     * 字节时会越过逻辑长度 2 字节；Vulkan robust buffer access 会把越界字读成
     * 0。多分配并对齐到 16 字节可保证这类字访问始终落在缓冲区内。 */
    size_t alloc_size = (size + 15u) & ~(size_t)15u;
    if (alloc_size == 0) alloc_size = 16u;

    VkBufferCreateInfo buf_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = alloc_size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };

    vk_buffer_t* buf = (vk_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;
    buf->dev = d->dev;
    buf->size = size;

    if (vkCreateBuffer(d->dev->device, &buf_info, NULL, &buf->buffer) != VK_SUCCESS) {
        free(buf);
        return ACE_ERROR_MEM;
    }

    VkMemoryRequirements reqs;
    vkGetBufferMemoryRequirements(d->dev->device, buf->buffer, &reqs);

    VkMemoryAllocateInfo alloc_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = reqs.size,
        .memoryTypeIndex = vk_find_memory_type(d->dev, reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
    };
    if (vkAllocateMemory(d->dev->device, &alloc_info, NULL, &buf->memory) != VK_SUCCESS ||
        vkBindBufferMemory(d->dev->device, buf->buffer, buf->memory, 0) != VK_SUCCESS) {
        if (buf->memory) vkFreeMemory(d->dev->device, buf->memory, NULL);
        vkDestroyBuffer(d->dev->device, buf->buffer, NULL);
        free(buf);
        return ACE_ERROR_MEM;
    }

    /* Map once at allocation: host-visible coherent memory makes mem_write /
     * mem_read / async ext copies plain memcpy, and lets the runtime-ext
     * layer treat every buffer as host-accessible. */
    if (vkMapMemory(d->dev->device, buf->memory, 0, alloc_size, 0, &buf->mapped) != VK_SUCCESS) {
        buf->mapped = NULL;  /* not fatal: sync write/read still work via map/unmap */
    } else if (alloc_size > size) {
        memset((unsigned char*)buf->mapped + size, 0, alloc_size - size);
    }

    *ptr = buf;
    return ACE_OK;
}

void vk_mem_free(void* dev, void* ptr) {
    (void)dev;
    if (!ptr) return;

    /* Single buffer type: no casting, no out-of-bounds sentinel probe.
     * `is_managed` and `staging` are real fields of vk_buffer_t. */
    vk_buffer_t* buf = (vk_buffer_t*)ptr;

    if (buf->mapped) vkUnmapMemory(buf->dev->device, buf->memory);
    if (buf->staging) vkDestroyBuffer(buf->dev->device, buf->staging, NULL);
    if (buf->buffer) vkDestroyBuffer(buf->dev->device, buf->buffer, NULL);
    if (buf->memory) vkFreeMemory(buf->dev->device, buf->memory, NULL);
    free(buf);
}

ace_error_t vk_mem_write(void* dev, void* dst, const void* src, size_t size) {
    (void)dev;
    vk_buffer_t* buf = (vk_buffer_t*)dst;
    if (!buf) return ACE_ERROR_DEVICE;
    if (buf->mapped) {
        memcpy(buf->mapped, src, size);
        return ACE_OK;
    }
    void* mapped;
    if (vkMapMemory(buf->dev->device, buf->memory, 0, size, 0, &mapped) != VK_SUCCESS)
        return ACE_ERROR_MEM;
    memcpy(mapped, src, size);
    vkUnmapMemory(buf->dev->device, buf->memory);
    return ACE_OK;
}

ace_error_t vk_mem_read(void* dev, void* dst, const void* src, size_t size) {
    (void)dev;
    vk_buffer_t* buf = (vk_buffer_t*)src;
    if (!buf) return ACE_ERROR_DEVICE;
    if (buf->mapped) {
        memcpy(dst, buf->mapped, size);
        return ACE_OK;
    }
    void* mapped;
    if (vkMapMemory(buf->dev->device, buf->memory, 0, size, 0, &mapped) != VK_SUCCESS)
        return ACE_ERROR_MEM;
    memcpy(dst, mapped, size);
    vkUnmapMemory(buf->dev->device, buf->memory);
    return ACE_OK;
}

ace_error_t vk_finish(void* dev) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (!d || !d->dev || !d->dev->queue) return ACE_ERROR_DEVICE;
    return (vkQueueWaitIdle(d->dev->queue) == VK_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* VULKAN_AVAILABLE */
