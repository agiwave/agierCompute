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

    VkBufferCreateInfo buf_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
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
    if (vkMapMemory(d->dev->device, buf->memory, 0, size, 0, &buf->mapped) != VK_SUCCESS) {
        buf->mapped = NULL;  /* not fatal: sync write/read still work via map/unmap */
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

ace_error_t vk_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size) {
    (void)dev;
    vk_buffer_t* buf = (vk_buffer_t*)dst;
    if (!buf) return ACE_ERROR_DEVICE;
    if (buf->mapped) {
        memset((unsigned char*)buf->mapped + offset, value, size);
        return ACE_OK;
    }
    void* mapped = NULL;
    if (vkMapMemory(buf->dev->device, buf->memory, 0, buf->size, 0, &mapped) != VK_SUCCESS || !mapped)
        return ACE_ERROR_MEM;
    memset((unsigned char*)mapped + offset, value, size);
    vkUnmapMemory(buf->dev->device, buf->memory);
    return ACE_OK;
}

ace_error_t vk_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                           const void* src, size_t src_offset, size_t src_pitch,
                           size_t width, size_t height) {
    (void)dev;
    vk_buffer_t* dbuf = (vk_buffer_t*)dst;
    vk_buffer_t* sbuf = (vk_buffer_t*)src;
    if (!dbuf || !sbuf) return ACE_ERROR_DEVICE;
    void* dmap = dbuf->mapped;
    void* smap = sbuf->mapped;
    int dtmp = 0, stmp = 0;
    if (!dmap) {
        if (vkMapMemory(dbuf->dev->device, dbuf->memory, 0, dbuf->size, 0, &dmap) != VK_SUCCESS || !dmap)
            return ACE_ERROR_MEM;
        dtmp = 1;
    }
    if (!smap) {
        if (vkMapMemory(sbuf->dev->device, sbuf->memory, 0, sbuf->size, 0, &smap) != VK_SUCCESS || !smap) {
            if (dtmp) vkUnmapMemory(dbuf->dev->device, dbuf->memory);
            return ACE_ERROR_MEM;
        }
        stmp = 1;
    }
    for (size_t r = 0; r < height; r++) {
        memcpy((unsigned char*)dmap + dst_offset + r * dst_pitch,
               (const unsigned char*)smap + src_offset + r * src_pitch, width);
    }
    if (stmp) vkUnmapMemory(sbuf->dev->device, sbuf->memory);
    if (dtmp) vkUnmapMemory(dbuf->dev->device, dbuf->memory);
    return ACE_OK;
}

ace_error_t vk_finish(void* dev) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (!d || !d->dev || !d->dev->queue) return ACE_ERROR_DEVICE;
    return (vkQueueWaitIdle(d->dev->queue) == VK_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* VULKAN_AVAILABLE */
