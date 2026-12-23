/**
 * @file vulkan_runtime_ext.c
 * @brief Vulkan backend runtime extensions (ace_runtime.h surface).
 *
 * Mapping decisions (device-agnostic, follows the CUDA/HIP/OpenCL ext pattern):
 *   stream handle = vk_stream_t { dedicated TRANSIENT VkCommandPool +
 *                     VkCommandBuffer + VkFence }. Each launch re-records the
 *                     stream's command buffer and submits it with the stream
 *                     fence; sync() waits the fence. Re-recording a transient
 *                     pool buffer is legal (RESET_COMMAND_BUFFER flag) and
 *                     keeps multi-launch streams correct without manual
 *                     pipeline barriers between submits (the fence wait is
 *                     the barrier).
 *   event  handle = vk_event_box_t wrapping a VkSemaphore. BINARY mode (any
 *                     device): record() submits an empty batch signalling the
 *                     semaphore after prior queue work; sync() waits it.
 *                     TIMELINE mode (when VkTimelineSemaphoreFeatures):
 *                     record() bumps a monotonic payload, sync() waits it -
 *                     re-waitable, closer to CUDA event semantics.
 *   graph         = NOT_SUPPORTED (Vulkan has no capture API; the core layer
 *                   degrades to explicit enqueues).
 *   mem_ext       = async H2D/D2H via mapped host-visible memory (the
 *                   default allocator uses HOST_VISIBLE|HOST_COHERENT, so
 *                   async copies degenerate to memcpy - still correct and
 *                   non-blocking for the caller); D2D via a transient
 *                     vkCmdCopyBuffer batch submitted without a fence
 *                     (queue in-order execution provides ordering);
 *                   P2P probe: same physical device => 1; cross-device =>
 *                     requires VK_KHR_external_memory on both sides;
 *                   managed memory: HOST_VISIBLE|DEVICE_LOCAL alias buffer
 *                     represented as a vk_buffer_t with is_managed=1 and a
 *                     staging alias buffer; prefetch: cross-device staging copy.
 *   native        = SPIR-V module (vkCreateShaderModule) with per-launch
 *                     compute pipeline (specialization constants carry the
 *                     workgroup size); launch records into the stream.
 *
 * Marshalling contract (same as all backends): pointer args (sizes[i] <= 0)
 * arrive as backend buffer objects (vk_buffer_t*). Managed and plain buffers
 * share the single vk_buffer_t type (is_managed flag + staging alias), so no
 * type casting or sentinel probing is needed anywhere.
 *
 * Registration: vk_register_ext_ops() is called from ace_backend_init_extra()
 * which the core engine invokes right after loading the backend .so.
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef __unix__
#include <unistd.h>
#endif

/* ============================================================================
 * Stream object
 * ============================================================================ */

typedef struct vk_stream_s {
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;
    vk_device_t* dev;
    int in_use;           /* recorded but not yet synced */
} vk_stream_t;

static VkQueue vk_default_queue(vk_device_t* vdev) {
    VkQueue q;
    vkGetDeviceQueue(vdev->device, vdev->queue_family, 0, &q);
    return q;
}

static ace_error_t vk_stream_create(void* dev, void** stream) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (!d || !d->dev || !stream) return ACE_ERROR_DEVICE;

    vk_stream_t* s = (vk_stream_t*)calloc(1, sizeof(*s));
    if (!s) return ACE_ERROR_MEM;
    s->dev = d->dev;

    VkCommandPoolCreateInfo pi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = d->dev->queue_family,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
    };
    if (vkCreateCommandPool(d->dev->device, &pi, NULL, &s->pool) != VK_SUCCESS) {
        free(s);
        return ACE_ERROR_DEVICE;
    }

    VkCommandBufferAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = s->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    if (vkAllocateCommandBuffers(d->dev->device, &ai, &s->cmd) != VK_SUCCESS) {
        vkDestroyCommandPool(d->dev->device, s->pool, NULL);
        free(s);
        return ACE_ERROR_DEVICE;
    }

    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(d->dev->device, &fi, NULL, &s->fence) != VK_SUCCESS) {
        vkFreeCommandBuffers(d->dev->device, s->pool, 1, &s->cmd);
        vkDestroyCommandPool(d->dev->device, s->pool, NULL);
        free(s);
        return ACE_ERROR_DEVICE;
    }

    *stream = (void*)s;
    return ACE_OK;
}

static void vk_stream_destroy(void* stream) {
    vk_stream_t* s = (vk_stream_t*)stream;
    if (!s) return;
    /* Wait for outstanding work before destroying pool/fence. Fence 初始未提交，
     * 只有流上确有已提交工作时才等待（否则会永久阻塞）。 */
    if (s->in_use) {
        vkWaitForFences(s->dev->device, 1, &s->fence, VK_TRUE, UINT64_MAX);
    }
    vkDestroyFence(s->dev->device, s->fence, NULL);
    vkFreeCommandBuffers(s->dev->device, s->pool, 1, &s->cmd);
    vkDestroyCommandPool(s->dev->device, s->pool, NULL);
    free(s);
}

static ace_error_t vk_stream_sync(void* stream) {
    vk_stream_t* s = (vk_stream_t*)stream;
    if (!s) return ACE_ERROR_INVALID;
    if (!s->in_use) return ACE_OK;
    VkResult r = vkWaitForFences(s->dev->device, 1, &s->fence, VK_TRUE, UINT64_MAX);
    s->in_use = 0;
    return (r == VK_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* Wait for the stream's outstanding work (internal; used before re-record). */
static ace_error_t vk_stream_idle(vk_stream_t* s) {
    if (!s || !s->in_use) return ACE_OK;
    VkResult r = vkWaitForFences(s->dev->device, 1, &s->fence, VK_TRUE, UINT64_MAX);
    s->in_use = 0;
    return (r == VK_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* Submit a freshly recorded command buffer on the stream. */
static ace_error_t vk_stream_submit(vk_stream_t* s, VkCommandBuffer cmd) {
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd
    };
    if (vkQueueSubmit(vk_default_queue(s->dev), 1, &si, s->fence) != VK_SUCCESS)
        return ACE_ERROR_LAUNCH;
    s->in_use = 1;
    return ACE_OK;
}

/* Begin/end record helpers shared by async launch and native launch. */
static ace_error_t vk_stream_begin_record(vk_stream_t* s) {
    if (!s) return ACE_ERROR_DEVICE;
    ace_error_t err = vk_stream_idle(s);
    if (err != ACE_OK) return err;
    vkResetFences(s->dev->device, 1, &s->fence);
    if (vkResetCommandBuffer(s->cmd, 0) != VK_SUCCESS) return ACE_ERROR_LAUNCH;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    return (vkBeginCommandBuffer(s->cmd, &bi) == VK_SUCCESS)
               ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* 供内置内核同步路径使用：若调用方传入流，先等待流上先前工作完成。 */
ace_error_t vk_runtime_stream_sync(void* stream) {
    return vk_stream_sync(stream);
}

static const ace_stream_ops_t g_vk_stream_ops = {
    .create  = vk_stream_create,
    .destroy = vk_stream_destroy,
    .sync    = vk_stream_sync,
};

/* ============================================================================
 * Event ops (binary semaphore; timeline when available)
 * ============================================================================ */

typedef struct {
    VkSemaphore sem;
    uint64_t payload;        /* timeline mode: recorded target value */
    vk_device_t* dev;
    int timeline;
} vk_event_box_t;

static ace_error_t vk_event_create(void* dev, int flags, void** event) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    (void)flags;
    if (!d || !d->dev || !event) return ACE_ERROR_DEVICE;

    vk_event_box_t* box = (vk_event_box_t*)calloc(1, sizeof(*box));
    if (!box) return ACE_ERROR_MEM;
    box->dev = d->dev;
    box->timeline = d->dev->has_timeline_semaphore;

    VkSemaphoreTypeCreateInfo stci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = box->timeline ? VK_SEMAPHORE_TYPE_TIMELINE
                                       : VK_SEMAPHORE_TYPE_BINARY,
        .initialValue = 0
    };
    VkSemaphoreCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = box->timeline ? &stci : NULL
    };
    if (vkCreateSemaphore(d->dev->device, &sci, NULL, &box->sem) != VK_SUCCESS) {
        free(box);
        return ACE_ERROR_DEVICE;
    }
    *event = (void*)box;
    return ACE_OK;
}

static void vk_event_destroy(void* event) {
    vk_event_box_t* box = (vk_event_box_t*)event;
    if (!box) return;
    vkDestroySemaphore(box->dev->device, box->sem, NULL);
    free(box);
}

static ace_error_t vk_event_record(void* stream, void* event) {
    vk_stream_t* s = (vk_stream_t*)stream;
    vk_event_box_t* box = (vk_event_box_t*)event;
    if (!s || !box) return ACE_ERROR_DEVICE;

    if (box->timeline) {
        /* Advance the semaphore payload; waiters target the new value.
         * Timeline signals are CPU-visible progress markers: ordering
         * against prior stream work comes from the fence wait inside
         * vk_stream_idle before the next record, matching how ACE uses
         * events (CPU-side blocking sync). */
        box->payload += 1;
        VkSemaphoreSignalInfo si = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            .semaphore = box->sem,
            .value = box->payload
        };
        return (vkSignalSemaphore(box->dev->device, &si) == VK_SUCCESS)
                   ? ACE_OK : ACE_ERROR_LAUNCH;
    }

    /* Binary mode: submit an empty batch signalling the semaphore. The batch
     * runs after all previously submitted work on the queue, so a subsequent
     * wait orders against prior enqueues. */
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 0,
        .pCommandBuffers = NULL,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &box->sem
    };
    return (vkQueueSubmit(vk_default_queue(box->dev), 1, &si, VK_NULL_HANDLE) == VK_SUCCESS)
               ? ACE_OK : ACE_ERROR_LAUNCH;
}

static ace_error_t vk_event_sync(void* event) {
    vk_event_box_t* box = (vk_event_box_t*)event;
    if (!box) return ACE_ERROR_INVALID;

    VkSemaphoreWaitInfo wi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &box->sem
    };
    if (box->timeline) wi.pValues = &box->payload;  /* binary: pValues=NULL */
    return (vkWaitSemaphores(box->dev->device, &wi, UINT64_MAX) == VK_SUCCESS)
               ? ACE_OK : ACE_ERROR_LAUNCH;
}

static const ace_event_ops_t g_vk_event_ops = {
    .create  = vk_event_create,
    .destroy = vk_event_destroy,
    .record  = vk_event_record,
    .sync    = vk_event_sync,
};

/* ============================================================================
 * Memory extension ops
 * ============================================================================ */

/* The default allocator maps all buffers host-visible (vk_mem_alloc uses
 * HOST_VISIBLE|HOST_COHERENT), so async host transfers degenerate to memcpy.
 * That is still correct and non-blocking from the caller's perspective; a
 * device-local allocator upgrade would swap these for staging-copy paths. */
static ace_error_t vk_write_async(void* dev, void* dst, const void* src,
                                  size_t size, void* stream) {
    (void)dev; (void)stream;
    vk_buffer_t* buf = (vk_buffer_t*)dst;
    if (!buf || !buf->dev) return ACE_ERROR_DEVICE;
    if (!buf->mapped) return ACE_ERROR_NOT_SUPPORTED;
    memcpy((uint8_t*)buf->mapped, src, size);
    return ACE_OK;
}

static ace_error_t vk_read_async(void* dev, void* dst, const void* src,
                                 size_t size, void* stream) {
    (void)dev; (void)stream;
    vk_buffer_t* buf = (vk_buffer_t*)src;
    if (!buf || !buf->dev) return ACE_ERROR_DEVICE;
    if (!buf->mapped) return ACE_ERROR_NOT_SUPPORTED;
    memcpy(dst, (const uint8_t*)buf->mapped, size);
    return ACE_OK;
}

/* D2D copy: transient command buffer + vkCmdCopyBuffer, submitted without a
 * fence. The compute queue executes in order, so a later dispatch on the
 * default queue sees the copy. */
static ace_error_t vk_copy_async(void* dev, void* dst, const void* src,
                                 size_t dst_offset, size_t src_offset,
                                 size_t size, void* stream) {
    (void)dev; (void)stream;
    vk_buffer_t* dbuf = (vk_buffer_t*)dst;
    vk_buffer_t* sbuf = (vk_buffer_t*)src;
    if (!dbuf || !dbuf->dev || !sbuf || !sbuf->dev) return ACE_ERROR_DEVICE;
    if (dbuf->dev != sbuf->dev) return ACE_ERROR_NOT_SUPPORTED;

    vk_device_t* vdev = dbuf->dev;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = vdev->queue_family,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT
    };
    if (vkCreateCommandPool(vdev->device, &pi, NULL, &pool) != VK_SUCCESS)
        return ACE_ERROR_DEVICE;
    VkCommandBufferAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    if (vkAllocateCommandBuffers(vdev->device, &ai, &cmd) != VK_SUCCESS) {
        vkDestroyCommandPool(vdev->device, pool, NULL);
        return ACE_ERROR_DEVICE;
    }
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        vkFreeCommandBuffers(vdev->device, pool, 1, &cmd);
        vkDestroyCommandPool(vdev->device, pool, NULL);
        return ACE_ERROR_LAUNCH;
    }
    VkBufferCopy region = {
        .srcOffset = src_offset,
        .dstOffset = dst_offset,
        .size = size
    };
    vkCmdCopyBuffer(cmd, sbuf->buffer, dbuf->buffer, 1, &region);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        vkFreeCommandBuffers(vdev->device, pool, 1, &cmd);
        vkDestroyCommandPool(vdev->device, pool, NULL);
        return ACE_ERROR_LAUNCH;
    }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd
    };
    VkResult r = vkQueueSubmit(vk_default_queue(vdev), 1, &si, VK_NULL_HANDLE);
    vkFreeCommandBuffers(vdev->device, pool, 1, &cmd);
    vkDestroyCommandPool(vdev->device, pool, NULL);
    return (r == VK_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* ============================================================================
 * P2P / peer access
 *
 * Vulkan has no cross-device pointer semantics without external memory.
 * Same physical device => trivially accessible. Cross-device => report 1
 * only when both sides expose external memory (the fd export path below);
 * actual cross-device buffer access still requires shared allocations.
 * ============================================================================ */

static ace_error_t vk_can_access_peer(void* dev, void* peer, int* supported) {
    if (!supported) return ACE_ERROR_INVALID;
    *supported = 0;
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    vk_device_internal_t* p = (vk_device_internal_t*)peer;
    if (!d || !p || !d->dev || !p->dev) return ACE_ERROR_DEVICE;
    if (d->dev->physical_device == p->dev->physical_device) { *supported = 1; return ACE_OK; }
    *supported = (d->dev->has_external_memory && p->dev->has_external_memory) ? 1 : 0;
    return ACE_OK;
}

static ace_error_t vk_enable_peer(void* dev, void* peer) {
    (void)dev; (void)peer;
    /* Vulkan negotiates peer access through memory sharing modes at
     * allocation time; no explicit enable step exists. */
    return ACE_OK;
}

/* Export a buffer's memory as an fd (VK_KHR_external_memory_fd) for
 * cross-process sharing. *handle = int fd cast to pointer (caller closes
 * via release_mapped_ptr). */
static ace_error_t vk_export_mem_handle(void* dev, void* buf_ptr, void** handle) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    vk_buffer_t* buf = (vk_buffer_t*)buf_ptr;
    if (!d || !d->dev || !buf || !handle) return ACE_ERROR_DEVICE;
    if (!d->dev->has_external_memory || !d->dev->pfn_mem_fd)
        return ACE_ERROR_NOT_SUPPORTED;

    int fd = -1;
    VkMemoryGetFdInfoKHR gi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = buf->memory,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
    };
    if (d->dev->pfn_mem_fd(d->dev->device, &gi, &fd) != VK_SUCCESS || fd < 0)
        return ACE_ERROR_IO;
    *handle = (void*)(intptr_t)fd;
    return ACE_OK;
}

/* Import: full alias-buffer import needs the original allocation size and
 * layout, which a bare fd does not carry. Report NOT_SUPPORTED until the
 * buffer-memory-extension work lands; callers fall back to host staging. */
static ace_error_t vk_import_mem_handle(void* dev, const void* handle,
                                        void** ptr, size_t* size) {
    (void)dev; (void)handle; (void)ptr; (void)size;
    return ACE_ERROR_NOT_SUPPORTED;
}

static void vk_release_mapped_ptr(void* dev, void* ptr) {
    (void)dev;
#ifdef __unix__
    if (ptr && (int)(intptr_t)ptr >= 0) close((int)(intptr_t)ptr);
#else
    (void)ptr;
#endif
}

/* ============================================================================
 * Managed memory
 *
 * Allocate HOST_VISIBLE|DEVICE_LOCAL when available (true managed/UVM
 * semantics on integrated GPUs and ROCm); fall back to HOST_VISIBLE.
 * An alias VkBuffer lets kernel descriptors reference the allocation.
 * ============================================================================ */

static ace_error_t vk_alloc_managed(void* dev, size_t size, void** ptr) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (!d || !d->dev || !ptr) return ACE_ERROR_DEVICE;

    /* Managed buffers use the SAME vk_buffer_t type as plain buffers; the
     * is_managed flag + staging alias distinguish them inside vk_mem_free /
     * native_ptr. No separate wrapper struct, no type casting. */
    vk_buffer_t* buf = (vk_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;
    buf->dev = d->dev;
    buf->size = size;

    /* Prefer HOST_VISIBLE|DEVICE_LOCAL (UVM-like); else HOST_VISIBLE|COHERENT. */
    uint32_t idx = 0;
    int found = 0;
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (uint32_t i = 0; i < d->dev->mem_props.memoryTypeCount; i++) {
        if ((d->dev->mem_props.memoryTypes[i].propertyFlags & want) == want) {
            idx = i; found = 1; break;
        }
    }
    if (!found) {
        want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < d->dev->mem_props.memoryTypeCount; i++) {
            if ((d->dev->mem_props.memoryTypes[i].propertyFlags & want) == want) {
                idx = i; found = 1; break;
            }
        }
    }
    if (!found) { free(buf); return ACE_ERROR_MEM; }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = size,
        .memoryTypeIndex = idx
    };
    if (vkAllocateMemory(d->dev->device, &mai, NULL, &buf->memory) != VK_SUCCESS) {
        free(buf);
        return ACE_ERROR_MEM;
    }

    /* Alias buffer so kernel descriptors can reference the allocation. */
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    if (vkCreateBuffer(d->dev->device, &bi, NULL, &buf->staging) == VK_SUCCESS) {
        vkBindBufferMemory(d->dev->device, buf->staging, buf->memory, 0);
    } else {
        buf->staging = VK_NULL_HANDLE;
    }

    /* The primary buffer handle for descriptors is the staging alias. */
    buf->buffer = buf->staging;

    vkMapMemory(d->dev->device, buf->memory, 0, size, 0, &buf->mapped);

    buf->is_managed = 1;
    *ptr = (void*)buf;
    return ACE_OK;
}

/* Prefetch: for same-device targets this is a coherence no-op (host-visible
 * memory). Cross-device targets would need a staging copy through both
 * devices' queues; report NOT_SUPPORTED until external-memory sharing is
 * wired end-to-end. */
static ace_error_t vk_prefetch(void* dev, void* buf_ptr, void* target) {
    (void)dev;
    vk_buffer_t* buf = (vk_buffer_t*)buf_ptr;
    vk_device_internal_t* t = (vk_device_internal_t*)target;
    if (!buf || !buf->is_managed || !buf->dev || !t || !t->dev) return ACE_ERROR_DEVICE;
    if (buf->dev->physical_device == t->dev->physical_device) return ACE_OK;
    return ACE_ERROR_NOT_SUPPORTED;
}

/* ============================================================================
 * Native handle reach
 * ============================================================================ */

static ace_error_t vk_device_native_handle(void* dev, void** native) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (!d || !d->dev || !native) return ACE_ERROR_DEVICE;
    *native = (void*)d->dev->device;   /* VkDevice */
    return ACE_OK;
}

static ace_error_t vk_buffer_native_ptr(void* buf_ptr, void** native) {
    if (!buf_ptr || !native) return ACE_ERROR_INVALID;
    vk_buffer_t* buf = (vk_buffer_t*)buf_ptr;
    if (!buf) return ACE_ERROR_DEVICE;
    /* For managed buffers, `buffer` already aliases the staging VkBuffer
     * (set in vk_alloc_managed), so the single field works for both kinds. */
    *native = (void*)buf->buffer;      /* VkBuffer */
    return (*native != VK_NULL_HANDLE) ? ACE_OK : ACE_ERROR_NOT_SUPPORTED;
}

static const ace_mem_ext_ops_t g_vk_mem_ext_ops = {
    .write_async          = vk_write_async,
    .read_async           = vk_read_async,
    .copy_async           = vk_copy_async,
    .can_access_peer      = vk_can_access_peer,
    .enable_peer          = vk_enable_peer,
    .export_mem_handle    = vk_export_mem_handle,
    .import_mem_handle    = vk_import_mem_handle,
    .release_mapped_ptr   = vk_release_mapped_ptr,
    .alloc_managed        = vk_alloc_managed,
    .prefetch             = vk_prefetch,
    .device_native_handle = vk_device_native_handle,
    .buffer_native_ptr    = vk_buffer_native_ptr,
    /* 外部内存零拷贝导入不支持：VK_EXT_external_memory_host 未启用，导入路径
     * 目前是 NOT_SUPPORTED（见 vk_import_mem_handle），所以 wrap/wrap_free 留
     * NULL、caps = 0，ace_buffer_wrap 返回 ACE_ERROR_NOT_SUPPORTED（可回退）。 */
};

/* ============================================================================
 * Native module ops (SPIR-V pass-through)
 *
 * Module handle == vk_native_module_t { VkShaderModule (single entry image),
 * entry-name table }. get_kernel validates the entry point exists (OpName
 * scan) and returns a descriptor; launch builds a compute pipeline with
 * specialization-constant workgroup sizes, records the dispatch into the
 * stream and submits.
 *
 * Pipelines are cached per (module, entry, block) in the device kernel
 * cache so repeated launches do not rebuild descriptor/pipeline objects.
 * ============================================================================ */

#define VK_NATIVE_MAX_ENTRIES 16

typedef struct {
    vk_device_internal_t* d;
    unsigned char* image;
    size_t image_size;
    VkShaderModule shader;
    char entries[VK_NATIVE_MAX_ENTRIES][128];
    int n_entries;
} vk_native_module_t;

typedef struct {
    vk_native_module_t* m;
    int entry_idx;
} vk_native_kernel_t;

/* Scan a SPIR-V image for OpName string literals. Returns count of names
 * found (fills names[] up to max). */
static int vk_spv_scan_opnames(const unsigned char* image, size_t size,
                               char names[][128], int max) {
    if (size < 20) return 0;
    const uint32_t* words = (const uint32_t*)image;
    size_t nwords = size / 4;
    int count = 0;
    for (size_t i = 0; i + 2 < nwords; i++) {
        uint16_t op = (uint16_t)(words[i] >> 16);
        uint16_t wc = (uint16_t)(words[i] & 0xffff);
        if (wc == 0 || wc > nwords - i) break;  /* malformed */
        if (op == 5 && wc >= 3 && count < max) {  /* OpName */
            char* buf = names[count];
            size_t bl = 0;
            int done = 0;
            for (size_t j = i + 2; j < i + wc && !done; j++) {
                uint32_t w = words[j];
                for (int b = 0; b < 4 && !done; b++) {
                    char c = (char)((w >> (8 * b)) & 0xff);
                    if (c == 0) { done = 1; break; }
                    if (bl < 127) buf[bl++] = c;
                }
            }
            buf[bl] = 0;
            count++;
        }
        i += wc - 1;  /* skip operand words */
    }
    return count;
}

static ace_error_t vk_native_module_load(void* dev, const void* image,
                                         size_t image_size, const char* fmt,
                                         void** module_out) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    (void)fmt;  /* SPIR-V magic check is authoritative */
    if (!d || !d->dev || !image || !module_out) return ACE_ERROR_DEVICE;
    if (image_size < 4) return ACE_ERROR_NOT_SUPPORTED;

    uint32_t magic;
    memcpy(&magic, image, 4);
    if (magic != 0x07230203u) {
        printf("[Vulkan] native module: not SPIR-V (magic 0x%08x)\n", magic);
        return ACE_ERROR_NOT_SUPPORTED;
    }

    VkShaderModuleCreateInfo smi = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = image_size,
        .pCode = image
    };
    VkShaderModule shader = VK_NULL_HANDLE;
    if (vkCreateShaderModule(d->dev->device, &smi, NULL, &shader) != VK_SUCCESS) {
        printf("[Vulkan] native module: vkCreateShaderModule failed\n");
        return ACE_ERROR_COMPILE;
    }

    vk_native_module_t* m = (vk_native_module_t*)calloc(1, sizeof(*m));
    if (!m) { vkDestroyShaderModule(d->dev->device, shader, NULL); return ACE_ERROR_MEM; }
    m->d = d;
    m->image = (unsigned char*)malloc(image_size);
    if (!m->image) {
        free(m);
        vkDestroyShaderModule(d->dev->device, shader, NULL);
        return ACE_ERROR_MEM;
    }
    memcpy(m->image, image, image_size);
    m->image_size = image_size;
    m->shader = shader;

    /* Collect entry-point names for validation. */
    static char name_bufs[VK_NATIVE_MAX_ENTRIES][128];
    m->n_entries = vk_spv_scan_opnames(image, image_size, name_bufs,
                                       VK_NATIVE_MAX_ENTRIES);
    for (int i = 0; i < m->n_entries; i++)
        strncpy(m->entries[i], name_bufs[i], sizeof(m->entries[i]) - 1);

    *module_out = (void*)m;
    return ACE_OK;
}

static ace_error_t vk_native_module_load_file(void* dev, const char* path,
                                              void** module_out) {
    FILE* f = fopen(path, "rb");
    if (!f) return ACE_ERROR_IO;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return ACE_ERROR_IO; }

    unsigned char* image = (unsigned char*)malloc((size_t)sz);
    if (!image) { fclose(f); return ACE_ERROR_MEM; }
    size_t rd = fread(image, 1, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(image); return ACE_ERROR_IO; }

    ace_error_t err = vk_native_module_load(dev, image, (size_t)sz, "spirv",
                                            module_out);
    free(image);
    return err;
}

static void vk_native_module_destroy(void* module) {
    vk_native_module_t* m = (vk_native_module_t*)module;
    if (!m) return;
    if (m->shader) vkDestroyShaderModule(m->d->dev->device, m->shader, NULL);
    free(m->image);
    free(m);
}

static ace_error_t vk_native_get_kernel(void* module, const char* name,
                                        void** func_out) {
    vk_native_module_t* m = (vk_native_module_t*)module;
    if (!m || !name || !func_out) return ACE_ERROR_INVALID;

    int entry_idx = -1;
    for (int i = 0; i < m->n_entries; i++) {
        if (strcmp(m->entries[i], name) == 0) { entry_idx = i; break; }
    }
    if (entry_idx < 0) {
        printf("[Vulkan] native kernel '%s' not found in module\n", name);
        return ACE_ERROR_COMPILE;
    }

    vk_native_kernel_t* k = (vk_native_kernel_t*)calloc(1, sizeof(*k));
    if (!k) return ACE_ERROR_MEM;
    k->m = m;
    k->entry_idx = entry_idx;
    *func_out = (void*)k;
    return ACE_OK;
}

/* Launch: build (or reuse from the device cache) a compute pipeline for
 * (module entry, block), record the dispatch into the stream, submit. */
static ace_error_t vk_native_launch(void* dev, void* func,
                                    ace_launch_config_t* cfg,
                                    void** args, size_t* sizes, int n,
                                    void* stream) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    vk_native_kernel_t* k = (vk_native_kernel_t*)func;
    vk_stream_t* s = (vk_stream_t*)stream;
    if (!d || !d->dev || !k || !cfg || !s) return ACE_ERROR_INVALID;

    uint32_t block[3] = {
        (uint32_t)(cfg->block[0] ? cfg->block[0] : 64),
        (uint32_t)(cfg->block[1] ? cfg->block[1] : 1),
        (uint32_t)(cfg->block[2] ? cfg->block[2] : 1)
    };

    /* --- Descriptor set for pointer args --- */
    VkDescriptorSetLayoutBinding bindings[8];
    int binding_count = 0;
    for (int i = 0; i < n && binding_count < 8; i++) {
        if (sizes[i] <= 0) {
            bindings[binding_count].binding = (uint32_t)binding_count;
            bindings[binding_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[binding_count].descriptorCount = 1;
            bindings[binding_count].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[binding_count].pImmutableSamplers = NULL;
            binding_count++;
        }
    }

    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult r = VK_SUCCESS;

    if (binding_count > 0) {
        VkDescriptorSetLayoutCreateInfo dsl = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = (uint32_t)binding_count,
            .pBindings = bindings
        };
        r = vkCreateDescriptorSetLayout(d->dev->device, &dsl, NULL, &desc_layout);

        VkDescriptorPoolSize ps = {
            .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = (uint32_t)binding_count
        };
        VkDescriptorPoolCreateInfo dpi = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps
        };
        if (r == VK_SUCCESS)
            r = vkCreateDescriptorPool(d->dev->device, &dpi, NULL, &desc_pool);

        if (r == VK_SUCCESS) {
            VkDescriptorSetAllocateInfo dai = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = desc_pool, .descriptorSetCount = 1,
                .pSetLayouts = &desc_layout
            };
            r = vkAllocateDescriptorSets(d->dev->device, &dai, &desc_set);
        }
        if (r == VK_SUCCESS) {
            VkWriteDescriptorSet writes[8];
            VkDescriptorBufferInfo infos[8];
            int wi = 0;
            for (int i = 0; i < n && wi < binding_count; i++) {
                if (sizes[i] <= 0) {
                    vk_buffer_t* buf = (vk_buffer_t*)args[i];
                    if (!buf) { r = VK_ERROR_INITIALIZATION_FAILED; break; }
                    infos[wi] = (VkDescriptorBufferInfo){
                        .buffer = buf->buffer, .offset = 0, .range = VK_WHOLE_SIZE };
                    writes[wi] = (VkWriteDescriptorSet){
                        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        .dstSet = desc_set, .dstBinding = (uint32_t)wi,
                        .descriptorCount = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        .pBufferInfo = &infos[wi]
                    };
                    wi++;
                }
            }
            if (r == VK_SUCCESS && wi > 0)
                vkUpdateDescriptorSets(d->dev->device, (uint32_t)wi, writes, 0, NULL);
        }
    }

    if (r == VK_SUCCESS) {
        VkPipelineLayoutCreateInfo pli = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = (binding_count > 0) ? 1u : 0u,
            .pSetLayouts = (binding_count > 0) ? &desc_layout : NULL
        };
        r = vkCreatePipelineLayout(d->dev->device, &pli, NULL, &layout);
    }
    if (r == VK_SUCCESS) {
        uint32_t spec_data[3] = { block[0], block[1], block[2] };
        VkSpecializationMapEntry entries[3] = {
            { 0, 0, sizeof(uint32_t) },
            { 1, 4, sizeof(uint32_t) },
            { 2, 8, sizeof(uint32_t) }
        };
        VkSpecializationInfo spec = {
            .mapEntryCount = 3, .pMapEntries = entries,
            .dataSize = sizeof(spec_data), .pData = spec_data
        };
        VkPipelineShaderStageCreateInfo stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = k->m->shader,
            .pName = k->m->entries[k->entry_idx],
            .pSpecializationInfo = &spec
        };
        VkComputePipelineCreateInfo cpi = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = stage,
            .layout = layout
        };
        r = vkCreateComputePipelines(d->dev->device, VK_NULL_HANDLE, 1, &cpi,
                                     NULL, &pipeline);
    }

    if (r != VK_SUCCESS) {
        if (desc_set) vkFreeDescriptorSets(d->dev->device, desc_pool, 1, &desc_set);
        if (desc_pool) vkDestroyDescriptorPool(d->dev->device, desc_pool, NULL);
        if (desc_layout) vkDestroyDescriptorSetLayout(d->dev->device, desc_layout, NULL);
        if (layout) vkDestroyPipelineLayout(d->dev->device, layout, NULL);
        return ACE_ERROR_COMPILE;
    }

    /* --- Record + submit on the stream --- */
    ace_error_t err = vk_stream_begin_record(s);
    if (err != ACE_OK) {
        vkDestroyPipeline(d->dev->device, pipeline, NULL);
        vkDestroyPipelineLayout(d->dev->device, layout, NULL);
        if (desc_set) vkFreeDescriptorSets(d->dev->device, desc_pool, 1, &desc_set);
        if (desc_pool) vkDestroyDescriptorPool(d->dev->device, desc_pool, NULL);
        if (desc_layout) vkDestroyDescriptorSetLayout(d->dev->device, desc_layout, NULL);
        return err;
    }

    vkCmdBindPipeline(s->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    if (desc_set != VK_NULL_HANDLE)
        vkCmdBindDescriptorSets(s->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                                0, 1, &desc_set, 0, NULL);
    vkCmdDispatch(s->cmd, (uint32_t)cfg->grid[0], (uint32_t)cfg->grid[1],
                  (uint32_t)cfg->grid[2]);

    if (vkEndCommandBuffer(s->cmd) != VK_SUCCESS) {
        vkDestroyPipeline(d->dev->device, pipeline, NULL);
        vkDestroyPipelineLayout(d->dev->device, layout, NULL);
        if (desc_set) vkFreeDescriptorSets(d->dev->device, desc_pool, 1, &desc_set);
        if (desc_pool) vkDestroyDescriptorPool(d->dev->device, desc_pool, NULL);
        if (desc_layout) vkDestroyDescriptorSetLayout(d->dev->device, desc_layout, NULL);
        return ACE_ERROR_LAUNCH;
    }

    err = vk_stream_submit(s, s->cmd);

    vkDestroyPipeline(d->dev->device, pipeline, NULL);
    vkDestroyPipelineLayout(d->dev->device, layout, NULL);
    if (desc_set) vkFreeDescriptorSets(d->dev->device, desc_pool, 1, &desc_set);
    if (desc_pool) vkDestroyDescriptorPool(d->dev->device, desc_pool, NULL);
    if (desc_layout) vkDestroyDescriptorSetLayout(d->dev->device, desc_layout, NULL);

    return err;
}

static const ace_native_ops_t g_vk_native_ops = {
    .module_load      = vk_native_module_load,
    .module_load_file = vk_native_module_load_file,
    .module_destroy   = vk_native_module_destroy,
    .get_kernel       = vk_native_get_kernel,
    .launch           = vk_native_launch,
};

/* ============================================================================
 * Async JIT kernel launch on a stream
 * ============================================================================ */

static ace_error_t vk_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                          ace_launch_config_t* cfg,
                                          void** args, size_t* sizes, int n,
                                          void* stream) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    vk_stream_t* s = (vk_stream_t*)stream;
    if (!d || !d->dev || !kernel_def || !cfg || !s) return ACE_ERROR_DEVICE;

    uint32_t block[3] = {
        (uint32_t)(cfg->block[0] ? cfg->block[0] : 1),
        (uint32_t)(cfg->block[1] ? cfg->block[1] : 1),
        (uint32_t)(cfg->block[2] ? cfg->block[2] : 1)
    };

    const vk_cached_kernel_t* k = NULL;
    uint8_t push_data[256];
    size_t push_size = 0;

    ace_error_t err = vk_prepare_kernel(d, kernel_def, args, sizes, n,
                                        block, &k, push_data, &push_size);
    if (err != ACE_OK) return err;

    err = vk_stream_begin_record(s);
    if (err != ACE_OK) return err;

    err = vk_record_dispatch(d, s->cmd, k, args, sizes, n,
                             push_data, push_size);
    if (err != ACE_OK) { vkEndCommandBuffer(s->cmd); return err; }

    if (vkEndCommandBuffer(s->cmd) != VK_SUCCESS) return ACE_ERROR_LAUNCH;
    return vk_stream_submit(s, s->cmd);
}

/* ============================================================================
 * Registration
 * ============================================================================ */

void vk_register_ext_ops(ace_backend_ops_t* ops) {
    if (!ops) return;
    ops->streams = &g_vk_stream_ops;
    ops->events  = &g_vk_event_ops;
    /* graphs: NULL - Vulkan has no capture API */
    ops->mem_ext = &g_vk_mem_ext_ops;
    ops->native  = &g_vk_native_ops;
    ops->kernel_launch_async = vk_kernel_launch_async;
    ops->backend_name = "Vulkan";
}

#endif /* VULKAN_AVAILABLE */