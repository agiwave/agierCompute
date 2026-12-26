/**
 * @file vulkan_backend.c
 * @brief Vulkan backend entry point
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

/* Backend ops table */
static ace_backend_ops_t vk_ops;

/* Runtime-extension ops registration (implemented in vulkan_runtime_ext.c) */
void vk_register_ext_ops(ace_backend_ops_t* ops);

static void vk_ops_init(void) {
    vk_ops.init = vk_init;
    vk_ops.shutdown = vk_shutdown;
    vk_ops.device_count = vk_device_count;
    vk_ops.device_get = vk_device_get;
    vk_ops.device_release = vk_device_release;
    vk_ops.device_props = vk_device_props;
    vk_ops.mem_alloc = vk_mem_alloc;
    vk_ops.mem_free = vk_mem_free;
    vk_ops.mem_write = vk_mem_write;
    vk_ops.mem_read = vk_mem_read;
    vk_ops.mem_memset = vk_mem_memset;
    vk_ops.mem_copy_2d = vk_mem_copy_2d;
    vk_ops.finish = vk_finish;
    vk_ops.kernel_launch = vk_kernel_launch;
    vk_ops.device_type = (ace_device_type_t)ACE_BACKEND_DEVICE_VULKAN;
    vk_ops.backend_name = "Vulkan";
    vk_register_ext_ops(&vk_ops);
}

ACE_BACKEND_API void ace_backend_init_extra(void) {
    vk_ops_init();
}

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_VULKAN, "Vulkan", &vk_ops)

#else

/* Vulkan SDK not available - provide stub */
static ace_backend_ops_t vk_ops = {0};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_VULKAN, "Vulkan (unavailable)", &vk_ops)

#endif /* VULKAN_AVAILABLE */