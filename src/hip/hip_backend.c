/**
 * @file hip_backend.c
 * @brief HIP backend entry point
 */
#include "hip_backend.h"

#ifdef HIP_AVAILABLE

static ace_backend_ops_t hip_ops = {
    .init = hip_init,
    .shutdown = hip_shutdown,
    .device_count = hip_device_count,
    .device_get = hip_device_get,
    .device_release = hip_device_release,
    .device_props = hip_device_props,
    .mem_alloc = hip_mem_alloc,
    .mem_free = hip_mem_free,
    .mem_write = hip_mem_write,
    .mem_read = hip_mem_read,
    .mem_copy = hip_mem_copy,
    .finish = hip_finish,
    .kernel_launch = hip_kernel_launch,
};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_HIP, "HIP", &hip_ops)

#else

static ace_backend_ops_t hip_ops = {0};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_HIP, "HIP (unavailable)", &hip_ops)

#endif /* HIP_AVAILABLE */
