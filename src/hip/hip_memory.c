/**
 * @file hip_memory.c
 * @brief HIP backend memory management
 */
#include "hip_backend.h"

#ifdef HIP_AVAILABLE

#include <stdlib.h>

ace_error_t hip_mem_alloc(void* dev, size_t size, void** ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;

    hipSetDevice(d->device_id);

    hip_buffer_t* buf = (hip_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;

    if (hipMalloc(&buf->ptr, size) != hipSuccess) {
        free(buf);
        return ACE_ERROR_MEM;
    }

    buf->size = size;
    *ptr = buf;
    return ACE_OK;
}

void hip_mem_free(void* dev, void* ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* buf = (hip_buffer_t*)ptr;
    if (d) hipSetDevice(d->device_id);
    if (buf) {
        if (buf->ptr) hipFree(buf->ptr);
        free(buf);
    }
}

ace_error_t hip_mem_write(void* dev, void* dst, const void* src, size_t size) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* buf = (hip_buffer_t*)dst;
    if (!d) return ACE_ERROR_DEVICE;
    if (!buf || !buf->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipMemcpy(buf->ptr, src, size, hipMemcpyHostToDevice) == hipSuccess)
        ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t hip_mem_read(void* dev, void* dst, const void* src, size_t size) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* buf = (hip_buffer_t*)src;
    if (!d) return ACE_ERROR_DEVICE;
    if (!buf || !buf->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipMemcpy(dst, buf->ptr, size, hipMemcpyDeviceToHost) == hipSuccess)
        ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t hip_finish(void* dev) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipDeviceSynchronize() == hipSuccess) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* HIP_AVAILABLE */
