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

ace_error_t hip_mem_copy(void* dev, void* dst, const void* src,
                         size_t dst_offset, size_t src_offset, size_t size) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* dbuf = (hip_buffer_t*)dst;
    hip_buffer_t* sbuf = (hip_buffer_t*)src;
    if (!d || !dbuf || !sbuf || !dbuf->ptr || !sbuf->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipMemcpy((unsigned char*)dbuf->ptr + dst_offset,
                      (const unsigned char*)sbuf->ptr + src_offset,
                      size, hipMemcpyDeviceToDevice) == hipSuccess)
        ? ACE_OK : ACE_ERROR_IO;
}

/* 切片：建立一个新的 hip_buffer_t 视图对象（不分配设备内存） */
ace_error_t hip_mem_slice(void* dev, void* base_ptr, size_t offset, size_t size,
                          void** out_ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* base = (hip_buffer_t*)base_ptr;
    if (!d || !base || !base->ptr || !out_ptr) return ACE_ERROR_DEVICE;
    if (offset > base->size || size > base->size - offset) return ACE_ERROR_INVALID;
    hip_buffer_t* v = (hip_buffer_t*)malloc(sizeof(*v));
    if (!v) return ACE_ERROR_MEM;
    v->ptr = (char*)base->ptr + offset;
    v->size = size;
    *out_ptr = v;
    return ACE_OK;
}

void hip_mem_slice_free(void* dev, void* ptr) {
    (void)dev;
    free(ptr);
}

/* 零拷贝导入：核心层要求 buf->ptr 是后端对象，所以为调用方的地址造一个
 * hip_buffer_t 视图（不分配设备内存、不接管映射、不隐式页锁定）。
 * hipHostMalloc 的映射地址也走这里，按 ACE_BUF_F_DEVICE 传入。 */
ace_error_t hip_mem_wrap(void* dev, void* external_ptr, size_t size, void** out_ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !external_ptr || !out_ptr) return ACE_ERROR_DEVICE;
    hip_buffer_t* v = (hip_buffer_t*)calloc(1, sizeof(*v));
    if (!v) return ACE_ERROR_MEM;
    v->ptr = external_ptr;
    v->size = size;
    *out_ptr = v;
    return ACE_OK;
}

/* 只回收视图对象；OWN_FREE 不会被允许到这一端（wrap_caps 里没有 WRAP_FREE），
 * 所以 free_external 恒为 0。 */
void hip_mem_wrap_free(void* dev, void* ptr, int free_external) {
    (void)dev;
    if (free_external) return;   /* 不该发生：HIP 不接受所有权转移 */
    free(ptr);
}

ace_error_t hip_finish(void* dev) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipDeviceSynchronize() == hipSuccess) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* HIP_AVAILABLE */
