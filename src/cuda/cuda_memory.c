/**
 * @file cuda_memory.c
 * @brief CUDA backend memory management
 */
#include "cuda_backend.h"

#ifdef CUDA_AVAILABLE

#include <stdlib.h>

ace_error_t cuda_mem_alloc(void* dev, size_t size, void** ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;

    cuCtxSetCurrent(d->context);

    cuda_buffer_t* buf = (cuda_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;

    if (cuMemAlloc(&buf->ptr, size) != CUDA_SUCCESS) {
        free(buf);
        return ACE_ERROR_MEM;
    }

    buf->size = size;
    *ptr = buf;
    return ACE_OK;
}

void cuda_mem_free(void* dev, void* ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* buf = (cuda_buffer_t*)ptr;
    if (d) cuCtxSetCurrent(d->context);
    if (buf) {
        if (buf->ptr) cuMemFree(buf->ptr);
        free(buf);
    }
}

ace_error_t cuda_mem_write(void* dev, void* dst, const void* src, size_t size) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* buf = (cuda_buffer_t*)dst;
    if (!d || !buf || !buf->ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    return (cuMemcpyHtoD(buf->ptr, src, size) == CUDA_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t cuda_mem_read(void* dev, void* dst, const void* src, size_t size) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* buf = (cuda_buffer_t*)src;
    if (!d || !buf || !buf->ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    return (cuMemcpyDtoH(dst, buf->ptr, size) == CUDA_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t cuda_mem_copy(void* dev, void* dst, const void* src,
                          size_t dst_offset, size_t src_offset, size_t size) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* dbuf = (cuda_buffer_t*)dst;
    cuda_buffer_t* sbuf = (cuda_buffer_t*)src;
    if (!d || !dbuf || !sbuf || !dbuf->ptr || !sbuf->ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    return (cuMemcpyDtoD(dbuf->ptr + dst_offset, sbuf->ptr + src_offset, size) == CUDA_SUCCESS)
        ? ACE_OK : ACE_ERROR_IO;
}

/* 切片：建立一个新的 cuda_buffer_t 视图对象（不分配设备内存） */
ace_error_t cuda_mem_slice(void* dev, void* base_ptr, size_t offset, size_t size,
                           void** out_ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* base = (cuda_buffer_t*)base_ptr;
    if (!d || !base || !base->ptr || !out_ptr) return ACE_ERROR_DEVICE;
    if (offset > base->size || size > base->size - offset) return ACE_ERROR_INVALID;
    cuda_buffer_t* v = (cuda_buffer_t*)malloc(sizeof(*v));
    if (!v) return ACE_ERROR_MEM;
    v->ptr = (CUdeviceptr)((unsigned long long)base->ptr + (unsigned long long)offset);
    v->size = size;
    *out_ptr = v;
    return ACE_OK;
}

void cuda_mem_slice_free(void* dev, void* ptr) {
    (void)dev;
    free(ptr);
}

/* 零拷贝导入：为调用方已有的设备地址造一个 cuda_buffer_t 视图（不分配设备
 * 内存、不接管映射）。调用方要保证该地址属于 wrap 时的同一个 context。 */
ace_error_t cuda_mem_wrap(void* dev, void* external_ptr, size_t size, void** out_ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !external_ptr || !out_ptr) return ACE_ERROR_DEVICE;
    cuda_buffer_t* v = (cuda_buffer_t*)calloc(1, sizeof(*v));
    if (!v) return ACE_ERROR_MEM;
    v->ptr = (CUdeviceptr)(uintptr_t)external_ptr;
    v->size = size;
    *out_ptr = v;
    return ACE_OK;
}

/* 只回收视图对象；OWN_FREE 不会被允许到这一端（wrap_caps 里没有 WRAP_FREE）。 */
void cuda_mem_wrap_free(void* dev, void* ptr, int free_external) {
    (void)dev;
    if (free_external) return;   /* 不该发生：CUDA 不接受所有权转移 */
    free(ptr);
}

ace_error_t cuda_finish(void* dev) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    return (cuCtxSynchronize() == CUDA_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* CUDA_AVAILABLE */
