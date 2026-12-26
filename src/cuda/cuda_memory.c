/**
 * @file cuda_memory.c
 * @brief CUDA backend memory management
 */
#include "cuda_backend.h"

#ifdef CUDA_AVAILABLE

#include <stdlib.h>
#include <string.h>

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
    buf->owned = 1;
    *ptr = buf;
    return ACE_OK;
}

void cuda_mem_free(void* dev, void* ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* buf = (cuda_buffer_t*)ptr;
    if (d) cuCtxSetCurrent(d->context);
    if (buf) {
        if (buf->ptr && buf->owned) {
            if (buf->async_alloc) {
                cuMemFreeAsync(buf->ptr, CU_STREAM_LEGACY);
            } else {
                cuMemFree(buf->ptr);
            }
        }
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

ace_error_t cuda_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* buf = (cuda_buffer_t*)dst;
    if (!d) return ACE_ERROR_DEVICE;
    if (!buf || !buf->ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    return (cuMemsetD8((CUdeviceptr)(buf->ptr + offset), (unsigned char)value, size) == CUDA_SUCCESS)
        ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t cuda_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                             const void* src, size_t src_offset, size_t src_pitch,
                             size_t width, size_t height) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* dbuf = (cuda_buffer_t*)dst;
    cuda_buffer_t* sbuf = (cuda_buffer_t*)src;
    if (!d || !dbuf || !sbuf || !dbuf->ptr || !sbuf->ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    CUDA_MEMCPY2D cpy;
    memset(&cpy, 0, sizeof(cpy));
    cpy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    cpy.srcDevice = (CUdeviceptr)(sbuf->ptr + src_offset);
    cpy.srcPitch = src_pitch;
    cpy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    cpy.dstDevice = (CUdeviceptr)(dbuf->ptr + dst_offset);
    cpy.dstPitch = dst_pitch;
    cpy.WidthInBytes = width;
    cpy.Height = height;
    return (cuMemcpy2D(&cpy) == CUDA_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t cuda_finish(void* dev) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    return (cuCtxSynchronize() == CUDA_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* CUDA_AVAILABLE */
