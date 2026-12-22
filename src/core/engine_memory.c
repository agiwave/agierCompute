/**
 * @file engine_memory.c
 * @brief Memory management API
 */
#include "engine_internal.h"

#include <stdlib.h>

ace_error_t ace_buffer_alloc(ace_device_t dev, size_t size, ace_buffer_t* buf) {
    if (!dev || !buf) return ACE_ERROR_INVALID;

    ace_buffer_t b = (ace_buffer_t)calloc(1, sizeof(*b));
    if (!b) return ACE_ERROR_MEM;

    b->dev = dev;
    b->size = size;
    b->owns_mem = 1;

    if (dev->backend && dev->backend->ops.mem_alloc) {
        ace_error_t err = dev->backend->ops.mem_alloc(dev->handle, size, &b->ptr);
        if (err != ACE_OK) {
            free(b);
            return err;
        }
    }

    *buf = b;
    return ACE_OK;
}

/* 切片：共享 base 的底层分配，只换 ptr/size。释放时只 free 句柄。
 * 写法按后端而定（HIP/CUDA 的 buf->ptr 是后端缓冲对象，CPU 是裸地址，
 * OpenCL/Vulkan 是不透明对象），所以由后端 op 建立视图；没有该 op
 * （OpenCL/Vulkan）返回 NOT_SUPPORTED。 */
ace_error_t ace_buffer_slice(ace_buffer_t base, size_t offset, size_t size,
                             ace_buffer_t* out) {
    if (!base || !out) return ACE_ERROR_INVALID;
    if (offset > base->size || size > base->size - offset) return ACE_ERROR_INVALID;
    if (!base->dev || !base->dev->backend) return ACE_ERROR_NOT_SUPPORTED;
    const ace_backend_ops_t* ops = &base->dev->backend->ops;
    if (!ops->mem_slice || !ops->mem_slice_free) return ACE_ERROR_NOT_SUPPORTED;

    void* vptr = NULL;
    ace_error_t err = ops->mem_slice(base->dev->handle, base->ptr, offset, size, &vptr);
    if (err != ACE_OK) return err;

    ace_buffer_t b = (ace_buffer_t)calloc(1, sizeof(*b));
    if (!b) {
        ops->mem_slice_free(base->dev->handle, vptr);
        return ACE_ERROR_MEM;
    }

    b->dev = base->dev;
    b->ptr = vptr;
    b->size = size;
    b->owns_mem = 0;
    b->base = base->base ? base->base : base;

    *out = b;
    return ACE_OK;
}

void ace_buffer_free(ace_buffer_t buf) {
    if (!buf) return;
    if (!buf->owns_mem) {
        /* 切片：只释放视图对象 */
        if (buf->dev && buf->dev->backend && buf->dev->backend->ops.mem_slice_free) {
            buf->dev->backend->ops.mem_slice_free(buf->dev->handle, buf->ptr);
        }
        free(buf);
        return;
    }
    if (buf->dev && buf->dev->backend && buf->dev->backend->ops.mem_free) {
        buf->dev->backend->ops.mem_free(buf->dev->handle, buf->ptr);
    }
    free(buf);
}

ace_error_t ace_buffer_write(ace_buffer_t buf, const void* data, size_t size) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (!data && size > 0) return ACE_ERROR_INVALID;
    if (size > buf->size) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_write) return ACE_ERROR_BACKEND;
    return buf->dev->backend->ops.mem_write(buf->dev->handle, buf->ptr, data, size);
}

ace_error_t ace_buffer_read(ace_buffer_t buf, void* data, size_t size) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (!data && size > 0) return ACE_ERROR_INVALID;
    if (size > buf->size) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_read) return ACE_ERROR_BACKEND;
    return buf->dev->backend->ops.mem_read(buf->dev->handle, data, buf->ptr, size);
}

ace_error_t ace_buffer_copy(ace_buffer_t dst, ace_buffer_t src, size_t size) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (size > dst->size || size > src->size) return ACE_ERROR_INVALID;
    if (size == 0) return ACE_OK;

    if (!dst->dev->backend || !src->dev->backend) return ACE_ERROR_BACKEND;

    /* Fast path: same device and backend supports direct device copy. */
    if (dst->dev == src->dev && dst->dev->backend->ops.mem_copy) {
        return dst->dev->backend->ops.mem_copy(dst->dev->handle, dst->ptr, src->ptr,
                                               0, 0, size);
    }

    /* Cross-device (or backend without mem_copy): stage through host memory. */
    if (!src->dev->backend->ops.mem_read || !dst->dev->backend->ops.mem_write) {
        return ACE_ERROR_BACKEND;
    }

    unsigned char* tmp = (unsigned char*)malloc(size);
    if (!tmp) return ACE_ERROR_MEM;

    ace_error_t err = src->dev->backend->ops.mem_read(src->dev->handle, tmp, src->ptr, size);
    if (err == ACE_OK) {
        err = dst->dev->backend->ops.mem_write(dst->dev->handle, dst->ptr, tmp, size);
    }
    free(tmp);
    return err;
}

ace_error_t ace_finish(ace_device_t dev) {
    if (!dev) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.finish) return ACE_ERROR_BACKEND;
    return dev->backend->ops.finish(dev->handle);
}
