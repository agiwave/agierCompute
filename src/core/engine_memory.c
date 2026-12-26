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

void ace_buffer_free(ace_buffer_t buf) {
    if (!buf) return;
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

ace_error_t ace_buffer_memset(ace_buffer_t buf, size_t offset, int value, size_t size) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (offset > buf->size || size > buf->size - offset) return ACE_ERROR_INVALID;
    if (size == 0) return ACE_OK;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_memset)
        return ACE_ERROR_NOT_SUPPORTED;
    return buf->dev->backend->ops.mem_memset(buf->dev->handle, buf->ptr, offset, value, size);
}

ace_error_t ace_buffer_copy_2d(ace_buffer_t dst, size_t dst_offset, size_t dst_pitch,
                               ace_buffer_t src, size_t src_offset, size_t src_pitch,
                               size_t width, size_t height) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (!ace_2d_bounds_ok(dst->size, dst_offset, dst_pitch, width, height)) return ACE_ERROR_INVALID;
    if (!ace_2d_bounds_ok(src->size, src_offset, src_pitch, width, height)) return ACE_ERROR_INVALID;
    if (width == 0 || height == 0) return ACE_OK;
    if (!dst->dev->backend || !src->dev->backend) return ACE_ERROR_BACKEND;

    if (dst->dev == src->dev) {
        const ace_backend_ops_t* ops = &dst->dev->backend->ops;
        if (ops->mem_copy_2d) {
            return ops->mem_copy_2d(dst->dev->handle, dst->ptr, dst_offset, dst_pitch,
                                    src->ptr, src_offset, src_pitch, width, height);
        }
        if (!ops->mem_copy) return ACE_ERROR_NOT_SUPPORTED;
        for (size_t r = 0; r < height; r++) {
            ace_error_t err = ops->mem_copy(dst->dev->handle, dst->ptr, src->ptr,
                                            dst_offset + r * dst_pitch,
                                            src_offset + r * src_pitch, width);
            if (err != ACE_OK) return err;
        }
        return ACE_OK;
    }

    /* 跨设备：同后端且支持 peer 拷贝时，用临时流逐行提交并同步。 */
    if (dst->dev->backend == src->dev->backend &&
        dst->dev->backend->ops.mem_ext && dst->dev->backend->ops.mem_ext->copy_peer_async &&
        dst->dev->backend->ops.streams && dst->dev->backend->ops.streams->create) {
        const ace_backend_ops_t* ops = &dst->dev->backend->ops;
        void* stream = NULL;
        ace_error_t err = ops->streams->create(dst->dev->handle, &stream);
        if (err != ACE_OK) return err;
        for (size_t r = 0; r < height && err == ACE_OK; r++) {
            err = ops->mem_ext->copy_peer_async(dst->dev->handle, dst->ptr,
                                                dst_offset + r * dst_pitch,
                                                src->dev->handle, src->ptr,
                                                src_offset + r * src_pitch, width, stream);
        }
        if (err == ACE_OK && ops->streams->sync) err = ops->streams->sync(stream);
        if (ops->streams->destroy) ops->streams->destroy(stream);
        return err;
    }
    return ACE_ERROR_NOT_SUPPORTED;
}

ace_error_t ace_device_sync(ace_device_t dev) {
    if (!dev) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.finish) return ACE_ERROR_BACKEND;
    return dev->backend->ops.finish(dev->handle);
}
