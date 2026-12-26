/**
 * @file opencl_memory.c
 * @brief OpenCL backend memory management
 */
#include "opencl_backend.h"

#ifdef OPENCL_AVAILABLE

#include <stdlib.h>
#include <string.h>

ace_error_t ocl_mem_alloc(void* dev, size_t size, void** ptr) {
    ocl_device_t* d = (ocl_device_t*)dev;

    cl_int err;
    cl_mem mem = clCreateBuffer(d->context, CL_MEM_READ_WRITE, size, NULL, &err);
    if (err != CL_SUCCESS) return ACE_ERROR_MEM;

    ocl_buffer_t* buf = (ocl_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) { clReleaseMemObject(mem); return ACE_ERROR_MEM; }
    buf->mem = mem;
    buf->size = size;
    *ptr = buf;
    return ACE_OK;
}

void ocl_mem_free(void* dev, void* ptr) {
    (void)dev;
    if (!ptr) return;

    /* Managed (SVM) allocations are wrapped by opencl_runtime_ext.c in an
     * ocl_svm_wrap_t { void* svm_ptr; size_t size; cl_context context; int is_svm; }.
     * The core layer only ever sees that wrapper for managed memory, so
     * detect it by the is_svm sentinel (see opencl_backend.h) before treating
     * the object as an ocl_buffer_t. */
    {
        /* ocl_buffer_t begins with { cl_mem mem; size_t size; } — on every
         * supported platform cl_mem is a real handle, never a small integer,
         * so a 1 at the is_svm offset can only be the SVM wrapper sentinel. */
        ocl_svm_wrap_t* w = (ocl_svm_wrap_t*)ptr;
        if (w->is_svm == 1) {
            clSVMFree(w->context, w->svm_ptr);
            free(ptr);
            return;
        }
    }

    ocl_buffer_t* buf = (ocl_buffer_t*)ptr;
    clReleaseMemObject(buf->mem);
    free(buf);
}

ace_error_t ocl_mem_write(void* dev, void* dst, const void* src, size_t size) {
    ocl_device_t* d = (ocl_device_t*)dev;
    ocl_buffer_t* buf = (ocl_buffer_t*)dst;
    cl_int err = clEnqueueWriteBuffer(d->queue, buf->mem, CL_TRUE, 0, size, src, 0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t ocl_mem_read(void* dev, void* dst, const void* src, size_t size) {
    ocl_device_t* d = (ocl_device_t*)dev;
    ocl_buffer_t* buf = (ocl_buffer_t*)src;
    cl_int err = clEnqueueReadBuffer(d->queue, buf->mem, CL_TRUE, 0, size, dst, 0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t ocl_mem_copy(void* dev, void* dst, const void* src,
                         size_t dst_offset, size_t src_offset, size_t size) {
    ocl_device_t* d = (ocl_device_t*)dev;
    ocl_buffer_t* dbuf = (ocl_buffer_t*)dst;
    ocl_buffer_t* sbuf = (ocl_buffer_t*)src;
    if (!d || !dbuf || !sbuf) return ACE_ERROR_DEVICE;
    cl_int err = clEnqueueCopyBuffer(d->queue, sbuf->mem, dbuf->mem,
                                     src_offset, dst_offset, size, 0, NULL, NULL);
    if (err == CL_SUCCESS) err = clFinish(d->queue);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t ocl_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size) {
    ocl_device_t* d = (ocl_device_t*)dev;
    ocl_buffer_t* buf = (ocl_buffer_t*)dst;
    if (!d || !buf || !buf->mem) return ACE_ERROR_DEVICE;
#if defined(CL_VERSION_1_2)
    unsigned char pattern = (unsigned char)value;
    cl_int err = clEnqueueFillBuffer(d->queue, buf->mem, &pattern, 1, offset, size,
                                     0, NULL, NULL);
    if (err == CL_SUCCESS) err = clFinish(d->queue);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
#else
    (void)offset; (void)value; (void)size;
    return ACE_ERROR_NOT_SUPPORTED;
#endif
}

ace_error_t ocl_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                            const void* src, size_t src_offset, size_t src_pitch,
                            size_t width, size_t height) {
    ocl_device_t* d = (ocl_device_t*)dev;
    ocl_buffer_t* dbuf = (ocl_buffer_t*)dst;
    ocl_buffer_t* sbuf = (ocl_buffer_t*)src;
    if (!d || !dbuf || !sbuf || !dbuf->mem || !sbuf->mem) return ACE_ERROR_DEVICE;
    size_t src_origin[3] = { src_offset, 0, 0 };
    size_t dst_origin[3] = { dst_offset, 0, 0 };
    size_t region[3] = { width, height, 1 };
    cl_int err = clEnqueueCopyBufferRect(d->queue, sbuf->mem, dbuf->mem,
                                         src_origin, dst_origin, region,
                                         src_pitch, 0, dst_pitch, 0, 0, NULL, NULL);
    if (err == CL_SUCCESS) err = clFinish(d->queue);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t ocl_finish(void* dev) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !d->queue) return ACE_ERROR_DEVICE;
    return (clFinish(d->queue) == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* OPENCL_AVAILABLE */
