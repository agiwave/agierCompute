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

    /* 与 Vulkan 后端一致：按 16 字节对齐多分配，避免量化权重块（如 Q6_K
     * 210 字节）末尾按 32 位字读取时越过逻辑长度。 */
    size_t alloc_size = (size + 15u) & ~(size_t)15u;
    if (alloc_size == 0) alloc_size = 16u;

    cl_int err;
    cl_mem mem = clCreateBuffer(d->context, CL_MEM_READ_WRITE, alloc_size, NULL, &err);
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

ace_error_t ocl_finish(void* dev) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !d->queue) return ACE_ERROR_DEVICE;
    return (clFinish(d->queue) == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* OPENCL_AVAILABLE */
