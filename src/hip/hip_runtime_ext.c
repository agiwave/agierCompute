/**
 * @file hip_runtime_ext.c
 * @brief HIP backend runtime extensions: stream/event/graph, async & P2P
 *        memory, and precompiled-module pass-through.
 *
 * Maps onto HIP Runtime API. Handles are native hipStream_t/hipEvent_t/etc.
 */
#include "hip_backend.h"

#ifdef HIP_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Stream (hipStream_t)
 * ============================================================================ */

static ace_error_t hip_stream_create(void* dev, void** stream) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !stream) return ACE_ERROR_DEVICE;

    hipSetDevice(d->device_id);
    hipStream_t s = NULL;
    hipError_t err = hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
    if (err != hipSuccess) {
        printf("[HIP] hipStreamCreateWithFlags failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    *stream = (void*)s;
    return ACE_OK;
}

static ace_error_t hip_stream_create_with_priority(void* dev, int priority, void** stream) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !stream) return ACE_ERROR_DEVICE;

    hipSetDevice(d->device_id);
    int least = 0, greatest = 0;
    if (hipDeviceGetStreamPriorityRange(&least, &greatest) != hipSuccess) {
        return hip_stream_create(dev, stream);
    }
    if (priority < greatest) priority = greatest;
    if (priority > least) priority = least;
    hipStream_t s = NULL;
    hipError_t err = hipStreamCreateWithPriority(&s, hipStreamNonBlocking, priority);
    if (err != hipSuccess) {
        printf("[HIP] hipStreamCreateWithPriority failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    *stream = (void*)s;
    return ACE_OK;
}

static ace_error_t hip_stream_wait_value32(void* stream, const void* addr,
                                           uint32_t value, unsigned int flags) {
#if defined(HIP_VERSION) && HIP_VERSION >= 60000000
    if (!stream || !addr) return ACE_ERROR_INVALID;
    unsigned int cflags = (flags & ACE_STREAM_WAIT_VALUE_GEQ)
                              ? hipStreamWaitValueGte
                              : hipStreamWaitValueEq;
    hipError_t r = hipStreamWaitValue32((hipStream_t)stream, (void*)addr, value, cflags, 0xFFFFFFFFu);
    if (r != hipSuccess) {
        printf("[HIP] hipStreamWaitValue32 failed: %s\n", hipGetErrorString(r));
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
#else
    (void)stream; (void)addr; (void)value; (void)flags;
    return ACE_ERROR_NOT_SUPPORTED;
#endif
}

static void hip_stream_destroy(void* stream) {
    if (stream) hipStreamDestroy((hipStream_t)stream);
}

static ace_error_t hip_stream_sync(void* stream) {
    hipError_t err = hipStreamSynchronize((hipStream_t)stream);
    if (err != hipSuccess) {
        printf("[HIP] hipStreamSynchronize failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static ace_error_t hip_stream_wait_event(void* stream, void* event, unsigned int flags) {
    if (!stream || !event) return ACE_ERROR_INVALID;
    hipError_t err = hipStreamWaitEvent((hipStream_t)stream, (hipEvent_t)event, flags);
    if (err != hipSuccess) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

static ace_error_t hip_stream_query(void* stream) {
    hipError_t err = hipStreamQuery((hipStream_t)stream);
    if (err == hipSuccess) return ACE_OK;
    if (err == hipErrorNotReady) return ACE_ERROR_NOT_READY;
    return ACE_ERROR_LAUNCH;
}

static ace_error_t hip_stream_is_capturing(void* stream, int* capturing) {
    if (!capturing) return ACE_ERROR_INVALID;
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    hipError_t err = hipStreamIsCapturing((hipStream_t)stream, &st);
    if (err != hipSuccess) return ACE_ERROR_LAUNCH;
    *capturing = (st != hipStreamCaptureStatusNone) ? 1 : 0;
    return ACE_OK;
}

static ace_error_t hip_stream_launch_host_func(void* stream, void (*fn)(void*), void* user_data) {
    if (!fn) return ACE_ERROR_INVALID;
    hipError_t err = hipLaunchHostFunc((hipStream_t)stream, fn, user_data);
    if (err != hipSuccess) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

static const ace_stream_ops_t g_hip_stream_ops = {
    .create = hip_stream_create,
    .destroy = hip_stream_destroy,
    .sync = hip_stream_sync,
    .wait_event = hip_stream_wait_event,
    .query = hip_stream_query,
    .is_capturing = hip_stream_is_capturing,
    .launch_host_func = hip_stream_launch_host_func,
    .create_with_priority = hip_stream_create_with_priority,
    .wait_value32 = hip_stream_wait_value32,
};

/* ============================================================================
 * Event (hipEvent_t)
 * ============================================================================ */

static ace_error_t hip_event_create(void* dev, int flags, void** event) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !event) return ACE_ERROR_DEVICE;

    hipSetDevice(d->device_id);
    hipEvent_t e = NULL;
    unsigned int f = (flags & 1) ? hipEventDisableTiming : 0;
    hipError_t err = hipEventCreateWithFlags(&e, f);
    if (err != hipSuccess) {
        printf("[HIP] hipEventCreateWithFlags failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    *event = (void*)e;
    return ACE_OK;
}

static void hip_event_destroy(void* event) {
    if (event) hipEventDestroy((hipEvent_t)event);
}

static ace_error_t hip_event_record(void* stream, void* event) {
    hipError_t err = hipEventRecord((hipEvent_t)event, (hipStream_t)stream);
    if (err != hipSuccess) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

static ace_error_t hip_event_sync(void* event) {
    hipError_t err = hipEventSynchronize((hipEvent_t)event);
    if (err != hipSuccess) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

static ace_error_t hip_event_query(void* event) {
    if (!event) return ACE_ERROR_INVALID;
    hipError_t err = hipEventQuery((hipEvent_t)event);
    if (err == hipSuccess) return ACE_OK;
    if (err == hipErrorNotReady) return ACE_ERROR_NOT_READY;
    return ACE_ERROR_LAUNCH;
}

static ace_error_t hip_event_elapsed_time(void* start, void* end, float* ms) {
    if (!start || !end || !ms) return ACE_ERROR_INVALID;
    hipError_t err = hipEventElapsedTime(ms, (hipEvent_t)start, (hipEvent_t)end);
    if (err != hipSuccess) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

static const ace_event_ops_t g_hip_event_ops = {
    .create = hip_event_create,
    .destroy = hip_event_destroy,
    .record = hip_event_record,
    .sync = hip_event_sync,
    .query = hip_event_query,
    .elapsed_time = hip_event_elapsed_time,
};

/* ============================================================================
 * Graph (stream capture -> instantiate -> launch)
 * ============================================================================ */

static ace_error_t hip_graph_begin_capture(void* stream) {
    hipError_t err = hipStreamBeginCapture((hipStream_t)stream, hipStreamCaptureModeThreadLocal);
    if (err != hipSuccess) {
        printf("[HIP] hipStreamBeginCapture failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static ace_error_t hip_graph_end_capture(void* stream, void** graph) {
    if (!graph) return ACE_ERROR_INVALID;
    hipGraph_t g = NULL;
    hipError_t err = hipStreamEndCapture((hipStream_t)stream, &g);
    if (err != hipSuccess || !g) {
        printf("[HIP] hipStreamEndCapture failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    *graph = (void*)g;
    return ACE_OK;
}

static ace_error_t hip_graph_cancel_capture(void* stream) {
    hipStreamEndCapture((hipStream_t)stream, NULL);
    return ACE_OK;
}

static ace_error_t hip_graph_instantiate(void* graph, void** exec) {
    if (!graph || !exec) return ACE_ERROR_INVALID;
    hipGraphExec_t e = NULL;
    hipError_t err = hipGraphInstantiate(&e, (hipGraph_t)graph, NULL, NULL, 0);
    if (err != hipSuccess || !e) {
        printf("[HIP] hipGraphInstantiate failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    *exec = (void*)e;
    return ACE_OK;
}

static ace_error_t hip_graph_launch(void* stream, void* exec) {
    hipError_t err = hipGraphLaunch((hipGraphExec_t)exec, (hipStream_t)stream);
    if (err != hipSuccess) {
        printf("[HIP] hipGraphLaunch failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static void hip_graph_exec_destroy(void* exec) {
    if (exec) hipGraphExecDestroy((hipGraphExec_t)exec);
}

static void hip_graph_graph_destroy(void* graph) {
    if (graph) hipGraphDestroy((hipGraph_t)graph);
}

static ace_error_t hip_graph_upload(void* stream, void* exec) {
    hipError_t err = hipGraphUpload((hipGraphExec_t)exec, (hipStream_t)stream);
    if (err != hipSuccess) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

static const ace_graph_ops_t g_hip_graph_ops = {
    .begin_capture = hip_graph_begin_capture,
    .end_capture = hip_graph_end_capture,
    .cancel_capture = hip_graph_cancel_capture,
    .instantiate = hip_graph_instantiate,
    .launch = hip_graph_launch,
    .exec_destroy = hip_graph_exec_destroy,
    .graph_destroy = hip_graph_graph_destroy,
    .upload = hip_graph_upload,
};

/* ============================================================================
 * Async / cross-device memory
 * ============================================================================ */

static ace_error_t hip_write_async(void* dev, void* dst, const void* src,
                                   size_t size, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);

    /* Core passes the hip_buffer_t* object, same model as hip_mem_write. */
    hip_buffer_t* buf = (hip_buffer_t*)dst;
    hipError_t err = hipMemcpyAsync(buf->ptr, src, size, hipMemcpyHostToDevice,
                                    (hipStream_t)stream);
    if (err != hipSuccess) return ACE_ERROR_IO;
    return ACE_OK;
}

static ace_error_t hip_read_async(void* dev, void* dst, const void* src,
                                  size_t size, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);

    hip_buffer_t* buf = (hip_buffer_t*)src;
    hipError_t err = hipMemcpyAsync(dst, buf->ptr, size, hipMemcpyDeviceToHost,
                                    (hipStream_t)stream);
    if (err != hipSuccess) return ACE_ERROR_IO;
    return ACE_OK;
}

static ace_error_t hip_copy_async(void* dev, void* dst, const void* src,
                                  size_t dst_offset, size_t src_offset,
                                  size_t size, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);

    hip_buffer_t* db = (hip_buffer_t*)dst;
    hip_buffer_t* sb = (hip_buffer_t*)src;
    hipError_t err = hipMemcpyAsync((unsigned char*)db->ptr + dst_offset,
                                    (const unsigned char*)sb->ptr + src_offset,
                                    size, hipMemcpyDeviceToDevice, (hipStream_t)stream);
    if (err != hipSuccess) return ACE_ERROR_IO;
    return ACE_OK;
}

static ace_error_t hip_can_access_peer(void* dev, void* peer, int* supported) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_device_t* p = (hip_device_t*)peer;
    if (!d || !p || !supported) return ACE_ERROR_DEVICE;
    *supported = 0;

    int can = 0;
    hipDeviceCanAccessPeer(&can, d->device_id, p->device_id);
    *supported = can ? 1 : 0;
    return ACE_OK;
}

static ace_error_t hip_enable_peer(void* dev, void* peer) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_device_t* p = (hip_device_t*)peer;
    if (!d || !p) return ACE_ERROR_DEVICE;

    hipSetDevice(d->device_id);
    hipError_t err = hipDeviceEnablePeerAccess(p->device_id, 0);
    if (err == hipSuccess) return ACE_OK;
    if (err == hipErrorPeerAccessAlreadyEnabled) return ACE_OK;

    printf("[HIP] hipDeviceEnablePeerAccess failed: %s\n", hipGetErrorString(err));
    return ACE_ERROR_NO_PEER;
}

static ace_error_t hip_export_mem_handle(void* dev, void* buf_ptr, void** handle) {
    /* HIP IPC uses cuIpcGetMemHandle from the CUDA compat layer on AMD;
     * for now report unsupported. */
    (void)dev; (void)buf_ptr; (void)handle;
    return ACE_ERROR_NOT_SUPPORTED;
}

static ace_error_t hip_import_mem_handle(void* dev, const void* handle,
                                         void** ptr, size_t* size) {
    (void)dev; (void)handle; (void)ptr; (void)size;
    return ACE_ERROR_NOT_SUPPORTED;
}

static void hip_release_mapped_ptr(void* dev, void* ptr) {
    (void)dev; (void)ptr;
}

static ace_error_t hip_alloc_managed(void* dev, size_t size, void** ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);

    hip_buffer_t* buf = (hip_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;

    hipError_t err = hipMallocManaged(&buf->ptr, size, hipMemAttachGlobal);
    if (err != hipSuccess) {
        free(buf);
        return ACE_ERROR_MEM;
    }
    buf->size = size;
    buf->owned = 1;
    *ptr = buf;
    return ACE_OK;
}

static ace_error_t hip_wrap_native(void* dev, void* native_ptr, size_t size, void** buf_out) {
    (void)dev;
    if (!native_ptr || !buf_out) return ACE_ERROR_INVALID;
    hip_buffer_t* buf = (hip_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;
    buf->ptr = native_ptr;
    buf->size = size;
    buf->owned = 0;
    *buf_out = buf;
    return ACE_OK;
}

static ace_error_t hip_prefetch(void* dev, void* buf_ptr, void* target) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_device_t* t = (hip_device_t*)target;
    if (!d || !buf_ptr || !t) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);

    hip_buffer_t* buf = (hip_buffer_t*)buf_ptr;
    hipError_t err = hipMemPrefetchAsync(buf->ptr, buf->size, t->device_id, 0);
    if (err != hipSuccess) return ACE_ERROR_IO;
    return ACE_OK;
}

static ace_error_t hip_device_native_handle(void* dev, void** native) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !native) return ACE_ERROR_DEVICE;
    *native = (void*)(intptr_t)d->device_id;
    return ACE_OK;
}

static ace_error_t hip_buffer_native_ptr(void* buf_ptr, void** native) {
    hip_buffer_t* buf = (hip_buffer_t*)buf_ptr;
    if (!buf || !native) return ACE_ERROR_DEVICE;
    *native = buf->ptr;
    return ACE_OK;
}

static ace_error_t hip_alloc_async(void* dev, size_t size, void** ptr, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
#if defined(HIP_VERSION) && (HIP_VERSION >= 50200000)
    hip_buffer_t* buf = (hip_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;
    hipStream_t s = stream ? (hipStream_t)stream : (hipStream_t)0;
    hipError_t err = hipMallocAsync(&buf->ptr, size, s);
    if (err != hipSuccess) {
        free(buf);
        if (err == hipErrorNotSupported) return ACE_ERROR_NOT_SUPPORTED;
        printf("[HIP] hipMallocAsync(%zu) failed: %s\n", size, hipGetErrorString(err));
        return ACE_ERROR_MEM;
    }
    buf->size = size;
    buf->owned = 1;
    buf->async_alloc = 1;
    *ptr = buf;
    return ACE_OK;
#else
    (void)size; (void)ptr; (void)stream;
    return ACE_ERROR_NOT_SUPPORTED;
#endif
}

static void hip_free_async(void* dev, void* ptr, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* buf = (hip_buffer_t*)ptr;
    if (d) hipSetDevice(d->device_id);
    if (!buf) return;
    if (buf->ptr && buf->owned) {
        if (buf->async_alloc) {
#if defined(HIP_VERSION) && (HIP_VERSION >= 50200000)
            hipStream_t s = stream ? (hipStream_t)stream : (hipStream_t)0;
            hipFreeAsync(buf->ptr, s);
#endif
        } else {
            hipFree(buf->ptr);
        }
    }
    free(buf);
}

static ace_error_t hip_memset_async(void* dev, void* dst, size_t offset, int value,
                                    size_t size, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* buf = (hip_buffer_t*)dst;
    if (!d) return ACE_ERROR_DEVICE;
    if (!buf || !buf->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    hipError_t err = hipMemsetAsync((unsigned char*)buf->ptr + offset, value, size,
                                    (hipStream_t)stream);
    return (err == hipSuccess) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t hip_copy_2d_async(void* dev, void* dst, size_t dst_offset,
                                     size_t dst_pitch, const void* src, size_t src_offset,
                                     size_t src_pitch, size_t width, size_t height,
                                     void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* db = (hip_buffer_t*)dst;
    hip_buffer_t* sb = (hip_buffer_t*)src;
    if (!d) return ACE_ERROR_DEVICE;
    if (!db || !sb || !db->ptr || !sb->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    hipError_t err = hipMemcpy2DAsync((unsigned char*)db->ptr + dst_offset, dst_pitch,
                                      (const unsigned char*)sb->ptr + src_offset, src_pitch,
                                      width, height, hipMemcpyDeviceToDevice,
                                      (hipStream_t)stream);
    return (err == hipSuccess) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t hip_copy_peer_async(void* dst_dev, void* dst, size_t dst_offset,
                                       void* src_dev, const void* src, size_t src_offset,
                                       size_t size, void* stream) {
    hip_device_t* dd = (hip_device_t*)dst_dev;
    hip_device_t* sd = (hip_device_t*)src_dev;
    hip_buffer_t* db = (hip_buffer_t*)dst;
    hip_buffer_t* sb = (hip_buffer_t*)src;
    if (!dd || !sd) return ACE_ERROR_DEVICE;
    if (!db || !sb || !db->ptr || !sb->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(dd->device_id);
    hipError_t err = hipMemcpyPeerAsync((unsigned char*)db->ptr + dst_offset, dd->device_id,
                                        (const unsigned char*)sb->ptr + src_offset, sd->device_id,
                                        size, (hipStream_t)stream);
    return (err == hipSuccess) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t hip_host_alloc(void* dev, size_t size, unsigned int flags,
                                  void** host_ptr, void** dev_ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !host_ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    unsigned int hflags = 0;
    if (flags & ACE_HOST_ALLOC_PORTABLE) hflags |= hipHostMallocPortable;
    /* MAPPED host memory must be coherent: kernels spin on host-written words. */
    if (flags & ACE_HOST_ALLOC_MAPPED) hflags |= hipHostMallocMapped | hipHostMallocCoherent;
    void* p = NULL;
    hipError_t err = hipHostMalloc(&p, size ? size : 1, hflags);
    if (err != hipSuccess) {
        printf("[HIP] hipHostMalloc(%zu, flags=%u) failed: %s\n",
               size, hflags, hipGetErrorString(err));
        return ACE_ERROR_MEM;
    }
    if (dev_ptr && (flags & ACE_HOST_ALLOC_MAPPED)) {
        void* dp = NULL;
        if (hipHostGetDevicePointer(&dp, p, 0) != hipSuccess || !dp) {
            hipHostFree(p);
            return ACE_ERROR_MEM;
        }
        *dev_ptr = dp;
    }
    *host_ptr = p;
    return ACE_OK;
}

static void hip_host_free(void* dev, void* host_ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !host_ptr) return;
    hipSetDevice(d->device_id);
    hipHostFree(host_ptr);
}

static ace_error_t hip_host_register(void* dev, void* host_ptr, size_t size,
                                     unsigned int flags, void** dev_ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !host_ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    unsigned int hflags = hipHostRegisterDefault;
    if (flags & ACE_HOST_ALLOC_PORTABLE) hflags |= hipHostRegisterPortable;
    if (flags & ACE_HOST_ALLOC_MAPPED) hflags |= hipHostRegisterMapped;
    hipError_t err = hipHostRegister(host_ptr, size, hflags);
    if (err != hipSuccess) return ACE_ERROR_IO;
    if (dev_ptr && (flags & ACE_HOST_ALLOC_MAPPED)) {
        void* dp = NULL;
        if (hipHostGetDevicePointer(&dp, host_ptr, 0) != hipSuccess || !dp) {
            hipHostUnregister(host_ptr);
            return ACE_ERROR_IO;
        }
        *dev_ptr = dp;
    }
    return ACE_OK;
}

static ace_error_t hip_host_unregister(void* dev, void* host_ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !host_ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipHostUnregister(host_ptr) == hipSuccess) ? ACE_OK : ACE_ERROR_IO;
}

static const ace_mem_ext_ops_t g_hip_mem_ext_ops = {
    .write_async = hip_write_async,
    .read_async = hip_read_async,
    .copy_async = hip_copy_async,
    .can_access_peer = hip_can_access_peer,
    .enable_peer = hip_enable_peer,
    .export_mem_handle = hip_export_mem_handle,
    .import_mem_handle = hip_import_mem_handle,
    .release_mapped_ptr = hip_release_mapped_ptr,
    .alloc_managed = hip_alloc_managed,
    .prefetch = hip_prefetch,
    .device_native_handle = hip_device_native_handle,
    .buffer_native_ptr = hip_buffer_native_ptr,
    .wrap_native = hip_wrap_native,
    .host_alloc = hip_host_alloc,
    .host_free = hip_host_free,
    .alloc_async = hip_alloc_async,
    .free_async = hip_free_async,
    .memset_async = hip_memset_async,
    .copy_2d_async = hip_copy_2d_async,
    .copy_peer_async = hip_copy_peer_async,
    .host_register = hip_host_register,
    .host_unregister = hip_host_unregister,
};

/* ============================================================================
 * Native module pass-through (precompiled hsaco)
 * ============================================================================ */

static ace_error_t hip_module_load(void* dev, const void* image, size_t image_size,
                                   const char* fmt, void** module_out) {
    (void)fmt;
    (void)image_size;
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !image || !module_out) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);

    hipModule_t m = NULL;
    hipError_t err = hipModuleLoadData(&m, image);
    if (err != hipSuccess || !m) {
        printf("[HIP] hipModuleLoadData failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_COMPILE;
    }
    *module_out = (void*)m;
    return ACE_OK;
}

static ace_error_t hip_module_load_file(void* dev, const char* path, void** module_out) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !path || !module_out) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);

    /* HIP does not have a direct hipModuleLoad from file; read it and use
     * hipModuleLoadData. */
    FILE* f = fopen(path, "rb");
    if (!f) return ACE_ERROR_IO;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void* image = malloc((size_t)sz);
    if (!image) { fclose(f); return ACE_ERROR_MEM; }
    size_t nread = fread(image, 1, (size_t)sz, f);
    fclose(f);
    if (nread != (size_t)sz) { free(image); return ACE_ERROR_IO; }

    hipModule_t m = NULL;
    hipError_t err = hipModuleLoadData(&m, image);
    free(image);
    if (err != hipSuccess || !m) {
        printf("[HIP] hipModuleLoadData(%s) failed: %s\n", path, hipGetErrorString(err));
        return ACE_ERROR_COMPILE;
    }
    *module_out = (void*)m;
    return ACE_OK;
}

static void hip_module_destroy(void* module) {
    if (module) hipModuleUnload((hipModule_t)module);
}

static ace_error_t hip_native_get_kernel(void* module, const char* name, void** func_out) {
    if (!module || !name || !func_out) return ACE_ERROR_INVALID;
    hipFunction_t f = NULL;
    hipError_t err = hipModuleGetFunction(&f, (hipModule_t)module, name);
    if (err != hipSuccess || !f) {
        printf("[HIP] hipModuleGetFunction(%s) failed: %s\n", name, hipGetErrorString(err));
        return ACE_ERROR_NOT_FOUND;
    }
    *func_out = (void*)f;
    return ACE_OK;
}

static ace_error_t hip_native_launch(void* dev, void* func, ace_launch_config_t* cfg,
                                     void** args, size_t* sizes, int n, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d || !func || !cfg) return ACE_ERROR_DEVICE;
    if (n > 32) return ACE_ERROR_INVALID;
    hipSetDevice(d->device_id);

    void* kernel_args[32];
    void* ptr_values[32];

    for (int i = 0; i < n; i++) {
        if (sizes && sizes[i] <= 0) {
            /* Core layer already unwrapped ace_buffer_t to hip_buffer_t*. */
            hip_buffer_t* buf = (hip_buffer_t*)args[i];
            ptr_values[i] = buf ? buf->ptr : NULL;
            kernel_args[i] = &ptr_values[i];
        } else {
            kernel_args[i] = args[i];
        }
    }

    if (cfg->shared_mem > 48u * 1024u) {
        hipError_t ar = hipFuncSetAttribute((hipFunction_t)func,
            hipFuncAttributeMaxDynamicSharedMemorySize, (int)cfg->shared_mem);
        if (ar != hipSuccess) {
            printf("[HIP] hipFuncSetAttribute (native) failed: %s\n", hipGetErrorString(ar));
            return ACE_ERROR_LAUNCH;
        }
    }

    hipError_t err = hipModuleLaunchKernel(
        (hipFunction_t)func,
        (unsigned int)cfg->grid[0], (unsigned int)cfg->grid[1], (unsigned int)cfg->grid[2],
        (unsigned int)cfg->block[0], (unsigned int)cfg->block[1], (unsigned int)cfg->block[2],
        (unsigned int)cfg->shared_mem, (hipStream_t)stream,
        kernel_args, NULL
    );
    if (err != hipSuccess) {
        printf("[HIP] hipModuleLaunchKernel (native) failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static const ace_native_ops_t g_hip_native_ops = {
    .module_load = hip_module_load,
    .module_load_file = hip_module_load_file,
    .module_destroy = hip_module_destroy,
    .get_kernel = hip_native_get_kernel,
    .launch = hip_native_launch,
};

/* ============================================================================
 * Ops table exposure
 * ============================================================================ */

const ace_stream_ops_t* hip_get_stream_ops(void) { return &g_hip_stream_ops; }
const ace_event_ops_t* hip_get_event_ops(void) { return &g_hip_event_ops; }
const ace_graph_ops_t* hip_get_graph_ops(void) { return &g_hip_graph_ops; }
const ace_mem_ext_ops_t* hip_get_mem_ext_ops(void) { return &g_hip_mem_ext_ops; }
const ace_native_ops_t* hip_get_native_ops(void) { return &g_hip_native_ops; }

#endif /* HIP_AVAILABLE */