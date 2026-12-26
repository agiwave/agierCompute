/**
 * @file cuda_runtime_ext.c
 * @brief CUDA backend runtime extensions: stream/event/graph, async & P2P
 *        memory, and precompiled-module (fatbin) pass-through.
 *
 * All operations map directly onto the CUDA Driver API. The stream/event/
 * graph handles stored here ARE the native CUstream/CUevent/CUgraph handles,
 * so specialized code can still reach them via ace_device_native_handle.
 */
#include "cuda_backend.h"

#ifdef CUDA_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Stream (CUstream)
 * ============================================================================ */

static ace_error_t cuda_stream_create(void* dev, void** stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !stream) return ACE_ERROR_DEVICE;

    cuCtxSetCurrent(d->context);
    CUstream s = NULL;
    CUresult r = cuStreamCreate(&s, CU_STREAM_NON_BLOCKING);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuStreamCreate failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    *stream = (void*)s;
    return ACE_OK;
}

static ace_error_t cuda_stream_create_with_priority(void* dev, int priority, void** stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !stream) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    int least = 0, greatest = 0;
    if (cuCtxGetStreamPriorityRange(&least, &greatest) != CUDA_SUCCESS) {
        least = 0; greatest = 0;
    }
    if (priority < greatest) priority = greatest;
    if (priority > least) priority = least;
    CUstream s = NULL;
    CUresult r = cuStreamCreateWithPriority(&s, CU_STREAM_NON_BLOCKING, priority);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuStreamCreateWithPriority failed: %d\n", (int)r);
        return ACE_ERROR_LAUNCH;
    }
    *stream = (void*)s;
    return ACE_OK;
}

static ace_error_t cuda_stream_wait_value32(void* stream, const void* addr,
                                            uint32_t value, unsigned int flags) {
    if (!stream || !addr) return ACE_ERROR_INVALID;
    unsigned int cflags = 0;
    if (flags & ACE_STREAM_WAIT_VALUE_GEQ) cflags |= CU_STREAM_WAIT_VALUE_GEQ;
    else cflags |= CU_STREAM_WAIT_VALUE_EQ;
    CUresult r = cuStreamWaitValue32((CUstream)stream, (CUdeviceptr)addr, value, cflags);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuStreamWaitValue32 failed: %d\n", (int)r);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static void cuda_stream_destroy(void* stream) {
    if (stream) cuStreamDestroy((CUstream)stream);
}

static ace_error_t cuda_stream_sync(void* stream) {
    CUresult r = cuStreamSynchronize((CUstream)stream);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuStreamSynchronize failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static ace_error_t cuda_stream_wait_event(void* stream, void* event, unsigned int flags) {
    if (!stream || !event) return ACE_ERROR_INVALID;
    CUresult r = cuStreamWaitEvent((CUstream)stream, (CUevent)event, flags);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuStreamWaitEvent failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static ace_error_t cuda_stream_query(void* stream) {
    CUresult r = cuStreamQuery(stream ? (CUstream)stream : (CUstream)0);
    if (r == CUDA_SUCCESS) return ACE_OK;
    if (r == CUDA_ERROR_NOT_READY) return ACE_ERROR_NOT_READY;
    return ACE_ERROR_LAUNCH;
}

static ace_error_t cuda_stream_is_capturing(void* stream, int* capturing) {
    if (!capturing) return ACE_ERROR_INVALID;
    CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
    CUresult r = cuStreamIsCapturing(stream ? (CUstream)stream : (CUstream)0, &st);
    if (r != CUDA_SUCCESS) return ACE_ERROR_LAUNCH;
    *capturing = (st != CU_STREAM_CAPTURE_STATUS_NONE) ? 1 : 0;
    return ACE_OK;
}

static ace_error_t cuda_stream_launch_host_func(void* stream, void (*fn)(void*), void* user_data) {
    if (!fn) return ACE_ERROR_INVALID;
    CUresult r = cuLaunchHostFunc(stream ? (CUstream)stream : (CUstream)0, (CUhostFn)fn, user_data);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuLaunchHostFunc failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static const ace_stream_ops_t g_cuda_stream_ops = {
    .create = cuda_stream_create,
    .destroy = cuda_stream_destroy,
    .sync = cuda_stream_sync,
    .wait_event = cuda_stream_wait_event,
    .query = cuda_stream_query,
    .is_capturing = cuda_stream_is_capturing,
    .launch_host_func = cuda_stream_launch_host_func,
    .create_with_priority = cuda_stream_create_with_priority,
    .wait_value32 = cuda_stream_wait_value32,
};

/* ============================================================================
 * Event (CUevent)
 * ============================================================================ */

static ace_error_t cuda_event_create(void* dev, int flags, void** event) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !event) return ACE_ERROR_DEVICE;

    cuCtxSetCurrent(d->context);
    CUevent e = NULL;
    unsigned int f = (flags & 1) ? CU_EVENT_DISABLE_TIMING : 0;
    CUresult r = cuEventCreate(&e, f);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuEventCreate failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    *event = (void*)e;
    return ACE_OK;
}

static void cuda_event_destroy(void* event) {
    if (event) cuEventDestroy((CUevent)event);
}

static ace_error_t cuda_event_record(void* stream, void* event) {
    CUresult r = cuEventRecord((CUevent)event, (CUstream)stream);
    if (r != CUDA_SUCCESS) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

static ace_error_t cuda_event_sync(void* event) {
    CUresult r = cuEventSynchronize((CUevent)event);
    if (r != CUDA_SUCCESS) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

static ace_error_t cuda_event_query(void* event) {
    if (!event) return ACE_ERROR_INVALID;
    CUresult r = cuEventQuery((CUevent)event);
    if (r == CUDA_SUCCESS) return ACE_OK;
    if (r == CUDA_ERROR_NOT_READY) return ACE_ERROR_NOT_READY;
    return ACE_ERROR_LAUNCH;
}

static ace_error_t cuda_event_elapsed_time(void* start, void* end, float* ms) {
    if (!start || !end || !ms) return ACE_ERROR_INVALID;
    CUresult r = cuEventElapsedTime(ms, (CUevent)start, (CUevent)end);
    if (r != CUDA_SUCCESS) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

static const ace_event_ops_t g_cuda_event_ops = {
    .create = cuda_event_create,
    .destroy = cuda_event_destroy,
    .record = cuda_event_record,
    .sync = cuda_event_sync,
    .query = cuda_event_query,
    .elapsed_time = cuda_event_elapsed_time,
};

/* ============================================================================
 * Graph (stream capture -> instantiate -> launch)
 * ============================================================================ */

/* Captured graphs are owned by the core ace_graph_t wrapper; here we pass
 * the raw CUgraph through. Instantiate produces a CUgraphExec. */

static ace_error_t cuda_graph_begin_capture(void* stream) {
    CUresult r = cuStreamBeginCapture((CUstream)stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuStreamBeginCapture failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static ace_error_t cuda_graph_end_capture(void* stream, void** graph) {
    if (!graph) return ACE_ERROR_INVALID;
    CUgraph g = NULL;
    CUresult r = cuStreamEndCapture((CUstream)stream, &g);
    if (r != CUDA_SUCCESS || !g) {
        printf("[CUDA] cuStreamEndCapture failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    *graph = (void*)g;
    return ACE_OK;
}

static ace_error_t cuda_graph_cancel_capture(void* stream) {
    cuStreamEndCapture((CUstream)stream, NULL);
    return ACE_OK;
}

static ace_error_t cuda_graph_instantiate(void* graph, void** exec) {
    if (!graph || !exec) return ACE_ERROR_INVALID;
    CUgraphExec e = NULL;
    CUresult r = cuGraphInstantiate(&e, (CUgraph)graph, 0);
    if (r != CUDA_SUCCESS || !e) {
        printf("[CUDA] cuGraphInstantiate failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    *exec = (void*)e;
    return ACE_OK;
}

static ace_error_t cuda_graph_launch(void* stream, void* exec) {
    CUresult r = cuGraphLaunch((CUgraphExec)exec, (CUstream)stream);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuGraphLaunch failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static ace_error_t cuda_graph_upload(void* stream, void* exec) {
    CUresult r = cuGraphUpload((CUgraphExec)exec, (CUstream)stream);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuGraphUpload failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static void cuda_graph_exec_destroy(void* exec) {
    if (exec) cuGraphExecDestroy((CUgraphExec)exec);
}

static void cuda_graph_graph_destroy(void* graph) {
    if (graph) cuGraphDestroy((CUgraph)graph);
}

static const ace_graph_ops_t g_cuda_graph_ops = {
    .begin_capture = cuda_graph_begin_capture,
    .end_capture = cuda_graph_end_capture,
    .cancel_capture = cuda_graph_cancel_capture,
    .instantiate = cuda_graph_instantiate,
    .launch = cuda_graph_launch,
    .exec_destroy = cuda_graph_exec_destroy,
    .graph_destroy = cuda_graph_graph_destroy,
    .upload = cuda_graph_upload,
};

/* ============================================================================
 * Async / cross-device memory
 * ============================================================================ */

static ace_error_t cuda_write_async(void* dev, void* dst, const void* src,
                                    size_t size, void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    /* NOTE: the core passes the cuda_buffer_t* object (same model as
     * cuda_mem_write), not the raw CUdeviceptr. */
    cuda_buffer_t* buf = (cuda_buffer_t*)dst;
    CUresult r = cuMemcpyHtoDAsync(buf->ptr, src, size, (CUstream)stream);
    if (r != CUDA_SUCCESS) return ACE_ERROR_IO;
    return ACE_OK;
}

static ace_error_t cuda_read_async(void* dev, void* dst, const void* src,
                                   size_t size, void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    cuda_buffer_t* buf = (cuda_buffer_t*)src;
    CUresult r = cuMemcpyDtoHAsync(dst, buf->ptr, size, (CUstream)stream);
    if (r != CUDA_SUCCESS) return ACE_ERROR_IO;
    return ACE_OK;
}

static ace_error_t cuda_copy_async(void* dev, void* dst, const void* src,
                                   size_t dst_offset, size_t src_offset,
                                   size_t size, void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    cuda_buffer_t* db = (cuda_buffer_t*)dst;
    cuda_buffer_t* sb = (cuda_buffer_t*)src;
    CUresult r = cuMemcpyDtoDAsync((CUdeviceptr)(db->ptr + dst_offset),
                                   (CUdeviceptr)(sb->ptr + src_offset),
                                   size, (CUstream)stream);
    if (r != CUDA_SUCCESS) return ACE_ERROR_IO;
    return ACE_OK;
}

static ace_error_t cuda_memset_async(void* dev, void* dst, size_t offset, int value,
                                     size_t size, void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* buf = (cuda_buffer_t*)dst;
    if (!d || !buf || !buf->ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    CUresult r = cuMemsetD8Async((CUdeviceptr)(buf->ptr + offset), (unsigned char)value,
                                 size, (CUstream)stream);
    return (r == CUDA_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t cuda_copy_2d_async(void* dev, void* dst, size_t dst_offset,
                                      size_t dst_pitch, const void* src, size_t src_offset,
                                      size_t src_pitch, size_t width, size_t height,
                                      void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* db = (cuda_buffer_t*)dst;
    cuda_buffer_t* sb = (cuda_buffer_t*)src;
    if (!d || !db || !sb || !db->ptr || !sb->ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    CUDA_MEMCPY2D cpy;
    memset(&cpy, 0, sizeof(cpy));
    cpy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    cpy.srcDevice = (CUdeviceptr)(sb->ptr + src_offset);
    cpy.srcPitch = src_pitch;
    cpy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    cpy.dstDevice = (CUdeviceptr)(db->ptr + dst_offset);
    cpy.dstPitch = dst_pitch;
    cpy.WidthInBytes = width;
    cpy.Height = height;
    CUresult r = cuMemcpy2DAsync(&cpy, (CUstream)stream);
    return (r == CUDA_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t cuda_copy_peer_async(void* dst_dev, void* dst, size_t dst_offset,
                                        void* src_dev, const void* src, size_t src_offset,
                                        size_t size, void* stream) {
    cuda_device_t* dd = (cuda_device_t*)dst_dev;
    cuda_device_t* sd = (cuda_device_t*)src_dev;
    cuda_buffer_t* db = (cuda_buffer_t*)dst;
    cuda_buffer_t* sb = (cuda_buffer_t*)src;
    if (!dd || !sd || !db || !sb || !db->ptr || !sb->ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(dd->context);
    CUresult r = cuMemcpyPeerAsync((CUdeviceptr)(db->ptr + dst_offset), dd->context,
                                   (CUdeviceptr)(sb->ptr + src_offset), sd->context,
                                   size, (CUstream)stream);
    return (r == CUDA_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t cuda_can_access_peer(void* dev, void* peer, int* supported) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_device_t* p = (cuda_device_t*)peer;
    if (!d || !p || !supported) return ACE_ERROR_DEVICE;
    *supported = 0;

    int can = 0;
    cuDeviceCanAccessPeer(&can, d->device, p->device);
    if (can) {
        /* Also verify the contexts allow peer access */
        CUresult r = cuCtxEnablePeerAccess(p->context, 0);
        if (r == CUDA_SUCCESS) {
            *supported = 1;
        } else if (r == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
            *supported = 1;
        }
        /* Other errors: peer memory exists but not accessible this way */
    }
    return ACE_OK;
}

static ace_error_t cuda_enable_peer(void* dev, void* peer) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_device_t* p = (cuda_device_t*)peer;
    if (!d || !p) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    CUresult r = cuCtxEnablePeerAccess(p->context, 0);
    if (r == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) return ACE_OK;
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuCtxEnablePeerAccess failed: %d\n", r);
        return ACE_ERROR_NO_PEER;
    }
    return ACE_OK;
}

static ace_error_t cuda_export_mem_handle(void* dev, void* buf_ptr, void** handle) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !buf_ptr || !handle) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    cuda_buffer_t* buf = (cuda_buffer_t*)buf_ptr;
    CUipcMemHandle* h = (CUipcMemHandle*)malloc(sizeof(CUipcMemHandle));
    if (!h) return ACE_ERROR_MEM;

    CUresult r = cuIpcGetMemHandle(h, buf->ptr);
    if (r != CUDA_SUCCESS) {
        free(h);
        printf("[CUDA] cuIpcGetMemHandle failed: %d\n", r);
        return ACE_ERROR_MEM;
    }
    *handle = (void*)h;
    return ACE_OK;
}

static ace_error_t cuda_import_mem_handle(void* dev, const void* handle,
                                          void** ptr, size_t* size) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !handle || !ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    CUdeviceptr dptr = 0;
    CUresult r = cuIpcOpenMemHandle(&dptr, *(const CUipcMemHandle*)handle,
                                    CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuIpcOpenMemHandle failed: %d\n", r);
        return ACE_ERROR_MEM;
    }
    *ptr = (void*)dptr;
    if (size) *size = 0;  /* size not carried by IPC handle; caller tracks it */
    return ACE_OK;
}

static void cuda_release_mapped_ptr(void* dev, void* ptr) {
    /* Imported IPC pointers are released by the importing side tracking them;
     * no-op here, kept for ops-table symmetry. */
    (void)dev;
    (void)ptr;
}

static ace_error_t cuda_alloc_managed(void* dev, size_t size, void** ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    cuda_buffer_t* buf = (cuda_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;

    CUresult r = cuMemAllocManaged(&buf->ptr, size, CU_MEM_ATTACH_GLOBAL);
    if (r != CUDA_SUCCESS) {
        free(buf);
        return ACE_ERROR_MEM;
    }
    buf->size = size;
    buf->owned = 1;
    *ptr = buf;
    return ACE_OK;
}

static ace_error_t cuda_wrap_native(void* dev, void* native_ptr, size_t size, void** buf_out) {
    (void)dev;
    if (!native_ptr || !buf_out) return ACE_ERROR_INVALID;
    cuda_buffer_t* buf = (cuda_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;
    buf->ptr = (CUdeviceptr)(uintptr_t)native_ptr;
    buf->size = size;
    buf->owned = 0;
    *buf_out = buf;
    return ACE_OK;
}

static ace_error_t cuda_prefetch(void* dev, void* buf_ptr, void* target) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_device_t* t = (cuda_device_t*)target;
    if (!d || !buf_ptr || !t) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    cuda_buffer_t* buf = (cuda_buffer_t*)buf_ptr;
#if CUDA_VERSION >= 13000
    /* CUDA 13 remaps cuMemPrefetchAsync to the CUmemLocation-based v2 form. */
    CUmemLocation loc;
    loc.type = CU_MEM_LOCATION_TYPE_DEVICE;
    loc.id = (long long)t->device;
    CUresult r = cuMemPrefetchAsync(buf->ptr, buf->size, loc, 0, (CUstream)0);
#else
    CUresult r = cuMemPrefetchAsync(buf->ptr, buf->size, t->device, (CUstream)0);
#endif
    if (r != CUDA_SUCCESS) return ACE_ERROR_IO;
    return ACE_OK;
}

static ace_error_t cuda_device_native_handle(void* dev, void** native) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !native) return ACE_ERROR_DEVICE;
    *native = (void*)(intptr_t)d->device;
    return ACE_OK;
}

static ace_error_t cuda_buffer_native_ptr(void* buf_ptr, void** native) {
    cuda_buffer_t* buf = (cuda_buffer_t*)buf_ptr;
    if (!buf || !native) return ACE_ERROR_DEVICE;
    *native = (void*)(intptr_t)buf->ptr;
    return ACE_OK;
}

static ace_error_t cuda_host_alloc(void* dev, size_t size, unsigned int flags, void** host_ptr, void** dev_ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !host_ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    unsigned int cflags = 0;
    if (flags & ACE_HOST_ALLOC_PORTABLE) cflags |= CU_MEMHOSTALLOC_PORTABLE;
    if (flags & ACE_HOST_ALLOC_MAPPED) cflags |= CU_MEMHOSTALLOC_DEVICEMAP;
    void* p = NULL;
    CUresult r = cuMemHostAlloc(&p, size ? size : 1, cflags);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuMemHostAlloc(%zu, flags=%u) failed: %d\n", size, cflags, (int)r);
        return ACE_ERROR_MEM;
    }
    if (dev_ptr && (flags & ACE_HOST_ALLOC_MAPPED)) {
        CUdeviceptr dp = 0;
        if (cuMemHostGetDevicePointer(&dp, p, 0) != CUDA_SUCCESS) {
            cuMemFreeHost(p);
            return ACE_ERROR_MEM;
        }
        *dev_ptr = (void*)(uintptr_t)dp;
    }
    *host_ptr = p;
    return ACE_OK;
}

static void cuda_host_free(void* dev, void* host_ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !host_ptr) return;
    cuCtxSetCurrent(d->context);
    cuMemFreeHost(host_ptr);
}

static ace_error_t cuda_host_register(void* dev, void* host_ptr, size_t size,
                                      unsigned int flags, void** dev_ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !host_ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    unsigned int cflags = 0;
    if (flags & ACE_HOST_ALLOC_PORTABLE) cflags |= CU_MEMHOSTREGISTER_PORTABLE;
    if (flags & ACE_HOST_ALLOC_MAPPED) cflags |= CU_MEMHOSTREGISTER_DEVICEMAP;
    CUresult r = cuMemHostRegister(host_ptr, size, cflags);
    if (r != CUDA_SUCCESS) return ACE_ERROR_IO;
    if (dev_ptr && (flags & ACE_HOST_ALLOC_MAPPED)) {
        CUdeviceptr dp = 0;
        if (cuMemHostGetDevicePointer(&dp, host_ptr, 0) != CUDA_SUCCESS) {
            cuMemHostUnregister(host_ptr);
            return ACE_ERROR_IO;
        }
        *dev_ptr = (void*)(uintptr_t)dp;
    }
    return ACE_OK;
}

static ace_error_t cuda_host_unregister(void* dev, void* host_ptr) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !host_ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    return (cuMemHostUnregister(host_ptr) == CUDA_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t cuda_alloc_async(void* dev, size_t size, void** ptr, void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !ptr) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    cuda_buffer_t* buf = (cuda_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;

    CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
    CUresult r = cuMemAllocAsync(&buf->ptr, size, s);
    if (r != CUDA_SUCCESS) {
        free(buf);
        if (r == CUDA_ERROR_NOT_SUPPORTED) return ACE_ERROR_NOT_SUPPORTED;
        printf("[CUDA] cuMemAllocAsync(%zu) failed: %d\n", size, (int)r);
        return ACE_ERROR_MEM;
    }
    buf->size = size;
    buf->owned = 1;
    buf->async_alloc = 1;
    *ptr = buf;
    return ACE_OK;
}

static void cuda_free_async(void* dev, void* ptr, void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    cuda_buffer_t* buf = (cuda_buffer_t*)ptr;
    if (d) cuCtxSetCurrent(d->context);
    if (!buf) return;
    if (buf->ptr && buf->owned) {
        if (buf->async_alloc) {
            CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
            CUresult r = cuMemFreeAsync(buf->ptr, s);
            if (r != CUDA_SUCCESS)
                printf("[CUDA] cuMemFreeAsync failed: %d\n", (int)r);
        } else {
            cuMemFree(buf->ptr);
        }
    }
    free(buf);
}

static const ace_mem_ext_ops_t g_cuda_mem_ext_ops = {
    .write_async = cuda_write_async,
    .read_async = cuda_read_async,
    .copy_async = cuda_copy_async,
    .can_access_peer = cuda_can_access_peer,
    .enable_peer = cuda_enable_peer,
    .export_mem_handle = cuda_export_mem_handle,
    .import_mem_handle = cuda_import_mem_handle,
    .release_mapped_ptr = cuda_release_mapped_ptr,
    .alloc_managed = cuda_alloc_managed,
    .prefetch = cuda_prefetch,
    .device_native_handle = cuda_device_native_handle,
    .buffer_native_ptr = cuda_buffer_native_ptr,
    .wrap_native = cuda_wrap_native,
    .host_alloc = cuda_host_alloc,
    .host_free = cuda_host_free,
    .alloc_async = cuda_alloc_async,
    .free_async = cuda_free_async,
    .memset_async = cuda_memset_async,
    .copy_2d_async = cuda_copy_2d_async,
    .copy_peer_async = cuda_copy_peer_async,
    .host_register = cuda_host_register,
    .host_unregister = cuda_host_unregister,
};

/* ============================================================================
 * Native module pass-through (precompiled fatbin)
 * ============================================================================ */

static ace_error_t cuda_module_load(void* dev, const void* image, size_t image_size,
                                    const char* fmt, void** module_out) {
    (void)fmt;  /* driver auto-detects fatbin content */
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !image || !module_out) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    CUmodule m = NULL;
    CUresult r = cuModuleLoadDataEx(&m, image, 0, NULL, NULL);
    if (r != CUDA_SUCCESS || !m) {
        printf("[CUDA] cuModuleLoadDataEx failed: %d (image %zu bytes)\n", r, image_size);
        return ACE_ERROR_COMPILE;
    }
    *module_out = (void*)m;
    return ACE_OK;
}

static ace_error_t cuda_module_load_file(void* dev, const char* path, void** module_out) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !path || !module_out) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);

    CUmodule m = NULL;
    CUresult r = cuModuleLoad(&m, path);
    if (r != CUDA_SUCCESS || !m) {
        printf("[CUDA] cuModuleLoad(%s) failed: %d\n", path, r);
        return ACE_ERROR_COMPILE;
    }
    *module_out = (void*)m;
    return ACE_OK;
}

static void cuda_module_destroy(void* module) {
    if (module) cuModuleUnload((CUmodule)module);
}

static ace_error_t cuda_native_get_kernel(void* module, const char* name, void** func_out) {
    if (!module || !name || !func_out) return ACE_ERROR_INVALID;
    CUfunction f = NULL;
    CUresult r = cuModuleGetFunction(&f, (CUmodule)module, name);
    if (r != CUDA_SUCCESS || !f) {
        printf("[CUDA] cuModuleGetFunction(%s) failed: %d\n", name, r);
        return ACE_ERROR_NOT_FOUND;
    }
    *func_out = (void*)f;
    return ACE_OK;
}

static ace_error_t cuda_native_launch(void* dev, void* func, ace_launch_config_t* cfg,
                                      void** args, size_t* sizes, int n, void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d || !func || !cfg) return ACE_ERROR_DEVICE;
    if (n > 32) return ACE_ERROR_INVALID;
    cuCtxSetCurrent(d->context);

    void* kernel_args[32];
    CUdeviceptr ptr_values[32];

    for (int i = 0; i < n; i++) {
        if (sizes && sizes[i] <= 0) {
            /* Core layer (ace_native_kernel_launch) already unwrapped
             * ace_buffer_t to the backend buffer object (cuda_buffer_t*).
             * Same contract as cuda_kernel_launch_async. */
            cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
            ptr_values[i] = buf ? buf->ptr : 0;
            kernel_args[i] = &ptr_values[i];
        } else {
            kernel_args[i] = args[i];
        }
    }

    CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
    CUresult r = cuLaunchKernel(
        (CUfunction)func,
        (unsigned int)cfg->grid[0], (unsigned int)cfg->grid[1], (unsigned int)cfg->grid[2],
        (unsigned int)cfg->block[0], (unsigned int)cfg->block[1], (unsigned int)cfg->block[2],
        (unsigned int)cfg->shared_mem, s,
        kernel_args, NULL
    );
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] cuLaunchKernel (native) failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static const ace_native_ops_t g_cuda_native_ops = {
    .module_load = cuda_module_load,
    .module_load_file = cuda_module_load_file,
    .module_destroy = cuda_module_destroy,
    .get_kernel = cuda_native_get_kernel,
    .launch = cuda_native_launch,
};

/* ============================================================================
 * Ops table exposure
 * ============================================================================ */

const ace_stream_ops_t* cuda_get_stream_ops(void) { return &g_cuda_stream_ops; }
const ace_event_ops_t* cuda_get_event_ops(void) { return &g_cuda_event_ops; }
const ace_graph_ops_t* cuda_get_graph_ops(void) { return &g_cuda_graph_ops; }
const ace_mem_ext_ops_t* cuda_get_mem_ext_ops(void) { return &g_cuda_mem_ext_ops; }
const ace_native_ops_t* cuda_get_native_ops(void) { return &g_cuda_native_ops; }

#endif /* CUDA_AVAILABLE */