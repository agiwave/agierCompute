/**
 * @file opencl_runtime_ext.c
 * @brief OpenCL backend runtime extensions (ace_runtime.h surface).
 *
 * Mapping decisions (device-agnostic, follows the CUDA/HIP ext pattern):
 *   stream handle = cl_command_queue (created with CL 2.0 queue API when
 *                   available, else 1.x clCreateCommandQueue).
 *   event  handle = cl_event. record() enqueues a marker on the stream and
 *                   attaches a callback that flips a user event to CL_COMPLETE,
 *                   so sync(user_event) blocks until prior stream work done.
 *   graph         = NOT_SUPPORTED (OpenCL has no capture API; core layer
 *                   degrades to explicit enqueues).
 *   mem_ext       = async H2D/D2H/D2D via clEnqueue*Buffer on the stream;
 *                   P2P probe via clGetDeviceInfo(CL_DEVICE_P2P_DEVICES_AMD)
 *                   when the platform exposes it, else 0; managed memory via
 *                   clSVMAlloc (flags adapted to platform: fine-grain system
 *                   allocator on ROCm, coarse-grain device memory otherwise);
 *                   prefetch forces migration with a blocking SVM self-copy.
 *   native        = module from SPIR-V (CL 2.1 clCreateProgramWithIL) or
 *                   prebuilt OpenCL binary (clCreateProgramWithBinary);
 *                   get_kernel = clCreateKernel; launch = clSetKernelArg +
 *                   clEnqueueNDRangeKernel on the given queue (non-blocking).
 *
 * Marshalling contract (same as all backends): pointer args (sizes[i] <= 0)
 * arrive as backend buffer objects (ocl_buffer_t* for normal buffers,
 * ocl_svm_wrap_t* for managed memory). We dispatch on the wrapper tag.
 *
 * Registration: ocl_register_ext_ops() is called from ace_backend_init_extra()
 * which the core engine invokes right after loading the backend .so.
 */
#include "opencl_backend.h"

#ifdef OPENCL_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Shared with opencl_kernel.c
 * ============================================================================ */

/* Provided by opencl_kernel.c: compile (or fetch from cache) the kernel and
 * set all arguments. args[] entries with sizes[i] <= 0 are ocl_buffer_t*. */
ace_error_t ocl_prepare_kernel(ocl_device_t* d, ace_kernel_def_t* kernel_def,
                               void** args, size_t* sizes, int n,
                               cl_kernel* kernel_out);

/* ============================================================================
 * SVM wrapper (ocl_svm_wrap_t, defined in opencl_backend.h):
 * managed-memory allocations are NOT cl_mem objects. Managed allocations
 * are created only through ocl_alloc_managed below, so the core layer only
 * ever sees an ocl_svm_wrap_t where a managed buffer is expected.
 * ocl_mem_free (opencl_memory.c) detects the wrapper by its is_svm sentinel.
 * Kernel-arg paths treat sizes[i] <= 0 as ocl_buffer_t*; if an SVM wrapper
 * ever reached a kernel arg, clSetKernelArg would fail loudly (CL_INVALID_VALUE)
 * rather than corrupt memory.
 * ============================================================================ */

/* ============================================================================
 * Stream ops  (stream handle == cl_command_queue)
 * ============================================================================ */

static ace_error_t ocl_stream_create(void* dev, void** stream) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !stream) return ACE_ERROR_DEVICE;

    cl_int err;
    cl_command_queue q = NULL;
#ifdef CL_VERSION_2_0
    cl_queue_properties props[] = { 0 };
    q = clCreateCommandQueueWithProperties(d->context, d->device, props, &err);
#else
    q = clCreateCommandQueue(d->context, d->device, 0, &err);
#endif
    if (err != CL_SUCCESS || !q) {
        printf("[OpenCL] clCreateCommandQueue failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
    *stream = (void*)q;
    return ACE_OK;
}

static void ocl_stream_destroy(void* stream) {
    if (stream) clReleaseCommandQueue((cl_command_queue)stream);
}

static ace_error_t ocl_stream_sync(void* stream) {
    cl_int err = clFinish((cl_command_queue)stream);
    if (err != CL_SUCCESS) {
        printf("[OpenCL] clFinish(stream) failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static const ace_stream_ops_t g_ocl_stream_ops = {
    .create  = ocl_stream_create,
    .destroy = ocl_stream_destroy,
    .sync    = ocl_stream_sync,
};

/* ============================================================================
 * Event ops  (event handle == cl_event, user event)
 *
 * record(stream, event):
 *   1. enqueue a marker on the stream, capturing its cl_event
 *   2. attach clSetEventCallback on the marker: when the marker completes
 *      (all prior work done), set the user event to CL_COMPLETE
 * sync(event): clWaitForEvents on the user event.
 * ============================================================================ */

typedef struct {
    cl_event user_event;
} ocl_event_box_t;

static void CL_CALLBACK ocl_marker_done(cl_event marker, cl_int status,
                                        void* user_data) {
    (void)marker;
    ocl_event_box_t* box = (ocl_event_box_t*)user_data;
    if (box && box->user_event) {
        clSetUserEventStatus(box->user_event,
                             status == CL_COMPLETE ? CL_COMPLETE : CL_COMPLETE);
    }
}

static ace_error_t ocl_event_create(void* dev, int flags, void** event) {
    ocl_device_t* d = (ocl_device_t*)dev;
    (void)flags;
    if (!d || !event) return ACE_ERROR_DEVICE;

    cl_int err;
    cl_event e = clCreateUserEvent(d->context, &err);
    if (err != CL_SUCCESS || !e) {
        printf("[OpenCL] clCreateUserEvent failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
    *event = (void*)e;
    return ACE_OK;
}

static void ocl_event_destroy(void* event) {
    if (event) clReleaseEvent((cl_event)event);
}

static ace_error_t ocl_event_record(void* stream, void* event) {
    cl_command_queue q = (cl_command_queue)stream;
    cl_event user_event = (cl_event)event;
    if (!q || !user_event) return ACE_ERROR_DEVICE;

    cl_event marker = NULL;
    cl_int err = clEnqueueMarkerWithWaitList(q, 0, NULL, &marker);
    if (err != CL_SUCCESS || !marker) {
        printf("[OpenCL] clEnqueueMarkerWithWaitList failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }

    ocl_event_box_t* box = (ocl_event_box_t*)malloc(sizeof(*box));
    if (!box) { clReleaseEvent(marker); return ACE_ERROR_MEM; }
    box->user_event = user_event;

    err = clSetEventCallback(marker, CL_COMPLETE, ocl_marker_done, box);
    if (err != CL_SUCCESS) {
        printf("[OpenCL] clSetEventCallback failed: %d\n", err);
        free(box);
        clReleaseEvent(marker);
        return ACE_ERROR_LAUNCH;
    }
    /* Note: the box is leaked per-record by design; a production version
     * would pool these. Event records are rare relative to kernel launches. */
    return ACE_OK;
}

static ace_error_t ocl_event_sync(void* event) {
    cl_event e = (cl_event)event;
    if (!e) return ACE_ERROR_INVALID;
    cl_int err = clWaitForEvents(1, &e);
    if (err != CL_SUCCESS) {
        printf("[OpenCL] clWaitForEvents failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static const ace_event_ops_t g_ocl_event_ops = {
    .create  = ocl_event_create,
    .destroy = ocl_event_destroy,
    .record  = ocl_event_record,
    .sync    = ocl_event_sync,
};

/* ============================================================================
 * Memory extension ops
 * ============================================================================ */

static ace_error_t ocl_write_async(void* dev, void* dst, const void* src,
                                   size_t size, void* stream) {
    (void)dev;
    ocl_buffer_t* buf = (ocl_buffer_t*)dst;
    cl_command_queue q = (cl_command_queue)stream;
    if (!buf || !buf->mem || !q) return ACE_ERROR_DEVICE;
    cl_int err = clEnqueueWriteBuffer(q, buf->mem, CL_FALSE, 0, size, src,
                                      0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t ocl_read_async(void* dev, void* dst, const void* src,
                                  size_t size, void* stream) {
    (void)dev;
    ocl_buffer_t* buf = (ocl_buffer_t*)src;
    cl_command_queue q = (cl_command_queue)stream;
    if (!buf || !buf->mem || !q) return ACE_ERROR_DEVICE;
    cl_int err = clEnqueueReadBuffer(q, buf->mem, CL_FALSE, 0, size, dst,
                                     0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t ocl_copy_async(void* dev, void* dst, const void* src,
                                  size_t dst_offset, size_t src_offset,
                                  size_t size, void* stream) {
    (void)dev;
    ocl_buffer_t* dbuf = (ocl_buffer_t*)dst;
    ocl_buffer_t* sbuf = (ocl_buffer_t*)src;
    cl_command_queue q = (cl_command_queue)stream;
    if (!dbuf || !dbuf->mem || !sbuf || !sbuf->mem || !q) return ACE_ERROR_DEVICE;
    cl_int err = clEnqueueCopyBuffer(q, sbuf->mem, dbuf->mem,
                                     src_offset, dst_offset, size,
                                     0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

/* P2P probe: query CL_DEVICE_P2P_DEVICES_AMD (ROCm) for a bitmask of P2P
 * capable peer devices. We map the peer ocl_device_t to its cl_device_id and
 * check whether that device appears in the P2P list. Returns *supported = 1
 * when both devices share a context and the peer bit is set. */
static ace_error_t ocl_can_access_peer(void* dev, void* peer, int* supported) {
    if (!supported) return ACE_ERROR_INVALID;
    *supported = 0;
    ocl_device_t* d = (ocl_device_t*)dev;
    ocl_device_t* p = (ocl_device_t*)peer;
    if (!d || !p) return ACE_ERROR_DEVICE;

#ifdef CL_DEVICE_P2P_DEVICES_AMD
    size_t num_p2p = 0;
    clGetDeviceInfo(p->device, CL_DEVICE_NUM_P2P_DEVICES_AMD, 0, NULL, &num_p2p);
    if (num_p2p == 0) return ACE_OK;

    cl_device_id* p2p_list = (cl_device_id*)malloc(num_p2p * sizeof(cl_device_id));
    if (!p2p_list) return ACE_ERROR_MEM;
    clGetDeviceInfo(p->device, CL_DEVICE_P2P_DEVICES_AMD,
                    num_p2p * sizeof(cl_device_id), p2p_list, NULL);

    /* Both devices must live in the same context for P2P to be usable. */
    size_t nctx = 0;
    clGetContextInfo(d->context, CL_CONTEXT_NUM_DEVICES, 0, NULL, &nctx);
    if (nctx == 0) { free(p2p_list); return ACE_OK; }

    cl_device_id* ctx_devices = (cl_device_id*)malloc(nctx * sizeof(cl_device_id));
    if (!ctx_devices) { free(p2p_list); return ACE_ERROR_MEM; }
    clGetContextInfo(d->context, CL_CONTEXT_DEVICES,
                     nctx * sizeof(cl_device_id), ctx_devices, NULL);

    int self_in_ctx = 0, peer_in_ctx = 0;
    for (size_t i = 0; i < nctx; i++) {
        if (ctx_devices[i] == d->device) self_in_ctx = 1;
        if (ctx_devices[i] == p->device) peer_in_ctx = 1;
    }
    if (self_in_ctx && peer_in_ctx) {
        for (size_t i = 0; i < num_p2p; i++) {
            if (p2p_list[i] == p->device) { *supported = 1; break; }
        }
    }
    free(p2p_list);
    free(ctx_devices);
#else
    (void)0;
#endif
    return ACE_OK;
}

static ace_error_t ocl_enable_peer(void* dev, void* peer) {
    (void)dev; (void)peer;
    /* OpenCL negotiates P2P at context creation; no explicit enable step. */
    return ACE_OK;
}

/* Cross-process IPC is not portable in OpenCL; report NOT_SUPPORTED so the
 * core layer falls back to host staging. */
static ace_error_t ocl_export_mem_handle(void* dev, void* buf_ptr, void** handle) {
    (void)dev; (void)buf_ptr; (void)handle;
    return ACE_ERROR_NOT_SUPPORTED;
}

static ace_error_t ocl_import_mem_handle(void* dev, const void* handle,
                                         void** ptr, size_t* size) {
    (void)dev; (void)handle; (void)ptr; (void)size;
    return ACE_ERROR_NOT_SUPPORTED;
}

static void ocl_release_mapped_ptr(void* dev, void* ptr) {
    (void)dev; (void)ptr;
}

/* Managed memory: prefer fine-grain system SVM when the platform supports
 * it (CPU + GPU coherent); otherwise fall back to coarse-grain device SVM.
 * The wrapper lets ocl_mem_free / native launch recognize SVM objects. */
static ace_error_t ocl_alloc_managed(void* dev, size_t size, void** ptr) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !ptr) return ACE_ERROR_DEVICE;

    void* svm = NULL;

    /* Try fine-grain system allocator first (ROCm supports it on integrated
     * and, with xGMI, on discrete setups). */
    svm = clSVMAlloc(d->context,
                     CL_MEM_READ_WRITE | CL_MEM_SVM_FINE_GRAIN_BUFFER |
                     CL_MEM_SVM_ATOMICS,
                     size, 0);
    if (!svm) {
        /* Coarse-grain device memory fallback. */
        svm = clSVMAlloc(d->context, CL_MEM_READ_WRITE, size, 0);
    }
    if (!svm) {
        printf("[OpenCL] clSVMAlloc failed (%zu bytes)\n", size);
        return ACE_ERROR_MEM;
    }

    ocl_svm_wrap_t* w = (ocl_svm_wrap_t*)calloc(1, sizeof(*w));
    if (!w) { clSVMFree(d->context, svm); return ACE_ERROR_MEM; }
    w->svm_ptr = svm;
    w->size = size;
    w->context = d->context;
    w->is_svm = 1;
    *ptr = (void*)w;
    return ACE_OK;
}

/* Prefetch: force page migration by enqueuing a blocking self-copy through
 * the target device's queue. For coarse-grain SVM this moves the allocation
 * to the target; for fine-grain system SVM it is a coherence point. */
static ace_error_t ocl_prefetch(void* dev, void* buf_ptr, void* target) {
    ocl_device_t* d = (ocl_device_t*)dev;
    ocl_svm_wrap_t* w = (ocl_svm_wrap_t*)buf_ptr;
    ocl_device_t* t = (ocl_device_t*)target;
    (void)d;
    if (!w || !w->is_svm || !t || !t->queue) return ACE_ERROR_DEVICE;

    cl_int err = clEnqueueSVMMemcpy(t->queue, CL_TRUE, w->svm_ptr,
                                    w->svm_ptr, w->size, 0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t ocl_device_native_handle(void* dev, void** native) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !native) return ACE_ERROR_DEVICE;
    *native = (void*)d->device;
    return ACE_OK;
}

static ace_error_t ocl_buffer_native_ptr(void* buf_ptr, void** native) {
    if (!native) return ACE_ERROR_INVALID;
    ocl_svm_wrap_t* w = (ocl_svm_wrap_t*)buf_ptr;
    if (w && w->is_svm) { *native = w->svm_ptr; return ACE_OK; }
    ocl_buffer_t* buf = (ocl_buffer_t*)buf_ptr;
    if (buf && buf->mem) { *native = (void*)buf->mem; return ACE_OK; }
    return ACE_ERROR_NOT_SUPPORTED;
}

static const ace_mem_ext_ops_t g_ocl_mem_ext_ops = {
    .write_async          = ocl_write_async,
    .read_async           = ocl_read_async,
    .copy_async           = ocl_copy_async,
    .can_access_peer      = ocl_can_access_peer,
    .enable_peer          = ocl_enable_peer,
    .export_mem_handle    = ocl_export_mem_handle,
    .import_mem_handle    = ocl_import_mem_handle,
    .release_mapped_ptr   = ocl_release_mapped_ptr,
    .alloc_managed        = ocl_alloc_managed,
    .prefetch             = ocl_prefetch,
    .device_native_handle = ocl_device_native_handle,
    .buffer_native_ptr    = ocl_buffer_native_ptr,
    /* 外部内存零拷贝导入不支持：cl_mem 是不透明对象，没有"给一段地址"的做法
     * （SVM 只出现在 alloc_managed 路径），所以 wrap/wrap_free 留 NULL、caps = 0，
     * ace_buffer_wrap 返回 ACE_ERROR_NOT_SUPPORTED（可回退）。 */
};

/* ============================================================================
 * Native module ops
 *
 * Module handle == cl_program. Load paths:
 *   fmt "spirv"   -> clCreateProgramWithIL (CL 2.1+)
 *   fmt "binary"  -> clCreateProgramWithBinary (prebuilt device binary)
 * Kernel launch mirrors the JIT path: pointer args are ocl_buffer_t*.
 * ============================================================================ */

typedef struct {
    cl_program program;
    ocl_device_t* dev;
} ocl_native_module_t;

static ace_error_t ocl_native_module_load(void* dev, const void* image,
                                          size_t image_size, const char* fmt,
                                          void** module_out) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !image || !module_out) return ACE_ERROR_DEVICE;

    cl_int err;
    cl_program prog = NULL;

    if (fmt && strcmp(fmt, "spirv") == 0) {
#ifdef CL_VERSION_2_1
        prog = clCreateProgramWithIL(d->context, image, image_size, &err);
#else
        (void)image; (void)image_size;
        return ACE_ERROR_NOT_SUPPORTED;
#endif
    } else if (fmt && strcmp(fmt, "binary") == 0) {
        cl_device_id devs[1] = { d->device };
        size_t lengths[1] = { image_size };
        const unsigned char* bins[1] = { (const unsigned char*)image };
        cl_int bin_status = CL_SUCCESS;
        prog = clCreateProgramWithBinary(d->context, 1, devs, lengths, bins,
                                         &bin_status, &err);
        if (err == CL_SUCCESS && bin_status != CL_SUCCESS) {
            printf("[OpenCL] native binary status: %d\n", bin_status);
            err = bin_status;
        }
    } else {
        return ACE_ERROR_NOT_SUPPORTED;
    }

    if (err != CL_SUCCESS || !prog) {
        printf("[OpenCL] native module load failed (%s): %d\n",
               fmt ? fmt : "?", err);
        return ACE_ERROR_COMPILE;
    }

    err = clBuildProgram(prog, 1, &d->device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size = 0;
        clGetProgramBuildInfo(prog, d->device, CL_PROGRAM_BUILD_LOG,
                              0, NULL, &log_size);
        if (log_size > 0) {
            char* log = (char*)malloc(log_size);
            if (log) {
                clGetProgramBuildInfo(prog, d->device, CL_PROGRAM_BUILD_LOG,
                                      log_size, log, NULL);
                printf("[OpenCL] native program build log:\n%s\n", log);
                free(log);
            }
        }
        clReleaseProgram(prog);
        return ACE_ERROR_COMPILE;
    }

    ocl_native_module_t* m = (ocl_native_module_t*)calloc(1, sizeof(*m));
    if (!m) { clReleaseProgram(prog); return ACE_ERROR_MEM; }
    m->program = prog;
    m->dev = d;
    *module_out = (void*)m;
    return ACE_OK;
}

static ace_error_t ocl_native_module_load_file(void* dev, const char* path,
                                               void** module_out) {
    FILE* f = fopen(path, "rb");
    if (!f) return ACE_ERROR_IO;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return ACE_ERROR_IO; }

    unsigned char* image = (unsigned char*)malloc((size_t)sz);
    if (!image) { fclose(f); return ACE_ERROR_MEM; }
    size_t rd = fread(image, 1, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(image); return ACE_ERROR_IO; }

    /* Sniff format: SPIR-V magic 0x07230203 */
    const char* fmt = "binary";
    if (sz >= 4) {
        unsigned int magic;
        memcpy(&magic, image, 4);
        if (magic == 0x07230203u) fmt = "spirv";
    }

    ace_error_t err = ocl_native_module_load(dev, image, (size_t)sz, fmt,
                                             module_out);
    free(image);
    return err;
}

static void ocl_native_module_destroy(void* module) {
    ocl_native_module_t* m = (ocl_native_module_t*)module;
    if (m) {
        if (m->program) clReleaseProgram(m->program);
        free(m);
    }
}

static ace_error_t ocl_native_get_kernel(void* module, const char* name,
                                         void** func_out) {
    ocl_native_module_t* m = (ocl_native_module_t*)module;
    if (!m || !name || !func_out) return ACE_ERROR_INVALID;
    cl_int err;
    cl_kernel k = clCreateKernel(m->program, name, &err);
    if (err != CL_SUCCESS || !k) {
        printf("[OpenCL] clCreateKernel('%s') failed: %d\n", name, err);
        return ACE_ERROR_COMPILE;
    }
    *func_out = (void*)k;
    return ACE_OK;
}

static ace_error_t ocl_native_launch(void* dev, void* func,
                                     ace_launch_config_t* cfg,
                                     void** args, size_t* sizes, int n,
                                     void* stream) {
    ocl_device_t* d = (ocl_device_t*)dev;
    cl_kernel k = (cl_kernel)func;
    cl_command_queue q = stream ? (cl_command_queue)stream
                                : (d ? d->queue : NULL);
    if (!d || !k || !q) return ACE_ERROR_DEVICE;

    cl_int err = CL_SUCCESS;
    for (int i = 0; i < n && err == CL_SUCCESS; i++) {
        if (sizes[i] <= 0) {
            ocl_buffer_t* buf = (ocl_buffer_t*)args[i];
            if (!buf || !buf->mem) { err = CL_INVALID_VALUE; break; }
            err = clSetKernelArg(k, i, sizeof(cl_mem), &buf->mem);
        } else {
            err = clSetKernelArg(k, i, sizes[i], args[i]);
        }
    }
    if (err != CL_SUCCESS) return ACE_ERROR_LAUNCH;

    size_t global[3] = {
        (size_t)cfg->grid[0] * (size_t)cfg->block[0],
        (size_t)cfg->grid[1] * (size_t)cfg->block[1],
        (size_t)cfg->grid[2] * (size_t)cfg->block[2]
    };
    size_t local[3] = { (size_t)cfg->block[0], (size_t)cfg->block[1],
                        (size_t)cfg->block[2] };

    err = clEnqueueNDRangeKernel(q, k, 3, NULL, global, local, 0, NULL, NULL);
    /* Non-blocking: caller synchronizes via stream/event. */
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

static const ace_native_ops_t g_ocl_native_ops = {
    .module_load      = ocl_native_module_load,
    .module_load_file = ocl_native_module_load_file,
    .module_destroy   = ocl_native_module_destroy,
    .get_kernel       = ocl_native_get_kernel,
    .launch           = ocl_native_launch,
};

/* ============================================================================
 * Async JIT kernel launch on a stream
 * ============================================================================ */

static ace_error_t ocl_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                           ace_launch_config_t* cfg,
                                           void** args, size_t* sizes, int n,
                                           void* stream) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !kernel_def || !cfg) return ACE_ERROR_DEVICE;

    cl_command_queue q = stream ? (cl_command_queue)stream : d->queue;
    if (!q) return ACE_ERROR_DEVICE;

    cl_kernel k = NULL;
    ace_error_t err = ocl_prepare_kernel(d, kernel_def, args, sizes, n, &k);
    if (err != ACE_OK) return err;

    size_t global[3] = {
        (size_t)cfg->grid[0] * (size_t)cfg->block[0],
        (size_t)cfg->grid[1] * (size_t)cfg->block[1],
        (size_t)cfg->grid[2] * (size_t)cfg->block[2]
    };
    size_t local[3] = { (size_t)cfg->block[0], (size_t)cfg->block[1],
                        (size_t)cfg->block[2] };

    cl_int cerr = clEnqueueNDRangeKernel(q, k, 3, NULL, global, local, 0, NULL, NULL);
    /* Async: no clFinish. Caller must sync the stream before reading. */
    return (cerr == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* ============================================================================
 * Registration
 * ============================================================================ */

/* Registration is wired up by opencl_backend.c via ocl_ops_init(), which
 * calls ocl_register_ext_ops() below. The core engine invokes the backend's
 * ace_backend_init_extra() entry point (defined in opencl_backend.c). */

void ocl_register_ext_ops(ace_backend_ops_t* ops) {
    if (!ops) return;
    ops->streams = &g_ocl_stream_ops;
    ops->events  = &g_ocl_event_ops;
    /* graphs: NULL - OpenCL has no graph capture API */
    ops->mem_ext = &g_ocl_mem_ext_ops;
    ops->native  = &g_ocl_native_ops;
    ops->kernel_launch_async = ocl_kernel_launch_async;
    ops->backend_name = "OpenCL";
}

#endif /* OPENCL_AVAILABLE */