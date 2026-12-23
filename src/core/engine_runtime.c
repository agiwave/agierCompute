/**
 * @file engine_runtime.c
 * @brief Runtime extension API (ace_runtime.h) - stream/event/graph/
 *        async memory/P2P/native kernel pass-through dispatch.
 *
 * All extension ops are optional per backend; missing ops return
 * ACE_ERROR_NOT_SUPPORTED so callers can fall back to the base API.
 */
#include "engine_internal.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ============================================================================
 * Opaque core wrappers
 * ============================================================================ */

/* struct ace_stream_ 定义在 engine_internal.h（活动流需要跨编译单元访问 handle） */

struct ace_event_ {
    ace_device_t dev;
    void* handle;
};

struct ace_graph_ {
    ace_device_t dev;
    void* handle;
};

struct ace_module_ {
    ace_device_t dev;
    void* handle;   /* backend-native module */
};

/* Native kernel registry (defined here, declared in engine_internal.h) */
native_kernel_t g_native_kernels[MAX_NATIVE_KERNELS];
int g_native_kernel_count = 0;

/* ============================================================================
 * Stream
 * ============================================================================ */

ace_error_t ace_stream_create(ace_device_t dev, ace_stream_t* stream) {
    if (!dev || !stream) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.streams || !dev->backend->ops.streams->create)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_stream_t s = (ace_stream_t)calloc(1, sizeof(*s));
    if (!s) return ACE_ERROR_MEM;

    ace_error_t err = dev->backend->ops.streams->create(dev->handle, &s->handle);
    if (err != ACE_OK) {
        free(s);
        return err;
    }
    s->dev = dev;
    *stream = s;
    return ACE_OK;
}

void ace_stream_destroy(ace_stream_t stream) {
    if (!stream) return;
    if (stream->dev && stream->dev->active_stream == stream) {
        stream->dev->active_stream = NULL;   /* 销毁活动流自动恢复逐次同步 */
    }
    if (stream->dev && stream->dev->backend && stream->dev->backend->ops.streams &&
        stream->dev->backend->ops.streams->destroy) {
        stream->dev->backend->ops.streams->destroy(stream->handle);
    }
    free(stream);
}

/* 设备级活动流：设置后 ace_kernel_invoke / ace_kernel_launch 都把内核异步
 * 入队到该流，不再逐次同步。逐次同步在 MI50 上约 10 us/次（与内核大小无关），
 * decode 一个 token 有七百多次内核调用，固定开销因此占到数毫秒。
 * 语义：设置期间调用返回时结果不保证可见，调用方在读取结果前必须
 * ace_finish(dev) 或 ace_stream_sync(stream)；传 NULL 恢复默认（逐次同步）。
 * 只有后端提供 kernel_launch_async 时才接受设置，其余返回 NOT_SUPPORTED。 */
ace_error_t ace_set_active_stream(ace_device_t dev, ace_stream_t stream) {
    if (!dev) return ACE_ERROR_INVALID;
    if (!stream) {
        dev->active_stream = NULL;
        return ACE_OK;
    }
    if (stream->dev != dev) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.kernel_launch_async)
        return ACE_ERROR_NOT_SUPPORTED;
    dev->active_stream = stream;
    return ACE_OK;
}

ace_error_t ace_stream_sync(ace_stream_t stream) {
    if (!stream) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.streams ||
        !stream->dev->backend->ops.streams->sync)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.streams->sync(stream->handle);
}

/* ============================================================================
 * Async kernel invoke (JIT path on a stream)
 * ============================================================================ */

ace_error_t ace_kernel_invoke_async(ace_device_t dev, ace_kernel_t kernel,
                                    ace_dtype_t dtype, size_t n,
                                    void** args, size_t* sizes, int nargs,
                                    ace_stream_t stream) {
    if (!dev || !kernel || !stream) return ACE_ERROR_INVALID;
    if (stream->dev != dev) return ACE_ERROR_INVALID;
    if (!dev->backend) return ACE_ERROR_BACKEND;

    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_COMPILE;
    if (nargs < 0 || nargs > 32) return ACE_ERROR_INVALID;
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    /* 参数编组与 ace_kernel_invoke 相同：sizes[i] <= 0 表示 buffer，解包为后端
     * buffer 对象；标量参数保持指针。 */
    void* processed_args[32];
    size_t arg_sizes[32];
    ace_device_t actual_dev = dev;

    for (int i = 0; i < nargs; i++) {
        if (sizes[i] <= 0) {
            struct ace_buffer_* buf = (struct ace_buffer_*)args[i];
            processed_args[i] = buf ? buf->ptr : NULL;
            arg_sizes[i] = 0;
            if (buf && buf->dev && actual_dev == dev) {
                actual_dev = buf->dev;
            }
        } else {
            processed_args[i] = args[i];
            arg_sizes[i] = (size_t)sizes[i];
        }
    }

    ace_kernel_def_t kernel_def;
    kernel_def.id = (int)(intptr_t)kernel;
    kernel_def.name = tmpl->name;
    kernel_def.src = tmpl->src;
    kernel_def.dtype = (int)dtype;
    kernel_def.cpu_launch = tmpl->cpu_launch;
    /* 与同步 ace_kernel_invoke 保持一致：传递编译配置。
     * 缺少此初始化会让后端读到栈上野指针 config，在 NVRTC 编译时崩溃。 */
    kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

    ace_launch_config_t cfg = ace_launch_1d(n, 256);

    /* 内置内核优先：所有后端都实现内置内核，stream 透传给后端启动函数
     * （CUDA/HIP 真正异步入队，OpenCL 入队到流队列，其余后端同步/降级）。 */
    int handled = 0;
    ace_error_t builtin_err = ace_engine_try_builtin(actual_dev, tmpl->name, tmpl->is_builtin,
                                                     dtype, &cfg,
                                                     processed_args, arg_sizes, nargs,
                                                     stream->handle, &handled);
    if (handled) {
        if (builtin_err != ACE_OK) {
            printf("[ACE] async builtin kernel failed: err=%d dtype=%d name=%s\n",
                   builtin_err, dtype, tmpl->name);
        }
        return builtin_err;
    }
    if (tmpl->is_builtin || !tmpl->src) {
        fprintf(stderr, "[ACE] builtin kernel '%s' has no backend implementation\n",
                tmpl->name);
        return ACE_ERROR_BACKEND;
    }

    /* Prefer the backend's native async launch when available. */
    if (actual_dev->backend->ops.kernel_launch_async) {
        return actual_dev->backend->ops.kernel_launch_async(actual_dev->handle, &kernel_def, &cfg,
                                                            processed_args, arg_sizes, nargs,
                                                            stream->handle);
    }

    /* Fallback: synchronous launch (semantic degradation, not an error). */
    return ACE_ERROR_NOT_SUPPORTED;
}

/* ============================================================================
 * Event
 * ============================================================================ */

ace_error_t ace_event_create(ace_device_t dev, int flags, ace_event_t* event) {
    if (!dev || !event) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.events || !dev->backend->ops.events->create)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_event_t e = (ace_event_t)calloc(1, sizeof(*e));
    if (!e) return ACE_ERROR_MEM;

    ace_error_t err = dev->backend->ops.events->create(dev->handle, flags, &e->handle);
    if (err != ACE_OK) {
        free(e);
        return err;
    }
    e->dev = dev;
    *event = e;
    return ACE_OK;
}

void ace_event_destroy(ace_event_t event) {
    if (!event) return;
    if (event->dev && event->dev->backend && event->dev->backend->ops.events &&
        event->dev->backend->ops.events->destroy) {
        event->dev->backend->ops.events->destroy(event->handle);
    }
    free(event);
}

ace_error_t ace_event_record(ace_stream_t stream, ace_event_t event) {
    if (!stream || !event) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.events ||
        !stream->dev->backend->ops.events->record)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.events->record(stream->handle, event->handle);
}

ace_error_t ace_event_sync(ace_event_t event) {
    if (!event) return ACE_ERROR_INVALID;
    if (!event->dev || !event->dev->backend || !event->dev->backend->ops.events ||
        !event->dev->backend->ops.events->sync)
        return ACE_ERROR_NOT_SUPPORTED;
    return event->dev->backend->ops.events->sync(event->handle);
}

/* ============================================================================
 * Graph
 * ============================================================================ */

ace_error_t ace_graph_begin_capture(ace_stream_t stream) {
    if (!stream) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->begin_capture)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.graphs->begin_capture(stream->handle);
}

ace_error_t ace_graph_end_capture(ace_stream_t stream, ace_graph_t* graph) {
    if (!stream || !graph) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->end_capture)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_graph_t g = (ace_graph_t)calloc(1, sizeof(*g));
    if (!g) return ACE_ERROR_MEM;

    ace_error_t err = stream->dev->backend->ops.graphs->end_capture(stream->handle, &g->handle);
    if (err != ACE_OK) {
        free(g);
        return err;
    }
    g->dev = stream->dev;
    *graph = g;
    return ACE_OK;
}

ace_error_t ace_graph_cancel_capture(ace_stream_t stream) {
    if (!stream) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->cancel_capture)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.graphs->cancel_capture(stream->handle);
}

ace_error_t ace_graph_instantiate(ace_graph_t graph, void** exec) {
    if (!graph || !exec) return ACE_ERROR_INVALID;
    if (!graph->dev || !graph->dev->backend || !graph->dev->backend->ops.graphs ||
        !graph->dev->backend->ops.graphs->instantiate)
        return ACE_ERROR_NOT_SUPPORTED;
    return graph->dev->backend->ops.graphs->instantiate(graph->handle, exec);
}

ace_error_t ace_graph_launch(ace_stream_t stream, void* exec) {
    if (!stream || !exec) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->launch)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.graphs->launch(stream->handle, exec);
}

void ace_graph_exec_destroy(void* exec) {
    /* Exec objects carry no backend pointer here; the caller that created
     * the exec via ace_graph_instantiate should keep the graph alive and
     * destroy via ace_graph_destroy. Provided for API symmetry. */
    (void)exec;
}

void ace_graph_destroy(ace_graph_t graph) {
    if (!graph) return;
    if (graph->dev && graph->dev->backend && graph->dev->backend->ops.graphs &&
        graph->dev->backend->ops.graphs->graph_destroy) {
        graph->dev->backend->ops.graphs->graph_destroy(graph->handle);
    }
    free(graph);
}

/* ============================================================================
 * Async / cross-device memory
 * ============================================================================ */

ace_error_t ace_buffer_write_async(ace_buffer_t buf, const void* data,
                                   size_t size, ace_stream_t stream) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (buf->flags & ACE_BUF_F_READONLY) return ACE_ERROR_INVALID;
    if (!data && size > 0) return ACE_ERROR_INVALID;
    if (size > buf->size) return ACE_ERROR_INVALID;
    if (!stream || stream->dev != buf->dev) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_ext ||
        !buf->dev->backend->ops.mem_ext->write_async)
        return ACE_ERROR_NOT_SUPPORTED;
    return buf->dev->backend->ops.mem_ext->write_async(buf->dev->handle, buf->ptr,
                                                   data, size, stream->handle);
}

ace_error_t ace_buffer_read_async(ace_buffer_t buf, void* data,
                                  size_t size, ace_stream_t stream) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (!data && size > 0) return ACE_ERROR_INVALID;
    if (size > buf->size) return ACE_ERROR_INVALID;
    if (!stream || stream->dev != buf->dev) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_ext ||
        !buf->dev->backend->ops.mem_ext->read_async)
        return ACE_ERROR_NOT_SUPPORTED;
    return buf->dev->backend->ops.mem_ext->read_async(buf->dev->handle, data,
                                                  buf->ptr, size, stream->handle);
}

ace_error_t ace_buffer_copy_async(ace_buffer_t dst, size_t dst_offset,
                                  ace_buffer_t src, size_t src_offset,
                                  size_t size, ace_stream_t stream) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (dst->flags & ACE_BUF_F_READONLY) return ACE_ERROR_INVALID;
    if (size > dst->size || size > src->size) return ACE_ERROR_INVALID;
    if (size == 0) return ACE_OK;
    if (!stream || stream->dev != dst->dev) return ACE_ERROR_INVALID;

    /* Fast path: same device and backend supports async device-to-device copy. */
    if (dst->dev == src->dev && dst->dev->backend &&
        dst->dev->backend->ops.mem_ext && dst->dev->backend->ops.mem_ext->copy_async) {
        return dst->dev->backend->ops.mem_ext->copy_async(dst->dev->handle, dst->ptr,
                                                      src->ptr, dst_offset, src_offset,
                                                      size, stream->handle);
    }

    /* Cross-device (or backend without copy_async): stage through host memory.
     * This preserves correctness; a future optimization can use P2P/IPC here. */
    if (!src->dev->backend || !src->dev->backend->ops.mem_read ||
        !dst->dev->backend || !dst->dev->backend->ops.mem_write)
        return ACE_ERROR_BACKEND;

    unsigned char* tmp = (unsigned char*)malloc(size);
    if (!tmp) return ACE_ERROR_MEM;

    ace_error_t err = src->dev->backend->ops.mem_read(src->dev->handle, tmp, src->ptr, size);
    if (err == ACE_OK) {
        err = dst->dev->backend->ops.mem_write(dst->dev->handle, dst->ptr, tmp, size);
    }
    free(tmp);
    return err;
}

ace_error_t ace_device_can_access_peer(ace_device_t dev, ace_device_t peer,
                                       int* supported) {
    if (!dev || !peer || !supported) return ACE_ERROR_INVALID;
    *supported = 0;
    if (!dev->backend || dev->backend != peer->backend) return ACE_ERROR_NOT_SUPPORTED;
    if (!dev->backend->ops.mem_ext || !dev->backend->ops.mem_ext->can_access_peer)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->can_access_peer(dev->handle, peer->handle, supported);
}

ace_error_t ace_device_enable_peer(ace_device_t dev, ace_device_t peer) {
    if (!dev || !peer) return ACE_ERROR_INVALID;
    if (!dev->backend || dev->backend != peer->backend) return ACE_ERROR_NOT_SUPPORTED;
    if (!dev->backend->ops.mem_ext || !dev->backend->ops.mem_ext->enable_peer)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->enable_peer(dev->handle, peer->handle);
}

ace_error_t ace_buffer_export_mem_handle(ace_buffer_t buf, void** handle_out) {
    if (!buf || !buf->dev || !handle_out) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_ext ||
        !buf->dev->backend->ops.mem_ext->export_mem_handle)
        return ACE_ERROR_NOT_SUPPORTED;
    return buf->dev->backend->ops.mem_ext->export_mem_handle(buf->dev->handle,
                                                         buf->ptr, handle_out);
}

ace_error_t ace_buffer_import_mem_handle(ace_device_t dev, const void* handle,
                                         void** ptr_out, size_t* size_out) {
    if (!dev || !handle || !ptr_out) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->import_mem_handle)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->import_mem_handle(dev->handle, handle,
                                                    ptr_out, size_out);
}

ace_error_t ace_buffer_alloc_managed(ace_device_t dev, size_t size, ace_buffer_t* buf) {
    if (!dev || !buf) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->alloc_managed)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_buffer_t b = (ace_buffer_t)calloc(1, sizeof(*b));
    if (!b) return ACE_ERROR_MEM;

    ace_error_t err = dev->backend->ops.mem_ext->alloc_managed(dev->handle, size, &b->ptr);
    if (err != ACE_OK) {
        free(b);
        return err;
    }
    b->dev = dev;
    b->size = size;
    b->owns_mem = 1;
    *buf = b;

    /* Mirror ace_buffer_alloc: if the core layer has no mem_free hook but
     * the backend supports it, free will still work because mem_free takes
     * the backend buffer object as its second argument. No extra action. */
    return ACE_OK;
}

ace_error_t ace_buffer_prefetch(ace_buffer_t buf, ace_device_t target) {
    if (!buf || !buf->dev || !target) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_ext ||
        !buf->dev->backend->ops.mem_ext->prefetch)
        return ACE_ERROR_NOT_SUPPORTED;
    return buf->dev->backend->ops.mem_ext->prefetch(buf->dev->handle, buf->ptr,
                                                target->handle);
}

/* ============================================================================
 * Native kernel pass-through
 * ============================================================================ */

ace_error_t ace_native_module_load(ace_device_t dev,
                                   const ace_native_module_desc_t* desc,
                                   ace_module_t* module) {
    if (!dev || !desc || !module || !desc->image) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.native ||
        !dev->backend->ops.native->module_load)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_module_t m = (ace_module_t)calloc(1, sizeof(*m));
    if (!m) return ACE_ERROR_MEM;

    ace_error_t err = dev->backend->ops.native->module_load(dev->handle, desc->image,
                                                        desc->image_size,
                                                        desc->fmt, &m->handle);
    if (err != ACE_OK) {
        free(m);
        return err;
    }
    m->dev = dev;
    *module = m;
    return ACE_OK;
}

ace_error_t ace_native_module_load_file(ace_device_t dev, const char* path,
                                        ace_device_type_t device_type,
                                        ace_module_t* module) {
    (void)device_type;
    if (!dev || !path || !module) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.native ||
        !dev->backend->ops.native->module_load_file)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_module_t m = (ace_module_t)calloc(1, sizeof(*m));
    if (!m) return ACE_ERROR_MEM;

    ace_error_t err = dev->backend->ops.native->module_load_file(dev->handle, path, &m->handle);
    if (err != ACE_OK) {
        free(m);
        return err;
    }
    m->dev = dev;
    *module = m;
    return ACE_OK;
}

void ace_native_module_destroy(ace_module_t module) {
    if (!module) return;
    /* Native kernels referencing this module remain in the registry but
     * become invalid after module destruction - caller must not launch them. */
    if (module->dev && module->dev->backend && module->dev->backend->ops.native &&
        module->dev->backend->ops.native->module_destroy) {
        module->dev->backend->ops.native->module_destroy(module->handle);
    }
    free(module);
}

ace_error_t ace_native_get_kernel(ace_module_t module, const char* name,
                                  ace_kernel_t* kernel) {
    if (!module || !name || !kernel) return ACE_ERROR_INVALID;
    if (!module->dev || !module->dev->backend || !module->dev->backend->ops.native ||
        !module->dev->backend->ops.native->get_kernel)
        return ACE_ERROR_NOT_SUPPORTED;

    void* func = NULL;
    ace_error_t err = module->dev->backend->ops.native->get_kernel(module->handle, name, &func);
    if (err != ACE_OK) return err;

    if (g_native_kernel_count >= MAX_NATIVE_KERNELS) return ACE_ERROR_MEM;

    native_kernel_t* nk = &g_native_kernels[g_native_kernel_count];
    nk->name = strdup(name);
    nk->module = module->handle;
    nk->func = func;
    nk->dev = module->dev;
    g_native_kernel_count++;

    *kernel = (ace_kernel_t)(intptr_t)(-(g_native_kernel_count));  /* negative = native */
    return ACE_OK;
}

ace_error_t ace_native_kernel_launch(ace_kernel_t kernel,
                                     ace_launch_config_t* cfg,
                                     void** args, size_t* sizes, int nargs,
                                     ace_stream_t stream) {
    if (!kernel) return ACE_ERROR_INVALID;
    intptr_t kid = (intptr_t)kernel;
    if (kid >= 0) return ACE_ERROR_INVALID;  /* not a native kernel handle */

    int idx = (int)(-kid) - 1;
    if (idx < 0 || idx >= g_native_kernel_count) return ACE_ERROR_INVALID;

    native_kernel_t* nk = &g_native_kernels[idx];
    if (!nk->dev || !nk->dev->backend || !nk->dev->backend->ops.native ||
        !nk->dev->backend->ops.native->launch)
        return ACE_ERROR_NOT_SUPPORTED;

    void* stream_handle = NULL;
    if (stream) {
        if (stream->dev != nk->dev) return ACE_ERROR_INVALID;
        stream_handle = stream->handle;
    }

    /* Unwrap ace_buffer_t args to backend buffer objects, mirroring
     * ace_kernel_invoke's marshalling: for pointer args (sizes[i] <= 0),
     * replace the ace_buffer_t wrapper with its ->ptr field (which holds
     * the backend buffer object the backend knows how to dereference). */
    if (nargs < 0 || nargs > 32) return ACE_ERROR_INVALID;
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    void* processed_args[32];
    for (int i = 0; i < nargs; i++) {
        if (sizes[i] <= 0) {
            struct ace_buffer_* buf = (struct ace_buffer_*)args[i];
            processed_args[i] = buf ? buf->ptr : NULL;
        } else {
            processed_args[i] = args[i];
        }
    }

    return nk->dev->backend->ops.native->launch(nk->dev->handle, nk->func, cfg,
                                            processed_args, sizes, nargs, stream_handle);
}

/* ============================================================================
 * IPC mapped pointer release (core wrapper)
 * ============================================================================ */

void ace_buffer_release_mapped_ptr(void* ptr) {
    /* Imported IPC pointers are not tracked by the core layer yet.
     * Backends that need explicit unmap/close can hook this via
     * ace_mem_ext_ops_t::release_mapped_ptr once the core passes device context.
     * This placeholder keeps the public API stable. */
    (void)ptr;
}

/* ============================================================================
 * Backend native access
 * ============================================================================ */

ace_error_t ace_backend_native_info(ace_device_t dev,
                                    ace_device_type_t* type,
                                    const char** backend_name,
                                    void** native_handle) {
    if (!dev) return ACE_ERROR_INVALID;
    if (!dev->backend) return ACE_ERROR_BACKEND;
    if (type) *type = dev->backend->ops.device_type;
    if (backend_name) *backend_name = dev->backend->ops.backend_name;
    if (native_handle) {
        if (!dev->backend->ops.mem_ext || !dev->backend->ops.mem_ext->device_native_handle)
            return ACE_ERROR_NOT_SUPPORTED;
        return dev->backend->ops.mem_ext->device_native_handle(dev->handle, native_handle);
    }
    return ACE_OK;
}

ace_error_t ace_device_native_handle(ace_device_t dev, void** native_handle) {
    if (!dev || !native_handle) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->device_native_handle)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->device_native_handle(dev->handle, native_handle);
}

ace_error_t ace_buffer_native_ptr(ace_buffer_t buf, void** native_ptr) {
    if (!buf || !buf->dev || !native_ptr) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_ext ||
        !buf->dev->backend->ops.mem_ext->buffer_native_ptr)
        return ACE_ERROR_NOT_SUPPORTED;
    return buf->dev->backend->ops.mem_ext->buffer_native_ptr(buf->ptr, native_ptr);
}