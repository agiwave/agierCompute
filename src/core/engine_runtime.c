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

#define MAX_INVOKE_ARGS 32

/* ============================================================================
 * Opaque core wrappers
 * ============================================================================ */

struct ace_stream_ {
    ace_device_t dev;
    void* handle;   /* backend-native stream */
    int owned;      /* 0 = wrapped native stream, do not destroy */
};

struct ace_event_ {
    ace_device_t dev;
    void* handle;
};

struct ace_graph_ {
    ace_device_t dev;
    void* handle;
};

/* 图实例包装：记录所属设备与后端句柄，使 ace_graph_exec_destroy 能真正释放后端资源 */
typedef struct ace_graph_exec_* ace_graph_exec_t;
struct ace_graph_exec_ {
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

ace_error_t ace_stream_create_with_priority(ace_device_t dev, int priority,
                                            ace_stream_t* stream) {
    if (!dev || !stream) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.streams || !dev->backend->ops.streams->create)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_stream_t s = (ace_stream_t)calloc(1, sizeof(*s));
    if (!s) return ACE_ERROR_MEM;

    ace_error_t err;
    const ace_stream_ops_t* ops = dev->backend->ops.streams;
    if (ops->create_with_priority)
        err = ops->create_with_priority(dev->handle, priority, &s->handle);
    else
        err = ops->create(dev->handle, &s->handle);
    if (err != ACE_OK) {
        free(s);
        return err;
    }
    s->dev = dev;
    s->owned = 1;
    *stream = s;
    return ACE_OK;
}

ace_error_t ace_stream_create(ace_device_t dev, ace_stream_t* stream) {
    return ace_stream_create_with_priority(dev, 0, stream);
}

ace_error_t ace_stream_wait_value32(ace_stream_t stream, const void* addr,
                                    uint32_t value, unsigned int flags) {
    if (!stream || !addr) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.streams ||
        !stream->dev->backend->ops.streams->wait_value32)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.streams->wait_value32(stream->handle, addr, value, flags);
}

ace_error_t ace_stream_wrap_native(ace_device_t dev, void* native_stream,
                                   ace_stream_t* stream) {
    /* native_stream == NULL 表示宿主默认流，同样允许包装 */
    if (!dev || !stream) return ACE_ERROR_INVALID;
    ace_stream_t s = (ace_stream_t)calloc(1, sizeof(*s));
    if (!s) return ACE_ERROR_MEM;
    s->dev = dev;
    s->handle = native_stream;
    s->owned = 0;
    *stream = s;
    return ACE_OK;
}

void ace_stream_destroy(ace_stream_t stream) {
    if (!stream) return;
    if (stream->owned && stream->dev && stream->dev->backend &&
        stream->dev->backend->ops.streams &&
        stream->dev->backend->ops.streams->destroy) {
        stream->dev->backend->ops.streams->destroy(stream->handle);
    }
    free(stream);
}

ace_error_t ace_stream_sync(ace_stream_t stream) {
    if (!stream) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.streams ||
        !stream->dev->backend->ops.streams->sync)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.streams->sync(stream->handle);
}

ace_error_t ace_stream_wait_event(ace_stream_t stream, ace_event_t event, unsigned int flags) {
    if (!stream || !event) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.streams ||
        !stream->dev->backend->ops.streams->wait_event)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.streams->wait_event(stream->handle, event->handle, flags);
}

ace_error_t ace_stream_query(ace_stream_t stream) {
    if (!stream) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.streams ||
        !stream->dev->backend->ops.streams->query)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.streams->query(stream->handle);
}

ace_error_t ace_stream_is_capturing(ace_stream_t stream, int* capturing) {
    if (!stream || !capturing) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.streams ||
        !stream->dev->backend->ops.streams->is_capturing)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.streams->is_capturing(stream->handle, capturing);
}

ace_error_t ace_stream_launch_host_func(ace_stream_t stream, void (*fn)(void*), void* user_data) {
    if (!stream || !fn) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.streams ||
        !stream->dev->backend->ops.streams->launch_host_func)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.streams->launch_host_func(stream->handle, fn, user_data);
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

    /* Prefer the backend's native async launch when available.
     * Marshalling contract: mirror ace_kernel_invoke's argument processing —
     * for pointer args (sizes[i] <= 0) unwrap ace_buffer_t to its ptr field
     * (which holds the backend buffer object), and auto-select the device
     * from the first buffer so cross-device launches still work. */
    if (dev->backend->ops.kernel_launch_async) {
        kernel_template_t* tmpl = engine_get_template(kernel);
        if (!tmpl) return ACE_ERROR_COMPILE;

        if (nargs < 0 || nargs > 32) return ACE_ERROR_INVALID;
        if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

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
        kernel_def.dtype2 = (int)dtype; /* ace_kernel_invoke_async 为单类型 1D 入口 */
        kernel_def.cpu_launch = tmpl->cpu_launch;
        /* 与同步 ace_kernel_invoke 保持一致：传递编译配置。
         * 缺少此初始化会让后端读到栈上野指针 config，在 NVRTC 编译时崩溃。 */
        kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

        ace_launch_config_t cfg = ace_launch_1d(n, 256);
        return actual_dev->backend->ops.kernel_launch_async(actual_dev->handle, &kernel_def, &cfg,
                                                            processed_args, arg_sizes, nargs,
                                                            stream->handle);
    }

    /* Fallback: synchronous launch (semantic degradation, not an error). */
    return ACE_ERROR_NOT_SUPPORTED;
}

ace_error_t ace_kernel_launch_async(ace_device_t dev, ace_kernel_t kernel,
                                    ace_dtype_t dtype, ace_launch_config_t* config,
                                    void** args, int* sizes, int nargs,
                                    ace_stream_t stream) {
    if (!dev || !kernel || !stream) return ACE_ERROR_INVALID;
    if (stream->dev != dev) return ACE_ERROR_INVALID;
    if (!dev->backend || (!dev->backend->ops.kernel_launch_async &&
                          !dev->backend->ops.kernel_launch))
        return ACE_ERROR_NOT_SUPPORTED;

    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_COMPILE;

    if (nargs < 0 || nargs > MAX_INVOKE_ARGS) return ACE_ERROR_INVALID;
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    void* processed_args[MAX_INVOKE_ARGS];
    size_t arg_sizes[MAX_INVOKE_ARGS];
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
    kernel_def.dtype2 = (int)ace_resolve_dtype2(dtype, config);
    kernel_def.cpu_launch = tmpl->cpu_launch;
    kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

    ace_launch_config_t default_cfg = ace_launch_1d(1, 1);
    ace_launch_config_t* cfg = config ? config : &default_cfg;
    if (actual_dev->backend->ops.kernel_launch_async) {
        return actual_dev->backend->ops.kernel_launch_async(actual_dev->handle, &kernel_def,
                                                             cfg, processed_args, arg_sizes,
                                                             nargs, stream->handle);
    }
    /* 后端无异步入口（例如 CPU 后端）：退化为同步启动，语义等价 */
    return actual_dev->backend->ops.kernel_launch(actual_dev->handle, &kernel_def,
                                                  cfg, processed_args, arg_sizes, nargs);
}

ace_error_t ace_buffer_wrap_native(ace_device_t dev, void* native_ptr,
                                   size_t size, ace_buffer_t* buf) {
    if (!dev || !native_ptr || !buf) return ACE_ERROR_INVALID;
    if (!dev->backend) return ACE_ERROR_BACKEND;

    ace_buffer_t b = (ace_buffer_t)calloc(1, sizeof(*b));
    if (!b) return ACE_ERROR_MEM;
    b->dev = dev;
    b->size = size;

    if (dev->backend->ops.mem_ext && dev->backend->ops.mem_ext->wrap_native) {
        ace_error_t err = dev->backend->ops.mem_ext->wrap_native(dev->handle, native_ptr,
                                                                 size, &b->ptr);
        if (err != ACE_OK) {
            free(b);
            return err;
        }
    } else {
        /* 无原生缓冲对象后端的通用路径（CPU 后端）：缓冲区对象即裸指针本身。
         * 调用方负责保证该包装对象不被 ace_buffer_free 释放宿主内存。 */
        b->ptr = native_ptr;
    }
    *buf = b;
    return ACE_OK;
}

/* ============================================================================
 * 统一启动网关（宿主引擎完整接管计算后端）
 *
 * 宿主在链接期用 --wrap=<launch_entry> 把所有原生 GPU 内核启动重定向到
 * ace_gateway_launch。网关统一持有 ACE 设备/流上下文并统计所有启动：
 *   - 登记过的热算子 -> ace_kernel_launch_async（ACE JIT 内核）
 *   - 其余已调优 AOT 内核 -> native() 回调转发（性能零回退）
 * 两条路径共享同一 ACE 设备与宿主原生流，无额外流同步或内存拷贝。
 * ============================================================================ */

#define ACE_GATEWAY_HOT_INIT_CAP 64
#define ACE_GATEWAY_HOT_MAX_CAP  (1 << 20)
#define ACE_GATEWAY_BUF_SLOTS 8192
#define ACE_GATEWAY_STR_SLOTS 128

typedef struct {
    const void* native_func;
    ace_kernel_t kernel;
    ace_dtype_t dtype;
    ace_gateway_filter_fn filter;
    int arg_sizes[MAX_INVOKE_ARGS];
    int nargs;
} gw_hot_t;

typedef struct {
    void* native_ptr;   /* NULL = 空槽 */
    ace_buffer_t buf;
} gw_buf_slot_t;

typedef struct {
    void* native_stream;
    ace_stream_t stream;
} gw_stream_slot_t;

static ace_device_t g_gw_dev = NULL;
/* 热算子映射表按需倍增扩容：单个进程登记的内核数随应用规模增长，
 * 固定上限会让超出部分静默回退原生路径，因此不设硬编码容量上限。 */
static gw_hot_t* g_gw_hot = NULL;
static int g_gw_hot_count = 0;
static int g_gw_hot_cap = 0;
static gw_buf_slot_t g_gw_bufs[ACE_GATEWAY_BUF_SLOTS];
static gw_stream_slot_t g_gw_streams[ACE_GATEWAY_STR_SLOTS];
static unsigned long long g_gw_launches = 0;
static unsigned long long g_gw_ace_kernels = 0;
static unsigned long long g_gw_native_kernels = 0;

#define GW_LOCK()   do { engine_ensure_mutex(); ACE_MUTEX_LOCK(g_engine.mutex); } while (0)
#define GW_UNLOCK() ACE_MUTEX_UNLOCK(g_engine.mutex)

#if defined(__GNUC__) || defined(__clang__)
#define GW_LOAD_PTR(p)    __atomic_load_n(&(p), __ATOMIC_ACQUIRE)
#define GW_STORE_PTR(p,v) __atomic_store_n(&(p), (v), __ATOMIC_RELEASE)
#define GW_INC(c)         __atomic_fetch_add(&(c), 1, __ATOMIC_RELAXED)
#define GW_LOAD64(c)      __atomic_load_n(&(c), __ATOMIC_RELAXED)
#else
#define GW_LOAD_PTR(p)    (p)
#define GW_STORE_PTR(p,v) ((p) = (v))
#define GW_INC(c)         do { GW_LOCK(); (c)++; GW_UNLOCK(); } while (0)
#define GW_LOAD64(c)      (c)
#endif

static unsigned gw_hash_ptr(const void* p) {
    unsigned long long x = (unsigned long long)(uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (unsigned)x;
}

/* 根据环境变量 / 编译期后端宏 / 已加载后端自动选择网关 ACE 设备 */
static ace_device_t gw_bind_device(void) {
    const char* names[] = { "ACE_GATEWAY_DEVICE", "ACE_BACKEND_DIR" };
    ace_device_type_t env_type = ACE_DEVICE_ALL;
    for (int k = 0; k < 2; k++) {
        const char* s = getenv(names[k]);
        if (!s) continue;
        if (strstr(s, "hip") || strstr(s, "HIP")) { env_type = ACE_DEVICE_HIP; break; }
        if (strstr(s, "cuda") || strstr(s, "CUDA")) { env_type = ACE_DEVICE_CUDA; break; }
        if (strstr(s, "cpu") || strstr(s, "CPU")) { env_type = ACE_DEVICE_CPU; break; }
    }

    ace_device_type_t order[8];
    int n = 0;
    if (env_type != ACE_DEVICE_ALL) order[n++] = env_type;
#ifdef ACE_GATEWAY_DEVICE_HIP
    order[n++] = ACE_DEVICE_HIP;
#endif
#ifdef ACE_GATEWAY_DEVICE_CUDA
    order[n++] = ACE_DEVICE_CUDA;
#endif
    order[n++] = ACE_DEVICE_HIP;
    order[n++] = ACE_DEVICE_CUDA;
    order[n++] = ACE_DEVICE_OPENCL;
    order[n++] = ACE_DEVICE_METAL;
    order[n++] = ACE_DEVICE_CPU;

    for (int i = 0; i < n; i++) {
        int count = 0;
        if (ace_device_count(order[i], &count) != ACE_OK || count <= 0) continue;
        ace_device_t d = NULL;
        if (ace_device_get(order[i], 0, &d) == ACE_OK && d) return d;
    }
    return NULL;
}

ace_device_t ace_gateway_device(void) {
    ace_device_t dev = GW_LOAD_PTR(g_gw_dev);
    if (dev) return dev;

    /* 设备获取会内部加锁，必须在 GW_LOCK 之外调用以避免自死锁 */
    ace_device_t bound = gw_bind_device();
    GW_LOCK();
    if (!GW_LOAD_PTR(g_gw_dev)) {
        GW_STORE_PTR(g_gw_dev, bound);
    } else {
        /* 另一线程已完成绑定，丢弃本次重复获取的设备对象 */
        if (bound) ace_device_release(bound);
    }
    dev = GW_LOAD_PTR(g_gw_dev);
    GW_UNLOCK();
    return dev;
}

ace_error_t ace_gateway_register_kernel(const void* native_func,
                                        ace_kernel_t kernel,
                                        ace_dtype_t dtype,
                                        const int* arg_sizes, int nargs,
                                        ace_gateway_filter_fn filter) {
    if (!native_func || !kernel) return ACE_ERROR_INVALID;
    if (nargs < 0 || nargs > MAX_INVOKE_ARGS) return ACE_ERROR_INVALID;
    if (nargs > 0 && !arg_sizes) return ACE_ERROR_INVALID;

    GW_LOCK();
    int idx = -1;
    for (int i = 0; i < g_gw_hot_count; i++) {
        if (g_gw_hot[i].native_func == native_func) { idx = i; break; }
    }
    if (idx < 0) {
        if (g_gw_hot_count >= g_gw_hot_cap) {
            if (g_gw_hot_cap >= ACE_GATEWAY_HOT_MAX_CAP) {
                GW_UNLOCK();
                return ACE_ERROR_MEM;
            }
            int new_cap = g_gw_hot_cap ? g_gw_hot_cap * 2 : ACE_GATEWAY_HOT_INIT_CAP;
            gw_hot_t* grown = (gw_hot_t*)realloc(g_gw_hot, (size_t)new_cap * sizeof(gw_hot_t));
            if (!grown) {
                GW_UNLOCK();
                return ACE_ERROR_MEM;
            }
            g_gw_hot = grown;
            g_gw_hot_cap = new_cap;
        }
        idx = g_gw_hot_count++;
    }
    gw_hot_t* h = &g_gw_hot[idx];
    h->native_func = native_func;
    h->kernel = kernel;
    h->dtype = dtype;
    h->filter = filter;
    h->nargs = nargs;
    for (int i = 0; i < nargs; i++) h->arg_sizes[i] = arg_sizes[i];
    GW_UNLOCK();
    return ACE_OK;
}

/* 宿主原始设备指针 -> 零拷贝 ace_buffer_t（owned=0，缓存复用，不释放宿主内存） */
static ace_buffer_t gw_buffer_for(ace_device_t dev, void* raw_ptr) {
    if (!raw_ptr) return NULL;
    unsigned base = gw_hash_ptr(raw_ptr) & (ACE_GATEWAY_BUF_SLOTS - 1);
    for (unsigned p = 0; p < 8; p++) {
        gw_buf_slot_t* s = &g_gw_bufs[(base + p) & (ACE_GATEWAY_BUF_SLOTS - 1)];
        if (s->native_ptr == raw_ptr) return s->buf;
        if (s->native_ptr == NULL) {
            ace_buffer_t b = NULL;
            if (ace_buffer_wrap_native(dev, raw_ptr, 0, &b) != ACE_OK) return NULL;
            s->native_ptr = raw_ptr;
            s->buf = b;
            return b;
        }
    }
    ace_buffer_t b = NULL;
    ace_buffer_wrap_native(dev, raw_ptr, 0, &b);
    return b;
}

/* 宿主原生流 -> 零拷贝 ace_stream_t（owned=0，缓存复用，默认流用 NULL 键） */
static ace_stream_t gw_stream_for(ace_device_t dev, void* native_stream) {
    unsigned base = gw_hash_ptr(native_stream) & (ACE_GATEWAY_STR_SLOTS - 1);
    for (unsigned p = 0; p < 8; p++) {
        gw_stream_slot_t* s = &g_gw_streams[(base + p) & (ACE_GATEWAY_STR_SLOTS - 1)];
        if (s->native_stream == native_stream && s->stream) return s->stream;
        if (s->stream == NULL) {
            ace_stream_t st = NULL;
            if (ace_stream_wrap_native(dev, native_stream, &st) != ACE_OK) return NULL;
            s->native_stream = native_stream;
            s->stream = st;
            return st;
        }
    }
    ace_stream_t st = NULL;
    ace_stream_wrap_native(dev, native_stream, &st);
    return st;
}

/* 热算子启动核心：found/filter 判定、指针参数包装并提交到 ACE 流。
 * stream_is_ace 为真时直接使用 ae_stream，否则按原生流查找/包装。 */
static ace_error_t gw_launch_hot(const void* func,
                                 const size_t grid[3], const size_t block[3],
                                 void** args, size_t shared_mem,
                                 ace_stream_t ae_stream, int stream_is_ace,
                                 void* native_stream, ace_gateway_native_fn native) {
    /* 查找热算子映射（复制到栈上，避免长持锁） */
    gw_hot_t hot;
    int found = 0;
    if (func) {
        GW_LOCK();
        for (int i = 0; i < g_gw_hot_count; i++) {
            if (g_gw_hot[i].native_func == func) {
                hot = g_gw_hot[i];
                found = 1;
                break;
            }
        }
        GW_UNLOCK();
    }

    void* filter_stream = stream_is_ace ? (void*)ae_stream->handle : native_stream;
    if (found && (!hot.filter || hot.filter(func, grid, block, args, shared_mem, filter_stream))) {
        ace_device_t dev = stream_is_ace ? ae_stream->dev : ace_gateway_device();
        if (dev && dev->backend &&
            (dev->backend->ops.kernel_launch_async || dev->backend->ops.kernel_launch) &&
            hot.nargs <= MAX_INVOKE_ARGS) {
            ace_stream_t st = ae_stream;
            if (!stream_is_ace) {
                GW_LOCK();
                st = gw_stream_for(dev, native_stream);
                GW_UNLOCK();
            }
            void* processed[MAX_INVOKE_ARGS];
            int sizes[MAX_INVOKE_ARGS];
            int ok = (st != NULL);
            for (int i = 0; ok && i < hot.nargs; i++) {
                if (hot.arg_sizes[i] > 0) {
                    processed[i] = args[i];
                    sizes[i] = hot.arg_sizes[i];
                } else {
                    /* 指针参数以 &ptr 传入 */
                    void* raw = args[i] ? *(void**)args[i] : NULL;
                    processed[i] = gw_buffer_for(dev, raw);
                    sizes[i] = 0;
                    if (raw && !processed[i]) ok = 0;
                }
            }

            if (ok) {
                ace_launch_config_t cfg;
                cfg.grid[0]   = grid[0];   cfg.grid[1]   = grid[1];   cfg.grid[2]   = grid[2];
                cfg.block[0]  = block[0];  cfg.block[1]  = block[1];  cfg.block[2]  = block[2];
                cfg.shared_mem = shared_mem;
                cfg.dtype2    = ACE_DTYPE_AUTO;
                ace_error_t e = ace_kernel_launch_async(dev, hot.kernel, hot.dtype,
                                                        &cfg, processed, sizes, hot.nargs, st);
                if (e == ACE_OK) {
                    GW_INC(g_gw_ace_kernels);
                    return ACE_OK;
                }
                if (getenv("ACE_GATEWAY_DEBUG"))
                    fprintf(stderr, "[ACE gateway] ACE kernel launch failed: %s\n", ace_error_string(e));
            } else if (getenv("ACE_GATEWAY_DEBUG")) {
                fprintf(stderr, "[ACE gateway] hot-kernel marshalling failed\n");
            }
        } else if (getenv("ACE_GATEWAY_DEBUG")) {
            fprintf(stderr, "[ACE gateway] async launch unavailable for hot kernel\n");
        }
        /* 热算子 ACE 路径不可用（编译失败/设备未就绪）时安全回退原生内核 */
    }

    ace_error_t err = native ? native(func, grid, block, args, shared_mem, filter_stream)
                             : ACE_ERROR_NOT_SUPPORTED;
    if (err == ACE_OK) GW_INC(g_gw_native_kernels);
    return err;
}

ace_error_t ace_gateway_launch(const void* func,
                               const size_t grid[3], const size_t block[3],
                               void** args, size_t shared_mem, void* native_stream,
                               ace_gateway_native_fn native) {
    GW_INC(g_gw_launches);
    return gw_launch_hot(func, grid, block, args, shared_mem, NULL, 0, native_stream, native);
}

ace_error_t ace_gateway_launch_on_stream(const void* func,
                                         const size_t grid[3], const size_t block[3],
                                         void** args, size_t shared_mem,
                                         ace_stream_t stream,
                                         ace_gateway_native_fn native) {
    if (!stream || !stream->dev) return ACE_ERROR_INVALID;
    GW_INC(g_gw_launches);
    return gw_launch_hot(func, grid, block, args, shared_mem, stream, 1, NULL, native);
}

void ace_gateway_stats(unsigned long long* launches,
                       unsigned long long* ace_kernels,
                       unsigned long long* native_kernels) {
    if (launches)       *launches       = GW_LOAD64(g_gw_launches);
    if (ace_kernels)    *ace_kernels    = GW_LOAD64(g_gw_ace_kernels);
    if (native_kernels) *native_kernels = GW_LOAD64(g_gw_native_kernels);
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

ace_error_t ace_event_query(ace_event_t event) {
    if (!event) return ACE_ERROR_INVALID;
    if (!event->dev || !event->dev->backend || !event->dev->backend->ops.events ||
        !event->dev->backend->ops.events->query)
        return ACE_ERROR_NOT_SUPPORTED;
    return event->dev->backend->ops.events->query(event->handle);
}

ace_error_t ace_event_elapsed_time(ace_event_t start, ace_event_t end, float* ms) {
    if (!start || !end || !ms) return ACE_ERROR_INVALID;
    if (!start->dev || !start->dev->backend || !start->dev->backend->ops.events ||
        !start->dev->backend->ops.events->elapsed_time)
        return ACE_ERROR_NOT_SUPPORTED;
    return start->dev->backend->ops.events->elapsed_time(start->handle, end->handle, ms);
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

    ace_graph_exec_t gx = (ace_graph_exec_t)calloc(1, sizeof(*gx));
    if (!gx) return ACE_ERROR_MEM;
    ace_error_t err = graph->dev->backend->ops.graphs->instantiate(graph->handle, &gx->handle);
    if (err != ACE_OK) {
        free(gx);
        return err;
    }
    gx->dev = graph->dev;
    *exec = gx;
    return ACE_OK;
}

ace_error_t ace_graph_launch(ace_stream_t stream, void* exec) {
    if (!stream || !exec) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->launch)
        return ACE_ERROR_NOT_SUPPORTED;
    ace_graph_exec_t gx = (ace_graph_exec_t)exec;
    if (gx->dev != stream->dev) return ACE_ERROR_INVALID;
    return stream->dev->backend->ops.graphs->launch(stream->handle, gx->handle);
}

ace_error_t ace_graph_upload(ace_stream_t stream, void* exec) {
    if (!stream || !exec) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->upload)
        return ACE_ERROR_NOT_SUPPORTED;
    ace_graph_exec_t gx = (ace_graph_exec_t)exec;
    if (gx->dev != stream->dev) return ACE_ERROR_INVALID;
    return stream->dev->backend->ops.graphs->upload(stream->handle, gx->handle);
}

void ace_graph_exec_destroy(void* exec) {
    if (!exec) return;
    ace_graph_exec_t gx = (ace_graph_exec_t)exec;
    if (gx->dev && gx->dev->backend && gx->dev->backend->ops.graphs &&
        gx->dev->backend->ops.graphs->exec_destroy) {
        gx->dev->backend->ops.graphs->exec_destroy(gx->handle);
    }
    free(gx);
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

/* 流上区间拷贝核心：同设备直拷、跨设备 peer 优先、最后主机暂存 */
static ace_error_t ace_copy_async_range(ace_buffer_t dst, size_t dst_offset,
                                        ace_buffer_t src, size_t src_offset,
                                        size_t size, ace_stream_t stream) {
    if (!dst->dev->backend || !src->dev->backend) return ACE_ERROR_BACKEND;

    if (dst->dev == src->dev) {
        const ace_backend_ops_t* ops = &dst->dev->backend->ops;
        if (ops->mem_ext && ops->mem_ext->copy_async) {
            return ops->mem_ext->copy_async(dst->dev->handle, dst->ptr, src->ptr,
                                            dst_offset, src_offset, size, stream->handle);
        }
        /* 无异步拷贝：同步拷贝后同步流，保证流序语义 */
        if (ops->mem_copy) {
            ace_error_t err = ops->mem_copy(dst->dev->handle, dst->ptr, src->ptr,
                                            dst_offset, src_offset, size);
            if (err == ACE_OK) err = ace_stream_sync(stream);
            return err;
        }
        return ACE_ERROR_NOT_SUPPORTED;
    }

    /* 跨设备同后端：优先 P2P 拷贝（drain 到目标设备的流） */
    if (dst->dev->backend == src->dev->backend &&
        dst->dev->backend->ops.mem_ext && dst->dev->backend->ops.mem_ext->copy_peer_async) {
        return dst->dev->backend->ops.mem_ext->copy_peer_async(
            dst->dev->handle, dst->ptr, dst_offset,
            src->dev->handle, src->ptr, src_offset, size, stream->handle);
    }

    /* 最后回退：经主机暂存（同步路径；仅支持整缓冲起始偏移） */
    if (dst_offset != 0 || src_offset != 0) return ACE_ERROR_NOT_SUPPORTED;
    if (!src->dev->backend->ops.mem_read || !dst->dev->backend->ops.mem_write)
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

ace_error_t ace_buffer_copy_async(ace_buffer_t dst, size_t dst_offset,
                                  ace_buffer_t src, size_t src_offset,
                                  size_t size, ace_stream_t stream) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (dst_offset > dst->size || size > dst->size - dst_offset) return ACE_ERROR_INVALID;
    if (src_offset > src->size || size > src->size - src_offset) return ACE_ERROR_INVALID;
    if (size == 0) return ACE_OK;
    if (!stream || stream->dev != dst->dev) return ACE_ERROR_INVALID;
    return ace_copy_async_range(dst, dst_offset, src, src_offset, size, stream);
}

ace_error_t ace_buffer_memset_async(ace_buffer_t buf, size_t offset, int value,
                                    size_t size, ace_stream_t stream) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (offset > buf->size || size > buf->size - offset) return ACE_ERROR_INVALID;
    if (size == 0) return ACE_OK;
    if (!stream || stream->dev != buf->dev) return ACE_ERROR_INVALID;
    if (!buf->dev->backend) return ACE_ERROR_BACKEND;

    const ace_backend_ops_t* ops = &buf->dev->backend->ops;
    if (ops->mem_ext && ops->mem_ext->memset_async) {
        return ops->mem_ext->memset_async(buf->dev->handle, buf->ptr, offset, value,
                                          size, stream->handle);
    }
    /* 无异步填充：同步填充后同步流，保持流序语义 */
    if (ops->mem_memset) {
        ace_error_t err = ops->mem_memset(buf->dev->handle, buf->ptr, offset, value, size);
        if (err == ACE_OK) err = ace_stream_sync(stream);
        return err;
    }
    return ACE_ERROR_NOT_SUPPORTED;
}

ace_error_t ace_buffer_copy_2d_async(ace_buffer_t dst, size_t dst_offset,
                                     size_t dst_pitch, ace_buffer_t src,
                                     size_t src_offset, size_t src_pitch,
                                     size_t width, size_t height,
                                     ace_stream_t stream) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (!ace_2d_bounds_ok(dst->size, dst_offset, dst_pitch, width, height)) return ACE_ERROR_INVALID;
    if (!ace_2d_bounds_ok(src->size, src_offset, src_pitch, width, height)) return ACE_ERROR_INVALID;
    if (width == 0 || height == 0) return ACE_OK;
    if (!stream || stream->dev != dst->dev) return ACE_ERROR_INVALID;
    if (!dst->dev->backend || !src->dev->backend) return ACE_ERROR_BACKEND;

    if (dst->dev == src->dev) {
        const ace_backend_ops_t* ops = &dst->dev->backend->ops;
        if (ops->mem_ext && ops->mem_ext->copy_2d_async) {
            return ops->mem_ext->copy_2d_async(dst->dev->handle, dst->ptr, dst_offset,
                                               dst_pitch, src->ptr, src_offset, src_pitch,
                                               width, height, stream->handle);
        }
    }
    /* 逐行回退：同设备走 copy_async，跨设备走 peer 拷贝 */
    for (size_t r = 0; r < height; r++) {
        ace_error_t err = ace_copy_async_range(dst, dst_offset + r * dst_pitch,
                                               src, src_offset + r * src_pitch,
                                               width, stream);
        if (err != ACE_OK) return err;
    }
    return ACE_OK;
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
    *buf = b;

    /* Mirror ace_buffer_alloc: if the core layer has no mem_free hook but
     * the backend supports it, free will still work because mem_free takes
     * the backend buffer object as its second argument. No extra action. */
    return ACE_OK;
}

ace_error_t ace_buffer_alloc_async(ace_device_t dev, size_t size, ace_buffer_t* buf,
                                   ace_stream_t stream) {
    if (!dev || !buf || !stream) return ACE_ERROR_INVALID;
    if (stream->dev != dev) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->alloc_async)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_buffer_t b = (ace_buffer_t)calloc(1, sizeof(*b));
    if (!b) return ACE_ERROR_MEM;
    b->dev = dev;
    b->size = size;

    ace_error_t err = dev->backend->ops.mem_ext->alloc_async(dev->handle, size, &b->ptr,
                                                             stream->handle);
    if (err != ACE_OK) {
        free(b);
        return err;
    }
    *buf = b;
    return ACE_OK;
}

ace_error_t ace_buffer_free_async(ace_buffer_t buf, ace_stream_t stream) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (!stream || stream->dev != buf->dev) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_ext ||
        !buf->dev->backend->ops.mem_ext->free_async)
        return ACE_ERROR_NOT_SUPPORTED;
    buf->dev->backend->ops.mem_ext->free_async(buf->dev->handle, buf->ptr, stream->handle);
    free(buf);
    return ACE_OK;
}

ace_error_t ace_host_alloc(ace_device_t dev, size_t size, unsigned int flags,
                           void** host_ptr, void** dev_ptr) {
    if (dev_ptr) *dev_ptr = NULL;
    if (!dev || !host_ptr) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->host_alloc)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->host_alloc(dev->handle, size, flags, host_ptr, dev_ptr);
}

void ace_host_free(ace_device_t dev, void* host_ptr) {
    if (!dev || !host_ptr) return;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->host_free)
        return;
    dev->backend->ops.mem_ext->host_free(dev->handle, host_ptr);
}

ace_error_t ace_host_register(ace_device_t dev, void* host_ptr, size_t size,
                              unsigned int flags, void** dev_ptr) {
    if (dev_ptr) *dev_ptr = NULL;
    if (!dev || !host_ptr || size == 0) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->host_register)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->host_register(dev->handle, host_ptr, size, flags, dev_ptr);
}

ace_error_t ace_host_unregister(ace_device_t dev, void* host_ptr) {
    if (!dev || !host_ptr) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->host_unregister)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->host_unregister(dev->handle, host_ptr);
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