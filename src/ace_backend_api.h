/**
 * @file ace_backend_api.h
 * @brief 后端插件API - 后端开发需要
 * 
 * 用户不需要包含此文件，只需包含 ace.h
 */
#ifndef ACE_BACKEND_API_H
#define ACE_BACKEND_API_H

#include <stddef.h>
#include "ace.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 后端导出宏
 * ============================================================================ */

#ifdef _WIN32
    #ifdef ACE_BACKEND_EXPORTS
        #define ACE_BACKEND_API __declspec(dllexport)
    #else
        #define ACE_BACKEND_API __declspec(dllimport)
    #endif
#else
    #define ACE_BACKEND_API __attribute__((visibility("default")))
#endif

/* ============================================================================
 * 类型定义（后端内部使用）
 * ============================================================================ */

typedef int ace_error_t;

#define ACE_OK              0
#define ACE_ERROR          -1
#define ACE_ERROR_MEM      -2
#define ACE_ERROR_DEVICE   -3
#define ACE_ERROR_COMPILE  -4
#define ACE_ERROR_LAUNCH   -5
#define ACE_ERROR_IO       -6
#define ACE_ERROR_BACKEND  -7
#define ACE_ERROR_NOT_SUPPORTED -10
#define ACE_ERROR_NO_PEER  -11

/* 设备类型 - 使用int以兼容枚举 */
typedef enum {
    ACE_BACKEND_DEVICE_CPU    = 0,
    ACE_BACKEND_DEVICE_CUDA   = 1,
    ACE_BACKEND_DEVICE_OPENCL = 2,
    ACE_BACKEND_DEVICE_VULKAN = 3,
    ACE_BACKEND_DEVICE_METAL  = 4,
    ACE_BACKEND_DEVICE_HIP    = 5,
} ace_backend_device_type_t;


/* 启动配置 - 前向声明（完整定义在 ace.h 中）*/
typedef struct ace_launch_config_ ace_launch_config_t;

/* CPU 后端向核心注册的分发实现（由 CPU 后端提供循环/并行优化） */
typedef ace_error_t (*ace_cpu_dispatch_impl_t)(const ace_launch_config_t* cfg,
                                               void* kernel_ctx, void** args,
                                               ace_cpu_thread_fn_t thread_fn);
ACE_API void ace_cpu_set_dispatch(ace_cpu_dispatch_impl_t fn);

typedef void (*ace_cpu_barrier_impl_t)(void);
ACE_API void ace_cpu_set_barrier(ace_cpu_barrier_impl_t fn);

/* ============================================================================
 * 后端信息结构
 * ============================================================================ */

typedef struct {
    ace_backend_device_type_t type;
    const char* name;
    void* user_data;
} ace_backend_info_t;

/* ============================================================================
 * 内核定义结构
 * ============================================================================ */

typedef struct {
    int id;              /* 内核 ID（唯一标识） */
    const char* name;    /* 内核名称 */
    const char* src;     /* 内核源代码 */
    int dtype;           /* 数据类型 */
    ace_cpu_launch_fn_t cpu_launch;  /* CPU 入口（无则为 NULL） */
    /* JIT 编译配置（NULL=默认）。后端编译选项与缓存键必须包含此配置。 */
    const void* config;  /* 实际类型 ace_compile_config_t*，避免头文件循环依赖 */
} ace_kernel_def_t;

/* ============================================================================
 * 后端内置内核（内部接口；用户只需包含 ace.h，无需了解这些符号）
 *
 * 后端在 ace_backend_init_extra() 中为每个内置内核注册一份实现。核心在
 * ace_kernel_invoke / ace_kernel_launch 时优先分发到内置实现；所有后端都必须
 * 实现全部内置内核，不存在按设备查询或按设备回退的接口。
 * ============================================================================ */

/* stream == NULL 表示同步语义（返回前完成）；非 NULL 为后端原生流句柄
 * （CUstream / hipStream_t / cl_command_queue / Vulkan stream / CPU 忽略），
 * 表示异步提交到该流，由调用方负责同步（ace_stream_sync / ace_finish）。 */
typedef ace_error_t (*ace_builtin_launch_fn_t)(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream);

/* 后端注册入口（由核心导出，后端在 ace_backend_init_extra() 中调用）。 */
ACE_API ace_error_t ace_builtin_register(const char* backend_name,
                                         const char* kernel_name,
                                         ace_builtin_launch_fn_t fn);

/* 内核缓存键计算：核心 id、dtype 与编译配置共同决定唯一编译产物。
 * 不同编译配置必须产生不同键，避免命中错误特化的缓存。
 * 返回值可直接用于后端缓存桶哈希（% CACHE_SIZE）与条目比较。 */
static inline int ace_kernel_cache_key(const ace_kernel_def_t* def) {
    unsigned key = (unsigned)def->id * 1000003u + (unsigned)def->dtype * 9176u;
    /* 名称哈希并入键：即使两个内核误用相同 id，也不会命中对方缓存 */
    if (def->name) {
        unsigned h = 2166136261u;
        for (const char* p = def->name; *p; p++) {
            h ^= (unsigned char)*p;
            h *= 16777619u;
        }
        key ^= h * 0x9e3779b1u;
    }
    if (def->config) {
        const ace_compile_config_t* c = (const ace_compile_config_t*)def->config;
        key ^= (unsigned)c->tile_size * 0x9e3779b1u;
        key ^= (unsigned)c->unroll * 0x85ebca6bu;
        key ^= (unsigned)c->fast_math * 0xc2b2ae35u;
        key ^= c->flags;
    }
    /* 保证正值（后端用 int 键，负 id 的 native kernel 不走 JIT 缓存） */
    return (int)(key & 0x7fffffffu);
}

/* 生成 OpenCL 编译选项字符串（写入 buf，返回 buf）。
 * 仅反映 ace_compile_config_t 中跨后端通用的字段；后端特有选项自行追加。 */
static inline const char* ace_ocl_build_options(const ace_kernel_def_t* def,
                                                 char* buf, size_t cap) {
    buf[0] = '\0';
    if (def->config) {
        const ace_compile_config_t* c = (const ace_compile_config_t*)def->config;
        size_t used = 0;
        if (c->fast_math) {
            used += (size_t)snprintf(buf + used, cap - used, "-cl-fast-relaxed-math ");
        }
        /* unroll/tile 用宏定义注入（内核可用 #pragma unroll ACE_UNROLL 或直接
         * 引用 ACE_TILE）；不用厂商特定的 -cl-loop-unroll-hint（NVIDIA 平台不支持）。 */
        if (c->unroll > 0) {
            used += (size_t)snprintf(buf + used, cap - used, "-DACE_UNROLL=%d ", c->unroll);
        }
        if (c->tile_size > 0) {
            used += (size_t)snprintf(buf + used, cap - used, "-DACE_TILE=%d ", c->tile_size);
        }
        (void)used;
    }
    return buf;
}

/* ============================================================================
 * 扩展操作表（ace_runtime.h API 使用；全部可选，NULL = NOT_SUPPORTED）
 * ============================================================================ */

typedef struct ace_stream_ops_s {
    /* stream 句柄即后端原生流（如 CUstream） */
    ace_error_t (*create)(void* dev, void** stream);
    void (*destroy)(void* stream);
    ace_error_t (*sync)(void* stream);
} ace_stream_ops_t;

typedef struct ace_event_ops_s {
    ace_error_t (*create)(void* dev, int flags, void** event);
    void (*destroy)(void* event);
    ace_error_t (*record)(void* stream, void* event);
    ace_error_t (*sync)(void* event);
} ace_event_ops_t;

typedef struct ace_graph_ops_s {
    ace_error_t (*begin_capture)(void* stream);
    ace_error_t (*end_capture)(void* stream, void** graph);
    ace_error_t (*cancel_capture)(void* stream);
    ace_error_t (*instantiate)(void* graph, void** exec);
    ace_error_t (*launch)(void* stream, void* exec);
    void (*exec_destroy)(void* exec);
    void (*graph_destroy)(void* graph);
} ace_graph_ops_t;

typedef struct ace_mem_ext_ops_s {
    ace_error_t (*write_async)(void* dev, void* dst, const void* src,
                               size_t size, void* stream);
    ace_error_t (*read_async)(void* dev, void* dst, const void* src,
                              size_t size, void* stream);
    ace_error_t (*copy_async)(void* dev, void* dst, const void* src,
                              size_t dst_offset, size_t src_offset,
                              size_t size, void* stream);
    ace_error_t (*can_access_peer)(void* dev, void* peer, int* supported);
    ace_error_t (*enable_peer)(void* dev, void* peer);
    ace_error_t (*export_mem_handle)(void* dev, void* buf_ptr, void** handle);
    ace_error_t (*import_mem_handle)(void* dev, const void* handle,
                                     void** ptr, size_t* size);
    void (*release_mapped_ptr)(void* dev, void* ptr);
    ace_error_t (*alloc_managed)(void* dev, size_t size, void** ptr);
    ace_error_t (*prefetch)(void* dev, void* buf_ptr, void* target);
    /* 原生句柄触达 */
    ace_error_t (*device_native_handle)(void* dev, void** native);
    ace_error_t (*buffer_native_ptr)(void* buf_ptr, void** native);

    /* 外部内存零拷贝导入（可选；NULL = 不支持，核心层返回 NOT_SUPPORTED）。
     * wrap: 为调用方的已有内存建立后端自己的视图对象（buf->ptr 的含义按后端而定），
     * 不复制、不接管映射。wrap_caps 是 ACE_CAPF_WRAP_* 的位或，是给调用方的承诺。
     * wrap_free: 只回收视图对象；free_external=1 表示所有权转移（v1 只有 CPU）。 */
    unsigned int wrap_caps;
    ace_error_t (*wrap)(void* dev, void* external_ptr, size_t size, void** out_ptr);
    void (*wrap_free)(void* dev, void* view_ptr, int free_external);
} ace_mem_ext_ops_t;

typedef struct ace_native_ops_s {
    /* 从内存镜像/文件加载预编译模块，module_out 为后端原生模块句柄 */
    ace_error_t (*module_load)(void* dev, const void* image, size_t image_size,
                               const char* fmt, void** module_out);
    ace_error_t (*module_load_file)(void* dev, const char* path, void** module_out);
    void (*module_destroy)(void* module);
    /* 按符号名取内核函数句柄 */
    ace_error_t (*get_kernel)(void* module, const char* name, void** func_out);
    /* 在流上启动（stream 可为 NULL = 默认流） */
    ace_error_t (*launch)(void* dev, void* func, ace_launch_config_t* cfg,
                          void** args, size_t* sizes, int n, void* stream);
} ace_native_ops_t;

/* ============================================================================
 * 后端操作函数表
 * ============================================================================ */

typedef struct {
    ace_error_t (*init)(ace_backend_info_t* info);
    void (*shutdown)(ace_backend_info_t* info);

    ace_error_t (*device_count)(int* count);
    ace_error_t (*device_get)(int idx, void** dev);
    void (*device_release)(void* dev);
    ace_error_t (*device_props)(void* dev, void* props);

    ace_error_t (*mem_alloc)(void* dev, size_t size, void** ptr);
    void (*mem_free)(void* dev, void* ptr);
    ace_error_t (*mem_write)(void* dev, void* dst, const void* src, size_t size);
    ace_error_t (*mem_read)(void* dev, void* dst, const void* src, size_t size);
    /* Same-device buffer-to-buffer copy (optional; NULL falls back to staging). */
    ace_error_t (*mem_copy)(void* dev, void* dst, const void* src,
                            size_t dst_offset, size_t src_offset, size_t size);
    ace_error_t (*finish)(void* dev);  /* 同步等待 */

    /* 缓冲区切片（可选）：为已有分配建立子视图，返回后端自己的缓冲对象；
     * 释放视图走 mem_slice_free（只释放对象，不释放底层分配）。
     * OpenCL/Vulkan 的缓冲区是不透明对象，留 NULL。 */
    ace_error_t (*mem_slice)(void* dev, void* base_ptr, size_t offset, size_t size,
                             void** out_ptr);
    void (*mem_slice_free)(void* dev, void* ptr);

    /* 内核执行：后端负责编译和缓存 */
    ace_error_t (*kernel_launch)(void* dev, ace_kernel_def_t* kernel_def,
                                  ace_launch_config_t* cfg, void** args, size_t* sizes, int n);

    /* 内核在指定流上异步执行（可选；NULL 时核心层回退到 kernel_launch + 同步） */
    ace_error_t (*kernel_launch_async)(void* dev, ace_kernel_def_t* kernel_def,
                                       ace_launch_config_t* cfg, void** args, size_t* sizes,
                                       int n, void* stream);

    /* ---- 扩展操作表（ace_runtime.h；均为可选） ---- */
    const ace_stream_ops_t* streams;
    const ace_event_ops_t* events;
    const ace_graph_ops_t* graphs;
    const ace_mem_ext_ops_t* mem_ext;
    const ace_native_ops_t* native;

    /* 后端标识（用于 ace_backend_native_info） */
    ace_device_type_t device_type;
    const char* backend_name;
} ace_backend_ops_t;

/* ============================================================================
 * 后端注册宏
 * ============================================================================ */

/* 后端必须导出的函数 */
typedef ace_backend_info_t* (*ace_get_backend_fn)(void);
typedef ace_backend_ops_t* (*ace_get_ops_fn)(void);

/* 后端定义宏 - 同时导出 info 和 ops */
#define ACE_DEFINE_BACKEND(type_, name_, ops_ptr_) \
    static ace_backend_info_t _g_backend_info; \
    static ace_backend_ops_t* _g_backend_ops_ptr = NULL; \
    static int _g_backend_inited = 0; \
    ACE_BACKEND_API ace_backend_info_t* ace_get_backend(void) { \
        if (!_g_backend_inited) { \
            _g_backend_info.type = type_; \
            _g_backend_info.name = name_; \
            _g_backend_info.user_data = NULL; \
            _g_backend_ops_ptr = ops_ptr_; \
            _g_backend_inited = 1; \
        } \
        return &_g_backend_info; \
    } \
    ACE_BACKEND_API ace_backend_ops_t* ace_get_backend_ops(void) { \
        return _g_backend_ops_ptr; \
    }

#ifdef __cplusplus
}
#endif

#endif /* ACE_BACKEND_API_H */