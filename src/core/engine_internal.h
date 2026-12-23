/**
 * @file engine_internal.h
 * @brief AgierCompute engine internal header
 */
#ifndef ENGINE_INTERNAL_H
#define ENGINE_INTERNAL_H

#include "ace.h"
#include "ace_runtime.h"
#include "ace_backend_api.h"

#ifdef _WIN32
    #include <windows.h>
    #define DYNLIB         HMODULE
    #define LOAD_LIB(n)    LoadLibraryA(n)
    #define GET_SYM(h, n)  ((void*)GetProcAddress(h, n))
    #define CLOSE_LIB(h)   FreeLibrary(h)
    /* Windows 互斥锁 */
    typedef CRITICAL_SECTION ace_mutex_t;
    #define ACE_MUTEX_INIT(m)    InitializeCriticalSection(&(m))
    #define ACE_MUTEX_LOCK(m)    EnterCriticalSection(&(m))
    #define ACE_MUTEX_UNLOCK(m)  LeaveCriticalSection(&(m))
    #define ACE_MUTEX_DESTROY(m) DeleteCriticalSection(&(m))
#else
    #include <dlfcn.h>
    #include <unistd.h>
    #include <pthread.h>
    #define DYNLIB         void*
    #define LOAD_LIB(n)    dlopen(n, RTLD_NOW)
    #define GET_SYM(h, n)  dlsym(h, n)
    #define CLOSE_LIB(h)   dlclose(h)
    /* POSIX 互斥锁 */
    typedef pthread_mutex_t ace_mutex_t;
    #define ACE_MUTEX_INIT(m)    pthread_mutex_init(&(m), NULL)
    #define ACE_MUTEX_LOCK(m)    pthread_mutex_lock(&(m))
    #define ACE_MUTEX_UNLOCK(m)  pthread_mutex_unlock(&(m))
    #define ACE_MUTEX_DESTROY(m) pthread_mutex_destroy(&(m))
#endif

/* ============================================================================
 * Internal structures
 * ============================================================================ */

typedef struct backend_entry_s backend_entry_t;

struct ace_device_ {
    backend_entry_t* backend;
    void* handle;
    /* 设备级活动流（ace_set_active_stream）：非空时所有内核调用改为在该流上
     * 异步入队、不再逐次同步，调用方在需要结果时自行 ace_finish/stream_sync。
     * 逐次同步在 MI50 上每次约 10 us（与内核大小无关），decode 一个 token 有
     * 七百多次调用，是固定开销的主要来源。NULL = 默认（逐次同步）。 */
    ace_stream_t active_stream;
};

/* 流句柄（ace_stream_t）：dev + 后端原生流 */
struct ace_stream_ {
    ace_device_t dev;
    void* handle;   /* backend-native stream */
};

struct ace_buffer_ {
    ace_device_t dev;
    void* ptr;
    size_t size;
    /* 0 = ace_buffer_slice 产生的切片：句柄本身要 free，底层分配由 base 释放 */
    int owns_mem;
    struct ace_buffer_* base;   /* 切片指向的根分配（非切片为 NULL） */
    /* 1 = ace_buffer_wrap 产生的外部内存句柄：底层内存不在 ace 手里，
     * 释放走后端的 wrap_free，绝不 free/munmap 底层内存（除非 free_external） */
    int external;
    int free_external;          /* 1 = 所有权已转移给 ace（仅 CPU host 内存） */
    unsigned int flags;         /* ACE_BUF_F_* 位词（只读/地址空间） */
};

struct backend_entry_s {
    ace_backend_info_t* info;
    ace_backend_ops_t ops;
    DYNLIB handle;
    int inited;
};

/* Kernel template */
typedef struct {
    char* name;
    char* src;
    ace_cpu_launch_fn_t cpu_launch;
    ace_compile_config_t config;  /* JIT 编译配置（默认全 0） */
    int has_config;               /* 是否显式设置过配置 */
    int is_builtin;               /* 1=内置内核：只能由后端实现执行，核心不持有源码 */
} kernel_template_t;

/* 预编译内核模板（直通路径；src 为 NULL） */
typedef struct {
    char* name;
    void* module;        /* 后端原生模块句柄 */
    void* func;          /* 后端原生内核函数句柄 */
    ace_device_t dev;    /* 模块所属设备 */
} native_kernel_t;

#define MAX_NATIVE_KERNELS 256

extern native_kernel_t g_native_kernels[MAX_NATIVE_KERNELS];
extern int g_native_kernel_count;

#define MAX_TEMPLATES 256
#define MAX_BACKENDS 16

/* Global engine state */
typedef struct {
    backend_entry_t list[MAX_BACKENDS];
    int count;
    int inited;
    int auto_init_attempted;
    ace_mutex_t mutex;
    int mutex_initialized;
} engine_state_t;

extern engine_state_t g_engine;

extern kernel_template_t g_templates[MAX_TEMPLATES];
extern int g_template_count;

/* ============================================================================
 * Backend loading (engine_backend.c)
 * ============================================================================ */

void engine_load_backend(const char* path);
void engine_scan_dir(const char* dir);
void engine_auto_init(void);
backend_entry_t* engine_find_backend(ace_device_type_t type);

/* ============================================================================
 * Device management (engine_device.c)
 * ============================================================================ */

/* ============================================================================
 * Memory management (engine_memory.c)
 * ============================================================================ */

/* ============================================================================
 * Kernel management (engine_kernel.c)
 * ============================================================================ */

kernel_template_t* engine_get_template(ace_kernel_t kernel);

/* 注册内置内核句柄（只有名字，没有源码/CPU 实现；实现由各后端提供）。 */
ace_kernel_t ace_kernel_register_builtin(const char* name);

/* 尝试将内核分发到后端内置实现。stream == NULL 为同步语义，非 NULL 为
 * 后端原生流（异步提交）。handled=1 表示已由内置实现处理（返回其错误码）。 */
ace_error_t ace_engine_try_builtin(ace_device_t dev, const char* kernel_name,
                                   int is_builtin, ace_dtype_t dtype,
                                   const ace_launch_config_t* cfg,
                                   void** args, size_t* sizes, int nargs,
                                   void* stream, int* handled);

#endif /* ENGINE_INTERNAL_H */
