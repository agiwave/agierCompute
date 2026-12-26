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
};

struct ace_buffer_ {
    ace_device_t dev;
    void* ptr;
    size_t size;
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

/* 2D 区间边界校验（防溢出）：[offset, offset + (height-1)*pitch + width) 落在 size 内。
 * height/width 为 0 时只要求 offset 不越界。 */
static inline int ace_2d_bounds_ok(size_t buf_size, size_t offset, size_t pitch,
                                   size_t width, size_t height) {
    if (height == 0 || width == 0) return offset <= buf_size;
    if (pitch < width) return 0;
    if (offset > buf_size || width > buf_size - offset) return 0;
    if (height == 1) return 1;
    if (pitch > (SIZE_MAX - offset - width) / (height - 1)) return 0;
    return offset + (height - 1) * pitch + width <= buf_size;
}

/* ============================================================================
 * Backend loading (engine_backend.c)
 * ============================================================================ */

void engine_ensure_mutex(void);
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

#endif /* ENGINE_INTERNAL_H */
