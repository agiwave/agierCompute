/**
 * @file engine_cpu.c
 * @brief Core bridge between ACE_KERNEL glue and the CPU backend dispatcher
 */
#include "engine_internal.h"
#include <stddef.h>

#if defined(_MSC_VER)
  #define ACE_CORE_THREAD_LOCAL __declspec(thread)
#else
  #define ACE_CORE_THREAD_LOCAL __thread
#endif

static ace_cpu_dispatch_impl_t g_cpu_dispatch_impl = NULL;
static ace_cpu_barrier_impl_t g_cpu_barrier_impl = NULL;

/* 块内共享内存分配器：每线程独立状态，由 ACE_KERNEL 生成的线程入口在
 * 每次进入内核时调用 ace_cpu_shared_begin 重置；ACE_SHARED 宏通过
 * ace_cpu_shared_alloc 以 16 字节对齐线性切分共享缓冲区。
 * 收敛到 ace_core 后，每个内核模板结构体不再各存一份 thread_local 状态。 */
static ACE_CORE_THREAD_LOCAL unsigned char* g_shared_base = NULL;
static ACE_CORE_THREAD_LOCAL size_t g_shared_offset = 0;
static ACE_CORE_THREAD_LOCAL size_t g_shared_capacity = 0;

void ace_cpu_shared_begin(void* base, size_t capacity) {
    g_shared_base = (unsigned char*)base;
    g_shared_offset = 0;
    g_shared_capacity = capacity;
}

void* ace_cpu_shared_alloc(size_t bytes) {
    size_t aligned = (g_shared_offset + 15u) & ~(size_t)15u;
    if (!g_shared_base || aligned > g_shared_capacity ||
        bytes > g_shared_capacity - aligned) return NULL;
    void* p = (void*)(g_shared_base + aligned);
    g_shared_offset = aligned + bytes;
    return p;
}

void ace_cpu_set_dispatch(ace_cpu_dispatch_impl_t fn) {
    g_cpu_dispatch_impl = fn;
}

void ace_cpu_set_barrier(ace_cpu_barrier_impl_t fn) {
    g_cpu_barrier_impl = fn;
}

void ace_cpu_barrier(void) {
    if (g_cpu_barrier_impl) g_cpu_barrier_impl();
}

ace_error_t ace_cpu_dispatch(const ace_launch_config_t* cfg, void* kernel_ctx,
                             void** args, ace_cpu_thread_fn_t thread_fn) {
    if (!cfg || !kernel_ctx || !thread_fn) return ACE_ERROR_INVALID;
    if (!g_cpu_dispatch_impl) return ACE_ERROR_BACKEND;
    return g_cpu_dispatch_impl(cfg, kernel_ctx, args, thread_fn);
}
