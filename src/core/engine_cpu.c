/**
 * @file engine_cpu.c
 * @brief Core bridge between ACE_KERNEL glue and the CPU backend dispatcher
 */
#include "engine_internal.h"

static ace_cpu_dispatch_impl_t g_cpu_dispatch_impl = NULL;
static ace_cpu_barrier_impl_t g_cpu_barrier_impl = NULL;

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
