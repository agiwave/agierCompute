/**
 * @file engine_kernel.c
 * @brief Kernel management API
 */
#include "engine_internal.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ============================================================================
 * Configuration constants
 * ============================================================================ */

/* 内置内核注册表容量：(后端, 内核名) 条目数。当前 15 个内置内核 × 5 个后端
 * = 75 条，这里按 128 留出余量；表满时 ace_builtin_register 返回 ACE_ERROR_MEM，
 * 后注册的内核会静默缺失，所以新增内置内核时要注意这个上限。 */
#define MAX_INVOKE_ARGS 32
#define MAX_BUILTIN_KERNELS 128

/* 后端内置内核注册表：按 (后端名, 内核名) 索引。
 * 内置内核由后端在 ace_backend_init_extra() 中注册；每个内置内核在所有后端
 * 都有实现，核心只负责分发，调用方不需要也不存在查询设备支持的接口。 */
typedef struct {
    char backend[32];
    char name[64];
    ace_builtin_launch_fn_t fn;
} ace_builtin_entry_t;

static ace_builtin_entry_t g_builtins[MAX_BUILTIN_KERNELS];
static int g_builtin_count = 0;

static ace_builtin_entry_t* find_builtin(const char* backend, const char* kernel_name) {
    if (!backend || !kernel_name) return NULL;
    for (int i = 0; i < g_builtin_count; i++) {
        if (strcmp(g_builtins[i].backend, backend) == 0 &&
            strcmp(g_builtins[i].name, kernel_name) == 0) {
            return &g_builtins[i];
        }
    }
    return NULL;
}

ace_error_t ace_builtin_register(const char* backend_name,
                                 const char* kernel_name,
                                 ace_builtin_launch_fn_t fn) {
    if (!backend_name || !kernel_name || !fn) return ACE_ERROR_INVALID;
    ace_builtin_entry_t* e = find_builtin(backend_name, kernel_name);
    if (!e) {
        if (g_builtin_count >= MAX_BUILTIN_KERNELS) return ACE_ERROR_MEM;
        e = &g_builtins[g_builtin_count++];
        snprintf(e->backend, sizeof(e->backend), "%s", backend_name);
        snprintf(e->name, sizeof(e->name), "%s", kernel_name);
    }
    e->fn = fn;
    return ACE_OK;
}

/* 返回 ACE_OK 且 handled=1 表示已由后端内置实现执行；handled=0 表示这是普通
 * 用户内核，继续走原有 JIT / CPU 静态路径。内置内核（is_builtin 模板或
 * builtin_ 前缀）没有任何核心侧实现：任一后端缺少实现时直接报错，不做隐式
 * 回退，保证“定义了内置内核 => 所有后端都实现”。 */
ace_error_t ace_engine_try_builtin(ace_device_t dev, const char* kernel_name,
                                   int is_builtin,
                                   ace_dtype_t dtype, const ace_launch_config_t* cfg,
                                   void** args, size_t* sizes, int nargs,
                                   void* stream, int* handled) {
    *handled = 0;
    if (!dev || !dev->backend || !dev->backend->info) return ACE_OK;
    ace_builtin_entry_t* e = find_builtin(dev->backend->info->name, kernel_name);
    if (!e) {
        if (is_builtin || strncmp(kernel_name, "builtin_", 8) == 0) {
            fprintf(stderr, "[ACE] builtin kernel '%s' is not implemented by backend '%s'\n",
                    kernel_name, dev->backend->info->name);
            *handled = 1;
            return ACE_ERROR_BACKEND;
        }
        return ACE_OK;
    }
    int arg_sizes_i[MAX_INVOKE_ARGS];
    for (int i = 0; i < nargs; i++) arg_sizes_i[i] = (int)sizes[i];
    *handled = 1;
    return e->fn(dev->handle, dtype, cfg, args, arg_sizes_i, nargs, stream);
}

/* Global kernel templates */
kernel_template_t g_templates[MAX_TEMPLATES];
int g_template_count = 0;

/* 前置声明（set/get config 用到） */
kernel_template_t* engine_get_template(ace_kernel_t kernel);

ace_kernel_t ace_kernel_register(const char* name, const char* src) {
    return ace_kernel_register_cpu(name, src, NULL);
}

ace_kernel_t ace_kernel_register_cpu(const char* name, const char* src,
                                     ace_cpu_launch_fn_t cpu_launch) {
    if (!name || !src) return NULL;
    if (g_template_count >= MAX_TEMPLATES) return NULL;

    /* 检查是否已注册 */
    for (int i = 0; i < g_template_count; i++) {
        if (strcmp(g_templates[i].name, name) == 0) {
            if (cpu_launch) g_templates[i].cpu_launch = cpu_launch;
            return (ace_kernel_t)(intptr_t)(i + 1);
        }
    }

    g_templates[g_template_count].name = strdup(name);
    g_templates[g_template_count].src = strdup(src);
    g_templates[g_template_count].cpu_launch = cpu_launch;
    g_templates[g_template_count].config = ace_compile_default();
    g_templates[g_template_count].has_config = 0;
    g_templates[g_template_count].is_builtin = 0;
    g_template_count++;

    return (ace_kernel_t)(intptr_t)g_template_count;
}

/* 内置内核句柄：只有名字，没有核心侧源码或 CPU 实现。
 * 执行完全依赖后端通过 ace_builtin_register() 注册的高性能实现。 */
ace_kernel_t ace_kernel_register_builtin(const char* name) {
    if (!name) return NULL;
    for (int i = 0; i < g_template_count; i++) {
        if (strcmp(g_templates[i].name, name) == 0) {
            g_templates[i].is_builtin = 1;
            return (ace_kernel_t)(intptr_t)(i + 1);
        }
    }
    if (g_template_count >= MAX_TEMPLATES) return NULL;
    g_templates[g_template_count].name = strdup(name);
    g_templates[g_template_count].src = NULL;
    g_templates[g_template_count].cpu_launch = NULL;
    g_templates[g_template_count].config = ace_compile_default();
    g_templates[g_template_count].has_config = 0;
    g_templates[g_template_count].is_builtin = 1;
    g_template_count++;
    return (ace_kernel_t)(intptr_t)g_template_count;
}

ace_error_t ace_kernel_set_config(ace_kernel_t kernel,
                                  const ace_compile_config_t* config) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_INVALID;
    if (config) {
        tmpl->config = *config;
        tmpl->has_config = 1;
    } else {
        tmpl->config = ace_compile_default();
        tmpl->has_config = 0;
    }
    return ACE_OK;
}

ace_error_t ace_kernel_get_config(ace_kernel_t kernel,
                                  ace_compile_config_t* out) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl || !out) return ACE_ERROR_INVALID;
    *out = tmpl->config;
    return ACE_OK;
}

kernel_template_t* engine_get_template(ace_kernel_t kernel) {
    int idx = (int)(intptr_t)kernel - 1;
    if (idx < 0 || idx >= g_template_count) return NULL;
    return &g_templates[idx];
}

ace_error_t ace_kernel_invoke(ace_device_t dev, ace_kernel_t kernel,
                               ace_dtype_t dtype, size_t n,
                               void** args, int* sizes, int nargs) {
    if (!dev || !kernel) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.kernel_launch) {
        return ACE_ERROR_BACKEND;
    }

    /* 设备级活动流：转给异步入口（不再逐次同步）。sizes 的 0 语义保持不变
     * （<=0 表示 buffer），所以负数在这里统一收敛成 0。 */
    if (dev->active_stream && nargs >= 0 && nargs <= 32) {
        size_t async_sizes[32];
        for (int i = 0; i < nargs; i++)
            async_sizes[i] = (sizes && sizes[i] > 0) ? (size_t)sizes[i] : 0;
        return ace_kernel_invoke_async(dev, kernel, dtype, n, args, async_sizes, nargs,
                                       dev->active_stream);
    }

    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_COMPILE;

    /* 参数数量检查 */
    if (nargs < 0 || nargs > MAX_INVOKE_ARGS) {
        fprintf(stderr, "[ACE] Invalid argument count: %d\n", nargs);
        return ACE_ERROR_INVALID;
    }
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    /* 处理参数，找到第一个 buffer 所属的设备 */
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
    kernel_def.cpu_launch = tmpl->cpu_launch;
    kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

    ace_launch_config_t cfg = ace_launch_1d(n, 256);

    /* 后端内置实现优先；内置内核（is_builtin）没有核心侧回退实现。 */
    int handled = 0;
    ace_error_t builtin_err = ace_engine_try_builtin(actual_dev, tmpl->name, tmpl->is_builtin,
                                                     dtype, &cfg,
                                                     processed_args, arg_sizes, nargs,
                                                     NULL, &handled);
    if (handled) {
        if (builtin_err != ACE_OK) {
            printf("[ACE] builtin kernel failed: err=%d dtype=%d name=%s\n",
                   builtin_err, dtype, tmpl->name);
        }
        return builtin_err;
    }
    if (tmpl->is_builtin || !tmpl->src) {
        fprintf(stderr, "[ACE] builtin kernel '%s' has no backend implementation\n",
                tmpl->name);
        return ACE_ERROR_BACKEND;
    }

    ace_error_t err = actual_dev->backend->ops.kernel_launch(actual_dev->handle, &kernel_def, &cfg, processed_args, arg_sizes, nargs);
    if (err != ACE_OK) {
        printf("[ACE] kernel_launch failed: err=%d dtype=%d\n", err, dtype);
    }
    return err;
}

ace_error_t ace_kernel_launch(ace_device_t dev, ace_kernel_t kernel,
                               ace_dtype_t dtype, ace_launch_config_t* config,
                               void** args, int* sizes, int nargs) {
    if (!dev || !kernel) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.kernel_launch) {
        return ACE_ERROR_BACKEND;
    }

    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_COMPILE;

    /* 参数数量检查 */
    if (nargs < 0 || nargs > MAX_INVOKE_ARGS) {
        fprintf(stderr, "[ACE] Invalid argument count: %d\n", nargs);
        return ACE_ERROR_INVALID;
    }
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
    kernel_def.cpu_launch = tmpl->cpu_launch;
    kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

    ace_launch_config_t default_cfg = ace_launch_1d(1, 1);
    const ace_launch_config_t* use_cfg = config ? config : &default_cfg;

    int handled = 0;
    void* st = dev->active_stream ? dev->active_stream->handle : NULL;
    ace_error_t builtin_err = ace_engine_try_builtin(actual_dev, tmpl->name, tmpl->is_builtin,
                                                     dtype, use_cfg,
                                                     processed_args, arg_sizes, nargs,
                                                     st, &handled);
    if (handled) return builtin_err;
    if (tmpl->is_builtin || !tmpl->src) {
        fprintf(stderr, "[ACE] builtin kernel '%s' has no backend implementation\n",
                tmpl->name);
        return ACE_ERROR_BACKEND;
    }

    /* 活动流：DSL 内核走后端的异步入队（后端无异步实现时退回同步，语义一致） */
    if (st && actual_dev->backend->ops.kernel_launch_async) {
        return actual_dev->backend->ops.kernel_launch_async(actual_dev->handle, &kernel_def,
                                                            use_cfg, processed_args,
                                                            arg_sizes, nargs, st);
    }

    return actual_dev->backend->ops.kernel_launch(actual_dev->handle, &kernel_def,
                                            use_cfg,
                                            processed_args, arg_sizes, nargs);
}

void ace_cleanup(void) {
    /* 释放所有内核模板内存 */
    for (int i = 0; i < g_template_count; i++) {
        if (g_templates[i].name) {
            free(g_templates[i].name);
            g_templates[i].name = NULL;
        }
        if (g_templates[i].src) {
            free(g_templates[i].src);
            g_templates[i].src = NULL;
        }
        g_templates[i].cpu_launch = NULL;
    }
    g_template_count = 0;
    
    /* 关闭所有后端 */
    for (int i = 0; i < g_engine.count; i++) {
        if (g_engine.list[i].inited && g_engine.list[i].ops.shutdown) {
            g_engine.list[i].ops.shutdown(g_engine.list[i].info);
        }
        if (g_engine.list[i].handle) {
            CLOSE_LIB(g_engine.list[i].handle);
            g_engine.list[i].handle = 0;
        }
        g_engine.list[i].inited = 0;
    }
    g_engine.count = 0;
    g_engine.inited = 0;
    g_engine.auto_init_attempted = 0;
    
    printf("[ACE] Cleanup complete\n");
}
