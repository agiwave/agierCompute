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

#define MAX_INVOKE_ARGS 32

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
    kernel_def.dtype2 = (int)dtype; /* ace_kernel_invoke 为单类型 1D 入口，dtype2 恒等于 dtype */
    kernel_def.cpu_launch = tmpl->cpu_launch;
    kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

    ace_launch_config_t cfg = ace_launch_1d(n, 256);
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
    kernel_def.dtype2 = (int)ace_resolve_dtype2(dtype, config);
    kernel_def.cpu_launch = tmpl->cpu_launch;
    kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

    ace_launch_config_t default_cfg = ace_launch_1d(1, 1);
    return actual_dev->backend->ops.kernel_launch(actual_dev->handle, &kernel_def,
                                            config ? config : &default_cfg,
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
