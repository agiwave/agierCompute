/**
 * @file opencl_kernel.c
 * @brief OpenCL backend kernel compilation and execution
 */
#include "opencl_backend.h"

#ifdef OPENCL_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int ocl_kernel_debug_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("ACE_DEBUG_KERNEL");
        enabled = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return enabled;
}

/* ============================================================================
 * Kernel preparation: compile (or fetch from the per-device cache) the kernel
 * and set all arguments. args[] entries with sizes[i] <= 0 are ocl_buffer_t*.
 * Shared by the synchronous launch path below and the async launch in
 * opencl_runtime_ext.c.
 * ============================================================================ */
ace_error_t ocl_prepare_kernel(ocl_device_t* d, ace_kernel_def_t* kernel_def,
                               void** args, size_t* sizes, int n,
                               cl_kernel* kernel_out) {
    if (!d || !kernel_def || !kernel_out) return ACE_ERROR_DEVICE;

    /* 查找缓存的内核 */
    int kernel_id = ace_kernel_cache_key(kernel_def);
    int bucket = kernel_id % KERNEL_CACHE_SIZE;
    ocl_kernel_t* cached = d->kernel_cache.buckets[bucket];
    while (cached) {
        if (cached->id == kernel_id) {
            break;
        }
        cached = cached->next;
    }

    /* 如果未缓存，编译内核 */
    if (!cached) {
        ace_dtype_t dtype = (ace_dtype_t)kernel_def->dtype;
        char* translated = ocl_translate_code(d, kernel_def->name, kernel_def->src, dtype);

        /* 可选调试输出：ACE_DEBUG_KERNEL=1 时打印生成的 OpenCL 代码 */
        if (ocl_kernel_debug_enabled()) {
            printf("[OpenCL] Generated code for %s:\n---\n%s\n---\n", kernel_def->name, translated);
            fflush(stdout);
        }

        cl_int err;
        const char* srcs[1] = { translated };
        size_t lens[1] = { strlen(translated) };

        cl_program prog = clCreateProgramWithSource(d->context, 1, srcs, lens, &err);
        if (err != CL_SUCCESS) {
            free(translated);
            return ACE_ERROR_COMPILE;
        }

        char build_opts[256];
        ace_ocl_build_options(kernel_def, build_opts, sizeof(build_opts));
        const char* opts_ptr = build_opts[0] ? build_opts : NULL;
        err = clBuildProgram(prog, 1, &d->device, opts_ptr, NULL, NULL);
        if (err != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(prog, d->device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
            char* log = NULL;
            if (log_size > 0) {
                log = (char*)malloc(log_size);
            }
            if (log) {
                clGetProgramBuildInfo(prog, d->device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
            }
            printf("[OpenCL] Compile error for %s (%s):\n%s\n", kernel_def->name,
                   ocl_get_type_name(d, dtype), log ? log : "(no log)");
            free(log);
            clReleaseProgram(prog);
            free(translated);
            return ACE_ERROR_COMPILE;
        }

        cl_kernel krn = clCreateKernel(prog, kernel_def->name, &err);
        free(translated);

        if (err != CL_SUCCESS) {
            clReleaseProgram(prog);
            return ACE_ERROR_COMPILE;
        }

        /* 创建缓存条目 */
        ocl_kernel_t* k = (ocl_kernel_t*)calloc(1, sizeof(*k));
        if (!k) { clReleaseProgram(prog); return ACE_ERROR_MEM; }
        k->id = kernel_id;
        k->name = strdup(kernel_def->name);
        k->kernel = krn;
        k->program = prog;

        /* 添加到缓存 */
        k->next = d->kernel_cache.buckets[bucket];
        d->kernel_cache.buckets[bucket] = k;
        cached = k;
    }

    /* 设置参数 */
    cl_int err = CL_SUCCESS;
    for (int i = 0; i < n; i++) {
        cl_int arg_err;
        if (sizes[i] <= 0) {
            ocl_buffer_t* buf = (ocl_buffer_t*)args[i];
            if (!buf || !buf->mem) {
                return ACE_ERROR_LAUNCH;
            }
            arg_err = clSetKernelArg(cached->kernel, i, sizeof(cl_mem), &buf->mem);
        } else {
            /* 根据参数大小传递正确的值 */
            arg_err = clSetKernelArg(cached->kernel, i, sizes[i], args[i]);
        }
        if (arg_err != CL_SUCCESS) {
            err = arg_err;
            break;
        }
    }
    if (err != CL_SUCCESS) return ACE_ERROR_LAUNCH;

    *kernel_out = cached->kernel;
    return ACE_OK;
}

ace_error_t ocl_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                               ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !d->queue) return ACE_ERROR_LAUNCH;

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

    cl_int cerr = clEnqueueNDRangeKernel(d->queue, k, 3, NULL, global, local, 0, NULL, NULL);

    /* 同步等待内核执行完成，确保与 CUDA 后端行为一致 */
    if (cerr == CL_SUCCESS) {
        cerr = clFinish(d->queue);
    }

    return (cerr == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* 异步提交到指定流队列（stream 为 cl_command_queue，不 clFinish）。
 * 供内置内核的 stream 路径复用，与 ocl_kernel_launch 共用编译/参数缓存。 */
ace_error_t ocl_kernel_launch_stream(void* dev, ace_kernel_def_t* kernel_def,
                                     ace_launch_config_t* cfg, void** args, size_t* sizes,
                                     int n, void* stream) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !stream) return ACE_ERROR_INVALID;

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

    cl_int cerr = clEnqueueNDRangeKernel((cl_command_queue)stream, k, 3, NULL,
                                         global, local, 0, NULL, NULL);
    return (cerr == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* OPENCL_AVAILABLE */