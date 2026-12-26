/**
 * @file hip_kernel.c
 * @brief HIP backend kernel compilation and execution
 */
#include "hip_backend.h"

#ifdef HIPRTC_AVAILABLE
#include <hip/hiprtc.h>
#endif

#ifdef HIP_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HIPRTC_AVAILABLE

static ace_error_t compile_and_cache_kernel(hip_device_t* d, ace_kernel_def_t* kernel_def,
                                             int kernel_id, int bucket, hip_kernel_t** out_kernel) {
    ace_dtype_t dtype = (ace_dtype_t)kernel_def->dtype;
    ace_dtype_t dtype2 = (ace_dtype_t)kernel_def->dtype2;
    char* hip_src = hip_translate_code(d, kernel_def->name, kernel_def->src, dtype, dtype2,
                                       (const ace_compile_config_t*)kernel_def->config);
    if (!hip_src) return ACE_ERROR_MEM;
    const char* dump_dir = getenv("ACE_DUMP_HIP_SRC");
    if (dump_dir && dump_dir[0]) {
        char dump_path[1024];
        snprintf(dump_path, sizeof(dump_path), "%s/%s.hip", dump_dir, kernel_def->name);
        FILE* df = fopen(dump_path, "w");
        if (df) { fputs(hip_src, df); fclose(df); }
    }

    hiprtcProgram prog;
    hiprtcResult res = hiprtcCreateProgram(&prog, hip_src, kernel_def->name, 0, NULL, NULL);
    if (res != HIPRTC_SUCCESS) {
        printf("[HIP] hiprtcCreateProgram failed for %s: %s\n",
               kernel_def->name, hiprtcGetErrorString(res));
        free(hip_src);
        return ACE_ERROR_COMPILE;
    }

    char arch_opt[320];
    snprintf(arch_opt, sizeof(arch_opt), "--offload-arch=%s",
             d->gcn_arch[0] ? d->gcn_arch : "native");

    char include_opt[512];
#ifdef ACE_HIP_INCLUDE_DIR
    snprintf(include_opt, sizeof(include_opt), "-I%s", ACE_HIP_INCLUDE_DIR);
#else
    snprintf(include_opt, sizeof(include_opt), "-I/opt/rocm/include");
#endif

    const char* opts[24];
    int opt_count = 0;
    const ace_compile_config_t* hcc = (const ace_compile_config_t*)kernel_def->config;
    opts[opt_count++] = arch_opt;
    opts[opt_count++] = "--std=c++17";
    /* 优化级别：默认 -O3；opt_level<=2 时显式降级 */
    opts[opt_count++] = (hcc && hcc->opt_level > 0 && hcc->opt_level <= 2) ? "-O2" : "-O3";
    opts[opt_count++] = "-mllvm";
    opts[opt_count++] = "-vectorize-slp=false";
    opts[opt_count++] = include_opt;
    opts[opt_count++] = "-D__HIP_PLATFORM_AMD__=1";
    /* 设备能力编译宏：动态编译时注入实际设备资源上限，供内核按设备特化 */
    char dev_shared_opt[96], dev_threads_opt[96], dev_cu_opt[64], dev_warp_opt[64];
    snprintf(dev_shared_opt, sizeof(dev_shared_opt), "-DACE_DEVICE_MAX_SHARED_MEMORY=%zu",
             d->props.sharedMemPerBlock > 0 ? (size_t)d->props.sharedMemPerBlock : (size_t)32768);
    snprintf(dev_threads_opt, sizeof(dev_threads_opt), "-DACE_DEVICE_MAX_THREADS=%d",
             d->max_threads > 0 ? d->max_threads : 256);
    snprintf(dev_cu_opt, sizeof(dev_cu_opt), "-DACE_DEVICE_COMPUTE_UNITS=%d",
             d->compute_units > 0 ? d->compute_units : 1);
    snprintf(dev_warp_opt, sizeof(dev_warp_opt), "-DACE_DEVICE_WARP_SIZE=%d",
             d->props.warpSize > 0 ? d->props.warpSize : 64);
    opts[opt_count++] = dev_shared_opt;
    opts[opt_count++] = dev_threads_opt;
    opts[opt_count++] = dev_cu_opt;
    opts[opt_count++] = dev_warp_opt;

    /* 每核编译配置 */
    char hip_unroll_opt[128], hip_tile_opt[128];
    if (kernel_def->config) {
        const ace_compile_config_t* cc = (const ace_compile_config_t*)kernel_def->config;
        if (cc->fast_math) opts[opt_count++] = "-ffast-math";
        if (cc->unroll > 0) {
            snprintf(hip_unroll_opt, sizeof(hip_unroll_opt), "-DACE_UNROLL=%d", cc->unroll);
            opts[opt_count++] = hip_unroll_opt;
        }
        if (cc->tile_size > 0) {
            snprintf(hip_tile_opt, sizeof(hip_tile_opt), "-DACE_TILE=%d", cc->tile_size);
            opts[opt_count++] = hip_tile_opt;
        }
    }

    res = hiprtcCompileProgram(prog, opt_count, opts);
    if (res != HIPRTC_SUCCESS) {
        size_t log_size = 0;
        hiprtcGetProgramLogSize(prog, &log_size);
        if (log_size > 1) {
            char* log = (char*)malloc(log_size);
            if (log) {
                hiprtcGetProgramLog(prog, log);
                printf("[HIP] Compile error for %s (%s):\n%s\n", kernel_def->name,
                       hip_get_type_name(d, dtype), log);
                free(log);
            }
        }
        hiprtcDestroyProgram(&prog);
        free(hip_src);
        return ACE_ERROR_COMPILE;
    }

    size_t code_size = 0;
    res = hiprtcGetCodeSize(prog, &code_size);
    if (res != HIPRTC_SUCCESS || code_size == 0) {
        printf("[HIP] hiprtcGetCodeSize failed for %s: %s\n",
               kernel_def->name, hiprtcGetErrorString(res));
        hiprtcDestroyProgram(&prog);
        free(hip_src);
        return ACE_ERROR_COMPILE;
    }

    char* code = (char*)malloc(code_size);
    if (!code) {
        hiprtcDestroyProgram(&prog);
        free(hip_src);
        return ACE_ERROR_MEM;
    }
    res = hiprtcGetCode(prog, code);
    hiprtcDestroyProgram(&prog);
    free(hip_src);
    if (res != HIPRTC_SUCCESS) {
        printf("[HIP] hiprtcGetCode failed for %s: %s\n",
               kernel_def->name, hiprtcGetErrorString(res));
        free(code);
        return ACE_ERROR_COMPILE;
    }

    hip_kernel_t* k = (hip_kernel_t*)calloc(1, sizeof(*k));
    if (!k) {
        free(code);
        return ACE_ERROR_MEM;
    }

    k->id = kernel_id;
    k->name = strdup(kernel_def->name);

    hipError_t err = hipModuleLoadData(&k->module, code);
    free(code);
    if (err != hipSuccess) {
        printf("[HIP] hipModuleLoadData failed for %s: %s\n",
               kernel_def->name, hipGetErrorString(err));
        free(k->name);
        free(k);
        return ACE_ERROR_COMPILE;
    }

    err = hipModuleGetFunction(&k->func, k->module, kernel_def->name);
    if (err != hipSuccess) {
        printf("[HIP] hipModuleGetFunction failed for %s: %s\n",
               kernel_def->name, hipGetErrorString(err));
        hipModuleUnload(k->module);
        free(k->name);
        free(k);
        return ACE_ERROR_COMPILE;
    }

    k->next = d->kernel_cache.buckets[bucket];
    d->kernel_cache.buckets[bucket] = k;
    *out_kernel = k;
    return ACE_OK;
}

#endif /* HIPRTC_AVAILABLE */

static ace_error_t hip_launch_kernel_internal(hip_device_t* d, ace_kernel_def_t* kernel_def,
                                              ace_launch_config_t* cfg, void** args,
                                              size_t* sizes, int n, hipStream_t stream) {
    if (!d || !kernel_def || !cfg) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);

    /* 自动以实际启动线程数生成 __launch_bounds__：在 gfx906 上缺省上限 1024
     * 会把 VGPR 压到 64 导致大量私有段溢出；调用方显式配置 max_threads 时优先，
     * 不同线程数的编译产物按缓存键自然区分。 */
    ace_kernel_def_t eff_def = *kernel_def;
    ace_compile_config_t auto_cfg;
    const ace_compile_config_t* given_cfg = (const ace_compile_config_t*)kernel_def->config;
    const int launch_threads = (int)(cfg->block[0] * cfg->block[1] * cfg->block[2]);
    if (launch_threads > 0 && (!given_cfg || given_cfg->max_threads <= 0)) {
        auto_cfg = given_cfg ? *given_cfg : ace_compile_default();
        auto_cfg.max_threads = launch_threads;
        eff_def.config = &auto_cfg;
    }

    int kernel_id = ace_kernel_cache_key(&eff_def);
    int bucket = kernel_id % KERNEL_CACHE_SIZE;
    hip_kernel_t* cached = d->kernel_cache.buckets[bucket];
    while (cached) {
        if (cached->id == kernel_id) {
            break;
        }
        cached = cached->next;
    }

    if (!cached) {
#ifdef HIPRTC_AVAILABLE
        ace_error_t err = compile_and_cache_kernel(d, &eff_def, kernel_id, bucket, &cached);
        if (err != ACE_OK) {
            return err;
        }
#else
        return ACE_ERROR_COMPILE;
#endif
    }

    /* 动态共享内存超过 48KB 时需为函数设置上限属性（LDS 64KB 等） */
    if (cfg->shared_mem > 48u * 1024u && cfg->shared_mem > cached->max_dyn_shared) {
        hipError_t ar = hipFuncSetAttribute(cached->func,
            hipFuncAttributeMaxDynamicSharedMemorySize, (int)cfg->shared_mem);
        if (ar != hipSuccess) {
            printf("[HIP] hipFuncSetAttribute(max dynamic shared) failed: %s\n", hipGetErrorString(ar));
            return ACE_ERROR_LAUNCH;
        }
        cached->max_dyn_shared = cfg->shared_mem;
    }

    if (n > 32) return ACE_ERROR_INVALID;
    void* kernel_args[32];
    void* ptr_values[32];

    for (int i = 0; i < n; i++) {
        if (sizes[i] <= 0) {
            hip_buffer_t* buf = (hip_buffer_t*)args[i];
            ptr_values[i] = buf ? buf->ptr : NULL;
            kernel_args[i] = &ptr_values[i];
        } else {
            kernel_args[i] = args[i];
        }
    }

    hipError_t err = hipModuleLaunchKernel(
        cached->func,
        (unsigned int)cfg->grid[0], (unsigned int)cfg->grid[1], (unsigned int)cfg->grid[2],
        (unsigned int)cfg->block[0], (unsigned int)cfg->block[1], (unsigned int)cfg->block[2],
        (unsigned int)cfg->shared_mem, stream,
        kernel_args, NULL
    );

    if (err != hipSuccess) {
        printf("[HIP] hipModuleLaunchKernel failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }

    return ACE_OK;
}

ace_error_t hip_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                              ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;

    ace_error_t err = hip_launch_kernel_internal(d, kernel_def, cfg, args, sizes, n, 0);
    if (err != ACE_OK) return err;

    err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        printf("[HIP] hipDeviceSynchronize failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

ace_error_t hip_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                    ace_launch_config_t* cfg, void** args,
                                    size_t* sizes, int n, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    return hip_launch_kernel_internal(d, kernel_def, cfg, args, sizes, n, (hipStream_t)stream);
}

#endif /* HIP_AVAILABLE */
