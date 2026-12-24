/**
 * @file cuda_kernel.c
 * @brief CUDA backend kernel compilation and execution
 */
#include "cuda_backend.h"

#ifdef NVRTC_AVAILABLE
#include <nvrtc.h>
#endif

#ifdef CUDA_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NVRTC_AVAILABLE

static int cuda_kernel_debug_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("ACE_DEBUG_KERNEL");
        enabled = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return enabled;
}

static ace_error_t compile_and_cache_kernel(cuda_device_t* d, ace_kernel_def_t* kernel_def,
                                             int kernel_id, int bucket, cuda_kernel_t** out_kernel) {
    ace_dtype_t dtype = (ace_dtype_t)kernel_def->dtype;
    ace_dtype_t dtype2 = (ace_dtype_t)kernel_def->dtype2;
    char* cuda_src = cuda_translate_code(d, kernel_def->name, kernel_def->src, dtype, dtype2,
                                         (const ace_compile_config_t*)kernel_def->config);
    
    /* 可选调试输出：ACE_DEBUG_KERNEL=1 时打印生成的 CUDA 代码 */
    if (cuda_kernel_debug_enabled()) {
        printf("[CUDA] Generated code for %s:\n---\n%s\n---\n", kernel_def->name, cuda_src);
    }

    nvrtcProgram prog;
    nvrtcResult res = nvrtcCreateProgram(&prog, cuda_src, kernel_def->name, 0, NULL, NULL);
    if (res != NVRTC_SUCCESS) {
        free(cuda_src);
        return ACE_ERROR_COMPILE;
    }

    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "-arch=compute_%d%d", d->compute_major, d->compute_minor);

    char include_opt[512];
#ifdef ACE_CUDA_INCLUDE_DIR
    snprintf(include_opt, sizeof(include_opt), "--include-path=%s", ACE_CUDA_INCLUDE_DIR);
#elif defined(_WIN32)
    snprintf(include_opt, sizeof(include_opt), "--include-path=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/include");
#else
    snprintf(include_opt, sizeof(include_opt), "--include-path=/usr/include");
#endif

    const char* opts[40];
    int opt_count = 4;
    opts[0] = arch_opt;
    opts[1] = "-default-device";
    opts[2] = "--std=c++11";
    opts[3] = include_opt;
    /* 设备能力编译宏：动态编译时注入实际设备资源上限，供内核按设备特化 */
    char dev_shared_opt[96], dev_threads_opt[96], dev_cu_opt[64];
    snprintf(dev_shared_opt, sizeof(dev_shared_opt), "-DACE_DEVICE_MAX_SHARED_MEMORY=%zu",
             d->max_shared_memory ? d->max_shared_memory : (size_t)32768);
    snprintf(dev_threads_opt, sizeof(dev_threads_opt), "-DACE_DEVICE_MAX_THREADS=%d",
             d->max_threads > 0 ? d->max_threads : 256);
    snprintf(dev_cu_opt, sizeof(dev_cu_opt), "-DACE_DEVICE_COMPUTE_UNITS=%d",
             d->sm_count > 0 ? d->sm_count : 1);
    opts[opt_count++] = dev_shared_opt;
    opts[opt_count++] = dev_threads_opt;
    opts[opt_count++] = dev_cu_opt;
    opts[opt_count++] = "-DACE_DEVICE_WARP_SIZE=32";

    /* 每核编译配置：fast-math / 循环展开 / tile 特化宏 / 寄存器上限 */
    char unroll_opt[128], tile_opt[128], rreg_opt[64];
    if (kernel_def->config) {
        const ace_compile_config_t* cc = (const ace_compile_config_t*)kernel_def->config;
        if (cc->fast_math) opts[opt_count++] = "--use_fast_math";
        if (cc->unroll > 0) {
            snprintf(unroll_opt, sizeof(unroll_opt), "-DACE_UNROLL=%d", cc->unroll);
            opts[opt_count++] = unroll_opt;
        }
        if (cc->tile_size > 0) {
            snprintf(tile_opt, sizeof(tile_opt), "-DACE_TILE=%d", cc->tile_size);
            opts[opt_count++] = tile_opt;
        }
        if (cc->max_regs > 0) {
            snprintf(rreg_opt, sizeof(rreg_opt), "--maxrregcount=%d", cc->max_regs);
            opts[opt_count++] = rreg_opt;
        }
    }

    /* 为 FP16/BF16 启用半精度支持 */
    if (dtype == ACE_DTYPE_FLOAT16 || dtype == ACE_DTYPE_BFLOAT16) {
        opts[opt_count++] = "--fmad=true";
        opts[opt_count++] = "--use_fast_math";

        int arch_version = d->compute_major * 10 + d->compute_minor;
        if (arch_version >= 60) {
            char arch_def[64];
            snprintf(arch_def, sizeof(arch_def), "-D__CUDA_ARCH__=%d%d", d->compute_major, d->compute_minor);
            opts[opt_count++] = arch_def;
        } else if (arch_version >= 50) {
            char arch_def[64];
            snprintf(arch_def, sizeof(arch_def), "-D__CUDA_ARCH__=%d0", d->compute_major);
            opts[opt_count++] = arch_def;
        }
    }

    res = nvrtcCompileProgram(prog, opt_count, opts);
    if (res != NVRTC_SUCCESS) {
        size_t log_size;
        nvrtcGetProgramLogSize(prog, &log_size);
        char* log = (char*)malloc(log_size);
        nvrtcGetProgramLog(prog, log);
        printf("[CUDA] Compile error for %s (%s):\n%s\n", kernel_def->name,
               cuda_get_type_name(d, dtype), log);
        free(log);
        nvrtcDestroyProgram(&prog);
        free(cuda_src);
        return ACE_ERROR_COMPILE;
    }

    size_t ptx_size;
    nvrtcGetPTXSize(prog, &ptx_size);
    char* ptx = (char*)malloc(ptx_size);
    nvrtcGetPTX(prog, ptx);
    nvrtcDestroyProgram(&prog);
    free(cuda_src);

    cuda_kernel_t* k = (cuda_kernel_t*)calloc(1, sizeof(*k));
    if (!k) {
        free(ptx);
        return ACE_ERROR_MEM;
    }

    k->id = kernel_id;
    k->name = strdup(kernel_def->name);

    if (cuModuleLoadData(&k->module, ptx) != CUDA_SUCCESS) {
        free(ptx);
        free(k->name);
        free(k);
        return ACE_ERROR_COMPILE;
    }
    free(ptx);

    if (cuModuleGetFunction(&k->func, k->module, kernel_def->name) != CUDA_SUCCESS) {
        cuModuleUnload(k->module);
        free(k->name);
        free(k);
        return ACE_ERROR_COMPILE;
    }

    /* 添加到缓存 */
    k->next = d->kernel_cache.buckets[bucket];
    d->kernel_cache.buckets[bucket] = k;
    *out_kernel = k;
    return ACE_OK;
}

#endif /* NVRTC_AVAILABLE */

ace_error_t cuda_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                                ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    ace_error_t err = cuda_kernel_launch_async(dev, kernel_def, cfg, args, sizes, n, NULL);
    if (err != ACE_OK) return err;
    return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
}

ace_error_t cuda_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                      ace_launch_config_t* cfg, void** args, size_t* sizes,
                                      int n, void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;

    cuCtxSetCurrent(d->context);

    /* 查找缓存的内核（键含编译配置，避免不同特化串缓存） */
    int kernel_id = ace_kernel_cache_key(kernel_def);
    int bucket = kernel_id % KERNEL_CACHE_SIZE;
    cuda_kernel_t* cached = d->kernel_cache.buckets[bucket];
    while (cached) {
        if (cached->id == kernel_id) {
            break;
        }
        cached = cached->next;
    }

    /* 如果未缓存，编译内核 */
    if (!cached) {
#ifdef NVRTC_AVAILABLE
        ace_error_t err = compile_and_cache_kernel(d, kernel_def, kernel_id, bucket, &cached);
        if (err != ACE_OK) {
            return err;
        }
#else
        return ACE_ERROR_COMPILE;
#endif
    }

    /* 执行内核。
     * 编组契约：ace_buffer_t 的 ptr 字段存放的是后端 buffer 对象
     * （此处为 cuda_buffer_t*，内含真实 CUdeviceptr）。核心层透传该对象，
     * 由后端自行解引用取真实设备指针。
     * sizes[i] <= 0 表示该参数是 buffer 对象，否则是标量值指针。 */
    /* 动态共享内存超过 48KB 时需为函数设置上限属性，否则 cuLaunchKernel 失败 */
    if (cfg->shared_mem > 48u * 1024u && cfg->shared_mem > cached->max_dyn_shared) {
        CUresult ar = cuFuncSetAttribute(cached->func,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)cfg->shared_mem);
        if (ar != CUDA_SUCCESS) {
            printf("[CUDA] cuFuncSetAttribute(max dynamic shared) failed: %d\n", ar);
            return ACE_ERROR_LAUNCH;
        }
        cached->max_dyn_shared = cfg->shared_mem;
    }

    if (n > 32) return ACE_ERROR_INVALID;
    void* kernel_args[32];
    CUdeviceptr ptr_values[32];

    for (int i = 0; i < n; i++) {
        if (sizes && sizes[i] <= 0) {
            cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
            ptr_values[i] = buf ? buf->ptr : 0;
            kernel_args[i] = &ptr_values[i];
        } else {
            kernel_args[i] = args[i];
        }
    }

    CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
    CUresult err = cuLaunchKernel(
        cached->func,
        (unsigned int)cfg->grid[0], (unsigned int)cfg->grid[1], (unsigned int)cfg->grid[2],
        (unsigned int)cfg->block[0], (unsigned int)cfg->block[1], (unsigned int)cfg->block[2],
        (unsigned int)cfg->shared_mem, s,
        kernel_args, NULL
    );

    if (err != CUDA_SUCCESS) {
        printf("[CUDA] cuLaunchKernel failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }

    return ACE_OK;
}

#endif /* CUDA_AVAILABLE */
