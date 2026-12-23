/**
 * @file cuda_backend.h
 * @brief CUDA backend internal header
 */
#ifndef CUDA_BACKEND_H
#define CUDA_BACKEND_H

#include "ace.h"
#include "../ace_backend_api.h"
#include "cuda_dtype_table.h"

#ifdef CUDA_AVAILABLE

#include <cuda.h>

/* ============================================================================
 * Internal structures
 * ============================================================================ */

#define KERNEL_CACHE_SIZE 256

typedef struct cuda_kernel_s {
    int id;                /* 内核 ID */
    CUmodule module;
    CUfunction func;
    char* name;
    struct cuda_kernel_s* next;  /* 哈希表链式处理 */
} cuda_kernel_t;

typedef struct {
    cuda_kernel_t* buckets[KERNEL_CACHE_SIZE];
} cuda_kernel_cache_t;

typedef struct {
    CUdevice device;
    CUcontext context;
    char name[256];
    size_t total_mem;
    int sm_count;
    int max_threads;
    int compute_major;
    int compute_minor;
    cuda_kernel_cache_t kernel_cache;
    cuda_dtype_table_t dtype_table;  /* 设备级别的类型表 */
} cuda_device_t;

typedef struct {
    CUdeviceptr ptr;
    size_t size;
} cuda_buffer_t;

/* ============================================================================
 * Type utilities (cuda_type_utils.c)
 * ============================================================================ */

/* 设备级别的类型信息访问 */
static inline const char* cuda_get_type_name(const cuda_device_t* dev, ace_dtype_t dtype) {
    return cuda_dtype_info(&dev->dtype_table, dtype)->name;
}

char* cuda_translate_code(const cuda_device_t* dev, const char* name, const char* src, ace_dtype_t dtype);

/* ============================================================================
 * Device management (cuda_device.c)
 * ============================================================================ */

ace_error_t cuda_init(ace_backend_info_t* info);
void cuda_shutdown(ace_backend_info_t* info);
ace_error_t cuda_device_count(int* count);
ace_error_t cuda_device_get(int idx, void** dev);
void cuda_device_release(void* dev);
ace_error_t cuda_device_props(void* dev, void* props);

/* ============================================================================
 * Memory management (cuda_memory.c)
 * ============================================================================ */

ace_error_t cuda_mem_alloc(void* dev, size_t size, void** ptr);
void cuda_mem_free(void* dev, void* ptr);
ace_error_t cuda_mem_write(void* dev, void* dst, const void* src, size_t size);
ace_error_t cuda_mem_read(void* dev, void* dst, const void* src, size_t size);
ace_error_t cuda_mem_copy(void* dev, void* dst, const void* src,
                          size_t dst_offset, size_t src_offset, size_t size);
ace_error_t cuda_mem_slice(void* dev, void* base_ptr, size_t offset, size_t size,
                           void** out_ptr);
void cuda_mem_slice_free(void* dev, void* ptr);
ace_error_t cuda_mem_wrap(void* dev, void* external_ptr, size_t size, void** out_ptr);
void cuda_mem_wrap_free(void* dev, void* ptr, int free_external);
ace_error_t cuda_finish(void* dev);

/* ============================================================================
 * Kernel management (cuda_kernel.c)
 * ============================================================================ */

ace_error_t cuda_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                                ace_launch_config_t* cfg, void** args, size_t* sizes, int n);

/* 后端内置内核入口（由 core 的 builtin 注册表调用） */
/* RMSNorm：同名覆盖 include/ace_llm.h 的 ace_llm_rmsnorm（一块一行、块内归约） */
ace_error_t cuda_builtin_rmsnorm_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream);
/* 残差 + RMSNorm 融合：同名覆盖 ace_llm_resid_rmsnorm（一块一行） */
ace_error_t cuda_builtin_resid_rmsnorm_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream);
/* T=1 专家 FFN 快路径：同名覆盖 include/ace_llm.h 的 ace_llm_moe_gu /
 * ace_llm_moe_down（与 HIP 共用 ACE_BUILTIN_MOE_GU_SRC / _DOWN_SRC） */
ace_error_t cuda_builtin_moe_gu_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream);
ace_error_t cuda_builtin_moe_down_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream);
/* int8 KV 量化：同名覆盖 ace_llm_kv_quantize（与 HIP 共用源码） */
ace_error_t cuda_builtin_kvq_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream);
ace_error_t cuda_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t cuda_builtin_gdn_scan_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t cuda_builtin_gemv_launch(void* dev, ace_dtype_t dtype,
                                     const ace_launch_config_t* cfg,
                                     void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t cuda_builtin_gemv_batch_launch(void* dev, ace_dtype_t dtype,
                                           const ace_launch_config_t* cfg,
                                           void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t cuda_builtin_attention_launch(void* dev, ace_dtype_t dtype,
                                          const ace_launch_config_t* cfg,
                                          void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t cuda_builtin_attention_sel_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream);
ace_error_t cuda_builtin_topk_softmax_launch(void* dev, ace_dtype_t dtype,
                                             const ace_launch_config_t* cfg,
                                             void** args, int* sizes, int nargs,
                                             void* stream);
/* v1.39.0：GEMV + top-K softmax 融合（以等价两步实现） */
ace_error_t cuda_builtin_gemv_topk_launch(void* dev, ace_dtype_t dtype,
                                          const ace_launch_config_t* cfg,
                                          void** args, int* sizes, int nargs,
                                          void* stream);
ace_error_t cuda_builtin_qsa_block_score_launch(void* dev, ace_dtype_t dtype,
                                                const ace_launch_config_t* cfg,
                                                void** args, int* sizes, int nargs,
                                                void* stream);
ace_error_t cuda_builtin_qsa_block_topk_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream);
ace_error_t cuda_builtin_moe_route_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream);
ace_error_t cuda_builtin_moe_tile_alloc_launch(void* dev, ace_dtype_t dtype,
                                                   const ace_launch_config_t* cfg,
                                                   void** args, int* sizes, int nargs,
                                                   void* stream);
ace_error_t cuda_builtin_moe_gather_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream);
ace_error_t cuda_builtin_moe_combine_launch(void* dev, ace_dtype_t dtype,
                                                const ace_launch_config_t* cfg,
                                                void** args, int* sizes, int nargs,
                                                void* stream);
ace_error_t cuda_builtin_gemm_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream);
ace_error_t cuda_builtin_moe_gemm_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream);
ace_error_t cuda_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                      ace_launch_config_t* cfg, void** args, size_t* sizes,
                                      int n, void* stream);
void cuda_register_ext_ops(ace_backend_ops_t* ops);

/* ============================================================================
 * Runtime extensions (cuda_runtime_ext.c)
 * ============================================================================ */

const ace_stream_ops_t* cuda_get_stream_ops(void);
const ace_event_ops_t* cuda_get_event_ops(void);
const ace_graph_ops_t* cuda_get_graph_ops(void);
const ace_mem_ext_ops_t* cuda_get_mem_ext_ops(void);
const ace_native_ops_t* cuda_get_native_ops(void);

#endif /* CUDA_AVAILABLE */

#endif /* CUDA_BACKEND_H */
