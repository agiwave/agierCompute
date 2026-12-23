/**
 * @file hip_backend.h
 * @brief HIP backend internal header
 */
#ifndef HIP_BACKEND_H
#define HIP_BACKEND_H

#include "ace.h"
#include "../ace_backend_api.h"
#include "hip_dtype_table.h"

#ifdef HIP_AVAILABLE

#include <hip/hip_runtime.h>

/* ============================================================================
 * Internal structures
 * ============================================================================ */

#define KERNEL_CACHE_SIZE 256

typedef struct hip_kernel_s {
    int id;
    hipModule_t module;
    hipFunction_t func;
    char* name;
    struct hip_kernel_s* next;
} hip_kernel_t;

typedef struct {
    hip_kernel_t* buckets[KERNEL_CACHE_SIZE];
} hip_kernel_cache_t;

typedef struct {
    int device_id;
    hipDeviceProp_t props;
    char name[256];
    char gcn_arch[256];
    size_t total_mem;
    int compute_units;
    int max_threads;
    hip_kernel_cache_t kernel_cache;
    hip_dtype_table_t dtype_table;
} hip_device_t;

typedef struct {
    void* ptr;
    size_t size;
} hip_buffer_t;

/* ============================================================================
 * Type utilities (hip_type_utils.c)
 * ============================================================================ */

static inline const char* hip_get_type_name(const hip_device_t* dev, ace_dtype_t dtype) {
    return hip_dtype_info(&dev->dtype_table, dtype)->name;
}

char* hip_translate_code(const hip_device_t* dev, const char* name, const char* src, ace_dtype_t dtype);

/* ============================================================================
 * Device management (hip_device.c)
 * ============================================================================ */

ace_error_t hip_init(ace_backend_info_t* info);
void hip_shutdown(ace_backend_info_t* info);
ace_error_t hip_device_count(int* count);
ace_error_t hip_device_get(int idx, void** dev);
void hip_device_release(void* dev);
ace_error_t hip_device_props(void* dev, void* props);

/* ============================================================================
 * Memory management (hip_memory.c)
 * ============================================================================ */

ace_error_t hip_mem_alloc(void* dev, size_t size, void** ptr);
void hip_mem_free(void* dev, void* ptr);
ace_error_t hip_mem_write(void* dev, void* dst, const void* src, size_t size);
ace_error_t hip_mem_read(void* dev, void* dst, const void* src, size_t size);
ace_error_t hip_mem_copy(void* dev, void* dst, const void* src,
                         size_t dst_offset, size_t src_offset, size_t size);
ace_error_t hip_mem_slice(void* dev, void* base_ptr, size_t offset, size_t size,
                          void** out_ptr);
void hip_mem_slice_free(void* dev, void* ptr);
ace_error_t hip_mem_wrap(void* dev, void* external_ptr, size_t size, void** out_ptr);
void hip_mem_wrap_free(void* dev, void* ptr, int free_external);
ace_error_t hip_finish(void* dev);

/* ============================================================================
 * Kernel management (hip_kernel.c)
 * ============================================================================ */

ace_error_t hip_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                               ace_launch_config_t* cfg, void** args, size_t* sizes, int n);

/* 后端内置内核入口（由 core 的 builtin 注册表调用） */
/* RMSNorm：同名覆盖 include/ace_llm.h 的 ace_llm_rmsnorm（一块一行、块内归约） */
ace_error_t hip_builtin_rmsnorm_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream);
/* 残差 + RMSNorm 融合：同名覆盖 ace_llm_resid_rmsnorm（一块一行） */
ace_error_t hip_builtin_resid_rmsnorm_launch(void* dev, ace_dtype_t dtype,
                                             const ace_launch_config_t* cfg,
                                             void** args, int* sizes, int nargs,
                                             void* stream);
/* T=1 专家 FFN 快路径：同名覆盖 include/ace_llm.h 的 ace_llm_moe_gu /
 * ace_llm_moe_down（每 wavefront 2 行 gate/up；down 每 wavefront 1 行） */
ace_error_t hip_builtin_moe_gu_launch(void* dev, ace_dtype_t dtype,
                                      const ace_launch_config_t* cfg,
                                      void** args, int* sizes, int nargs,
                                      void* stream);
ace_error_t hip_builtin_moe_down_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream);
/* v1.40.0：K-quant（Q4_K/Q5_K/Q6_K）专家 decode，权重为 GGUF 原始块 */
ace_error_t hip_builtin_moe_gu_kq_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t hip_builtin_moe_down_kq_launch(void* dev, ace_dtype_t dtype,
                                           const ace_launch_config_t* cfg,
                                           void** args, int* sizes, int nargs,
                                           void* stream);
/* int8 KV 量化：同名覆盖 ace_llm_kv_quantize（一块处理一个 (token,head)） */
ace_error_t hip_builtin_kvq_launch(void* dev, ace_dtype_t dtype,
                                   const ace_launch_config_t* cfg,
                                   void** args, int* sizes, int nargs,
                                   void* stream);
/* 激活 int8 量化：同名覆盖 ace_llm_quantize_q8（4 lane 一个 32 元素块） */
ace_error_t hip_builtin_quantq8_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream);
ace_error_t hip_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                          void* stream);
/* 内置 GDN 多 token 扫描（一次推进 T 个 token，state 跨 token 共享） */
ace_error_t hip_builtin_gdn_scan_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream);
/* 自研稠密 GEMM（builtin_gemm 稠密权重格式）；静态 hsaco 未启用时返回错误 */
ace_error_t hip_builtin_dense_gemm_launch(void* dev, ace_dtype_t dtype,
                                          int M, int N, int K, int trans_b,
                                          void* a, void* b, void* c, void* stream);
/* 可选加速：外部 BLAS（rocBLAS）互操作，未编译进来时返回 ACE_ERROR_BACKEND */
ace_error_t hip_builtin_blas_gemm_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream);
ace_error_t hip_builtin_gemv_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                          void* stream);
ace_error_t hip_builtin_gemv_batch_launch(void* dev, ace_dtype_t dtype,
                                          const ace_launch_config_t* cfg,
                                          void** args, int* sizes, int nargs,
                                          void* stream);
/* v1.39.0：Q8_PACKED 单列 GEMV + top-K softmax 融合（不可用时内部回退两次调用） */
ace_error_t hip_builtin_gemv_topk_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t hip_builtin_attention_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                          void* stream);
ace_error_t hip_builtin_attention_sel_launch(void* dev, ace_dtype_t dtype,
                                             const ace_launch_config_t* cfg,
                                             void** args, int* sizes, int nargs,
                                             void* stream);
ace_error_t hip_builtin_qsa_block_score_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream);
ace_error_t hip_builtin_qsa_block_topk_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream);
ace_error_t hip_builtin_topk_softmax_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream);
ace_error_t hip_builtin_moe_route_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream);
ace_error_t hip_builtin_moe_tile_alloc_launch(void* dev, ace_dtype_t dtype,
                                                   const ace_launch_config_t* cfg,
                                                   void** args, int* sizes, int nargs,
                                                   void* stream);
ace_error_t hip_builtin_moe_gather_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream);
ace_error_t hip_builtin_moe_combine_launch(void* dev, ace_dtype_t dtype,
                                                const ace_launch_config_t* cfg,
                                                void** args, int* sizes, int nargs,
                                                void* stream);
ace_error_t hip_builtin_gemm_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream);
ace_error_t hip_builtin_moe_gemm_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream);
ace_error_t hip_builtin_moe_gu_sw_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream);
ace_error_t hip_builtin_moe_dec_gu_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream);
ace_error_t hip_builtin_moe_dec_dn_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream);
ace_error_t hip_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                    ace_launch_config_t* cfg, void** args,
                                    size_t* sizes, int n, void* stream);

/* ============================================================================
 * Runtime extensions (hip_runtime_ext.c)
 * ============================================================================ */

const ace_stream_ops_t* hip_get_stream_ops(void);
const ace_event_ops_t* hip_get_event_ops(void);
const ace_graph_ops_t* hip_get_graph_ops(void);
const ace_mem_ext_ops_t* hip_get_mem_ext_ops(void);
const ace_native_ops_t* hip_get_native_ops(void);
void hip_register_ext_ops(ace_backend_ops_t* ops);

#endif /* HIP_AVAILABLE */

#endif /* HIP_BACKEND_H */
