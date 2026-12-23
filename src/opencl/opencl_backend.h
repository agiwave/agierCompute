/**
 * @file opencl_backend.h
 * @brief OpenCL backend internal header
 */
#ifndef OPENCL_BACKEND_H
#define OPENCL_BACKEND_H

#include "ace.h"
#include "../ace_backend_api.h"
#include "opencl_dtype_table.h"

#ifdef OPENCL_AVAILABLE

#define CL_TARGET_OPENCL_VERSION 210
#include <CL/cl.h>
#include <CL/cl_ext.h>

/* ============================================================================
 * Internal structures
 * ============================================================================ */

#define KERNEL_CACHE_SIZE 256

typedef struct ocl_kernel_s {
    int id;                /* 内核 ID */
    cl_kernel kernel;
    cl_program program;
    char* name;
    struct ocl_kernel_s* next;
} ocl_kernel_t;

typedef struct {
    ocl_kernel_t* buckets[KERNEL_CACHE_SIZE];
} ocl_kernel_cache_t;

typedef struct {
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    char name[256];
    size_t total_mem;
    int compute_units;
    int max_threads;
    ocl_kernel_cache_t kernel_cache;
    ocl_dtype_table_t dtype_table;  /* 设备级别的类型表 */
} ocl_device_t;

typedef struct {
    cl_mem mem;
    size_t size;
} ocl_buffer_t;

/* Managed-memory (SVM) wrapper: allocations created via the mem_ext
 * alloc_managed op are NOT cl_mem objects. ocl_mem_free detects them by the
 * is_svm sentinel before treating the object as an ocl_buffer_t. */
typedef struct ocl_svm_wrap_s {
    void* svm_ptr;      /* raw SVM pointer */
    size_t size;
    cl_context context; /* owning context (clSVMFree is context-scoped) */
    int is_svm;         /* == 1 sentinel */
} ocl_svm_wrap_t;

/* Global platform */
extern cl_platform_id g_opencl_platform;

/* ============================================================================
 * Type utilities (opencl_type_utils.c)
 * ============================================================================ */

/* 设备级别的类型信息访问 */
static inline const char* ocl_get_type_name(const ocl_device_t* dev, ace_dtype_t dtype) {
    return ocl_dtype_info(&dev->dtype_table, dtype)->name;
}

char* ocl_translate_code(const ocl_device_t* dev, const char* name, const char* src, ace_dtype_t dtype);

/* ============================================================================
 * Device management (opencl_device.c)
 * ============================================================================ */

ace_error_t ocl_init(ace_backend_info_t* info);
void ocl_shutdown(ace_backend_info_t* info);
ace_error_t ocl_device_count(int* count);
ace_error_t ocl_device_get(int idx, void** dev);
void ocl_device_release(void* dev);
ace_error_t ocl_device_props(void* dev, void* props);

/* ============================================================================
 * Memory management (opencl_memory.c)
 * ============================================================================ */

ace_error_t ocl_mem_alloc(void* dev, size_t size, void** ptr);
void ocl_mem_free(void* dev, void* ptr);
ace_error_t ocl_mem_write(void* dev, void* dst, const void* src, size_t size);
ace_error_t ocl_mem_read(void* dev, void* dst, const void* src, size_t size);
ace_error_t ocl_mem_copy(void* dev, void* dst, const void* src,
                         size_t dst_offset, size_t src_offset, size_t size);
ace_error_t ocl_finish(void* dev);

/* ============================================================================
 * Kernel management (opencl_kernel.c)
 * ============================================================================ */

ace_error_t ocl_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                               ace_launch_config_t* cfg, void** args, size_t* sizes, int n);
/* 异步提交到指定 cl_command_queue（不 clFinish）；stream 为流队列句柄。 */
ace_error_t ocl_kernel_launch_stream(void* dev, ace_kernel_def_t* kernel_def,
                                     ace_launch_config_t* cfg, void** args, size_t* sizes,
                                     int n, void* stream);

/* 后端内置内核入口（opencl_builtin_kernels.c） */
ace_error_t ocl_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream);
ace_error_t ocl_builtin_gdn_scan_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream);
ace_error_t ocl_builtin_gemv_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream);
ace_error_t ocl_builtin_gemv_batch_launch(void* dev, ace_dtype_t dtype,
                                          const ace_launch_config_t* cfg,
                                          void** args, int* sizes, int nargs,
                                          void* stream);
ace_error_t ocl_builtin_attention_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t ocl_builtin_attention_sel_launch(void* dev, ace_dtype_t dtype,
                                             const ace_launch_config_t* cfg,
                                             void** args, int* sizes, int nargs,
                                             void* stream);
ace_error_t ocl_builtin_topk_softmax_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream);
/* v1.39.0：GEMV + top-K softmax 融合（以等价两步实现） */
ace_error_t ocl_builtin_gemv_topk_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t ocl_builtin_qsa_block_score_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream);
ace_error_t ocl_builtin_qsa_block_topk_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream);
ace_error_t ocl_builtin_moe_route_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream);
ace_error_t ocl_builtin_moe_tile_alloc_launch(void* dev, ace_dtype_t dtype,
                                                   const ace_launch_config_t* cfg,
                                                   void** args, int* sizes, int nargs,
                                                   void* stream);
ace_error_t ocl_builtin_moe_gather_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream);
ace_error_t ocl_builtin_moe_combine_launch(void* dev, ace_dtype_t dtype,
                                                const ace_launch_config_t* cfg,
                                                void** args, int* sizes, int nargs,
                                                void* stream);
ace_error_t ocl_builtin_gemm_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream);
ace_error_t ocl_builtin_moe_gemm_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream);

#endif /* OPENCL_AVAILABLE */

#endif /* OPENCL_BACKEND_H */
