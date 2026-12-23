/**
 * @file vulkan_backend.h
 * @brief Vulkan backend internal header
 */
#ifndef VULKAN_BACKEND_H
#define VULKAN_BACKEND_H

#include "ace.h"
#include "../ace_backend_api.h"
#include "vulkan_dtype_table.h"

#ifdef VULKAN_AVAILABLE

#include <vulkan/vulkan.h>

#ifdef SHADERC_AVAILABLE
#include <shaderc/shaderc.h>
#endif

/* ============================================================================
 * Internal structures
 * ============================================================================ */

typedef struct {
    VkPhysicalDevice physical_device;
    VkDevice device;
    VkQueue queue;
    VkCommandPool cmd_pool;
    uint32_t queue_family;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;

    /* ---- Runtime extension (vulkan_runtime_ext.c) ---- */
    VkCommandPool stream_pool;            /* transient pool for streams */
    int api_version_12;                   /* physical device supports Vulkan 1.2+ */
    int has_bda;                          /* bufferDeviceAddress (device enabled) */
    int has_external_memory;              /* externalMemory (VK 1.1+) / fd export enabled */
    int has_timeline_semaphore;           /* timelineSemaphore feature available */
    VkSemaphoreType timeline_type;        /* TIMELINE or BINARY depending on has_timeline_semaphore */

    PFN_vkGetBufferDeviceAddress pfn_bda;
    PFN_vkGetMemoryFdKHR pfn_mem_fd;      /* exported via VK_KHR_external_memory_fd */
    PFN_vkGetFenceFdKHR pfn_fence_fd;     /* exported via VK_KHR_external_fence_fd */
    PFN_vkGetSemaphoreFdKHR pfn_sem_fd;   /* exported via VK_KHR_external_semaphore_fd */
} vk_device_t;

/* Unified device-buffer representation.
 *
 * Every ace buffer object (allocated via the plain mem path OR the managed
 * mem_ext path) is a vk_buffer_t. There is exactly ONE buffer type so the
 * core layer can hand the same pointer back to mem_free / native_ptr /
 * read_async without any type casting or sentinel probing.
 *
 * The `is_managed` flag lives INSIDE the struct (no out-of-bounds sentinel
 * read). `staging` is only used by managed allocations (an alias VkBuffer so
 * kernel descriptors can reference the managed VkDeviceMemory); it is
 * VK_NULL_HANDLE for plain buffers. */
typedef struct vk_buffer_s {
    VkBuffer buffer;          /* primary VkBuffer (storage/descriptor target) */
    VkDeviceMemory memory;    /* backing allocation */
    size_t size;
    void* mapped;             /* host-visible mapping (may be NULL) */
    vk_device_t* dev;
    VkBuffer staging;         /* managed-only alias buffer (VK_NULL_HANDLE otherwise) */
    int is_managed;           /* 1 when allocated via mem_ext alloc_managed */
} vk_buffer_t;

/* 每设备缓存的内核 */
typedef struct {
    int id;                /* 内核 ID (core_id * 16 + dtype) */
    char* name;
    char* src;
    VkShaderModule shader;
    VkPipeline pipeline;
    VkPipelineLayout layout;
    VkDescriptorSetLayout desc_layout;
    VkDescriptorPool desc_pool;
    VkDescriptorSet desc_set;
    int n_buffers;
    int n_scalars;
    uint32_t block[3];     /* 当前 pipeline 使用的 specialization 常量（工作组大小） */
} vk_cached_kernel_t;

#define MAX_CACHED_KERNELS 256
#define MAX_CMD_BUFFERS 16

typedef struct {
    vk_device_t* dev;
    vk_cached_kernel_t kernels[MAX_CACHED_KERNELS];
    int kernel_count;
    VkCommandBuffer cmd_buffers[MAX_CMD_BUFFERS];
    int cmd_buffer_index;
    VkFence fences[MAX_CMD_BUFFERS];
    VkSemaphore semaphores[MAX_CMD_BUFFERS];
    vk_dtype_table_t dtype_table;  /* 设备级别的类型表 */

    /* ---- Runtime extension state ---- */
    VkQueryPool timing_pool;        /* timestamp queries (VK 1.2 core / VK_EXT) */
    VkPipelineCache pipeline_cache; /* precompiled SPIR-V cache for native path */
} vk_device_internal_t;

/* ============================================================================
 * Type utilities (vulkan_type_utils.c)
 * ============================================================================ */

/* 检测设备特性 */
void vk_detect_device_features(VkPhysicalDevice physical_device, vk_device_features_t* features);

/* 检测运行时扩展能力（buffer device address / external memory / timeline
 * semaphore / Vulkan 1.2）。必须在 vkCreateDevice 之前调用。 */
void vk_ext_detect(vk_device_t* dev);

/* 设备创建后解析扩展函数指针（loader 直接导出则用之，否则降级）。 */
void vk_ext_resolve_fns(vk_device_t* dev);

/* 设备级别的类型信息访问 */
static inline const char* vk_get_type_name(const vk_device_internal_t* dev, ace_dtype_t dtype) {
    return vk_dtype_info(&dev->dtype_table, dtype)->name;
}

char* vk_translate_to_glsl(const vk_device_internal_t* dev, const char* name, const char* src, 
                           ace_dtype_t dtype, int* n_buffers, int* n_scalars);

/* ============================================================================
 * Device management (vulkan_device.c)
 * ============================================================================ */

ace_error_t vk_init(ace_backend_info_t* info);
void vk_shutdown(ace_backend_info_t* info);
ace_error_t vk_device_count(int* count);
ace_error_t vk_device_get(int idx, void** dev);
void vk_device_release(void* dev);
ace_error_t vk_device_props(void* dev, void* props);

/* ============================================================================
 * Memory management (vulkan_memory.c)
 * ============================================================================ */

ace_error_t vk_mem_alloc(void* dev, size_t size, void** ptr);
void vk_mem_free(void* dev, void* ptr);
ace_error_t vk_mem_write(void* dev, void* dst, const void* src, size_t size);
ace_error_t vk_mem_read(void* dev, void* dst, const void* src, size_t size);
ace_error_t vk_finish(void* dev);

/* ============================================================================
 * Kernel management (vulkan_kernel.c)
 * ============================================================================ */

ace_error_t vk_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                              ace_launch_config_t* cfg, void** args, size_t* sizes, int n);
/* 等待 Vulkan 流上已提交的工作（供同步执行的内置内核保持流顺序）。 */
ace_error_t vk_runtime_stream_sync(void* stream);

/* 后端内置内核入口（vulkan_builtin_kernels.c） */
ace_error_t vk_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream);
ace_error_t vk_builtin_gdn_scan_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream);
ace_error_t vk_builtin_gemv_launch(void* dev, ace_dtype_t dtype,
                                   const ace_launch_config_t* cfg,
                                   void** args, int* sizes, int nargs,
                                   void* stream);
ace_error_t vk_builtin_gemv_batch_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream);
ace_error_t vk_builtin_attention_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream);
ace_error_t vk_builtin_attention_sel_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream);
ace_error_t vk_builtin_topk_softmax_launch(void* dev, ace_dtype_t dtype,
                                           const ace_launch_config_t* cfg,
                                           void** args, int* sizes, int nargs,
                                           void* stream);
/* v1.39.0：GEMV + top-K softmax 融合（以等价两步实现） */
ace_error_t vk_builtin_gemv_topk_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream);
ace_error_t vk_builtin_qsa_block_score_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream);
ace_error_t vk_builtin_qsa_block_topk_launch(void* dev, ace_dtype_t dtype,
                                             const ace_launch_config_t* cfg,
                                             void** args, int* sizes, int nargs,
                                             void* stream);
ace_error_t vk_builtin_moe_route_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream);
ace_error_t vk_builtin_moe_tile_alloc_launch(void* dev, ace_dtype_t dtype,
                                                   const ace_launch_config_t* cfg,
                                                   void** args, int* sizes, int nargs,
                                                   void* stream);
ace_error_t vk_builtin_moe_gather_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream);
ace_error_t vk_builtin_moe_combine_launch(void* dev, ace_dtype_t dtype,
                                                const ace_launch_config_t* cfg,
                                                void** args, int* sizes, int nargs,
                                                void* stream);
ace_error_t vk_builtin_gemm_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream);
ace_error_t vk_builtin_moe_gemm_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream);

/* ============================================================================
 * Global state
 * ============================================================================ */

extern VkInstance g_vk_instance;
extern int g_vk_initialized;
#ifdef SHADERC_AVAILABLE
extern shaderc_compiler_t g_shaderc_compiler;
#endif

/* ============================================================================
 * Runtime extensions (vulkan_runtime_ext.c)
 * ============================================================================ */

/* Registration entry called from ace_backend_init_extra() */
void vk_register_ext_ops(ace_backend_ops_t* ops);

/* Shared kernel-launch helpers (implemented in vulkan_kernel.c) used by
 * both the sync path and the async extension path. */
ace_error_t vk_prepare_kernel(vk_device_internal_t* d, ace_kernel_def_t* kernel_def,
                              void** args, size_t* sizes, int n,
                              const uint32_t block[3],
                              const vk_cached_kernel_t** k_out,
                              uint8_t* push_data, size_t* push_size_out);
ace_error_t vk_record_dispatch(vk_device_internal_t* d, VkCommandBuffer cmd,
                               const vk_cached_kernel_t* k,
                               void** args, size_t* sizes, int n,
                               const uint8_t* push_data, size_t push_size);

/* ============================================================================
 * Internal utilities
 * ============================================================================ */

uint32_t vk_find_memory_type(vk_device_t* dev, uint32_t filter, VkMemoryPropertyFlags props);

#endif /* VULKAN_AVAILABLE */

#endif /* VULKAN_BACKEND_H */
