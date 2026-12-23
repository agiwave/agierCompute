/**
 * @file opencl_backend.c
 * @brief OpenCL backend entry point
 */
#include "opencl_backend.h"

#ifdef OPENCL_AVAILABLE

/* Backend ops table */
static ace_backend_ops_t ocl_ops;

/* Runtime-extension ops registration (implemented in opencl_runtime_ext.c) */
void ocl_register_ext_ops(ace_backend_ops_t* ops);

static void ocl_ops_init(void) {
    ocl_ops.init = ocl_init;
    ocl_ops.shutdown = ocl_shutdown;
    ocl_ops.device_count = ocl_device_count;
    ocl_ops.device_get = ocl_device_get;
    ocl_ops.device_release = ocl_device_release;
    ocl_ops.device_props = ocl_device_props;
    ocl_ops.mem_alloc = ocl_mem_alloc;
    ocl_ops.mem_free = ocl_mem_free;
    ocl_ops.mem_write = ocl_mem_write;
    ocl_ops.mem_read = ocl_mem_read;
    ocl_ops.mem_copy = ocl_mem_copy;
    ocl_ops.finish = ocl_finish;
    ocl_ops.kernel_launch = ocl_kernel_launch;
    ocl_ops.device_type = (ace_device_type_t)ACE_BACKEND_DEVICE_OPENCL;
    ocl_ops.backend_name = "OpenCL";
    ocl_register_ext_ops(&ocl_ops);
}

ACE_BACKEND_API void ace_backend_init_extra(void) {
    ocl_ops_init();
    /* 后端内置内核：OpenCL 实现（S<=128 row-group DSL，S>128 通用串行）。 */
    ace_builtin_register("OpenCL", "builtin_gdn_step", ocl_builtin_gdn_step_launch);
    ace_builtin_register("OpenCL", "builtin_gdn_scan", ocl_builtin_gdn_scan_launch);
    ace_builtin_register("OpenCL", "builtin_gemv", ocl_builtin_gemv_launch);
    ace_builtin_register("OpenCL", "builtin_gemv_batch", ocl_builtin_gemv_batch_launch);
    ace_builtin_register("OpenCL", "builtin_gemv_topk", ocl_builtin_gemv_topk_launch);
    ace_builtin_register("OpenCL", "builtin_attention", ocl_builtin_attention_launch);
    ace_builtin_register("OpenCL", "builtin_attention_sel", ocl_builtin_attention_sel_launch);
    ace_builtin_register("OpenCL", "builtin_qsa_block_score", ocl_builtin_qsa_block_score_launch);
    ace_builtin_register("OpenCL", "builtin_qsa_block_topk", ocl_builtin_qsa_block_topk_launch);
    ace_builtin_register("OpenCL", "builtin_topk_softmax", ocl_builtin_topk_softmax_launch);
    ace_builtin_register("OpenCL", "builtin_moe_route", ocl_builtin_moe_route_launch);
    ace_builtin_register("OpenCL", "builtin_moe_tile_alloc", ocl_builtin_moe_tile_alloc_launch);
    ace_builtin_register("OpenCL", "builtin_moe_gather", ocl_builtin_moe_gather_launch);
    ace_builtin_register("OpenCL", "builtin_moe_combine", ocl_builtin_moe_combine_launch);
    ace_builtin_register("OpenCL", "builtin_gemm", ocl_builtin_gemm_launch);
    ace_builtin_register("OpenCL", "builtin_moe_gemm", ocl_builtin_moe_gemm_launch);
}

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_OPENCL, "OpenCL", &ocl_ops)

#else

/* OpenCL SDK not available - provide stub */
static ace_backend_ops_t ocl_ops = {0};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_OPENCL, "OpenCL (unavailable)", &ocl_ops)

#endif /* OPENCL_AVAILABLE */
