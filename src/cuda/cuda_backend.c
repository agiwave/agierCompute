/**
 * @file cuda_backend.c
 * @brief CUDA backend entry point
 */
#include "cuda_backend.h"

#ifdef CUDA_AVAILABLE

/* Backend ops table */
static ace_backend_ops_t cuda_ops;

static void cuda_ops_init(void) {
    cuda_ops.init = cuda_init;
    cuda_ops.shutdown = cuda_shutdown;
    cuda_ops.device_count = cuda_device_count;
    cuda_ops.device_get = cuda_device_get;
    cuda_ops.device_release = cuda_device_release;
    cuda_ops.device_props = cuda_device_props;
    cuda_ops.mem_alloc = cuda_mem_alloc;
    cuda_ops.mem_free = cuda_mem_free;
    cuda_ops.mem_write = cuda_mem_write;
    cuda_ops.mem_read = cuda_mem_read;
    cuda_ops.mem_copy = cuda_mem_copy;
    cuda_ops.mem_slice = cuda_mem_slice;
    cuda_ops.mem_slice_free = cuda_mem_slice_free;
    cuda_ops.finish = cuda_finish;
    cuda_ops.kernel_launch = cuda_kernel_launch;
    cuda_ops.kernel_launch_async = cuda_kernel_launch_async;
    cuda_ops.device_type = ACE_BACKEND_DEVICE_CUDA;
    cuda_ops.backend_name = "CUDA";
    cuda_register_ext_ops(&cuda_ops);
}

void cuda_register_ext_ops(ace_backend_ops_t* ops) {
    ops->streams = cuda_get_stream_ops();
    ops->events = cuda_get_event_ops();
    ops->graphs = cuda_get_graph_ops();
    ops->mem_ext = cuda_get_mem_ext_ops();
    ops->native = cuda_get_native_ops();
    ops->kernel_launch_async = cuda_kernel_launch_async;
}

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_CUDA, "CUDA", &cuda_ops)

ACE_BACKEND_API void ace_backend_init_extra(void) {
    cuda_ops_init();
    /* 后端内置高性能内核：同名内核优先走这里，用户侧 ACE_INVOKE 不变。 */
    ace_builtin_register("CUDA", "builtin_gdn_step", cuda_builtin_gdn_step_launch);
    ace_builtin_register("CUDA", "builtin_gdn_scan", cuda_builtin_gdn_scan_launch);
    /* 同名覆盖可移植 RMSNorm：decode 时 rows=1，DSL 版只有单 lane 在跑整行 */
    ace_builtin_register("CUDA", "ace_llm_rmsnorm", cuda_builtin_rmsnorm_launch);
    /* 残差 + RMSNorm 融合：省掉一次发射与一次整行读写 */
    ace_builtin_register("CUDA", "ace_llm_resid_rmsnorm", cuda_builtin_resid_rmsnorm_launch);
    ace_builtin_register("CUDA", "ace_llm_moe_gu", cuda_builtin_moe_gu_launch);
    ace_builtin_register("CUDA", "ace_llm_moe_down", cuda_builtin_moe_down_launch);
    ace_builtin_register("CUDA", "ace_llm_kv_quantize", cuda_builtin_kvq_launch);
    ace_builtin_register("CUDA", "builtin_gemv", cuda_builtin_gemv_launch);
    ace_builtin_register("CUDA", "builtin_gemv_batch", cuda_builtin_gemv_batch_launch);
    ace_builtin_register("CUDA", "builtin_gemv_topk", cuda_builtin_gemv_topk_launch);
    ace_builtin_register("CUDA", "builtin_attention", cuda_builtin_attention_launch);
    ace_builtin_register("CUDA", "builtin_attention_sel", cuda_builtin_attention_sel_launch);
    ace_builtin_register("CUDA", "builtin_qsa_block_score", cuda_builtin_qsa_block_score_launch);
    ace_builtin_register("CUDA", "builtin_qsa_block_topk", cuda_builtin_qsa_block_topk_launch);
    ace_builtin_register("CUDA", "builtin_topk_softmax", cuda_builtin_topk_softmax_launch);
    ace_builtin_register("CUDA", "builtin_moe_route", cuda_builtin_moe_route_launch);
    ace_builtin_register("CUDA", "builtin_moe_tile_alloc", cuda_builtin_moe_tile_alloc_launch);
    ace_builtin_register("CUDA", "builtin_moe_gather", cuda_builtin_moe_gather_launch);
    ace_builtin_register("CUDA", "builtin_moe_combine", cuda_builtin_moe_combine_launch);
    ace_builtin_register("CUDA", "builtin_gemm", cuda_builtin_gemm_launch);
    ace_builtin_register("CUDA", "builtin_moe_gemm", cuda_builtin_moe_gemm_launch);
}

#else

/* CUDA SDK not available - provide stub */
static ace_backend_ops_t cuda_ops = {0};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_CUDA, "CUDA (unavailable)", &cuda_ops)

#endif /* CUDA_AVAILABLE */
