/**
 * @file hip_backend.c
 * @brief HIP backend entry point
 */
#include "hip_backend.h"

#ifdef HIP_AVAILABLE

static ace_backend_ops_t hip_ops;

static void hip_ops_init(void) {
    hip_ops.init = hip_init;
    hip_ops.shutdown = hip_shutdown;
    hip_ops.device_count = hip_device_count;
    hip_ops.device_get = hip_device_get;
    hip_ops.device_release = hip_device_release;
    hip_ops.device_props = hip_device_props;
    hip_ops.mem_alloc = hip_mem_alloc;
    hip_ops.mem_free = hip_mem_free;
    hip_ops.mem_write = hip_mem_write;
    hip_ops.mem_read = hip_mem_read;
    hip_ops.mem_copy = hip_mem_copy;
    hip_ops.mem_slice = hip_mem_slice;
    hip_ops.mem_slice_free = hip_mem_slice_free;
    hip_ops.finish = hip_finish;
    hip_ops.kernel_launch = hip_kernel_launch;
    hip_ops.kernel_launch_async = hip_kernel_launch_async;
    hip_ops.device_type = ACE_BACKEND_DEVICE_HIP;
    hip_ops.backend_name = "HIP";
    hip_register_ext_ops(&hip_ops);
}

void hip_register_ext_ops(ace_backend_ops_t* ops) {
    ops->streams = hip_get_stream_ops();
    ops->events = hip_get_event_ops();
    ops->graphs = hip_get_graph_ops();
    ops->mem_ext = hip_get_mem_ext_ops();
    ops->native = hip_get_native_ops();
}

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_HIP, "HIP", &hip_ops)

ACE_BACKEND_API void ace_backend_init_extra(void) {
    hip_ops_init();
    /* 后端内置高性能内核：wave64 特化的 GDN step，用户侧 ACE_INVOKE 不变。 */
    ace_builtin_register("HIP", "builtin_gdn_step", hip_builtin_gdn_step_launch);
    ace_builtin_register("HIP", "builtin_gdn_scan", hip_builtin_gdn_scan_launch);
    /* 同名覆盖可移植 RMSNorm：decode 时 rows=1，DSL 版只有单 lane 在跑整行 */
    ace_builtin_register("HIP", "ace_llm_rmsnorm", hip_builtin_rmsnorm_launch);
    /* 残差 + RMSNorm 融合：省掉一次发射与一次整行读写 */
    ace_builtin_register("HIP", "ace_llm_resid_rmsnorm", hip_builtin_resid_rmsnorm_launch);
    /* 同名覆盖 T=1 专家 FFN 快路径（gate/up+SwiGLU、down+combine） */
    ace_builtin_register("HIP", "ace_llm_moe_gu", hip_builtin_moe_gu_launch);
    ace_builtin_register("HIP", "ace_llm_moe_down", hip_builtin_moe_down_launch);
    /* v1.40.0：K-quant（Q4_K/Q5_K/Q6_K）专家 decode，权重是 GGUF 原始块 */
    ace_builtin_register("HIP", "ace_llm_moe_gu_kq", hip_builtin_moe_gu_kq_launch);
    ace_builtin_register("HIP", "ace_llm_moe_down_kq", hip_builtin_moe_down_kq_launch);
    ace_builtin_register("HIP", "ace_llm_kv_quantize", hip_builtin_kvq_launch);
    /* 同名覆盖激活 int8 量化：DSL 版一工作项一块、标量循环，prefill 只有 19 GB/s */
    ace_builtin_register("HIP", "ace_llm_quantize_q8", hip_builtin_quantq8_launch);
    ace_builtin_register("HIP", "builtin_gemv", hip_builtin_gemv_launch);
    ace_builtin_register("HIP", "builtin_gemv_batch", hip_builtin_gemv_batch_launch);
    ace_builtin_register("HIP", "builtin_gemv_topk", hip_builtin_gemv_topk_launch);
    ace_builtin_register("HIP", "builtin_attention", hip_builtin_attention_launch);
    ace_builtin_register("HIP", "builtin_attention_sel", hip_builtin_attention_sel_launch);
    ace_builtin_register("HIP", "builtin_qsa_block_score", hip_builtin_qsa_block_score_launch);
    ace_builtin_register("HIP", "builtin_qsa_block_topk", hip_builtin_qsa_block_topk_launch);
    ace_builtin_register("HIP", "builtin_topk_softmax", hip_builtin_topk_softmax_launch);
    ace_builtin_register("HIP", "builtin_moe_route", hip_builtin_moe_route_launch);
    ace_builtin_register("HIP", "builtin_moe_tile_alloc", hip_builtin_moe_tile_alloc_launch);
    ace_builtin_register("HIP", "builtin_moe_gather", hip_builtin_moe_gather_launch);
    ace_builtin_register("HIP", "builtin_moe_combine", hip_builtin_moe_combine_launch);
    ace_builtin_register("HIP", "builtin_gemm", hip_builtin_gemm_launch);
    ace_builtin_register("HIP", "builtin_moe_gemm", hip_builtin_moe_gemm_launch);
    /* v1.41.0：prefill 专家 gate/up 融合（SwiGLU + H 量化在 epilogue） */
    ace_builtin_register("HIP", "builtin_moe_gu_sw", hip_builtin_moe_gu_sw_launch);
    /* v1.46.0：gate/up 只有这一个注册名，Q4_K 与 Q8_PACKED 都是它的参数
     * （down 走 builtin_moe_gemm 的 fmt 分派）。 */
    /* v1.49.0：T=1 decode 的两段（K 按 lane 分摊、一个 warp 出一行，0 B LDS、
     * 0 个屏障）。形状/策略名，数据格式是参数。 */
    ace_builtin_register("HIP", "builtin_moe_dec_gu", hip_builtin_moe_dec_gu_launch);
    ace_builtin_register("HIP", "builtin_moe_dec_dn", hip_builtin_moe_dec_dn_launch);
}

#else

static ace_backend_ops_t hip_ops = {0};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_HIP, "HIP (unavailable)", &hip_ops)

#endif /* HIP_AVAILABLE */
