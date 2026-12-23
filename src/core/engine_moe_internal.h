/**
 * @file engine_moe_internal.h
 * @brief 内部实现细节（不安装、不构成对外 API）：MoE 专家 FFN 的分段入口
 *
 * 接口边界：公开头文件（include/）只表达"跑一层 MoE 专家 FFN"，
 * 走哪条实现、tile 怎么分由库内部按张量格式与批大小判定，调用方无从选择。
 * 这里的声明只给仓库内部的工具（基准、测试）做分段计时与逐段对拍用。
 */
#ifndef ACE_ENGINE_MOE_INTERNAL_H
#define ACE_ENGINE_MOE_INTERNAL_H

#include "ace.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 专家 gate/up 段：语义 = gate 分组 GEMM + up 分组 GEMM + SwiGLU + H 的
 * 32 元素块对称 int8 量化（与 ace_llm_quantize_q8 同语义）。
 *
 * 输入：xq[T*K]、xsc[T, K/32] 为分组后的 int8 激活及其缩放（量化形式，
 *       与 T 精度形状无关，所以两条实现可以共用同一份输入与输出）；
 *       gw/uw [E, N, (K+3)/4]、gsc/usc [E, N, (K+31)/32] 为 Q8_PACKED 权重。
 * 输出：hq[T*N]（int8）、hsc[T, N/32]（float）。rows = T。
 * tile_expert/tile_row0/offsets/num_tiles 来自 builtin_moe_tile_alloc。
 *
 * 内部按形状与后端能力选择：能融合时一次发射（builtin_moe_gu_sw，tile 128 行、
 * 权重每个 tile 只读一次、H 不落浮点中间 buffer），否则回退四段链路。
 * *used_fused 只用于报告实际走了哪条（基准/日志），不参与选择。 */
ACE_API ace_error_t ace_moe_gu_stage(ace_device_t dev, ace_dtype_t dtype,
                             int rows, int E, int N, int K, int TM, int cap,
                             ace_buffer_t tile_expert, ace_buffer_t tile_row0,
                             ace_buffer_t offsets, ace_buffer_t num_tiles,
                             ace_buffer_t xq, ace_buffer_t xsc,
                             ace_buffer_t gw, ace_buffer_t gsc,
                             ace_buffer_t uw, ace_buffer_t usc,
                             ace_buffer_t hq, ace_buffer_t hsc,
                             int* used_fused);

#ifdef __cplusplus
}   /* extern "C" */
#endif

#endif /* ACE_ENGINE_MOE_INTERNAL_H */
