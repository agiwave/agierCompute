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
 *       fmt 是权重格式（"数据是什么"，不是路径选择）：
 *         ACE_DTYPE_Q8_PACKED —— gw/uw [E, N, (K+3)/4]、gsc/usc [E, N, (K+31)/32]；
 *         ACE_DTYPE_Q4_K      —— gw/uw 为 [E*N, (K/256)*144] 的原始块行，
 *                                gsc/usc 不用（缩放在块内），传 NULL 即可。
 * 输出：hq[T*N]（int8）、hsc[T, N/32]（float）。rows = T。
 * tile_expert/tile_row0/offsets/num_tiles 来自 builtin_moe_tile_alloc。
 *
 * 内部按形状与后端能力选择：能融合时一次发射（builtin_moe_gu_sw，tile 128 行、
 * 权重每个 tile 只读一次、H 不落浮点中间 buffer）；行数很少（T=1 decode，见
 * ACE_MOE_DEC_ROW_MAXROWS）时走 decode 专用的一行一 warp 内核（builtin_moe_dec_gu，
 * 0 B LDS、0 个屏障，H 先落 dtype T 再量化一次），否则回退四段链路。
 * *used_fused 只用于报告实际走了哪条（基准/日志），不参与选择：
 *   0 = 四段链路，1 = prefill 形状的融合 tile 内核，2 = decode 的一行一 warp 内核。
 * 回退开关是环境变量 ACE_MOE_DEC_ROW（内部，不进 include/ace.h）：= 0 关闭
 * decode 路径，缺省启用。 */
ACE_API ace_error_t ace_moe_gu_stage(ace_device_t dev, ace_dtype_t dtype,
                             ace_dtype_t fmt,
                             int rows, int E, int N, int K, int TM, int cap,
                             ace_buffer_t tile_expert, ace_buffer_t tile_row0,
                             ace_buffer_t offsets, ace_buffer_t num_tiles,
                             ace_buffer_t xq, ace_buffer_t xsc,
                             ace_buffer_t gw, ace_buffer_t gsc,
                             ace_buffer_t uw, ace_buffer_t usc,
                             ace_buffer_t hq, ace_buffer_t hsc,
                             int* used_fused);

/* 专家 down 段：语义 = down 分组 GEMM（分组激活 int8 -> T 精度的 [rows, N]）。
 * 只有一处与公开链路不同：Q4_K 表项要让"一个 block 覆盖 128 个 entry"，tile 行数
 * 小于 128 时这里按 128 重建 tile 列表（调用方的容量够，重建只让 tile 数变少），
 * 其余格式与公开链路完全一致。 */
ACE_API ace_error_t ace_moe_down_stage(ace_device_t dev, ace_dtype_t dtype,
                             ace_dtype_t fmt,
                             int rows, int E, int N, int K, int TM, int cap,
                             ace_buffer_t tile_expert, ace_buffer_t tile_row0,
                             ace_buffer_t offsets, ace_buffer_t num_tiles,
                             ace_buffer_t xq, ace_buffer_t xsc,
                             ace_buffer_t w, ace_buffer_t sc,
                             ace_buffer_t y);

#ifdef __cplusplus
}   /* extern "C" */
#endif

#endif /* ACE_ENGINE_MOE_INTERNAL_H */
