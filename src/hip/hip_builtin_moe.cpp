/**
 * @file hip_builtin_moe.cpp
 * @brief HIP 后端内置 MoE / INT8 GEMM 内核（构建期 hipcc 静态编译为 hsaco）
 *
 * 与 CUDA 版本共用 src/moe_device.h；入口与 CUDA 完全同名同 ABI。
 */
#include "../moe_device.h"

extern "C" __global__ void __launch_bounds__(128)
builtin_topk_softmax(int T, int E, int K, int normalize,
                     const float* logits, int* idx, float* weights) {
    ace_topk_softmax_body(T, E, K, normalize, logits, idx, weights);
}

/* v1.21.0：一个 wave 一个 token 的小 E 版（K 轮里没有块内屏障）。
 * w4 / w8 是"logit 进寄存器"的两个形状（每 lane 4 / 8 个），w 是通用版。 */
extern "C" __global__ void __launch_bounds__(64)
builtin_topk_softmax_w(int T, int E, int K, int normalize,
                       const float* logits, int* idx, float* weights) {
    ace_topk_softmax_wave_body<0>(T, E, K, normalize, logits, idx, weights);
}

extern "C" __global__ void __launch_bounds__(64)
builtin_topk_softmax_w4(int T, int E, int K, int normalize,
                        const float* logits, int* idx, float* weights) {
    ace_topk_softmax_wave_body<4>(T, E, K, normalize, logits, idx, weights);
}

extern "C" __global__ void __launch_bounds__(64)
builtin_topk_softmax_w8(int T, int E, int K, int normalize,
                        const float* logits, int* idx, float* weights) {
    ace_topk_softmax_wave_body<8>(T, E, K, normalize, logits, idx, weights);
}

/* v1.21.0：大词表两段式 top-K（见 moe_device.h 的注释）。T=1 专用。 */
extern "C" __global__ void __launch_bounds__(128)
builtin_topk_softmax_p1(int E, int K, int nblk, const float* logits,
                        float* pmax, float* psum, float* pval, int* pidx) {
    ace_topk_softmax_p1_body(E, K, nblk, logits, pmax, psum, pval, pidx);
}

extern "C" __global__ void __launch_bounds__(128)
builtin_topk_softmax_p2(int K, int nblk, int normalize, const float* pmax,
                        const float* psum, const float* pval, const int* pidx,
                        int* idx, float* weights) {
    ace_topk_softmax_p2_body(K, nblk, normalize, pmax, psum, pval, pidx, idx, weights);
}

extern "C" __global__ void __launch_bounds__(128)
builtin_moe_route(int T, int K, int E, const int* idx, int* offsets, int* slot_map) {
    ace_moe_route_body(T, K, E, idx, offsets, slot_map);
}

extern "C" __global__ void
builtin_moe_tile_alloc(int E, int TM, const int* offsets,
                       int* tile_expert, int* tile_row0, int* num_tiles) {
    ace_moe_tile_alloc_body(E, TM, offsets, tile_expert, tile_row0, num_tiles);
}

#define ACE_MOE_T_ENTRIES(DT, SFX) \
extern "C" __global__ void __launch_bounds__(128) \
builtin_moe_gather_##SFX(int Tn, int K, int D, const DT* x, const int* slot_map, \
                         const float* weights, DT* sorted_x, float* sorted_weights) { \
    ace_moe_gather_body<DT>(Tn, K, D, x, slot_map, weights, sorted_x, sorted_weights); \
} \
extern "C" __global__ void __launch_bounds__(128) \
builtin_moe_combine_##SFX(int Tn, int K, int D, const DT* sorted_y, const int* slot_map, \
                          const float* weights, DT* out) { \
    ace_moe_combine_body<DT>(Tn, K, D, sorted_y, slot_map, weights, out); \
} \
extern "C" __global__ void __launch_bounds__(128) \
builtin_gemm_##SFX(int M, int N, int K, int fmt, int afmt, \
                   const DT* x, const signed char* xq, const float* xsc, \
                   const unsigned int* w, const float* sc, DT* y) { \
    ace_gemm_body<DT>(M, N, K, fmt, afmt, x, xq, xsc, w, sc, y); \
} \
extern "C" __global__ void __launch_bounds__(128) \
builtin_moe_gemm_##SFX(int E, int N, int K, int TM, int cap, int fmt, int afmt, \
                       const int* tile_expert, const int* tile_row0, \
                       const int* offsets, const int* num_tiles, \
                       const DT* sorted_x, const signed char* sorted_xq, \
                       const float* sorted_xsc, const unsigned int* w, \
                       const float* sc, DT* sorted_y) { \
    ace_moe_gemm_body<DT>(E, N, K, TM, cap, fmt, afmt, tile_expert, tile_row0, \
                          offsets, num_tiles, sorted_x, sorted_xq, sorted_xsc, \
                          w, sc, sorted_y); \
} \
extern "C" __global__ void __launch_bounds__(128) \
builtin_moe_gemm_dec_##SFX(int E, int N, int K, int TM, int cap, int fmt, int afmt, \
                           const int* tile_expert, const int* tile_row0, \
                           const int* offsets, const int* num_tiles, \
                           const DT* sorted_x, const signed char* sorted_xq, \
                           const float* sorted_xsc, const unsigned int* w, \
                           const float* sc, DT* sorted_y) { \
    ace_moe_gemm_decode_entry<DT>(E, N, K, TM, cap, fmt, afmt, tile_expert, \
                                  tile_row0, offsets, num_tiles, sorted_x, \
                                  sorted_xq, sorted_xsc, w, sc, sorted_y); \
} \
extern "C" __global__ void __launch_bounds__(128) \
builtin_moe_gemm_dec2_##SFX(int E, int N, int K, int TM, int cap, int fmt, int afmt, \
                            const int* tile_expert, const int* tile_row0, \
                            const int* offsets, const int* num_tiles, \
                            const DT* sorted_x, const signed char* sorted_xq, \
                            const float* sorted_xsc, const unsigned int* w, \
                            const float* sc, DT* sorted_y) { \
    ace_moe_gemm_decode2_entry<DT>(E, N, K, TM, cap, fmt, afmt, tile_expert, \
                                   tile_row0, offsets, num_tiles, sorted_x, \
                                   sorted_xq, sorted_xsc, w, sc, sorted_y); \
}

ACE_MOE_T_ENTRIES(float, f32)
ACE_MOE_T_ENTRIES(__half, f16)
ACE_MOE_T_ENTRIES(ace_bf16_t, bf16)

/* v1.20.0：T=1 专家 FFN 的两段（gate/up+SwiGLU、down+combine）。
 * 与 HIP 共用 src/moe_device.h 的实现；__launch_bounds__(256) 让编译器把
 * VGPR 预算压在与内置 GEMV 相同的水平。 */
#define ACE_MOE_DEC_ENTRIES(DT, SFX) \
extern "C" __global__ void __launch_bounds__(256) \
ace_llm_moe_gu_##SFX(int Ktop, int H, int I, const DT* x, const int* idx, \
                     const unsigned int* gw, const float* gsc, \
                     const unsigned int* uw, const float* usc, DT* act) { \
    ace_moe_dec_gu_body<DT>(Ktop, H, I, x, idx, gw, gsc, uw, usc, act); \
} \
extern "C" __global__ void __launch_bounds__(256) \
ace_llm_moe_down_##SFX(int Ktop, int H, int I, const DT* act, const int* idx, \
                       const float* wt, const unsigned int* dw, const float* dsc, \
                       DT* out) { \
    ace_moe_dec_down_body<DT>(Ktop, H, I, act, idx, wt, dw, dsc, out); \
}

ACE_MOE_DEC_ENTRIES(float, f32)
ACE_MOE_DEC_ENTRIES(__half, f16)
ACE_MOE_DEC_ENTRIES(ace_bf16_t, bf16)

/* gu 的"无尾部补齐"入口（H % 8 == 0 时用，见 moe_device.h 的 TAIL 说明）。
 * 单独一个符号而不是运行时判断：那段永不执行的尾部循环让寄存器从 59 涨到
 * 63、主循环变慢 12%（MI50 40.8 → 36.7 us）。 */
#define ACE_MOE_DEC_GU_NT_ENTRIES(DT, SFX) \
extern "C" __global__ void __launch_bounds__(256) \
ace_llm_moe_gu_nt_##SFX(int Ktop, int H, int I, const DT* x, const int* idx, \
                        const unsigned int* gw, const float* gsc, \
                        const unsigned int* uw, const float* usc, DT* act) { \
    ace_moe_dec_gu_body<DT, 0>(Ktop, H, I, x, idx, gw, gsc, uw, usc, act); \
}

ACE_MOE_DEC_GU_NT_ENTRIES(float, f32)
ACE_MOE_DEC_GU_NT_ENTRIES(__half, f16)
ACE_MOE_DEC_GU_NT_ENTRIES(ace_bf16_t, bf16)

/* down 的 16 元素/lane 版本（I % 16 == 0 时用，见 ace_moe_dec_down16_body） */
extern "C" __global__ void __launch_bounds__(256)
ace_llm_moe_down16_f16(int Ktop, int H, int I, const __half* act, const int* idx,
                       const float* wt, const unsigned int* dw, const float* dsc,
                       __half* out) {
    ace_moe_dec_down16_body<__half, 8>(Ktop, H, I, act, idx, wt, dw, dsc, out);
}
extern "C" __global__ void __launch_bounds__(256)
ace_llm_moe_down16_f32(int Ktop, int H, int I, const float* act, const int* idx,
                       const float* wt, const unsigned int* dw, const float* dsc,
                       float* out) {
    ace_moe_dec_down16_body<float, 8>(Ktop, H, I, act, idx, wt, dw, dsc, out);
}

/* v1.37.0：down 的 2 行/lane 版（每个 wavefront 4 行，见 ace_moe_dec_down16x2_body）。
 * 只有 F32 激活用它：MI50 实测 Ktop=8、H=2048、I=512 时 367 GB/s，dn16 同形状
 * 261 GB/s；F16 则是 414 对 439（略慢），所以 F16 仍走 dn16。 */
extern "C" __global__ void __launch_bounds__(256)
ace_llm_moe_down16x2_f32(int Ktop, int H, int I, const float* act, const int* idx,
                         const float* wt, const unsigned int* dw, const float* dsc,
                         float* out) {
    ace_moe_dec_down16x2_body<float, 8>(Ktop, H, I, act, idx, wt, dw, dsc, out);
}

/* v1.38.0：down 的 int8 激活 + dp4a 版（见 ace_moe_dec_down16_i8_body）。
 * 激活在块首量化进 LDS，主循环用 v_dot4_i32_i8。 */
#define ACE_MOE_DEC_DN16_I8_ENTRIES(DT, SFX) \
extern "C" __global__ void __launch_bounds__(256) \
ace_llm_moe_dn16_i8_##SFX(int Ktop, int H, int I, const DT* act, const int* idx, \
                          const float* wt, const unsigned int* dw, const float* dsc, \
                          DT* out) { \
    ace_moe_dec_down16_i8_body<DT>(Ktop, H, I, act, idx, wt, dw, dsc, out); \
}

ACE_MOE_DEC_DN16_I8_ENTRIES(float, f32)
ACE_MOE_DEC_DN16_I8_ENTRIES(__half, f16)
ACE_MOE_DEC_DN16_I8_ENTRIES(ace_bf16_t, bf16)

/* v1.40.0：K-quant（Q4_K/Q5_K/Q6_K）专家 decode。权重是 GGUF 原始块，
 * 行字节数 = (K/256)*BLK_BYTES，没有单独的缩放数组（见 moe_device.h）。 */
#define ACE_MOE_DEC_KQ_ENTRIES(DT, SFX, DEC) \
extern "C" __global__ void __launch_bounds__(256) \
ace_llm_moe_gu_kq_##SFX(int fmt, int Ktop, int H, int I, const DT* x, const int* idx, \
                        const unsigned char* gw, const unsigned char* uw, DT* act) { \
    (void)fmt; \
    ace_moe_dec_gu_kq_body<DT, DEC, ACE_MOE_KQ_GU_RQ>(Ktop, H, I, x, idx, gw, uw, act); \
} \
extern "C" __global__ void __launch_bounds__(256) \
ace_llm_moe_down_kq_##SFX(int fmt, int Ktop, int H, int I, const DT* act, const int* idx, \
                          const float* wt, const unsigned char* dw, DT* out) { \
    (void)fmt; \
    ace_moe_dec_down_kq_body<DT, DEC, ACE_MOE_KQ_DOWN_RQ>(Ktop, H, I, act, idx, wt, dw, out); \
}

ACE_MOE_DEC_KQ_ENTRIES(float, q4k_f32, AceQ4KFastDec)
ACE_MOE_DEC_KQ_ENTRIES(__half, q4k_f16, AceQ4KFastDec)
ACE_MOE_DEC_KQ_ENTRIES(ace_bf16_t, q4k_bf16, AceQ4KFastDec)
ACE_MOE_DEC_KQ_ENTRIES(float, q5k_f32, AceQ5KFastDec)
ACE_MOE_DEC_KQ_ENTRIES(__half, q5k_f16, AceQ5KFastDec)
ACE_MOE_DEC_KQ_ENTRIES(ace_bf16_t, q5k_bf16, AceQ5KFastDec)
ACE_MOE_DEC_KQ_ENTRIES(float, q6k_f32, AceQ6KFastDec)
ACE_MOE_DEC_KQ_ENTRIES(__half, q6k_f16, AceQ6KFastDec)
ACE_MOE_DEC_KQ_ENTRIES(ace_bf16_t, q6k_bf16, AceQ6KFastDec)

/* v1.41.0：融合 gate/up + SwiGLU + H 量化的分组 GEMM（形态借鉴 Strata-gfx906
 * 的 i8b_kernel，见 moe_device.h 的注释）。256 线程、动态 LDS 53248 B。
 *
 * v1.46.0：注册名只有一个（builtin_moe_gu_sw），数据格式是参数（fmt + 块字节数
 * wblk_bytes）。同一注册名下按"聚合策略"分两个符号，彼此是同一份
 * ace_moe_gemm_gu_body 的编译期特化：
 *   builtin_moe_gu_sw_<dt>     —— 打包 int8：缩放是块外的 float（每 32 值一个）
 *   builtin_moe_gu_sw_aff_<dt> —— 块内仿射聚合：每个 32 值子块带 scale/min 记录
 * 分成两个符号的唯一原因是性能：把两份 tile 循环编进同一个 kernel 会让 L0 的
 * 三次中位退化 2.0%（Q8_PACKED）与 2.3%（Q4_K），超过 1% 的门槛；策略名不进
 * 数据格式词（docs/BACKEND_CONTRACT.md §4），新增块格式只会在 aff 符号里加一个
 * 解码分支，不新增名字。
 * v1.47.0：aff 符号里的块格式种类（Q4_K 144 B / Q5_K 176 B）是运行期参数 fmt，
 * 只在 stage 粒度选解码原语（ace_kq_stage32）；tile 循环、LDS 布局与 epilogue
 * 一份，格式数与内核数无关。 */
#define ACE_MOE_GU_SW_ENTRIES(DT, SFX) \
extern "C" __global__ void __launch_bounds__(256, 1) \
builtin_moe_gu_sw_##SFX(int E, int N, int K, int TM, int cap, \
                        const int* tile_expert, const int* tile_row0, \
                        const int* offsets, const int* num_tiles, \
                        const signed char* xq, const float* xsc, \
                        const unsigned int* gw, const float* gsc, \
                        const unsigned int* uw, const float* usc, \
                        signed char* hq, float* hsc, int fmt, int wblk_bytes) { \
    (void)fmt; (void)wblk_bytes; \
    ace_moe_gemm_gu_body<DT, ACE_DTYPE_Q8_PACKED>(E, N, K, TM, cap, tile_expert, \
        tile_row0, offsets, num_tiles, xq, xsc, gw, gsc, uw, usc, hq, hsc, 0, 0); \
} \
extern "C" __global__ void __launch_bounds__(256, 1) \
builtin_moe_gu_sw_aff_##SFX(int E, int N, int K, int TM, int cap, \
                            const int* tile_expert, const int* tile_row0, \
                            const int* offsets, const int* num_tiles, \
                            const signed char* xq, const float* xsc, \
                            const unsigned int* gw, const float* gsc, \
                            const unsigned int* uw, const float* usc, \
                            signed char* hq, float* hsc, int fmt, int wblk_bytes) { \
    ace_moe_gemm_gu_body<DT, ACE_DTYPE_Q4_K>(E, N, K, TM, cap, tile_expert, \
        tile_row0, offsets, num_tiles, xq, xsc, gw, gsc, uw, usc, hq, hsc, wblk_bytes, fmt); \
}

ACE_MOE_GU_SW_ENTRIES(float, f32)
ACE_MOE_GU_SW_ENTRIES(__half, f16)
ACE_MOE_GU_SW_ENTRIES(ace_bf16_t, bf16)

/* v1.43.0：原始块的 prefill 专家段（权重保持 checkpoint 原样：每 256 值一个
 * 自描述块，不再展开成 int8 + 独立缩放）。形态与 Strata-gfx906 的
 * `i8b_kernel<12,false>`（down）一致：128 行 x 128 entry tile、K 按 64 值一个
 * stage 双缓冲、激活在 LDS 里被整个 tile 共享。
 * v1.46.0：符号名改成几何名 t128（128 行 tile），不再带数据格式词；权重格式走
 * fmt 参数，本符号族的解码实例化由 moe_device.h 的模板决定。
 * v1.47.0：块格式（Q4_K/Q5_K）是运行期参数 fmt，解码原语按 stage 分派；同一个
 * 符号覆盖多种块格式，块格式数不为每种格式复制内核。 */
#define ACE_MOE_GEMM_T128_ENTRIES(DT, SFX) \
extern "C" __global__ void __launch_bounds__(256) \
builtin_moe_gemm_t128_##SFX(int E, int N, int K, int TM, int cap, int fmt, int afmt, \
                          const int* tile_expert, const int* tile_row0, \
                          const int* offsets, const int* num_tiles, \
                          const DT* sorted_x, const signed char* sorted_xq, \
                          const float* sorted_xsc, const unsigned int* w, \
                          const float* sc, DT* sorted_y) { \
    (void)afmt; (void)sorted_x; \
    ace_moe_gemm_dn_body<DT, 1>(E, N, K, TM, cap, tile_expert, tile_row0, offsets, \
                                num_tiles, sorted_xq, sorted_xsc, w, sc, sorted_y, fmt); \
}

ACE_MOE_GEMM_T128_ENTRIES(float, f32)
ACE_MOE_GEMM_T128_ENTRIES(__half, f16)
ACE_MOE_GEMM_T128_ENTRIES(ace_bf16_t, bf16)

/* v1.46.0：down 的 128 行 tile，缩放数组在块外的那种数据格式（打包 int8）。
 * 同一份 ace_moe_gemm_dn_body 的另一个编译期特化：符号名只表达形状（t128）与
 * 策略（ext = 缩放是块外的每 32 值一条记录），不带数据格式词。分两个符号而不是
 * 在内核里按 fmt 运行期分支，是因为两套取数路径编进同一个内核会让寄存器分配
 * 互相牵扯（gu 上实测 2.0~2.3% 的代价，见 builtin_moe_gu_sw 的注释）。 */
#define ACE_MOE_GEMM_T128_EXT_ENTRIES(DT, SFX) \
extern "C" __global__ void __launch_bounds__(256) \
builtin_moe_gemm_t128_ext_##SFX(int E, int N, int K, int TM, int cap, int fmt, int afmt, \
                          const int* tile_expert, const int* tile_row0, \
                          const int* offsets, const int* num_tiles, \
                          const DT* sorted_x, const signed char* sorted_xq, \
                          const float* sorted_xsc, const unsigned int* w, \
                          const float* sc, DT* sorted_y) { \
    (void)afmt; (void)sorted_x; \
    ace_moe_gemm_dn_body<DT, 0>(E, N, K, TM, cap, tile_expert, tile_row0, offsets, \
                                num_tiles, sorted_xq, sorted_xsc, w, sc, sorted_y, fmt); \
}

ACE_MOE_GEMM_T128_EXT_ENTRIES(float, f32)
ACE_MOE_GEMM_T128_EXT_ENTRIES(__half, f16)
ACE_MOE_GEMM_T128_EXT_ENTRIES(ace_bf16_t, bf16)

/* v1.49.0：T=1 decode 的"K 按 lane 分摊、一个 warp 出一行"两段（见 moe_device.h
 * 的注释）。符号名只表达形状：
 *   builtin_moe_dec_gu_w1  —— gate/up + SwiGLU，**一个 warp 出一行**（32 lane 分摊 K），
 *                             8 个 warp 一个 block，0 B LDS、0 个屏障；
 *   builtin_moe_dec_dn_w2  —— down 段同一几何，**一个 warp 出两行**（16 lane 一行）：
 *                             down 的 K 是 MoE 中间维（Qwen4 是 512 = 16 个 32 值
 *                             子块），32 lane 一行会有一半 lane 空转。
 * 数据格式是运行期参数 fmt（原始块只经 ace_kq_stage32 分派，四种块格式都在里面），
 * 块字节数由 host 从唯一表下发（与 prefill 那两个符号族同一套约定）。
 * 只是 HIP 后端的表项：CUDA 侧没有注册这两个名字，路由会回退到 prefill 形状的内核。 */
#define ACE_MOE_DEC_ROW_ENTRIES(DT, SFX) \
extern "C" __global__ void __launch_bounds__(256) \
builtin_moe_dec_gu_w1_##SFX(int rows, int E, int N, int K, int fmt, int wblk, \
                            const int* offsets, const signed char* xq, \
                            const float* xsc, const unsigned int* gw, \
                            const float* gsc, const unsigned int* uw, \
                            const float* usc, DT* h) { \
    ace_moe_dec_row_gu_body<DT, 32>(rows, E, N, K, fmt, wblk, offsets, xq, xsc, \
                                    gw, gsc, uw, usc, h); \
} \
extern "C" __global__ void __launch_bounds__(256) \
builtin_moe_dec_dn_w2_##SFX(int rows, int E, int N, int K, int fmt, int wblk, \
                            const int* offsets, const signed char* xq, \
                            const float* xsc, const unsigned int* w, \
                            const float* sc, DT* y) { \
    ace_moe_dec_row_dn_body<DT, 16>(rows, E, N, K, fmt, wblk, offsets, xq, xsc, \
                                    w, sc, y); \
}

ACE_MOE_DEC_ROW_ENTRIES(float, f32)
ACE_MOE_DEC_ROW_ENTRIES(__half, f16)
ACE_MOE_DEC_ROW_ENTRIES(ace_bf16_t, bf16)

/* decode 的 top-K 常见值是 8：把上界变成编译期常量以展开 8 次权重行加载。 */
extern "C" __global__ void __launch_bounds__(256)
ace_llm_moe_down8_f16(int Ktop, int H, int I, const __half* act, const int* idx,
                      const float* wt, const unsigned int* dw, const float* dsc,
                      __half* out) {
    ace_moe_dec_down_body<__half, 8>(Ktop, H, I, act, idx, wt, dw, dsc, out);
}
extern "C" __global__ void __launch_bounds__(256)
ace_llm_moe_down8_f32(int Ktop, int H, int I, const float* act, const int* idx,
                      const float* wt, const unsigned int* dw, const float* dsc,
                      float* out) {
    ace_moe_dec_down_body<float, 8>(Ktop, H, I, act, idx, wt, dw, dsc, out);
}
