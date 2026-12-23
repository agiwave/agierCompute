/**
 * @file cuda_builtin_attention.cu
 * @brief CUDA 后端内置 GQA+int8-KV 注意力内核（构建期 nvcc 静态编译为 fatbin）
 *
 * 三个 extern "C" 入口按 Q/O dtype 特化（FLOAT32/FLOAT16/BFLOAT16）。
 * 语义与 tests/test_llm_kernels.c 的 llm_attention_gqa_i8 一致，性能路径为
 * wave 级 KV 并行 + 寄存器内 online softmax + 跨 warp 合并。
 */
#include "../attention_device.h"
/* sm_86 静态 LDS 上限 48 KB，而融合式路径要约 58 KB，CUDA 侧改走动态共享内存。 */
#define ACE_FA_DYNAMIC_SMEM 1
#include "../attention_flash_device.h"

/* 一个 block 需要申请的动态共享内存字节数（与 ACE_FA_SMEM_HALVES 一致）。 */
#define ACE_FA_SMEM_BYTES ((int)(ACE_FA_SMEM_HALVES * 2))

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_f32(int M, int N, int H, int Hkv, int D, float scale,
                      int causal, int winsz,
                      const float* Q, const signed char* Kq, const signed char* Vq,
                      const float* Ksc, const float* Vsc, float* O) {
    ace_attention_body<float>(M, N, H, Hkv, D, scale, causal, winsz,
                              Q, Kq, Vq, Ksc, Vsc, O);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_f16(int M, int N, int H, int Hkv, int D, float scale,
                      int causal, int winsz,
                      const __half* Q, const signed char* Kq, const signed char* Vq,
                      const float* Ksc, const float* Vsc, __half* O) {
    ace_attention_body<__half>(M, N, H, Hkv, D, scale, causal, winsz,
                               Q, Kq, Vq, Ksc, Vsc, O);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_bf16(int M, int N, int H, int Hkv, int D, float scale,
                       int causal, int winsz,
                       const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                       const float* Ksc, const float* Vsc, ace_bf16_t* O) {
    ace_attention_body<ace_bf16_t>(M, N, H, Hkv, D, scale, causal, winsz,
                                   Q, Kq, Vq, Ksc, Vsc, O);
}

/* ---- split-KV 路径入口（decode 低并行度场景） ---- */

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_split_f32(int M, int N, int H, int Hkv, int D, float scale,
                            int causal, int winsz,
                            const float* Q, const signed char* Kq, const signed char* Vq,
                            const float* Ksc, const float* Vsc,
                            float* scratch, int nsplit) {
    ace_attention_split_body<float>(M, N, H, Hkv, D, scale, causal, winsz,
                                    Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_split_f16(int M, int N, int H, int Hkv, int D, float scale,
                            int causal, int winsz,
                            const __half* Q, const signed char* Kq, const signed char* Vq,
                            const float* Ksc, const float* Vsc,
                            float* scratch, int nsplit) {
    ace_attention_split_body<__half>(M, N, H, Hkv, D, scale, causal, winsz,
                                     Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_split_bf16(int M, int N, int H, int Hkv, int D, float scale,
                             int causal, int winsz,
                             const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                             const float* Ksc, const float* Vsc,
                             float* scratch, int nsplit) {
    ace_attention_split_body<ace_bf16_t>(M, N, H, Hkv, D, scale, causal, winsz,
                                         Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

/* ---- 融合式（flash）路径入口（ACE_ATTN_FLASH，M>=16 的 prefill 形状）----
 * 与 HIP 共用 src/attention_flash_device.h；CUDA 侧用动态共享内存
 * （ACE_FA_SMEM_BYTES），host 端需要 cuFuncSetAttribute 放开上限。 */

#define ACE_FA_CUDA_ENTRY(NAME, TY, QT)                                        \
    extern "C" __global__ void __launch_bounds__(512)                          \
    builtin_attention_flash_##NAME(int M, int N, int H, int Hkv, int D,         \
                                   float scale, int causal, int winsz,         \
                                   const QT* Q, const signed char* Kq,         \
                                   const signed char* Vq, const float* Ksc,    \
                                   const float* Vsc, float* scratch,           \
                                   int nsplit) {                               \
        extern __shared__ __align__(16) char ace_fa_sm[];                       \
        ace_attention_flash_body<TY>(M, N, H, Hkv, D, scale, causal, winsz,     \
                                     Q, Kq, Vq, Ksc, Vsc, scratch, nsplit,     \
                                     ace_fa_sm);                               \
    }

ACE_FA_CUDA_ENTRY(f32, float, float)
ACE_FA_CUDA_ENTRY(f16, __half, __half)
ACE_FA_CUDA_ENTRY(bf16, ace_bf16_t, ace_bf16_t)

extern "C" __global__ void __launch_bounds__(256)
builtin_attention_combine_f32(int M, int H, int D, int nsplit,
                              const float* scratch, float* O) {
    ace_attention_combine_body<float>(M, H, D, nsplit, scratch, O);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_attention_combine_f16(int M, int H, int D, int nsplit,
                              const float* scratch, __half* O) {
    ace_attention_combine_body<__half>(M, H, D, nsplit, scratch, O);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_attention_combine_bf16(int M, int H, int D, int nsplit,
                               const float* scratch, ace_bf16_t* O) {
    ace_attention_combine_body<ace_bf16_t>(M, H, D, nsplit, scratch, O);
}

/* ---- 稀疏选择路径（v1.30.0，Qwen4 QSA，与 HIP 同一份模板）----
 * 一个 block 一行（m 在 grid.z），block 内 gq 个 warp 各管一个 q head，
 * 共用选择列表与 LDS tile。参数 ABI（18）：
 * (int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
 *  Q, Kq, Vq, Ksc, Vsc, int* cells, int* ncells, int sel_stride,
 *  float* scratch, int nsplit)。 */

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_sel_f32(int M, int N, int H, int Hkv, int D, float scale,
                          int causal, int winsz,
                          const float* Q, const signed char* Kq, const signed char* Vq,
                          const float* Ksc, const float* Vsc,
                          const int* cells, const int* ncells, int sel_stride,
                          float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<float, 2 * ACE_GQA_NC, 256, 1, 1, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit,
        cells, ncells, sel_stride);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_sel_f16(int M, int N, int H, int Hkv, int D, float scale,
                          int causal, int winsz,
                          const __half* Q, const signed char* Kq, const signed char* Vq,
                          const float* Ksc, const float* Vsc,
                          const int* cells, const int* ncells, int sel_stride,
                          float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<__half, 2 * ACE_GQA_NC, 256, 1, 1, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit,
        cells, ncells, sel_stride);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_sel_bf16(int M, int N, int H, int Hkv, int D, float scale,
                           int causal, int winsz,
                           const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                           const float* Ksc, const float* Vsc,
                           const int* cells, const int* ncells, int sel_stride,
                           float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<ace_bf16_t, 2 * ACE_GQA_NC, 256, 1, 1, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit,
        cells, ncells, sel_stride);
}

/* ---- 多 head 单 wave 版（v1.31.0），与 HIP 同一份模板 ---- */

#define ACE_SEL_MH_ENTRY(NAME, TYPE, NH, NW)                                   \
    extern "C" __global__ void __launch_bounds__(512)                         \
    builtin_attention_sel_mh##NH##w##NW##_##NAME(int M, int N, int H, int Hkv, \
                                                 int D, float scale,          \
                                                 int causal, int winsz,       \
                                                 const TYPE* Q,               \
                                                 const signed char* Kq,       \
                                                 const signed char* Vq,       \
                                                 const float* Ksc,            \
                                                 const float* Vsc,            \
                                                 const int* cells,            \
                                                 const int* ncells,           \
                                                 int sel_stride,              \
                                                 float* scratch, int nsplit) {\
        ace_attention_gqa_mh_tile_body<TYPE, 2 * ACE_GQA_NC, 256, NH, NW, 1>(  \
            M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc,        \
            scratch, nsplit, cells, ncells, sel_stride);                       \
    }

ACE_SEL_MH_ENTRY(f32, float, 4, 2)
ACE_SEL_MH_ENTRY(f16, __half, 4, 2)
ACE_SEL_MH_ENTRY(bf16, ace_bf16_t, 4, 2)
ACE_SEL_MH_ENTRY(f32, float, 4, 3)
ACE_SEL_MH_ENTRY(f16, __half, 4, 3)
ACE_SEL_MH_ENTRY(bf16, ace_bf16_t, 4, 3)
