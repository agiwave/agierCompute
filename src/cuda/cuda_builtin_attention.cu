/**
 * @file cuda_builtin_attention.cu
 * @brief CUDA 后端内置 GQA+int8-KV 注意力内核（构建期 nvcc 静态编译为 fatbin）
 *
 * 三个 extern "C" 入口按 Q/O dtype 特化（FLOAT32/FLOAT16/BFLOAT16）。
 * 语义与 tests/test_llm_kernels.c 的 llm_attention_gqa_i8 一致，性能路径为
 * wave 级 KV 并行 + 寄存器内 online softmax + 跨 warp 合并。
 */
#include "../attention_device.h"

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

extern "C" __global__ void __launch_bounds__(128)
builtin_attention_combine_f32(int M, int H, int D, int nsplit,
                              const float* scratch, float* O) {
    ace_attention_combine_body<float>(M, H, D, nsplit, scratch, O);
}

extern "C" __global__ void __launch_bounds__(128)
builtin_attention_combine_f16(int M, int H, int D, int nsplit,
                              const float* scratch, __half* O) {
    ace_attention_combine_body<__half>(M, H, D, nsplit, scratch, O);
}

extern "C" __global__ void __launch_bounds__(128)
builtin_attention_combine_bf16(int M, int H, int D, int nsplit,
                               const float* scratch, ace_bf16_t* O) {
    ace_attention_combine_body<ace_bf16_t>(M, H, D, nsplit, scratch, O);
}
