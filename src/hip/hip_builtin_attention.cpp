/**
 * @file hip_builtin_attention.cpp
 * @brief HIP 后端内置 GQA+int8-KV 注意力内核（构建期 hipcc 静态编译为 hsaco）
 *
 * 与 CUDA 版本共用 src/attention_device.h；wave 宽度自适应（gfx906 wave64
 * 时每 block 4 wave，wave32 时 8 wave），每个 lane 负责最多 4 个 D 维分量。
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
