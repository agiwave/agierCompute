/**
 * @file hip_builtin_gemm.cpp
 * @brief HIP 后端自研稠密 GEMM（builtin_gemm 稠密权重格式）
 *
 * 静态编译为 hsaco 嵌入后端库。见 src/gemm_dense_device.h。
 *   - builtin_gemm_dense_*       : 单 block 遍历整个 K
 *   - builtin_gemm_dense_split_* : split-K（M 小时提高并行度）写 float 部分和
 *   - builtin_gemm_dense_reduce_*: 归约 ksplit 段并转回 T
 */
#include "../gemm_dense_device.h"

#define ACE_GD_DENSE_ENTRY(DT, SFX)                                              \
extern "C" __global__ void __launch_bounds__(ACE_GD_THREADS, 2)                  \
builtin_gemm_dense_##SFX(int M, int N, int K, int trans_b,                       \
                         const DT* A, const DT* B, DT* C) {                      \
    ace_gemm_dense_body<DT>(M, N, K, trans_b, A, B, C);                          \
}                                                                                \
extern "C" __global__ void __launch_bounds__(ACE_GD_THREADS, 2)                  \
builtin_gemm_dense_split_##SFX(int M, int N, int K, int trans_b, int ksplit,      \
                               const DT* A, const DT* B, float* scratch) {       \
    ace_gemm_dense_split_body<DT>(M, N, K, trans_b, ksplit, A, B, scratch);      \
}                                                                                \
extern "C" __global__ void __launch_bounds__(256)                                \
builtin_gemm_dense_reduce_##SFX(int M, int N, int ksplit,                        \
                                const float* scratch, DT* C) {                   \
    ace_gemm_dense_reduce_body<DT>(M, N, ksplit, scratch, C);                    \
}

ACE_GD_DENSE_ENTRY(__half, f16)
ACE_GD_DENSE_ENTRY(float, f32)
