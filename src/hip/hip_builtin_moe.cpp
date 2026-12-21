/**
 * @file hip_builtin_moe.cpp
 * @brief HIP 后端内置 MoE 路由 top-k softmax 内核（构建期 hipcc 静态编译为 hsaco）
 *
 * 与 CUDA 版本共用 src/moe_device.h。
 * 参数 ABI：T, E, K, normalize, logits[T,E], idx[T,K], weights[T,K]。
 */
#include "../moe_device.h"

extern "C" __global__ void __launch_bounds__(128)
builtin_topk_softmax(int T, int E, int K, int normalize,
                     const float* logits, int* idx, float* weights) {
    ace_topk_softmax_body(T, E, K, normalize, logits, idx, weights);
}
