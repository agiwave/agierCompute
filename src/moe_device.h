/**
 * @file moe_device.h
 * @brief CUDA/HIP 共用的内置 MoE 路由 top-k softmax 设备端实现
 *
 * 由 cuda_builtin_moe.cu / hip_builtin_moe.cpp 在构建期静态编译为
 * fatbin / hsaco 并嵌入后端库，运行时不经过 NVRTC / HIPRTC。
 *
 * 语义（每 token 一行 logits[T, E] -> idx[T, K], weights[T, K]）：
 *   - 对 E 个 logits 做数值稳定 softmax：p_e = exp(x_e - max) / sum
 *   - 取 top-K（按 score 降序；同分时较小的专家下标优先）
 *   - weights 为选中专家的 softmax 概率；normalize != 0 时在 top-K 内重新
 *     归一化使权重和为 1（Qwen MoE 路由惯例）
 *
 * 并行几何：一个 block 负责一个 token，block = 128 线程。
 *   1) 块内 max 归约；
 *   2) 块内 sum(exp) 归约；
 *   3) K 轮块内 argmax 归约（每轮排除已选中的 (value, index)），选出 top-K；
 *   4) 可选对 top-K 权重重新归一化。
 * E 任意（线程按 stride=128 扫描），K <= E。
 */
#ifndef ACE_MOE_DEVICE_H
#define ACE_MOE_DEVICE_H

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

__device__ __forceinline__ void ace_topk_softmax_body(
    int T, int E, int K, int normalize,
    const float* logits, int* idx, float* weights) {
    int t = (int)blockIdx.x;
    if (t >= T) return;
    int lid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    const float* row = logits + (size_t)t * (size_t)E;
    int* irow = idx + (size_t)t * (size_t)K;
    float* wrow = weights + (size_t)t * (size_t)K;

    __shared__ float sh_val[256];
    __shared__ int sh_idx[256];

    /* 1) max over all experts */
    float lmax = -3.402823466e+38f;
    for (int e = lid; e < E; e += bdim) {
        float v = row[e];
        if (v > lmax) lmax = v;
    }
    sh_val[lid] = lmax;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            float o = sh_val[lid + s];
            if (o > sh_val[lid]) sh_val[lid] = o;
        }
        __syncthreads();
    }
    float gmax = sh_val[0];

    /* 2) sum of exp(logit - gmax) */
    float lsum = 0.0f;
    for (int e = lid; e < E; e += bdim) lsum += expf(row[e] - gmax);
    sh_val[lid] = lsum;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (lid < s) sh_val[lid] += sh_val[lid + s];
        __syncthreads();
    }
    float denom = sh_val[0];
    float inv_den = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    /* 3) top-K selection: K 轮块内 argmax，排除已选中的 (value, index)。 */
    float prev_v = 3.402823466e+38f;
    int prev_e = -1;
    for (int k = 0; k < K; k++) {
        float bv = -3.402823466e+38f;
        int be = 0x7fffffff;
        for (int e = lid; e < E; e += bdim) {
            float v = row[e];
            int avail = (v < prev_v) || (v == prev_v && e > prev_e);
            if (!avail) continue;
            if (v > bv || (v == bv && e < be)) { bv = v; be = e; }
        }
        sh_val[lid] = bv;
        sh_idx[lid] = be;
        __syncthreads();
        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (lid < s) {
                float ov = sh_val[lid + s];
                int oe = sh_idx[lid + s];
                if (ov > sh_val[lid] || (ov == sh_val[lid] && oe < sh_idx[lid])) {
                    sh_val[lid] = ov;
                    sh_idx[lid] = oe;
                }
            }
            __syncthreads();
        }
        if (lid == 0) {
            irow[k] = sh_idx[0];
            wrow[k] = expf(sh_val[0] - gmax) * inv_den;
        }
        prev_v = sh_val[0];
        prev_e = sh_idx[0];
        __syncthreads();
    }

    /* 4) optional renormalize over top-K */
    if (normalize) {
        float s = 0.0f;
        for (int k = lid; k < K; k += bdim) s += wrow[k];
        sh_val[lid] = s;
        __syncthreads();
        for (int st = bdim >> 1; st > 0; st >>= 1) {
            if (lid < st) sh_val[lid] += sh_val[lid + st];
            __syncthreads();
        }
        float inv = (sh_val[0] > 0.0f) ? (1.0f / sh_val[0]) : 0.0f;
        for (int k = lid; k < K; k += bdim) wrow[k] *= inv;
    }
}

#endif /* ACE_MOE_DEVICE_H */
