/**
 * @file attention_device.h
 * @brief CUDA/HIP 共用的内置 GQA+int8-KV 注意力设备端模板
 *
 * 由 cuda_builtin_attention.cu / hip_builtin_attention.cpp 在构建期静态编译为
 * fatbin / hsaco 并嵌入后端库，运行时不经过 NVRTC / HIPRTC。
 *
 * 语义与 tests/test_llm_kernels.c 的 llm_attention_gqa_i8 一致：
 *   Q/O 形状 [M, H, D]（类型 T = float / half / bf16）
 *   Kq/Vq 形状 [N, Hkv, D]（signed char），Ksc/Vsc 形状 [N, Hkv]（float）
 *   k = Kq * Ksc，v = Vq * Vsc；GQA 映射 hk = h / (H/Hkv)
 *   cur = N - M + m；causal 时 hi = min(N, cur+1)；winsz>0 时 lo = max(0, cur-winsz+1)
 *   online softmax（数值稳定，不存逐 token score）
 *
 * 并行几何（decode / prefill 通用）：
 *   - 一个 block 负责一个 (m, h)，block = 1024 线程（decode 时 head 数少、
 *     靠块内多 wave 并行掩盖 KV 访问延迟）。
 *   - block 内按 wave 划分 KV：每个 wave 以 stride = nwarps 遍历可见 KV。
 *   - 每个 lane 负责 D 维中 lane + j*ws（j=0..3，覆盖 D<=128；HIP wave64 时
 *     覆盖到 256 但仅访问 d<D），寄存器内保存 q[4] 与局部 acc[4]。
 *   - 每个 KV token 的 score 用 wave 内 xor shuffle 归约（无共享内存/无屏障）。
 *   - 循环结束后把各 wave 的 (mx, den, acc[4]) 写入共享内存，由 wave 0 合并
 *     在线 softmax 状态并写回 O。
 *   - 循环内无任何块屏障；共享内存 4KB + 小量元数据。
 */
#ifndef ACE_ATTENTION_DEVICE_H
#define ACE_ATTENTION_DEVICE_H

#include "gemv_quant_device.h"

#if defined(__HIP__) || defined(__HIPCC__)
#define ACE_ATT_SHFL_XOR(v, m) __shfl_xor((v), (m))
#define ACE_ATT_WARP_SIZE() ((int)warpSize)
#else
#define ACE_ATT_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#define ACE_ATT_WARP_SIZE() 32
#endif

template <typename T>
__device__ __forceinline__ void ace_attention_body(
    int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
    const T* Q, const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc, T* O) {
    int bid = (int)blockIdx.x;
    int m = bid / H;
    int h = bid - m * H;
    if (m >= M) return;

    int ws = ACE_ATT_WARP_SIZE();
    int lid = (int)threadIdx.x;
    int warp = lid / ws;
    int lane = lid - warp * ws;
    int nwarps = (int)blockDim.x / ws;

    int gq = H / Hkv;
    int hk = h / gq;

    int cur = N - M + m;
    int lo = 0;
    int hi = N;
    if (causal && hi > cur + 1) hi = cur + 1;
    if (winsz > 0) {
        int wl = cur - winsz + 1;
        if (wl > lo) lo = wl;
    }
    if (lo < 0) lo = 0;

    int qbase = (m * H + h) * D;
    float qv[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int d = lane + j * ws;
        qv[j] = (d < D) ? ace_to_f32(Q[qbase + d]) : 0.0f;
    }

    float mx = -3.402823466e+38f;
    float den = 0.0f;
    float acc[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[j] = 0.0f;

    for (int n = lo + warp; n < hi; n += nwarps) {
        int kvbase = (n * Hkv + hk) * D;
        float ks = Ksc[n * Hkv + hk];
        float vs = Vsc[n * Hkv + hk];
        float score = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int d = lane + j * ws;
            if (d < D) score += qv[j] * (float)Kq[kvbase + d] * ks;
        }
        for (int off = ws >> 1; off > 0; off >>= 1)
            score += ACE_ATT_SHFL_XOR(score, off);
        score *= scale;

        float nmx = (score > mx) ? score : mx;
        float alpha = expf(mx - nmx);
        float p = expf(score - nmx);
        den = den * alpha + p;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int d = lane + j * ws;
            if (d < D) acc[j] = acc[j] * alpha + p * ((float)Vq[kvbase + d] * vs);
        }
        mx = nmx;
    }

    __shared__ float sh_acc[4096];   /* 1024 threads * 4 dims / thread */
    __shared__ float sh_mx[32];
    __shared__ float sh_den[32];
    if (lane == 0) {
        sh_mx[warp] = mx;
        sh_den[warp] = den;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) sh_acc[(warp * 4 + j) * ws + lane] = acc[j];
    __syncthreads();

    if (warp == 0) {
        float gmax = -3.402823466e+38f;
        for (int w = 0; w < nwarps; w++) {
            if (sh_mx[w] > gmax) gmax = sh_mx[w];
        }
        float gden = 0.0f;
        float gacc[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) gacc[j] = 0.0f;
        for (int w = 0; w < nwarps; w++) {
            float wgt = (sh_den[w] > 0.0f) ? expf(sh_mx[w] - gmax) : 0.0f;
            gden += sh_den[w] * wgt;
            #pragma unroll
            for (int j = 0; j < 4; j++)
                gacc[j] += sh_acc[(w * 4 + j) * ws + lane] * wgt;
        }
        float inv = (gden > 0.0f) ? (1.0f / gden) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int d = lane + j * ws;
            if (d < D) ace_store_f32(&O[qbase + d], gacc[j] * inv);
        }
    }
}

#endif /* ACE_ATTENTION_DEVICE_H */
