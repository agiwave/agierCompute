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
/* 每 lane 保存的 D 维槽位必须是非变量长度的编译期常量（v1.9.3 修复：
 * 原来用 `(ws == 64) ? 4 : 8` 作数组长度，nvcc 报
 * "expression must have a constant value"，CUDA 后端无法构建）。
 * HIP wave64 下 4 轮即可覆盖 D<=256，CUDA warp32 下需 8 轮；
 * 循环按 DMAX 全展开并用 d<D 守卫，与旧行为一致。 */
#define ACE_ATT_DMAX 4
#else
#define ACE_ATT_DMAX 8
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
    /* v1.9.2: 支持 D<=256（Qwen4 head_dim=256）。每 lane 负责 ceil(D/ws) 个维度，
     * HIP wave64 时 D=256 需要 4 个循环（lane, lane+64, lane+128, lane+192），
     * CUDA warp32 时 D=256 需要 8 个循环。这里用 DMAX=8 覆盖两种情况。 */
    const int DMAX = ACE_ATT_DMAX;
    float qv[DMAX];
    for (int j = 0; j < DMAX; j++) {
        int d = lane + j * ws;
        qv[j] = (d < D) ? ace_to_f32(Q[qbase + d]) : 0.0f;
    }

    float mx = -3.402823466e+38f;
    float den = 0.0f;
    float acc[DMAX];
    for (int j = 0; j < DMAX; j++) acc[j] = 0.0f;

    /* v1.9.3：KV 循环展开 NU 个 token。原先每轮只有一条 token 链：
     * 取 K → 点积 → 6 步 shuffle → expf → 取 V，访存完全串行，只能看到
     * 1 个未完成请求，实测每 token 花掉上千周期。展开后 NU 个 token 的
     * 取数先一起发起（NU 份未完成请求），shuffle 归约也 NU 链并行。
     * 与旧结果逐位一致：score <= mx 时 alpha = exp(0) = 1、反之 p = exp(0) = 1，
     * 这里直接写 1.0f；无效 token 整块跳过（不改在线 softmax 状态）。 */
    const int NU = 4;
    for (int n0 = lo + warp; n0 < hi; n0 += nwarps * NU) {
        float sc[NU];
        int base[NU];
        #pragma unroll
        for (int u = 0; u < NU; u++) {
            int n = n0 + u * nwarps;
            int ni = (n < hi) ? n : (hi - 1);
            base[u] = (ni * Hkv + hk) * D;
            float ks = Ksc[ni * Hkv + hk];
            float s = 0.0f;
            for (int j = 0; j < DMAX; j++) {
                int d = lane + j * ws;
                if (d < D) s += qv[j] * (float)Kq[base[u] + d] * ks;
            }
            sc[u] = s;
        }
        for (int off = ws >> 1; off > 0; off >>= 1) {
            #pragma unroll
            for (int u = 0; u < NU; u++) sc[u] += ACE_ATT_SHFL_XOR(sc[u], off);
        }
        #pragma unroll
        for (int u = 0; u < NU; u++) {
            if (n0 + u * nwarps >= hi) continue;
            float score = sc[u] * scale;
            int up = (score > mx);
            float nmx = up ? score : mx;
            float alpha = up ? expf(mx - nmx) : 1.0f;
            float p = up ? 1.0f : expf(score - nmx);
            den = den * alpha + p;
            float vs = Vsc[base[u] / D];
            for (int j = 0; j < DMAX; j++) {
                int d = lane + j * ws;
                if (d < D) acc[j] = acc[j] * alpha + p * ((float)Vq[base[u] + d] * vs);
            }
            mx = nmx;
        }
    }

    /* v1.9.2: 共享内存大小 = blockDim.x * DMAX（1024 线程 * 8 维 = 8192 float = 32 KB） */
    __shared__ float sh_acc[8192];   /* 1024 threads * 8 dims / thread (D<=256) */
    __shared__ float sh_mx[32];
    __shared__ float sh_den[32];
    if (lane == 0) {
        sh_mx[warp] = mx;
        sh_den[warp] = den;
    }
    for (int j = 0; j < DMAX; j++) sh_acc[(warp * DMAX + j) * ws + lane] = acc[j];
    __syncthreads();

    if (warp == 0) {
        float gmax = -3.402823466e+38f;
        for (int w = 0; w < nwarps; w++) {
            if (sh_mx[w] > gmax) gmax = sh_mx[w];
        }
        float gden = 0.0f;
        float gacc[DMAX];
        for (int j = 0; j < DMAX; j++) gacc[j] = 0.0f;
        for (int w = 0; w < nwarps; w++) {
            float wgt = (sh_den[w] > 0.0f) ? expf(sh_mx[w] - gmax) : 0.0f;
            gden += sh_den[w] * wgt;
            for (int j = 0; j < DMAX; j++)
                gacc[j] += sh_acc[(w * DMAX + j) * ws + lane] * wgt;
        }
        float inv = (gden > 0.0f) ? (1.0f / gden) : 0.0f;
        for (int j = 0; j < DMAX; j++) {
            int d = lane + j * ws;
            if (d < D) ace_store_f32(&O[qbase + d], gacc[j] * inv);
        }
    }
}


/* ============================================================================
 * decode split-KV 路径
 *
 * 当 M*H 较小（decode：M=1，H 个 block 填不满 GPU）且 N 较大时，把每个
 * (m, h) 的可见 KV 区间 [lo, hi) 切成 nsplit 段，每个 block 负责一段，
 * grid = (M*H, nsplit)。split kernel 把各段的部分 online-softmax 状态
 * (mx, den, acc[D]) 写入 scratch[split][bid][D + 2]（float），combine kernel
 * （block=128，一线程一维）归约各段并写回 O。
 *
 * 数值上等价于单 pass：combine 用 gmax = max_s mx_s，权重 exp(mx_s - gmax)。
 * ============================================================================ */

template <typename T>
__device__ __forceinline__ void ace_attention_split_body(
    int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
    const T* Q, const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc, float* scratch, int nsplit) {
    int bid = (int)blockIdx.x;
    int split = (int)blockIdx.y;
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

    int len = hi - lo;
    if (len < 0) len = 0;
    int chunk = (len + nsplit - 1) / nsplit;
    int slo = lo + split * chunk;
    int shi = slo + chunk;
    if (slo > hi) slo = hi;
    if (shi > hi) shi = hi;
    if (shi < slo) shi = slo;

    int qbase = (m * H + h) * D;
    const int DMAX = ACE_ATT_DMAX;
    float qv[DMAX];
    for (int j = 0; j < DMAX; j++) {
        int d = lane + j * ws;
        qv[j] = (d < D) ? ace_to_f32(Q[qbase + d]) : 0.0f;
    }

    float mx = -3.402823466e+38f;
    float den = 0.0f;
    float acc[DMAX];
    for (int j = 0; j < DMAX; j++) acc[j] = 0.0f;

    /* v1.9.3：与主路径相同的 NU 路展开（decode split 路径批量取数）。 */
    const int NU = 4;
    for (int n0 = slo + warp; n0 < shi; n0 += nwarps * NU) {
        float sc[NU];
        int base[NU];
        #pragma unroll
        for (int u = 0; u < NU; u++) {
            int n = n0 + u * nwarps;
            int ni = (n < shi) ? n : (shi - 1);
            base[u] = (ni * Hkv + hk) * D;
            float ks = Ksc[ni * Hkv + hk];
            float s = 0.0f;
            for (int j = 0; j < DMAX; j++) {
                int d = lane + j * ws;
                if (d < D) s += qv[j] * (float)Kq[base[u] + d] * ks;
            }
            sc[u] = s;
        }
        for (int off = ws >> 1; off > 0; off >>= 1) {
            #pragma unroll
            for (int u = 0; u < NU; u++) sc[u] += ACE_ATT_SHFL_XOR(sc[u], off);
        }
        #pragma unroll
        for (int u = 0; u < NU; u++) {
            if (n0 + u * nwarps >= shi) continue;
            float score = sc[u] * scale;
            int up = (score > mx);
            float nmx = up ? score : mx;
            float alpha = up ? expf(mx - nmx) : 1.0f;
            float p = up ? 1.0f : expf(score - nmx);
            den = den * alpha + p;
            float vs = Vsc[base[u] / D];
            for (int j = 0; j < DMAX; j++) {
                int d = lane + j * ws;
                if (d < D) acc[j] = acc[j] * alpha + p * ((float)Vq[base[u] + d] * vs);
            }
            mx = nmx;
        }
    }

    __shared__ float sh_acc[8192];   /* 1024 threads * 8 dims / thread (D<=256) */
    __shared__ float sh_mx[32];
    __shared__ float sh_den[32];
    if (lane == 0) {
        sh_mx[warp] = mx;
        sh_den[warp] = den;
    }
    for (int j = 0; j < DMAX; j++) sh_acc[(warp * DMAX + j) * ws + lane] = acc[j];
    __syncthreads();

    if (warp == 0) {
        float gmax = -3.402823466e+38f;
        for (int w = 0; w < nwarps; w++) {
            if (sh_mx[w] > gmax) gmax = sh_mx[w];
        }
        float gden = 0.0f;
        float gacc[DMAX];
        for (int j = 0; j < DMAX; j++) gacc[j] = 0.0f;
        for (int w = 0; w < nwarps; w++) {
            float wgt = (sh_den[w] > 0.0f) ? expf(sh_mx[w] - gmax) : 0.0f;
            gden += sh_den[w] * wgt;
            for (int j = 0; j < DMAX; j++)
                gacc[j] += sh_acc[(w * DMAX + j) * ws + lane] * wgt;
        }
        size_t sb = ((size_t)split * (size_t)(M * H) + (size_t)bid) * (size_t)(D + 2);
        if (lane == 0) {
            scratch[sb + D] = gmax;
            scratch[sb + D + 1] = gden;
        }
        for (int j = 0; j < DMAX; j++) {
            int d = lane + j * ws;
            if (d < D) scratch[sb + d] = gacc[j];
        }
    }
}

template <typename T>
__device__ __forceinline__ void ace_attention_combine_body(
    int M, int H, int D, int nsplit, const float* scratch, T* O) {
    int bid = (int)blockIdx.x;
    int m = bid / H;
    if (m >= M) return;
    int lid = (int)threadIdx.x;
    if (lid >= D) return;

    size_t stride = (size_t)(D + 2);
    size_t base = (size_t)bid * stride;

    float gmax = -3.402823466e+38f;
    for (int s = 0; s < nsplit; s++) {
        size_t sb = (size_t)s * (size_t)(M * H) * stride + base;
        float mx = scratch[sb + D];
        float den = scratch[sb + D + 1];
        if (den > 0.0f && mx > gmax) gmax = mx;
    }
    float gden = 0.0f;
    float gacc = 0.0f;
    for (int s = 0; s < nsplit; s++) {
        size_t sb = (size_t)s * (size_t)(M * H) * stride + base;
        float mx = scratch[sb + D];
        float den = scratch[sb + D + 1];
        if (den <= 0.0f) continue;
        float wgt = expf(mx - gmax);
        gden += den * wgt;
        gacc += scratch[sb + lid] * wgt;
    }
    float inv = (gden > 0.0f) ? (1.0f / gden) : 0.0f;
    ace_store_f32(&O[(size_t)bid * (size_t)D + (size_t)lid], gacc * inv);
}

#endif /* ACE_ATTENTION_DEVICE_H */
