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

/* ============================================================================
 * decode GQA 合并快路径（v1.11.0）
 *
 * 动机：decode 时 M*H 很小，split 路径让每个 (m, h) 各读一遍同一份 KV，
 * gq 个 q head 把 KV 读 gq 遍。实测（MI50，M=1 H=16 Hkv=4 D=128 N=2048）
 * 0.123 ms，有效带宽只有 70 GB/s，而 KV 本身只有 2 MB。
 *
 * 结构：
 *   - 一个 block = 一个 KV head × 一个 KV 分片；block 内一个 wave 负责一个
 *     (m, h)。同一个 KV head 组的 gq 个 q head 共享 LDS 里的同一份 K/V tile，
 *     DRAM 只读一遍。
 *   - K/V tile（ACE_GQA_TK 个 token × D<=DCAP 字节）用 int4 向量化搬进 LDS，
 *     并且寄存器双缓冲：算 tile t 的同时把 tile t+1 的全局读发出去。
 *   - 每个 wave 维护自己的在线 softmax，块内没有跨 wave 归约；结束时直接按
 *     [split][m*H+h][D+2] 写部分状态，复用既有 combine 内核。
 *   - host 端条件：gq >= 2、D % 16 == 0、blockDim 在 [128, 512]。
 *
 * v1.14.0：把每 lane 的 D 槽位数 NC 与 LDS tile 行宽 DCAP 提成模板参数，
 * 于是同一条路径可以按 D<=128（NC = ACE_GQA_NC）与 D<=256（NC = 2×）各实例化
 * 一份，LDS 只按用到的宽度分配。D=256 是 Qwen4 QSA 的 head_dim，此前只能落到
 * 老的 split 路径（每 (m,h) 各读一遍 KV、每 token 6 步 shuffle 归约）。
 * ========================================================================== */

#if defined(__HIP__) || defined(__HIPCC__)
#  if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
#    define ACE_GQA_NC 4
#  else
#    define ACE_GQA_NC 2
#  endif
#else
#  define ACE_GQA_NC 4
#endif
#define ACE_GQA_TK 32      /* 每个 tile 的 token 数 */
#define ACE_GQA_PAD 160    /* LDS 尾部余量：D 不是 NC*ws 的整数倍时按 lane+j*ws
                            * 取数会越过行尾 */

/* 取一个 tile 的 K/V 到寄存器（每线程最多 NR 个 int4），顺带取该 token 的
 * K/V 量化缩放（只有 lid < TK 的线程参与）。寄存器里的值在下一轮 store 阶段
 * 才写进 LDS，这样计算当前 tile 和读下一个 tile 可以重叠。
 * v1.14.0：原来是写死的 2 轮（nv <= 2*128），D=256 时一个 tile 有
 * TK*D/16 = 512 个 int4，blockDim=128 只能覆盖一半，剩下的 token 全是零，
 * 表现为测试里部分维度根本没写回。改成按 DCAP 推导轮数 NR。 */
template <int NR, int TK>
__device__ __forceinline__ void ace_gqa_fetch_tile(
    int4* kreg, int4* vreg, float* ksreg, float* vsreg,
    int nv, int nthreads, int lid, int dv,
    const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc,
    int kt0, int shi, int hk, int D, int Hkv) {
    #pragma unroll
    for (int r = 0; r < NR; r++) {
        int i = lid + r * nthreads;
        int4 zk;
        zk.x = 0; zk.y = 0; zk.z = 0; zk.w = 0;
        if (i < nv) {
            int t = i / dv;
            int n = kt0 + t;
            if (n < shi && t < TK) {
                size_t b = (size_t)n * Hkv + hk;
                const int4* kp = (const int4*)(Kq + b * (size_t)D) + (i - t * dv);
                const int4* vp = (const int4*)(Vq + b * (size_t)D) + (i - t * dv);
                zk = *kp;
                int4 zv = *vp;
                vreg[r] = zv;
            } else {
                vreg[r] = zk;
            }
        } else {
            vreg[r] = zk;
        }
        kreg[r] = zk;
    }
    if (lid < TK) {
        int n = kt0 + lid;
        if (n < shi) {
            size_t b = (size_t)n * Hkv + hk;
            *ksreg = Ksc[b];
            *vsreg = Vsc[b];
        } else {
            *ksreg = 0.0f;
            *vsreg = 0.0f;
        }
    }
}

template <typename T, int NC, int DCAP>
__device__ __forceinline__ void ace_attention_gqa_decode_body(
    int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
    const T* Q, const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc, float* scratch, int nsplit) {
    const int ws = ACE_ATT_WARP_SIZE();
    const int lid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const int wave = lid / ws;
    const int lane = lid - wave * ws;

    const int hk = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int gq = H / Hkv;
    const int m = wave / gq;
    const int h = hk * gq + (wave - m * gq);

    /* 本 wave 自己那一行的可见区间（M>1 时各行不同） */
    int rlo = 0, rhi = N;
    {
        int cur = N - M + m;
        if (causal && rhi > cur + 1) rhi = cur + 1;
        if (winsz > 0) {
            int wl = cur - winsz + 1;
            if (wl > rlo) rlo = wl;
        }
        if (rlo < 0) rlo = 0;
        if (rhi < rlo) rhi = rlo;
    }
    /* 整个 block 覆盖的区间：各行 lo 取最小、hi 取最大 */
    int lo_min = 0, hi_max = N;
    {
        int cur0 = N - M;
        int cur1 = N - 1;
        if (winsz > 0) {
            lo_min = cur0 - winsz + 1;
            if (lo_min < 0) lo_min = 0;
        }
        if (causal && cur1 + 1 < hi_max) hi_max = cur1 + 1;
        if (hi_max < lo_min) hi_max = lo_min;
    }

    int len = hi_max - lo_min;
    int chunk = (len > 0) ? ((len + nsplit - 1) / nsplit) : 0;
    int slo = lo_min + split * chunk;
    int shi = slo + chunk;
    if (slo > hi_max) slo = hi_max;
    if (shi > hi_max) shi = hi_max;
    if (shi < slo) shi = slo;

    __shared__ __align__(16) signed char sh_k[ACE_GQA_TK * DCAP + ACE_GQA_PAD];
    __shared__ __align__(16) signed char sh_v[ACE_GQA_TK * DCAP + ACE_GQA_PAD];
    __shared__ float sh_ks[ACE_GQA_TK];
    __shared__ float sh_vs[ACE_GQA_TK];

    const int dv = D / 16;
    const int nv = ACE_GQA_TK * dv;
    /* 一个 tile 的 int4 个数上限 / 最小 blockDim(128)向上取整：保证无论
     * blockDim 是 128 还是 512，都用整数轮把整个 tile 搬完。 */
    constexpr int NR = (ACE_GQA_TK * DCAP / 16 + 127) / 128;

    int qbase = (m * H + h) * D;
    float qv[NC];
    #pragma unroll
    for (int j = 0; j < NC; j++) {
        int d = lane + j * ws;
        qv[j] = (d < D) ? ace_to_f32(Q[qbase + d]) : 0.0f;
    }

    float mx = -3.402823466e+38f;
    float den = 0.0f;
    float acc[NC];
    #pragma unroll
    for (int j = 0; j < NC; j++) acc[j] = 0.0f;

    int ntiles = (shi > slo) ? ((shi - slo + ACE_GQA_TK - 1) / ACE_GQA_TK) : 0;
    int4 kreg[NR], vreg[NR];
    float ksreg = 0.0f, vsreg = 0.0f;

    if (ntiles > 0) {
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            kreg[r].x = 0; kreg[r].y = 0; kreg[r].z = 0; kreg[r].w = 0;
            vreg[r] = kreg[r];
        }
        ace_gqa_fetch_tile<NR, ACE_GQA_TK>(kreg, vreg, &ksreg, &vsreg, nv, nthreads, lid, dv,
                                           Kq, Vq, Ksc, Vsc, slo, shi, hk, D, Hkv);
    }

    for (int ti = 0; ti < ntiles; ti++) {
        int kt0 = slo + ti * ACE_GQA_TK;
        int ntok = shi - kt0;
        if (ntok > ACE_GQA_TK) ntok = ACE_GQA_TK;

        /* ---- 寄存器 → LDS ---- */
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            int i = lid + r * nthreads;
            if (i < nv) ((int4*)sh_k)[i] = kreg[r];
            if (i < nv) ((int4*)sh_v)[i] = vreg[r];
        }
        if (lid < ACE_GQA_TK && lid < ntok) {
            sh_ks[lid] = ksreg;
            sh_vs[lid] = vsreg;
        }
        __syncthreads();

        /* ---- 发出下一个 tile 的全局读（与下面的计算重叠） ---- */
        if (ti + 1 < ntiles) {
            ace_gqa_fetch_tile<NR, ACE_GQA_TK>(kreg, vreg, &ksreg, &vsreg, nv, nthreads, lid, dv,
                                               Kq, Vq, Ksc, Vsc, kt0 + ACE_GQA_TK, shi, hk, D, Hkv);
        }

        /* ---- 计算本 tile：4 个 token 一组做点积 + 波内归约 ---- */
        #pragma unroll
        for (int t0 = 0; t0 < ACE_GQA_TK; t0 += 4) {
            float sc[4];
            float qk[4][NC];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int tt = t0 + u;
                float ks = (tt < ntok) ? sh_ks[tt] : 0.0f;
                sc[u] = 0.0f;
                #pragma unroll
                for (int j = 0; j < NC; j++) qk[u][j] = qv[j] * ks;
                if (tt < ntok) {
                    const signed char* kp = sh_k + tt * D;
                    #pragma unroll
                    for (int j = 0; j < NC; j++)
                        sc[u] += qk[u][j] * (float)kp[lane + j * ws];
                }
            }
            for (int off = ws >> 1; off > 0; off >>= 1) {
                #pragma unroll
                for (int u = 0; u < 4; u++) sc[u] += ACE_ATT_SHFL_XOR(sc[u], off);
            }
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int tt = t0 + u;
                int n = kt0 + tt;
                if (tt >= ntok || n < rlo || n >= rhi) continue;
                float score = sc[u] * scale;
                int up = (score > mx);
                float nmx = up ? score : mx;
                float alpha = up ? expf(mx - nmx) : 1.0f;
                float p = up ? 1.0f : expf(score - nmx);
                den = den * alpha + p;
                float pv = p * sh_vs[tt];
                const signed char* vp = sh_v + tt * D;
                #pragma unroll
                for (int j = 0; j < NC; j++)
                    acc[j] = acc[j] * alpha + pv * (float)vp[lane + j * ws];
                mx = nmx;
            }
        }
        __syncthreads();   /* 本 tile 读完 LDS，下一轮才能覆盖 */
    }

    /* ---- 写部分在线 softmax 状态到 scratch[split][m*H+h][D+2] ---- */
    size_t sb = ((size_t)split * (size_t)(M * H) + (size_t)(m * H + h)) *
                (size_t)(D + 2);
    #pragma unroll
    for (int j = 0; j < NC; j++) {
        int d = lane + j * ws;
        if (d < D) scratch[sb + d] = acc[j];
    }
    if (lane == 0) {
        scratch[sb + D] = mx;
        scratch[sb + D + 1] = den;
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
    size_t span = (size_t)(M * H) * stride;
    const float* base = scratch + (size_t)bid * stride;

    /* v1.11.0：把 nsplit 次状态读取改成 4 个一组、去掉分支，让组内 3 次
     * 读（mx/den/acc）互相独立、可以流水。原写法先串行求 gmax、再串行
     * 带 continue 累加，每次都要等一次完整 DRAM 延迟；而 combine 只有
     * M*H 个 block（decode 时 16 个），在 60 CU 上几乎没有并行度可用，
     * 实测这一核单独就要 15 us，比 gqa 主体还贵。
     * 语义不变：空分片的 mx 保持初值 -FLT_MAX（对 gmax 无影响）、den=0，
     * 下面用 (den>0) 布尔量把权重置 0，与原来的提前 continue 一致。 */
    const int UN = 4;
    float gmax = -3.402823466e+38f;
    for (int s0 = 0; s0 < nsplit; s0 += UN) {
        float mx[UN];
        #pragma unroll
        for (int u = 0; u < UN; u++) {
            int s = s0 + u;
            if (s >= nsplit) s = nsplit - 1;      /* 尾部重复读最后一个分片 */
            mx[u] = base[(size_t)s * span + D];
        }
        #pragma unroll
        for (int u = 0; u < UN; u++) {
            if (s0 + u < nsplit && mx[u] > gmax) gmax = mx[u];
        }
    }
    float gden = 0.0f;
    float gacc = 0.0f;
    for (int s0 = 0; s0 < nsplit; s0 += UN) {
        float mx[UN], dn[UN], av[UN];
        #pragma unroll
        for (int u = 0; u < UN; u++) {
            int s = s0 + u;
            if (s >= nsplit) s = nsplit - 1;
            const float* p = base + (size_t)s * span;
            mx[u] = p[D];
            dn[u] = p[D + 1];
            av[u] = p[lid];
        }
        #pragma unroll
        for (int u = 0; u < UN; u++) {
            int ok = (s0 + u < nsplit) && (dn[u] > 0.0f);
            float wgt = ok ? expf(mx[u] - gmax) : 0.0f;
            gden += dn[u] * wgt;
            gacc += av[u] * wgt;
        }
    }
    float inv = (gden > 0.0f) ? (1.0f / gden) : 0.0f;
    ace_store_f32(&O[(size_t)bid * (size_t)D + (size_t)lid], gacc * inv);
}

#endif /* ACE_ATTENTION_DEVICE_H */
