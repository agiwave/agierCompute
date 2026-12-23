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
#define ACE_ATT_SHFL(v, s) __shfl((v), (s))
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
#define ACE_ATT_SHFL(v, s) __shfl_sync(0xffffffffu, (v), (s))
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
/* v1.31.0：编译期的 wave 宽度（NR 之类的常量表达式要用）。HIP 的 hsaco 只按
 * wave64 架构编译，CUDA 恒 32；host 侧只在设备 wave 宽度与之一致时才走对应入口。 */
#if defined(__HIP__) || defined(__HIPCC__)
#  define ACE_ATT_WARP_N 64
#else
#  define ACE_ATT_WARP_N 32
#endif

/* 取一个 tile 的 K/V 到寄存器（每线程最多 NR 个 int4），顺带取该 token 的
 * K/V 量化缩放（只有 lid < TK 的线程参与）。寄存器里的值在下一轮 store 阶段
 * 才写进 LDS，这样计算当前 tile 和读下一个 tile 可以重叠。
 * v1.14.0：原来是写死的 2 轮（nv <= 2*128），D=256 时一个 tile 有
 * TK*D/16 = 512 个 int4，blockDim=128 只能覆盖一半，剩下的 token 全是零，
 * 表现为测试里部分维度根本没写回。改成按 DCAP 推导轮数 NR。 */
/* v1.30.0：SEL=1 时 KV 的位置不再等于访问序号，而是由该行的选择列表 cells 给出
 * （cells 里是 KV 缓存的绝对位置）。SEL=0 时位置就是访问序号 vi，与旧行为逐位
 * 相同。 */
template <int NR, int TK, int SEL = 0>
__device__ __forceinline__ void ace_gqa_fetch_tile(
    int4* kreg, int4* vreg, float* ksreg, float* vsreg,
    int nv, int nthreads, int lid, int dv,
    const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc,
    int kt0, int shi, int hk, int D, int Hkv, const int* cells = 0) {
    #pragma unroll
    for (int r = 0; r < NR; r++) {
        int i = lid + r * nthreads;
        int4 zk;
        zk.x = 0; zk.y = 0; zk.z = 0; zk.w = 0;
        if (i < nv) {
            int t = i / dv;
            int vi = kt0 + t;
            if (vi < shi && t < TK) {
                int n = (SEL && cells) ? cells[vi] : vi;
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
        int vi = kt0 + lid;
        if (vi < shi) {
            int n = (SEL && cells) ? cells[vi] : vi;
            size_t b = (size_t)n * Hkv + hk;
            *ksreg = Ksc[b];
            *vsreg = Vsc[b];
        } else {
            *ksreg = 0.0f;
            *vsreg = 0.0f;
        }
    }
}

/* v1.25.0：投机验证（M=2..4）的 GQA 路径。
 *
 * 原来的 block 内布局是 wave = m*gq + hh，M 越大 blockDim 越大（M=2、gq=8、
 * ws=64 就顶到 1024，而入口声明的是 __launch_bounds__(512)，launch 直接失败，
 * 于是这一档掉回 legacy 逐 (m,h) 路径：MI50 实测每层 0.49 ms，是 gqa 路径
 * 0.07 ms 的 7 倍）。
 *
 * GQ_IN_GRID=1 时把 m 提到 grid.z，block 内只放 gq 个 wave，blockDim 恒为
 * gq*ws（Qwen4 QSA 是 8*64=512），M 只影响 grid 大小；可见区间也只按本行算。
 * GQ_IN_GRID=0 与旧行为逐位一致（默认路径不变）。 */
/* v1.30.0：SEL=1 走稀疏选择路径（Qwen4 QSA）。每个 block 只放一行
 * （必须是 GQ_IN_GRID=1、MG=1），KV 位置不再是区间 [lo, hi) 而是该行的
 * 选择列表：sel_cells[m*sel_stride + i]（i < sel_n[m]，绝对位置，升序）。
 * 区间版的 rlo/rhi 掩码在这里不用（列表已按因果 + 本地窗口裁剪过）。
 * SEL=0 时与原路径逐位相同。 */
template <typename T, int NC, int DCAP, int GQ_IN_GRID = 0, int MG = 1, int SEL = 0>
__device__ __forceinline__ void ace_attention_gqa_decode_body(
    int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
    const T* Q, const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc, float* scratch, int nsplit,
    const int* sel_cells = 0, const int* sel_n = 0, int sel_stride = 0) {
    static_assert(SEL == 0 || (GQ_IN_GRID == 1 && MG == 1),
                  "稀疏选择路径要求一个 block 只放一行（m 在 grid.z）");
    const int ws = ACE_ATT_WARP_SIZE();
    const int lid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const int wave = lid / ws;
    const int lane = lid - wave * ws;

    const int hk = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int gq = H / Hkv;
    /* v1.28.0：MG = 每个 block 放几个 m。MG=1 时与旧行为逐位一致；MG=2 时
     * block 内 2 个 m × gq 个 head 共读同一段 KV，prefill（M 大）的 KV 读放大
     * 从 8 倍摊到 16 倍。blockDim = MG*gq*ws。 */
    const int mgi = GQ_IN_GRID ? (wave / gq) : 0;
    const int m = GQ_IN_GRID ? ((int)blockIdx.z * MG + mgi) : (wave / gq);
    const int h = GQ_IN_GRID ? (hk * gq + (wave - mgi * gq)) : (hk * gq + (wave - m * gq));
    if (GQ_IN_GRID && m >= M) return;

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
    /* 整个 block 覆盖的区间：各行 lo 取最小、hi 取最大（GQ_IN_GRID 下 block
     * 只有一行，直接用该行的区间）。 */
    int lo_min = 0, hi_max = N;
    if (GQ_IN_GRID && MG == 1) {
        lo_min = rlo;
        hi_max = rhi;
    } else if (GQ_IN_GRID) {
        /* MG>1：block 内 MG 个 m 共享同一份 LDS KV tile，范围必须取这几个 m
         * 的并集（各 wave 再用自己的 rlo/rhi 掩码）。只取本 wave 的区间会让
         * 同 block 的另一个 m 读到错的 tile。 */
        int mb0 = (int)blockIdx.z * MG;
        int mb1 = mb0 + MG - 1;
        if (mb1 > M - 1) mb1 = M - 1;
        int cur0 = N - M + mb0;
        int cur1 = N - M + mb1;
        if (winsz > 0) {
            lo_min = cur0 - winsz + 1;
            if (lo_min < 0) lo_min = 0;
        }
        if (causal && cur1 + 1 < hi_max) hi_max = cur1 + 1;
        if (hi_max < lo_min) hi_max = lo_min;
    } else {
        int cur0 = N - M;
        int cur1 = N - 1;
        if (winsz > 0) {
            lo_min = cur0 - winsz + 1;
            if (lo_min < 0) lo_min = 0;
        }
        if (causal && cur1 + 1 < hi_max) hi_max = cur1 + 1;
        if (hi_max < lo_min) hi_max = lo_min;
    }

    /* v1.30.0：稀疏选择路径。访问序号空间是 [0, rvis)，位置由选择列表给出；
     * 列表为空（rvis == 0）时本 block 不做任何访存，直接写空的在线状态。
     * ncells[m] < 0 表示这一行不稀疏，按上面的区间 [lo_min, hi_max) 全量算
     * （与 builtin_attention 的 dense 语义一致，短序列不必造列表）。 */
    const int* rlist = 0;
    int rvis = 0;
    if (SEL) {
        int cn = (sel_n && sel_cells) ? sel_n[m] : -1;
        if (cn >= 0) {
            if (cn > 0) {
                rlist = sel_cells + (size_t)m * (size_t)sel_stride;
                rvis = cn;
            }
            lo_min = 0;
            hi_max = rvis;
        }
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
        ace_gqa_fetch_tile<NR, ACE_GQA_TK, SEL>(kreg, vreg, &ksreg, &vsreg, nv, nthreads, lid, dv,
                                               Kq, Vq, Ksc, Vsc, slo, shi, hk, D, Hkv,
                                               rlist);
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
            ace_gqa_fetch_tile<NR, ACE_GQA_TK, SEL>(kreg, vreg, &ksreg, &vsreg, nv, nthreads, lid, dv,
                                                   Kq, Vq, Ksc, Vsc, kt0 + ACE_GQA_TK, shi, hk, D, Hkv,
                                                   rlist);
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
                if (tt >= ntok) continue;
                /* SEL=1：位置来自选择列表；列表本身已裁剪，不再做区间掩码。 */
                int n = rlist ? rlist[kt0 + tt] : (kt0 + tt);
                if (!rlist && (n < rlo || n >= rhi)) continue;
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

/* ============================================================================
 * 多 head 单 wave 版（v1.31.0，Qwen4 QSA 稀疏路径的第二代）
 *
 * 上面那一代的 block 内是「一个 wave 一个 head」，gq 个 wave 共用 LDS 里的一份
 * KV tile。LDS 省下了全局流量，但每个 head 仍各付一遍 int8→float 转换、一遍
 * LDS 读、一遍 6 步波内归约。MI50 上按 SASS 统计，每个 (token, head) 约 50 条
 * 指令，其中真正干活的 MAC 只有 4 条。
 *
 * 这一代改成「一个 wave 持本 KV 组全部 NH 个 head 的 q」（NH*(D/ws) 个寄存器），
 * 于是同一个 token 的 K/V 只读一次、只转换一次，NH 个 head 共用：
 *   - 不再需要 LDS 暂存（block 内只有一个 wave，没有跨 wave 复用）；
 *     每个 lane 直接按 lane + j*ws 从全局读 K/V，指令本身是合并访问。
 *   - 每 token 的取数与转换从 NH 份降到 1 份；score/归约/softmax 仍按 head 各算。
 * 数值上与逐 head 版本一致（同一在线 softmax，只是归约顺序相同、分组不同）。
 *
 * 参数：NH = 本 wave 负责的 head 数（必须整除 gq），blockDim = ws * (gq/NH)。
 * SEL=1 时位置来自 cells（与上面同一套口径）。
 * ========================================================================== */
template <typename T, int NC, int DCAP, int NH, int SEL>
__device__ __forceinline__ void ace_attention_gqa_mh_body(
    int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
    const T* Q, const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc, float* scratch, int nsplit,
    const int* sel_cells = 0, const int* sel_n = 0, int sel_stride = 0) {
    const int ws = ACE_ATT_WARP_SIZE();
    const int lid = (int)threadIdx.x;
    const int wave = lid / ws;
    const int lane = lid - wave * ws;

    const int hk = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= M) return;

    const int gq = H / Hkv;
    const int h0 = hk * gq + wave * NH;

    /* 本行的可见集合：[lo, hi) 区间，或选择列表 [0, rvis)。 */
    int lo = 0, hi = N;
    {
        int cur = N - M + m;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) {
            int wl = cur - winsz + 1;
            if (wl > lo) lo = wl;
        }
        if (lo < 0) lo = 0;
        if (hi < lo) hi = lo;
    }
    const int* rlist = 0;
    if (SEL) {
        int cn = (sel_n && sel_cells) ? sel_n[m] : -1;
        if (cn >= 0) {
            if (cn > 0) rlist = sel_cells + (size_t)m * (size_t)sel_stride;
            lo = 0;
            hi = cn;
        }
    }

    int len = hi - lo;
    int chunk = (len > 0) ? ((len + nsplit - 1) / nsplit) : 0;
    int slo = lo + split * chunk;
    int shi = slo + chunk;
    if (slo > hi) slo = hi;
    if (shi > hi) shi = hi;
    if (shi < slo) shi = slo;

    float qv[NH][NC];
    #pragma unroll
    for (int i = 0; i < NH; i++) {
        int qb = (m * H + (h0 + i)) * D;
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            int d = lane + j * ws;
            qv[i][j] = (d < D) ? ace_to_f32(Q[qb + d]) : 0.0f;
        }
    }

    float mx[NH], den[NH], acc[NH][NC];
    #pragma unroll
    for (int i = 0; i < NH; i++) {
        mx[i] = -3.402823466e+38f;
        den[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < NC; j++) acc[i][j] = 0.0f;
    }

    const float ks_scale = scale;
    for (int vi = slo; vi < shi; vi++) {
        int n = rlist ? rlist[vi] : vi;
        size_t b = (size_t)n * Hkv + (size_t)hk;
        const signed char* kp = Kq + b * (size_t)D;
        const signed char* vp = Vq + b * (size_t)D;
        float ks = Ksc[b] * ks_scale;
        float vs = Vsc[b];

        /* K 读一次、转换一次，NH 个 head 共用的部分在这里。 */
        float kf[NC];
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            int d = lane + j * ws;
            kf[j] = (d < D) ? (float)kp[d] : 0.0f;
        }

        float sc[NH];
        #pragma unroll
        for (int i = 0; i < NH; i++) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < NC; j++) s += qv[i][j] * kf[j];
            sc[i] = s * ks;
        }
        /* NH 个 head 的波内归约：彼此独立，可以交错填满 shuffle 延迟。 */
        for (int off = ws >> 1; off > 0; off >>= 1) {
            #pragma unroll
            for (int i = 0; i < NH; i++) sc[i] += ACE_ATT_SHFL_XOR(sc[i], off);
        }

        /* V 同样读一次、转换一次。 */
        float vf[NC];
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            int d = lane + j * ws;
            vf[j] = (d < D) ? (float)vp[d] : 0.0f;
        }

        #pragma unroll
        for (int i = 0; i < NH; i++) {
            float score = sc[i];
            int up = (score > mx[i]);
            float nm = up ? score : mx[i];
            float alpha = up ? expf(mx[i] - nm) : 1.0f;
            float p = up ? 1.0f : expf(score - nm);
            den[i] = den[i] * alpha + p;
            float pv = p * vs;
            #pragma unroll
            for (int j = 0; j < NC; j++) acc[i][j] = acc[i][j] * alpha + pv * vf[j];
            mx[i] = nm;
        }
    }

    /* 部分在线 softmax 状态：[split][m*H+h][D+2]，交由 combine 合并。 */
    #pragma unroll
    for (int i = 0; i < NH; i++) {
        size_t sb = ((size_t)split * (size_t)(M * H) + (size_t)(m * H + (h0 + i))) *
                    (size_t)(D + 2);
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            int d = lane + j * ws;
            if (d < D) scratch[sb + d] = acc[i][j];
        }
        if (lane == 0) {
            scratch[sb + D] = mx[i];
            scratch[sb + D + 1] = den[i];
        }
    }
}

/* v1.31.0：多 head + LDS tile 预取版。
 *
 * 上面那个「直接读全局」的多 head 版实测更慢（MI50 prefill 32k：18.0 → 28.7 ms），
 * 原因是逐 head 版把 32-token 的 K/V tile 先预取到 LDS 再算，全局延迟被重叠掉；
 * 直接读全局时每个 token 都要等一次 ~500 周期。所以这里保留 tile 预取结构，
 * 只把「一个 wave 一个 head」换成「一个 wave 管 NH 个 head」：
 *   - 同一个 token 的 int8→float 转换与 LDS 读只做一次，NH 个 head 共用；
 *   - blockDim = ws*NW（NW = gq/NH），tile 仍由整个 block 协作搬入。
 * NW 必须是编译期常量，否则每线程要搬多少 int4（NR）算不出来。
 * 数值与逐 head 版本一致（同一在线 softmax，只是归约顺序相同、分组不同）。 */
template <typename T, int NC, int DCAP, int NH, int NW, int SEL>
__device__ __forceinline__ void ace_attention_gqa_mh_tile_body(
    int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
    const T* Q, const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc, float* scratch, int nsplit,
    const int* sel_cells = 0, const int* sel_n = 0, int sel_stride = 0) {
    const int ws = ACE_ATT_WARP_SIZE();
    const int lid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const int wave = lid / ws;
    const int lane = lid - wave * ws;

    const int hk = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= M) return;

    const int gq = H / Hkv;
    const int h0 = hk * gq + wave * NH;

    int lo = 0, hi = N;
    {
        int cur = N - M + m;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) {
            int wl = cur - winsz + 1;
            if (wl > lo) lo = wl;
        }
        if (lo < 0) lo = 0;
        if (hi < lo) hi = lo;
    }
    const int* rlist = 0;
    if (SEL) {
        int cn = (sel_n && sel_cells) ? sel_n[m] : -1;
        if (cn >= 0) {
            if (cn > 0) rlist = sel_cells + (size_t)m * (size_t)sel_stride;
            lo = 0;
            hi = cn;
        }
    }

    int len = hi - lo;
    int chunk = (len > 0) ? ((len + nsplit - 1) / nsplit) : 0;
    int slo = lo + split * chunk;
    int shi = slo + chunk;
    if (slo > hi) slo = hi;
    if (shi > hi) shi = hi;
    if (shi < slo) shi = slo;

    __shared__ __align__(16) signed char sh_k[ACE_GQA_TK * DCAP + ACE_GQA_PAD];
    __shared__ __align__(16) signed char sh_v[ACE_GQA_TK * DCAP + ACE_GQA_PAD];
    __shared__ float sh_ks[ACE_GQA_TK];
    __shared__ float sh_vs[ACE_GQA_TK];

    const int dv = D / 16;
    const int nv = ACE_GQA_TK * dv;
    constexpr int NR = (ACE_GQA_TK * DCAP / 16 + (ACE_ATT_WARP_N * NW) - 1) / (ACE_ATT_WARP_N * NW);

    float qv[NH][NC];
    #pragma unroll
    for (int i = 0; i < NH; i++) {
        int qb = (m * H + (h0 + i)) * D;
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            int d = lane + j * ws;
            qv[i][j] = (d < D) ? ace_to_f32(Q[qb + d]) : 0.0f;
        }
    }

    float mx[NH], den[NH], acc[NH][NC];
    #pragma unroll
    for (int i = 0; i < NH; i++) {
        mx[i] = -3.402823466e+38f;
        den[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < NC; j++) acc[i][j] = 0.0f;
    }

    int ntiles = (shi > slo) ? ((shi - slo + ACE_GQA_TK - 1) / ACE_GQA_TK) : 0;
    int4 kreg[NR], vreg[NR];
    float ksreg = 0.0f, vsreg = 0.0f;
    if (ntiles > 0) {
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            kreg[r].x = 0; kreg[r].y = 0; kreg[r].z = 0; kreg[r].w = 0;
            vreg[r] = kreg[r];
        }
        ace_gqa_fetch_tile<NR, ACE_GQA_TK, SEL>(kreg, vreg, &ksreg, &vsreg, nv, nthreads,
                                               lid, dv, Kq, Vq, Ksc, Vsc, slo, shi,
                                               hk, D, Hkv, rlist);
    }

    for (int ti = 0; ti < ntiles; ti++) {
        int kt0 = slo + ti * ACE_GQA_TK;
        int ntok = shi - kt0;
        if (ntok > ACE_GQA_TK) ntok = ACE_GQA_TK;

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

        if (ti + 1 < ntiles) {
            ace_gqa_fetch_tile<NR, ACE_GQA_TK, SEL>(kreg, vreg, &ksreg, &vsreg, nv, nthreads,
                                                   lid, dv, Kq, Vq, Ksc, Vsc,
                                                   kt0 + ACE_GQA_TK, shi, hk, D, Hkv,
                                                   rlist);
        }

        for (int tt = 0; tt < ntok; tt++) {
            float kf[NC], vf[NC];
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                int d = lane + j * ws;
                kf[j] = (d < D) ? (float)sh_k[tt * D + d] : 0.0f;
                vf[j] = (d < D) ? (float)sh_v[tt * D + d] : 0.0f;
            }
            float ks = sh_ks[tt] * scale;
            float vs = sh_vs[tt];
            float sc[NH];
            #pragma unroll
            for (int i = 0; i < NH; i++) {
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < NC; j++) s += qv[i][j] * kf[j];
                sc[i] = s * ks;
            }
            for (int off = ws >> 1; off > 0; off >>= 1) {
                #pragma unroll
                for (int i = 0; i < NH; i++) sc[i] += ACE_ATT_SHFL_XOR(sc[i], off);
            }
            #pragma unroll
            for (int i = 0; i < NH; i++) {
                float score = sc[i];
                int up = (score > mx[i]);
                float nm = up ? score : mx[i];
                float alpha = up ? expf(mx[i] - nm) : 1.0f;
                float p = up ? 1.0f : expf(score - nm);
                den[i] = den[i] * alpha + p;
                float pv = p * vs;
                #pragma unroll
                for (int j = 0; j < NC; j++) acc[i][j] = acc[i][j] * alpha + pv * vf[j];
                mx[i] = nm;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < NH; i++) {
        size_t sb = ((size_t)split * (size_t)(M * H) + (size_t)(m * H + (h0 + i))) *
                    (size_t)(D + 2);
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            int d = lane + j * ws;
            if (d < D) scratch[sb + d] = acc[i][j];
        }
        if (lane == 0) {
            scratch[sb + D] = mx[i];
            scratch[sb + D + 1] = den[i];
        }
    }
}

/* ============================================================================
 * 稀疏注意力第三代（v1.33.0）：wave 内按 LG 个 lane 分组，多个 token 同时在飞
 *
 * 前两代都是「整 wave（64 lane）算一个 token」：点积归约 6 步 shuffle，随后的
 * 在线 softmax（~10 条标量指令：比较、exp、den/acc 缩放）也占满整个 wave。
 * 本版把 wave 切成 NG = ws/LG 组（LG=16 → 4 组），每组持自己的 mx/den/acc，
 * 各管一组 token（组 g 管第 g、g+NG、g+2NG… 个 token）：
 *   - 归约从 6 步降到 4 步（组内 xor，组号在归约中不变）；
 *   - NG 个 token 的 softmax 与 acc 更新在同一条指令里一起推进，标量开销摊掉
 *     NG 倍；在线 softmax 的依赖链也从「每 token 串行」变成 NG 条并行；
 *   - 每组状态独立，循环结束跨组合并一次（shfl 按 lane 号跨组取，NG-1 次
 *     合并、每次 2 个 exp + NC 个 acc 相加）。
 * 代价：每个 lane 持 NC = D/LG 个维度的 q 与 acc（D=256、LG=16 时各 16 个
 * 寄存器），所以 NH=1（一个 wave 一个 head）。数值等价于逐 head 版（同一个
 * 在线 softmax，只是求和的分组不同，浮点结合律差异在容差内）。
 */
template <typename T, int NC, int DCAP, int LG, int NW, int NH, int SEL>
__device__ __forceinline__ void ace_attention_gqa_grp_tile_body(
    int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
    const T* Q, const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc, float* scratch, int nsplit,
    const int* sel_cells = 0, const int* sel_n = 0, int sel_stride = 0) {
    const int ws = ACE_ATT_WARP_SIZE();
    const int NG = (LG < ws) ? (ws / LG) : 1;
    const int lid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const int wave = lid / ws;
    const int lane = lid - wave * ws;
    const int lg = (LG < ws) ? (lane / LG) : 0;   /* 组号 = 本 lane 负责的 token 槽 */
    const int ln = (LG < ws) ? (lane - lg * LG) : lane; /* 组内号 = 维度偏移 */

    const int hk = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= M) return;

    const int gq = H / Hkv;
    /* 一个 block 覆盖 NW*NH 个 head（不依赖 gq 是否为它的倍数）；越界的 head
     * 读最后一个 head 但绝不写，保证块内所有 wave 都能走到 __syncthreads()。 */
    int hb = hk * (NW * NH) + wave * NH;
    int hwrite = (hb + NH <= H) ? 1 : 0;
    if (!hwrite) hb = H - NH;
    const int kvh = hb / gq;

    int lo = 0, hi = N;
    {
        int cur = N - M + m;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) {
            int wl = cur - winsz + 1;
            if (wl > lo) lo = wl;
        }
        if (lo < 0) lo = 0;
        if (hi < lo) hi = lo;
    }
    const int* rlist = 0;
    if (SEL) {
        int cn = (sel_n && sel_cells) ? sel_n[m] : -1;
        if (cn >= 0) {
            if (cn > 0) rlist = sel_cells + (size_t)m * (size_t)sel_stride;
            lo = 0;
            hi = cn;
        }
    }

    int len = hi - lo;
    int chunk = (len > 0) ? ((len + nsplit - 1) / nsplit) : 0;
    int slo = lo + split * chunk;
    int shi = slo + chunk;
    if (slo > hi) slo = hi;
    if (shi > hi) shi = hi;
    if (shi < slo) shi = slo;

    __shared__ __align__(16) signed char sh_k[ACE_GQA_TK * DCAP + ACE_GQA_PAD];
    __shared__ __align__(16) signed char sh_v[ACE_GQA_TK * DCAP + ACE_GQA_PAD];
    __shared__ float sh_ks[ACE_GQA_TK];
    __shared__ float sh_vs[ACE_GQA_TK];
    /* 跨组合并用：一次只搬一个组的状态，逐组并入组 0。缓冲区按 wave 分段
     * ——同一个 block 的每个 wave 是不同 head，共用一份会互相覆盖。 */
    constexpr int NBL = LG * NC * NH + 2 * NH;
    __shared__ float sh_mg[NW * NBL];

    const int dv = D / 16;
    const int nv = ACE_GQA_TK * dv;
    constexpr int NRT = (ACE_GQA_TK * DCAP / 16 + (ACE_ATT_WARP_N * NW) - 1) / (ACE_ATT_WARP_N * NW);

    /* q：本 lane 只持组内偏移 ln + j*LG 这 NC 个维度、NH 个 head */
    float qv[NH][NC];
    #pragma unroll
    for (int i = 0; i < NH; i++) {
        int qb = (m * H + (hb + i)) * D;
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            int d = ln + j * LG;
            qv[i][j] = (d < D) ? ace_to_f32(Q[qb + d]) : 0.0f;
        }
    }

    float mx[NH], den[NH], acc[NH][NC];
    #pragma unroll
    for (int i = 0; i < NH; i++) {
        mx[i] = -3.402823466e+38f;
        den[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < NC; j++) acc[i][j] = 0.0f;
    }

    int ntiles = (shi > slo) ? ((shi - slo + ACE_GQA_TK - 1) / ACE_GQA_TK) : 0;
    int4 kreg[NRT], vreg[NRT];
    float ksreg = 0.0f, vsreg = 0.0f;
    if (ntiles > 0) {
        #pragma unroll
        for (int r = 0; r < NRT; r++) {
            kreg[r].x = 0; kreg[r].y = 0; kreg[r].z = 0; kreg[r].w = 0;
            vreg[r] = kreg[r];
        }
        ace_gqa_fetch_tile<NRT, ACE_GQA_TK, SEL>(kreg, vreg, &ksreg, &vsreg, nv, nthreads,
                                                lid, dv, Kq, Vq, Ksc, Vsc, slo, shi,
                                                kvh, D, Hkv, rlist);
    }

    for (int ti = 0; ti < ntiles; ti++) {
        int kt0 = slo + ti * ACE_GQA_TK;
        int ntok = shi - kt0;
        if (ntok > ACE_GQA_TK) ntok = ACE_GQA_TK;

        #pragma unroll
        for (int r = 0; r < NRT; r++) {
            int i = lid + r * nthreads;
            if (i < nv) {
                ((int4*)sh_k)[i] = kreg[r];
                ((int4*)sh_v)[i] = vreg[r];
            }
        }
        if (lid < ACE_GQA_TK && lid < ntok) {
            sh_ks[lid] = ksreg;
            sh_vs[lid] = vsreg;
        }
        __syncthreads();

        if (ti + 1 < ntiles) {
            ace_gqa_fetch_tile<NRT, ACE_GQA_TK, SEL>(kreg, vreg, &ksreg, &vsreg, nv, nthreads,
                                                    lid, dv, Kq, Vq, Ksc, Vsc,
                                                    kt0 + ACE_GQA_TK, shi, kvh, D, Hkv,
                                                    rlist);
        }

        /* 每组依次处理属于它的 token；最后一步可能有的组没有活，用「读 0 号
         * token、丢弃结果」保持组间不分支（shuffle 需要同组 lane 全部在）。 */
        int nsteps = (ntok + NG - 1) / NG;
        for (int it = 0; it < nsteps; it++) {
            int tt = it * NG + lg;
            int ok = (tt < ntok) ? 1 : 0;
            int tv = ok ? tt : 0;
            float kf[NC];
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                int d = ln + j * LG;
                kf[j] = (d < D) ? (float)sh_k[tv * D + d] : 0.0f;
            }
            float sc[NH];
            #pragma unroll
            for (int i = 0; i < NH; i++) {
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < NC; j++) s += qv[i][j] * kf[j];
                #pragma unroll
                for (int off = LG >> 1; off > 0; off >>= 1) s += ACE_ATT_SHFL_XOR(s, off);
                sc[i] = s * (sh_ks[tv] * scale);
            }
            float vs = sh_vs[tv];
            if (ok) {
                #pragma unroll
                for (int i = 0; i < NH; i++) {
                    float score = sc[i];
                    int up = (score > mx[i]);
                    float nm = up ? score : mx[i];
                    float alpha = up ? expf(mx[i] - nm) : 1.0f;
                    float p = up ? 1.0f : expf(score - nm);
                    den[i] = den[i] * alpha + p;
                    float pv = p * vs;
                    #pragma unroll
                    for (int j = 0; j < NC; j++) {
                        int d = ln + j * LG;
                        float vf = (d < D) ? (float)sh_v[tv * D + d] : 0.0f;
                        acc[i][j] = acc[i][j] * alpha + pv * vf;
                    }
                    mx[i] = nm;
                }
            }
        }
        __syncthreads();
    }

    /* 跨组合并：逐组把状态搬进本 wave 的缓冲区，并入组 0。 */
    float* mg = sh_mg + wave * NBL;
    for (int g = 1; g < NG; g++) {
        if (lg == g) {
            #pragma unroll
            for (int i = 0; i < NH; i++) {
                #pragma unroll
                for (int j = 0; j < NC; j++) mg[(i * LG + ln) * NC + j] = acc[i][j];
                if (ln == 0) {
                    mg[LG * NC * NH + 2 * i] = mx[i];
                    mg[LG * NC * NH + 2 * i + 1] = den[i];
                }
            }
        }
        __syncthreads();
        if (lg == 0) {
            #pragma unroll
            for (int i = 0; i < NH; i++) {
                float om = mg[LG * NC * NH + 2 * i];
                float od = mg[LG * NC * NH + 2 * i + 1];
                float nm = (om > mx[i]) ? om : mx[i];
                /* 两组都没 token 时 mx = om = -inf，exp(-inf-(-inf)) 是 NaN；
                 * 用相等判断挡掉（此时 od = 0，den 不变）。 */
                float beta = (mx[i] == nm) ? 1.0f : expf(mx[i] - nm);
                float gamma = (om == nm) ? 1.0f : expf(om - nm);
                den[i] = den[i] * beta + od * gamma;
                #pragma unroll
                for (int j = 0; j < NC; j++) {
                    float oa = mg[(i * LG + ln) * NC + j];
                    acc[i][j] = acc[i][j] * beta + oa * gamma;
                }
                mx[i] = nm;
            }
        }
        __syncthreads();
    }

    /* 只有组 0 的 lane 覆盖了全部 D 个维度（ln + j*LG，ln < LG、j < NC）。 */
    if (lg == 0 && hwrite) {
        #pragma unroll
        for (int i = 0; i < NH; i++) {
            size_t sb = ((size_t)split * (size_t)(M * H) + (size_t)(m * H + (hb + i))) *
                        (size_t)(D + 2);
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                int d = ln + j * LG;
                if (d < D) scratch[sb + d] = acc[i][j];
            }
            if (ln == 0) {
                scratch[sb + D] = mx[i];
                scratch[sb + D + 1] = den[i];
            }
        }
    }
}

/* ============================================================================
 * decode GQA 合并 第二代（v1.15.0）
 *
 * 第一代（ace_attention_gqa_decode_body）在 MI50 上实测 D=256 decode
 * 93 us（KV 只有 4 MB，对应 43 GB/s），反汇编统计每个 token 约 156 条指令，
 * 其中真正做 MAC 的不到两成：剩下的是一次 8 个 ds_read_i8 + 8 次 int8→float
 * 转换（每个 q head 都重复付）、每 token 一次 6 步 shuffle 归约、每 token 一次
 * acc = acc*alpha + p*v 的在线 softmax 以及大量掩码分支（s_and_saveexec /
 * s_cbranch_execz / v_cndmask）和寄存器搬运（v_mov）。
 *
 * 这一代改了四件事：
 *  1. tile 搬入时就把 K、V 反量化成 fp32 存进 LDS（量化缩放留到 score 和 p 上，
 *     所以搬入只做符号扩展 + int→float 转换）。gq 个 q head 复用同一份结果，
 *     每元素只付一次转换。
 *  2. 内循环完全按 TK（编译期）展开且没有 per-token 分支：无效 token 的 K/V
 *     搬入时写 0，score 掩码用 -inf，exp(-inf)=0 自然把 p 归零。
 *  3. softmax 改成 tile 级：一个 tile 只算一次 max、一次 exp、一次 acc 缩放，
 *     不是每个 token 都做一遍在线更新。
 *  4. 每 lane 负责的维度是 lane + j*ws（连续 lane 读连续地址），LDS 无 bank
 *     冲突；行宽 DCAP+4 让不同 token 的行错开。
 *
 * 限制（host 侧保证）：M == 1（所有 head 的可见区间相同）、D == NC*ws、
 * D % 16 == 0、gq >= 2。其它形状仍走第一代 / split 路径。
 * ========================================================================== */

template <typename T, int NC, int DCAP, int TK>
__device__ __forceinline__ void ace_attention_gqa2_decode_body(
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

    /* M == 1：所有 head 的可见区间相同（cur = N-1）。 */
    int lo = 0, hi = N;
    {
        int cur = N - 1;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) {
            int wl = cur - winsz + 1;
            if (wl > lo) lo = wl;
        }
        if (lo < 0) lo = 0;
        if (hi < lo) hi = lo;
    }
    int len = hi - lo;
    int chunk = (len > 0) ? ((len + nsplit - 1) / nsplit) : 0;
    int slo = lo + split * chunk;
    int shi = slo + chunk;
    if (slo > hi) slo = hi;
    if (shi > hi) shi = hi;
    if (shi < slo) shi = slo;

    /* LDS：K/V 各 TK 行，行宽 DCAP+4（float）——尾 4 个 float 只是让下一行的
     * 起始字在不同 bank 上，同时保证 16 字节对齐（DCAP 是 16 的倍数）。 */
    __shared__ __align__(16) float sh_k[TK * (DCAP + 4)];
    __shared__ __align__(16) float sh_v[TK * (DCAP + 4)];

    const int krow = DCAP + 4;
    constexpr int nq = DCAP / 4;          /* 每个 token 的 4 元素组数（2 的幂） */
    const int nquad = TK * nq;

    float qv[NC];
    int qbase = (m * H + h) * D;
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

    for (int kt0 = slo; kt0 < shi; kt0 += TK) {
        int ntok = shi - kt0;
        if (ntok > TK) ntok = TK;

        /* ---- tile 搬入 + 反量化（K、V 各付一次，gq 个 head 共用） ----
         * K 乘上 (Ksc*scale)、V 乘上 Vsc，于是内循环里 score 和 p 都不再需要
         * 逐 token 的乘法。t 由常量 nq 求商（2 的幂，编译成移位）。 */
        for (int i = lid; i < nquad; i += nthreads) {
            int t = i / nq;
            int q = i - t * nq;
            float4 kf, vf;
            if (t < ntok) {
                size_t b = ((size_t)(kt0 + t) * Hkv + hk) * (size_t)D +
                           (size_t)q * 4;
                unsigned int kw = *(const unsigned int*)(Kq + b);
                unsigned int vw = *(const unsigned int*)(Vq + b);
                /* 缩放直接从全局读（同 token 的线程读同一地址，L1 广播），
                 * 省掉“先写 LDS 再屏障再读”的一轮屏障。 */
                float ks = Ksc[(size_t)(kt0 + t) * Hkv + hk] * scale;
                float vs = Vsc[(size_t)(kt0 + t) * Hkv + hk];
                kf.x = (float)((int)(kw << 24) >> 24) * ks;
                kf.y = (float)((int)(kw << 16) >> 24) * ks;
                kf.z = (float)((int)(kw << 8) >> 24) * ks;
                kf.w = (float)((int)kw >> 24) * ks;
                vf.x = (float)((int)(vw << 24) >> 24) * vs;
                vf.y = (float)((int)(vw << 16) >> 24) * vs;
                vf.z = (float)((int)(vw << 8) >> 24) * vs;
                vf.w = (float)((int)vw >> 24) * vs;
            } else {
                /* 尾 tile 的空槽写 0，避免把上一 tile 的残值以 NaN 带进累加。 */
                kf.x = 0.0f; kf.y = 0.0f; kf.z = 0.0f; kf.w = 0.0f;
                vf = kf;
            }
            *((float4*)(sh_k + t * krow + q * 4)) = kf;
            *((float4*)(sh_v + t * krow + q * 4)) = vf;
        }
        __syncthreads();

        /* ---- 本 tile 的 TK 个 score：q·k 后波内归约 ---- */
        float s[TK];
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            float a = 0.0f;
            const float* kp = sh_k + t * krow + lane;
            #pragma unroll
            for (int j = 0; j < NC; j++) a += qv[j] * kp[j * ws];
            for (int off = ws >> 1; off > 0; off >>= 1)
                a += ACE_ATT_SHFL_XOR(a, off);
            s[t] = a;
        }

        /* ---- tile 级 softmax：一次 max、一次 exp、一次 acc 缩放 ----
         * 有效 token 已经是 -inf（exp 后为 0），不需要分支；exp 用硬件
         * v_exp_f32（__expf）—— 精确 expf 在 gfx906 上展开成 10 条指令，
         * 而这里每个 tile 有 TK+1 次 exp。 */
        float tmax = -3.402823466e+38f;
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            float v = (t < ntok) ? s[t] : -3.402823466e+38f;
            s[t] = v;
            if (v > tmax) tmax = v;
        }
        float nmx = (tmax > mx) ? tmax : mx;
        float alpha = __expf(mx - nmx);      /* 不需要更新时恰为 exp(0)=1 */
        float psum = 0.0f;
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            float p = __expf(s[t] - nmx);
            s[t] = p;
            psum += p;
        }
        den = den * alpha + psum;
        #pragma unroll
        for (int j = 0; j < NC; j++) acc[j] *= alpha;
        mx = nmx;

        /* ---- P·V：把本 tile 的 TK 个 token 累加进 acc ---- */
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            float pv = s[t];
            const float* vp = sh_v + t * krow + lane;
            #pragma unroll
            for (int j = 0; j < NC; j++) acc[j] += pv * vp[j * ws];
        }
        __syncthreads();
    }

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
