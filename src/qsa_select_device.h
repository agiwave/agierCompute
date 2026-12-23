/**
 * @file qsa_select_device.h
 * @brief CUDA/HIP 共用的 Qwen4 QSA indexer 设备端模板（块打分 + 块选择）
 *
 * 由 hip_builtin_qsa.cpp / cuda_builtin_qsa.cpp 在构建期静态编译为 hsaco /
 * fatbin 并嵌入后端库，运行时不经过 HIPRTC / NVRTC。语义与 Strata 的
 * `qsa_index` + `topk_512`（split/src、engine/src/kernels/cuda/qsa.cu）一致：
 *
 *   块分数   score[b] = Σ_h relu(dot(K[b], Q[h]))         （逐 head 取 relu 再求和）
 *   选择规则   宽度 width = min(n_kv, top_k + block - 1)
 *              每行取分数最大的 width 个 cell；同分按 cell 下标升序
 *              输出按绝对位置升序
 *
 * 为什么是「块分数」而不是逐 cell 分数：一个池化块里的 block 个 cell 分数完全
 * 相同（QSA 每 block 个 token 池化成一个 key），所以逐 cell 的 top-k 等价于
 * 「按块排序 + 边界块只取前 rem 个 cell」。同分规则也随之变成「块下标升序」，
 * 输出仍然升序，因此本内核直接用块下标扫描输出，不需要再排一次。
 *
 * 精度：Q/K/score 全部 FP32。Strata 的 indexer key 是 FP32（docs 里明确拒绝
 * FP16/INT8：选择边界对舍入敏感），所以这一条路径没有 f16/bf16 实例。
 * 两处实现（本文件与 RTC 版本）在数值上可能差最后几位，选择结果的差别只在
 * 「分数几乎相等」的边界块上，与 Strata 自己 block_scores(FP32) 相对
 * qsa_index(FP64 累加) 的关系相同。
 */
#ifndef ACE_QSA_SELECT_DEVICE_H
#define ACE_QSA_SELECT_DEVICE_H

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#if defined(__HIP__) || defined(__HIPCC__)
#define ACE_QSA_WS() ((int)warpSize)
#define ACE_QSA_SHFL_DOWN(v, o) __shfl_down((v), (o))
#define ACE_QSA_SHFL_XOR(v, o) __shfl_xor((v), (o))
#define ACE_QSA_SHFL_UP(v, o) __shfl_up((v), (o))
#define ACE_QSA_SHFL(v, s) __shfl((v), (s))
#else
#define ACE_QSA_WS() 32
/* CUDA 的 *_sync 变体要求 mask 恰好等于真实参与集合。这些原语大部分在
 * 「只有 wave 0 / 只有 lane < nwv」这类条件分支里调用，写死 0xffffffff
 * 会让只到达一部分 lane 的 shfl 死等（sm_86 实测：qsa block topk 的
 * scan 第二段只有 8 个 lane 活跃，之后卡在 cuda_sm70_shflsync_up_p 里，
 * GPU 100% 占用、调用永不返回）。__activemask() 才是这里的正确语义。 */
#define ACE_QSA_SHFL_DOWN(v, o) __shfl_down_sync(__activemask(), (v), (o))
#define ACE_QSA_SHFL_XOR(v, o) __shfl_xor_sync(__activemask(), (v), (o))
#define ACE_QSA_SHFL_UP(v, o) __shfl_up_sync(__activemask(), (v), (o))
#define ACE_QSA_SHFL(v, s) __shfl_sync(__activemask(), (v), (s))
#endif

/* 块打分：score[m][b] = Σ_h relu(dot(K[b], Q[m,h]))。
 *
 * 一个 wave 负责一条 query 的一段 block：Hq 是 2 的幂时把 wave 按 head 切成
 * Hq 组（每组 lph = ws/Hq 个 lane），四个 head 的点积同时算，最后 wave 内
 * 一次 6 步归约就得到整块分数——与「逐 head 一次 wave 归约」相比 shuffle
 * 从 4×6 降到 6 步。Q 的切片只有 8 个 float 且被整行复用（驻留 L1/L2），
 * 每个 block 只需要读 K[b] 的 512B。
 * grid = (nchunk, M)，grid.y 是一条 query，grid.x 把这条 query 的 block
 * 范围切开，让 decode（M=1）也能填满 GPU。
 *
 * Hq 不是 2 的幂（或大于 wave）时退回「逐 head 一次整 wave 归约」：
 * 同样正确，只是 shuffle 多 4 倍。 */
__device__ __forceinline__ void ace_qsa_block_score_body(
    int M, int nblk, int Hq, int D,
    const float* __restrict__ Q, const float* __restrict__ K,
    float* __restrict__ S, int sstride) {
    const int m = (int)(blockIdx.y);
    if (m >= M) return;
    const int ws = ACE_QSA_WS();
    const int nw = (int)(blockDim.x) / ws;
    const int lane = (int)(threadIdx.x) % ws;
    const int wave = (int)(threadIdx.x) / ws;
    const int c = (int)(blockIdx.x);
    const int nchunk = (int)(gridDim.x);   /* 由 launcher 按 M 决定 */

    /* 本 workgroup 的 block 区间，nw 个 wave 交替处理 */
    const int per = (nblk + nchunk - 1) / nchunk;
    int b0 = c * per;
    int b1 = b0 + per;
    if (b1 > nblk) b1 = nblk;
    if (b0 > nblk) b0 = nblk;

    float* srow = S + (size_t)m * (size_t)sstride;
    const bool grouped = (Hq > 0) && ((Hq & (Hq - 1)) == 0) && (Hq <= ws) &&
                         (((ws / Hq) & (ws / Hq - 1)) == 0);

    if (grouped) {
        const int lph = ws / Hq;         /* 每个 head 分到的 lane 数 */
        const int hh = lane / lph;
        const int sub = lane - hh * lph;
        const float* qp = Q + ((size_t)m * (size_t)Hq + (size_t)hh) * (size_t)D;
        for (int b = b0 + wave; b < b1; b += nw) {
            const float* kp = K + (size_t)b * (size_t)D;
            float acc = 0.0f;
            for (int d = sub; d < D; d += lph) acc += qp[d] * kp[d];
            for (int off = lph / 2; off > 0; off >>= 1) acc += ACE_QSA_SHFL_DOWN(acc, off);
            acc = fmaxf(acc, 0.0f);       /* relu 是逐 head 的 */
            for (int off = lph; off < ws; off <<= 1) acc += ACE_QSA_SHFL_XOR(acc, off);
            if (lane == 0) srow[b] = acc;
        }
    } else {
        for (int b = b0 + wave; b < b1; b += nw) {
            const float* kp = K + (size_t)b * (size_t)D;
            float total = 0.0f;
            for (int h = 0; h < Hq; h++) {
                const float* qp = Q + ((size_t)m * (size_t)Hq + (size_t)h) * (size_t)D;
                float acc = 0.0f;
                for (int d = lane; d < D; d += ws) acc += qp[d] * kp[d];
                for (int off = ws / 2; off > 0; off >>= 1) acc += ACE_QSA_SHFL_DOWN(acc, off);
                total += fmaxf(acc, 0.0f);
            }
            if (lane == 0) srow[b] = total;
        }
    }
}

/* 多 query × 同一块的寄存器分块打分（Hq=4、D=128 专用）。
 *
 * 上面那个版本一个 wave 算一个 (m, b)：K[b] 被 4 个 head 组各读一遍，而且每个
 * (m, b) 都要重新读一次 K[b]。prefill（M=512、32k 上下文）时的全局流量是
 * 8.6 GB，实测 1.16 TB/s（接近 MI50 的带宽），算力只有 577 GFLOPS、约峰值的
 * 4%，瓶颈在访存而不是乘加（docs/QWEN4_ROOFLINE_2026-12.md §3.5e）。
 *
 * 这里把「一个 lane 的活」换成：一条 query 的 4 个 head + D/4 = 32 维。
 *   - 一块 32 维的 K 只读一次，4 个 head 共用（4 次乘加 / 一个 float）；
 *   - Q 的 4×32 个 float 常驻寄存器，整条 query 只读一次；
 *   - 一个 workgroup 的 NT/4 组 lane 同时挂在很多条 query 上，K[b] 的读在
 *     组间被合并成一次（同一 wave 的组读同一块，L1 里也留得住）。
 * 每个 lane 每块：8 次 float4 读 + 128 次乘加 + 8 次 shuffle。
 *
 * 为什么是 4 个 lane、32 维：归约走 gfx906 的 ds_bpermute（DS 单元），实测
 * 一次约等于 5 次乘加的发射时间，是这里最贵的一步（把归约去掉后同一份
 * 代码 1.58 → 0.78 ms）。8 个 lane 一组时要 3 步归约 × 4 个 head = 12 次，
 * 摊到 64 次乘加上；4 个 lane 一组只要 2 步 × 4 = 8 次，摊到 128 次乘加上，
 * 密度降到 1/16（另一条路「每 lane 2 个 head + 32 维」把归约降到 5 次，但
 * 每 lane 只有 64 次乘加、K 的读翻倍，实测反而慢到 2.72 ms）。
 *
 * 归约：lane = c + 4*g，同组 4 个 lane 下标连续，xor 1/2 落在组内；每组
 * 拿到的是 4 个 head 各自完整的点积，先 relu 再按 h 升序相加。每个 head 的
 * 32 维分 4 条链再合并，所以与参考实现的差别只在最后几位的结合顺序上
 * （测试用整数数据，逐位相同）。组内 lane 0 写一个 float。
 * grid = (块分片, ceil(M / QG))，NT/4 组按「QG 条 query × BG 个块」铺开
 * （QG×BG = NT/4），每组的块步长就是 BG。 */
template <int NT>
__device__ __forceinline__ void ace_qsa_block_score_tile_body(
    int M, int nblk, const float* __restrict__ Q, const float* __restrict__ K,
    float* __restrict__ S, int sstride, int QG, int BG) {
    const int Hq = 4, D = 128, LA = 4, NC = 32;
    const int tid = (int)(threadIdx.x);
    const int c = tid & (LA - 1);          /* 本 lane 负责的 32 维 */
    const int gi = tid >> 2;               /* 组号 0..NT/4-1 */
    /* 组按 (query, 块) 铺开：QG 条 query × BG 个块 = NT/4 组。prefill 用
     * QG=32/BG=1（一组一条 query、一个块，全部组读同一块、读被合并），
     * decode（M 很小）用 QG=1/BG=32（一组一个块，同一 wave 里 32 个块在飞，
     * 这时 K 本来就没有跨 query 的复用）。 */
    const int ql = gi % QG;
    const int bl = gi / QG;
    const int m = (int)(blockIdx.y) * QG + ql;
    if (m >= M) return;                    /* 下面没有块内屏障，可以提前退出 */

    float q[Hq][NC];
    {
        const float* qb = Q + ((size_t)m * (size_t)Hq) * (size_t)D + c * NC;
        #pragma unroll
        for (int h = 0; h < Hq; h++) {
            const float4* v = (const float4*)(qb + h * D);
            #pragma unroll
            for (int i = 0; i < NC / 4; i++) {
                const float4 t = v[i];
                q[h][i * 4 + 0] = t.x;
                q[h][i * 4 + 1] = t.y;
                q[h][i * 4 + 2] = t.z;
                q[h][i * 4 + 3] = t.w;
            }
        }
    }

    const int per = (nblk + (int)gridDim.x - 1) / (int)gridDim.x;
    int b0 = (int)(blockIdx.x) * per;
    int b1 = b0 + per;
    if (b1 > nblk) b1 = nblk;
    if (b0 > nblk) b0 = nblk;
    float* srow = S + (size_t)m * (size_t)sstride;

    for (int b = b0 + bl; b < b1; b += BG) {
        const float4* kv4 = (const float4*)(K + (size_t)b * (size_t)D + c * NC);
        float4 vv[NC / 4];
        #pragma unroll
        for (int i = 0; i < NC / 4; i++) vv[i] = kv4[i];
        /* 每个 head 四条累加链（每 8 维一条）：16 条独立链，乘加的延迟不用等 */
        float a[Hq][4];
        #pragma unroll
        for (int h = 0; h < Hq; h++)
            #pragma unroll
            for (int q4 = 0; q4 < 4; q4++) a[h][q4] = 0.0f;
        #pragma unroll
        for (int i = 0; i < NC / 4; i++) {
            const float kv[4] = {vv[i].x, vv[i].y, vv[i].z, vv[i].w};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float x = kv[j];
                const int o = i * 4 + j;
                #pragma unroll
                for (int h = 0; h < Hq; h++) a[h][i >> 1] += q[h][o] * x;
            }
        }
        float tot = 0.0f;
        #pragma unroll
        for (int h = 0; h < Hq; h++) {
            float v = (a[h][0] + a[h][1]) + (a[h][2] + a[h][3]);
            #pragma unroll
            for (int off = 1; off < LA; off <<= 1) v += ACE_QSA_SHFL_XOR(v, off);
            tot += fmaxf(v, 0.0f);
        }
        if (c == 0) srow[b] = tot;
    }
}

/* f32 -> 全序 uint 键（与 Strata 的 order_key 相同）：+0.0f 把 -0.0 折成 +0.0，
 * NaN 排到最小（永不被选中）。分数由 relu 求和而来，实际只会走非负分支。 */
__device__ __forceinline__ unsigned int ace_qsa_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const unsigned int b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/* ---- 块内并行原语 ----------------------------------------------------------
 * 这三个原语都要求调用它的整个 workgroup 都到达（内部有 __syncthreads），
 * 且 NT 必须是 blockDim.x。它们取代的是原版里「线程 0 串行扫 256/nt 个
 * 共享单元」的写法：decode（M=1）只有一个 workgroup 时，那几段串行循环
 * 单独就占了 topk 固定开销的大头。 */

/* NT 个线程的独占前缀和；*total 回填总和。 */
template <int NT>
__device__ __forceinline__ int ace_qsa_block_scan(
    int val, volatile int* s_wave, volatile int* s_tot, int* total) {
    const int ws = ACE_QSA_WS();
    const int nwv = NT / ws;
    const int lane = (int)threadIdx.x % ws;
    const int wave = (int)threadIdx.x / ws;
    int incl = val;
    for (int off = 1; off < ws; off <<= 1) {
        const int t = ACE_QSA_SHFL_UP(incl, off);
        if (lane >= off) incl += t;
    }
    if (lane == ws - 1) s_wave[wave] = incl;      /* 各 wave 的包含和 */
    __syncthreads();
    if (wave == 0 && lane < nwv) {
        const int own = s_wave[lane];
        int w = own;
        for (int off = 1; off < ws; off <<= 1) {
            const int t = ACE_QSA_SHFL_UP(w, off);
            if (lane >= off) w += t;
        }
        s_wave[lane] = w - own;                   /* wave 的独占前缀 */
        if (lane == nwv - 1) s_tot[0] = w;        /* 总和 */
    }
    __syncthreads();
    *total = s_tot[0];
    return s_wave[wave] + incl - val;
}

/* 256 桶直方图里选「排名第 need 大（0 起）」的桶：返回最大的 v 使
 * Σ_{u≥v} hist[u] ≥ need，以及 gt = Σ_{u>v} hist[u]。
 * 只有 wave 0 干活：每个 lane 持 per = 256/ws 个桶，wave 内做前缀和 + 6 步
 * 归约，不需要块级屏障（调用方在前后各加一次）。
 */
__device__ __forceinline__ void ace_qsa_pick_bucket(
    const int* hist, int need, volatile int* s_pv, volatile int* s_pgt) {
    const int ws = ACE_QSA_WS();
    const int lane = (int)threadIdx.x % ws;
    /* 只有 wave 0 干活，但**不能提前 return**：调用方在这个函数之后还有
     * __syncthreads()，而 CUDA 上"部分线程已退出 + 块内屏障"是未定义行为
     * （sm_86 实测直接挂死，HIP 的 s_barrier 因为能扣掉已退出的 wave 才没事）。
     * 所以这里把整段包进条件而不是 return，所有线程都能到达后面的屏障。 */
    if ((int)threadIdx.x < ws) {
        const int per = 256 / ws;                     /* wave64 → 4，wave32 → 8 */
        int c[8];
        int local = 0;
        for (int i = 0; i < 8; i++) {
            c[i] = (i < per) ? hist[lane * per + i] : 0;
            local += c[i];
        }
        int incl = local;
        for (int off = 1; off < ws; off <<= 1) {
            const int t = ACE_QSA_SHFL_UP(incl, off);
            if (lane >= off) incl += t;
        }
        const int total = ACE_QSA_SHFL(incl, ws - 1);
        int acc = total - incl;                       /* 比本段所有桶都高的键数 */
        int best = -1, bestgt = 0;
        /* 只有「本段之上还不够 need」的那一段会跨越：acc >= need 的 lane 说明
        * 更大的桶已经够数，不能算命中（否则多个 lane 同时命中，gt 会被重复累加）。 */
        if (acc < need) {
            for (int i = 7; i >= 0; i--) {
                if (i < per) {
                    if (acc + c[i] >= need) { best = lane * per + i; bestgt = acc; break; }
                    acc += c[i];
                }
            }
        }
        int bv = best;                                /* 只有一个 lane 命中 */
        for (int off = ws / 2; off > 0; off >>= 1) {
            const int t = ACE_QSA_SHFL_XOR(bv, off);
            if (t > bv) bv = t;
        }
        int g = (best >= 0) ? bestgt : 0;
        for (int off = ws / 2; off > 0; off >>= 1) g += ACE_QSA_SHFL_XOR(g, off);
        if (lane == 0) {
            /* need > 全部键数（调用方保证不会）时退回「最高桶、零个更高」，与串行
            * 版本的初值一致，不让阈值变成无意义的值。 */
            if (bv < 0) { bv = 0; g = 0; }
            s_pv[0] = bv;
            s_pgt[0] = g;
        }
    }
}

/* NT 线程的 unsigned 最大值 / 最小值归约。 */
template <int NT>
__device__ __forceinline__ unsigned int ace_qsa_block_maxu(
    unsigned int v, volatile unsigned int* s_red) {
    const int ws = ACE_QSA_WS();
    const int nwv = NT / ws;
    const int lane = (int)threadIdx.x % ws;
    const int wave = (int)threadIdx.x / ws;
    for (int off = ws / 2; off > 0; off >>= 1) {
        const unsigned int t = ACE_QSA_SHFL_XOR(v, off);
        if (t > v) v = t;
    }
    if (lane == 0) s_red[wave] = v;
    __syncthreads();
    if (wave == 0) {
        unsigned int r = (lane < nwv) ? s_red[lane] : 0u;
        for (int off = ws / 2; off > 0; off >>= 1) {
            const unsigned int t = ACE_QSA_SHFL_XOR(r, off);
            if (t > r) r = t;
        }
        if (lane == 0) s_red[0] = r;
    }
    __syncthreads();
    return s_red[0];
}

template <int NT>
__device__ __forceinline__ unsigned int ace_qsa_block_minu(
    unsigned int v, volatile unsigned int* s_red) {
    const int ws = ACE_QSA_WS();
    const int nwv = NT / ws;
    const int lane = (int)threadIdx.x % ws;
    const int wave = (int)threadIdx.x / ws;
    for (int off = ws / 2; off > 0; off >>= 1) {
        const unsigned int t = ACE_QSA_SHFL_XOR(v, off);
        if (t < v) v = t;
    }
    if (lane == 0) s_red[wave] = v;
    __syncthreads();
    if (wave == 0) {
        unsigned int r = (lane < nwv) ? s_red[lane] : 0xffffffffu;
        for (int off = ws / 2; off > 0; off >>= 1) {
            const unsigned int t = ACE_QSA_SHFL_XOR(r, off);
            if (t < r) r = t;
        }
        if (lane == 0) s_red[0] = r;
    }
    __syncthreads();
    return s_red[0];
}

/* 块选择：4 级 8 位基数选择找第 kb 大的块分数，然后按下标升序输出整块 +
 * 边界块前 rem 个 cell + 尾部残余 cell。
 *
 * NT 是 blockDim.x（256 或 1024）。decode 只有一行（M=1）时整个 topk 只有
 * 一个 workgroup，访存并行度全靠 threads × 每线程未完成请求数，所以用 1024
 * 线程；prefill 一行一个 workgroup 已能填满 GPU，用 256 线程保持占用率。
 *
 * PER > 0 时每线程把 ceil(nbid/NT) 个键缓存在寄存器里（见函数内注释），
 * 调用方必须保证 nbid <= NT*PER；PER == 0 为每遍回全局读取的通用版。
 *
 * 参数与 builtin_qsa_block_topk 的 ABI 一致；n_kv 由 N 与行号推出
 * （n_kv = N - M + 1 + row，与 builtin_attention_sel 的 cur+1 同口径）。 */
template <int NT, int PER = 0>
__device__ __forceinline__ void ace_qsa_block_topk_body(
    int M, int N, int block, int top_k, int nblk, int sstride,
    const float* __restrict__ S, int* __restrict__ cells,
    int* __restrict__ ncells, int sel_stride) {
    const int row = (int)(blockIdx.x);
    if (row >= M) return;
    const int nt = NT;
    const int tid = (int)(threadIdx.x);

    const int nkv = N - M + 1 + row;
    if (nkv <= 0) {   /* 这一行还没有可见的 cell */
        if (tid == 0 && ncells) ncells[row] = 0;
        return;
    }
    const int nbid = nkv / block;
    const int tail = nkv - nbid * block;
    int width = nkv;
    const int wmax = top_k + block - 1;
    if (width > wmax) width = wmax;
    if (width > sel_stride) width = sel_stride;
    int fromb = width - tail;
    if (fromb < 0) fromb = 0;
    const int kb = fromb / block;
    const int rem = fromb - kb * block;

    int* grow = cells + (size_t)row * (size_t)sel_stride;
    const float* srow = S + (size_t)row * (size_t)sstride;
    if (tid == 0 && ncells) ncells[row] = width;

    /* 全部块都进选择：列表就是从 0 到 n_kv-1 的恒等映射（source 的
     * 「context 不超过预算时选择跳过」就是这一支）。 */
    if (kb >= nbid) {
        for (int i = tid; i < width; i += nt) grow[i] = i;
        return;
    }

    /* 跨线程传值用的共享变量一律 volatile：只靠 __syncthreads() 分隔时，
     * hipcc 会把共享标量读缓存在寄存器里（实测边界块的值有时读不到），
     * 这里用 volatile 明确要求每次重新读。s_hist 要跑 atomicAdd，保持非 volatile。 */
    __shared__ int s_hist[256];
    __shared__ volatile int s_wave[NT / 32 + 1];      /* wave 前缀和 */
    __shared__ volatile int s_tot;
    __shared__ volatile unsigned int s_red[NT / 32 + 1];
    __shared__ volatile int s_pv;                     /* 本级选中的桶 */
    __shared__ volatile int s_pgt;
    __shared__ volatile int s_bnd;

    if (tid == 0) { s_bnd = -1; s_pv = 0; s_pgt = 0; }
    __syncthreads();

    /* 每线程负责一段连续的块区间 [c0, c1)：缓存版固定 PER 个，非缓存版按
     * ceil(nbid / nt) 切。
     *
     * PER > 0：把这段的键一次读进寄存器（PER 个 unsigned），后面 4 级直方图 +
     * 计数 + 边界块 + 输出都从寄存器走。decode 只有一个 workgroup，单
     * workgroup 的全局有效带宽实测约 4.5 GB/s，所以「读几遍」直接决定耗时；
     * 缓存后只读一遍。要求 nbid <= NT*PER（launcher 选 PER 时保证）。 */
    const int per = (PER > 0) ? PER : (nbid + nt - 1) / nt;
    const int c0 = (tid * per < nbid) ? tid * per : nbid;
    const int c1 = (c0 + per < nbid) ? c0 + per : nbid;
    const int nru = (PER > 0) ? PER : (c1 - c0);   /* 循环上界：缓存版固定 PER */

    unsigned int kk[PER > 0 ? PER : 1];
    if (PER > 0) {
        #pragma unroll
        for (int u = 0; u < PER; u++) {
            const int i = c0 + u;
            kk[u] = (i < c1) ? ace_qsa_order_key(srow[i]) : 0u;
        }
    }
    /* 第 u 个块（c0 + u）的键：缓存版取自寄存器，非缓存版回全局。 */
    #define ACE_QSA_KEY(u) ((PER > 0) ? kk[u] : ace_qsa_order_key(srow[c0 + (u)]))

    /* 一次发起 U 个 block 的取数：decode 只有一个 workgroup 时全靠这些
     * 未完成请求掩盖全局访存延迟（U=4、256 线程时实测 0.451 ms，见
     * docs/QWEN4_ROOFLINE_2026-12.md §3.5d）。 */
    const int U = 8;
    int above = 0;
    unsigned int thr = 0u;
    for (int level = 0; level < 4; level++) {
        for (int i = tid; i < 256; i += nt) s_hist[i] = 0;
        __syncthreads();
        const int sh = 32 - 8 * level;
        const int bsh = 24 - 8 * level;
        const unsigned int prefix = thr;
        const unsigned int pm = (level > 0) ? (prefix >> sh) : 0u;
        if (PER > 0) {
            #pragma unroll
            for (int u = 0; u < PER; u++) {
                if (c0 + u >= c1) break;
                const unsigned int key = kk[u];
                if (level == 0 || (key >> sh) == pm) {
                    atomicAdd(&s_hist[(key >> bsh) & 255u], 1);
                }
            }
        } else {
            for (int b = tid; b < nbid; b += nt * U) {
                unsigned int k[U];
                #pragma unroll
                for (int u = 0; u < U; u++) {
                    const int bb = b + u * nt;
                    k[u] = (bb < nbid) ? ace_qsa_order_key(srow[bb]) : 0u;
                }
                #pragma unroll
                for (int u = 0; u < U; u++) {
                    const int bb = b + u * nt;
                    const bool ok = (bb < nbid) && (level == 0 || (k[u] >> sh) == pm);
                    if (ok) atomicAdd(&s_hist[(k[u] >> bsh) & 255u], 1);
                }
            }
        }
        __syncthreads();
        ace_qsa_pick_bucket(s_hist, kb - above, &s_pv, &s_pgt);
        __syncthreads();
        thr = prefix | ((unsigned int)s_pv << bsh);
        above += s_pgt;
    }

    /* 每线程在自己那段区间里先统计 key > thr / key == thr 的个数并做前缀和，
     * 再按下标升序输出。输出位置 = 已保留的块数 × block，与块下标无关，
     * 因此升序扫描时两个计数器就够。（同分块的次序由前缀和 + 区间内计数
     * 决定，与设备上原子的到达顺序无关，跨后端一致。） */
    int gtc = 0, eqc = 0;
    if (PER > 0) {
        #pragma unroll
        for (int u = 0; u < PER; u++) {
            if (c0 + u >= c1) break;
            gtc += (kk[u] > thr) ? 1 : 0;
            eqc += (kk[u] == thr) ? 1 : 0;
        }
    } else {
        int b = c0;
        for (; b + U - 1 < c1; b += U) {   /* U 路展开：U 份未完成访存并行 */
            unsigned int k[U];
            #pragma unroll
            for (int u = 0; u < U; u++) k[u] = ace_qsa_order_key(srow[b + u]);
            #pragma unroll
            for (int u = 0; u < U; u++) {
                gtc += (k[u] > thr) ? 1 : 0;
                eqc += (k[u] == thr) ? 1 : 0;
            }
        }
        for (; b < c1; b++) {
            const unsigned int key = ace_qsa_order_key(srow[b]);
            if (key > thr) gtc++;
            else if (key == thr) eqc++;
        }
    }
    int gt_all = 0, eq_all = 0;
    const int gt_before = ace_qsa_block_scan<NT>(gtc, s_wave, &s_tot, &gt_all);
    __syncthreads();   /* 第一次扫描的 s_wave 读完之后再复用 */
    const int eq_before = ace_qsa_block_scan<NT>(eqc, s_wave, &s_tot, &eq_all);
    int eq_keep = kb - gt_all;
    if (eq_keep < 0) eq_keep = 0;

    /* 边界块：排名第 kb（0 起）的那个块，只取它前 rem 个 cell。
     * 若还有同分块没用完，它就是下一个同分块（下标次序，恰有一个）；
     * 否则是同分块用尽后分数最大的那个块（分数相同取下标最小）。
     * 这里不用共享内存原子：gfx906 上 atomicMin/atomicMax 作用在 LDS 上实测
     * 无效（atomicAdd 正常），改成「归约到共享槽位」，结果是确定的。 */
    if (rem > 0) {
        if (eq_keep < eq_all) {
            int local_eq = 0;
            for (int u = 0; u < nru; u++) {
                if (c0 + u >= c1) break;
                if (ACE_QSA_KEY(u) != thr) continue;
                if (eq_before + local_eq == eq_keep) { s_bnd = c0 + u; break; }
                local_eq++;
            }
        } else {
            unsigned int best = 0u;
            for (int u = 0; u < nru; u++) {
                if (c0 + u >= c1) break;
                const unsigned int key = ACE_QSA_KEY(u);
                if (key < thr && key > best) best = key;
            }
            const unsigned int bkey = ace_qsa_block_maxu<NT>(best, s_red);
            unsigned int cand = (unsigned int)nbid;
            for (int u = 0; u < nru; u++) {
                if (c0 + u >= c1) break;
                const unsigned int key = ACE_QSA_KEY(u);
                if (key == bkey && key < thr) { cand = (unsigned int)(c0 + u); break; }
            }
            const unsigned int fb = ace_qsa_block_minu<NT>(cand, s_red);
            if (tid == 0) s_bnd = (fb < (unsigned int)nbid) ? (int)fb : -1;
        }
    }

    int gloc = 0, eloc = 0;
    __syncthreads();
    const int bnd = s_bnd;
    for (int u = 0; u < nru; u++) {
        if (c0 + u >= c1) break;
        const int b = c0 + u;
        const unsigned int key = ACE_QSA_KEY(u);
        /* 边界块只占 rem 个 cell，它之后的块整体后移 rem 个位置 */
        const int shift = (rem > 0 && bnd >= 0 && b > bnd) ? rem : 0;
        if (key > thr) {
            /* 本块之前的同分块里，被保留的个数 = min(同分前缀, eq_keep) */
            int keep_eq = eq_before + eloc;
            if (keep_eq > eq_keep) keep_eq = eq_keep;
            const int pos = (gt_before + gloc + keep_eq) * block + shift;
            const int base = b * block;
            for (int j = 0; j < block; j++) grow[pos + j] = base + j;
            gloc++;
        } else if (key == thr) {
            const int eqi = eq_before + eloc;
            if (eqi < eq_keep) {
                /* 保留的块数 = 更大的块 + 本块之前被保留的同分块 */
                const int pos = (gt_before + gloc + eqi) * block + shift;
                const int base = b * block;
                for (int j = 0; j < block; j++) grow[pos + j] = base + j;
            } else if (b == bnd) {
                /* 同分块用尽的边界块：只写前 rem 个 cell */
                const int pos = (gt_before + gloc + eq_keep) * block;
                const int base = b * block;
                for (int j = 0; j < rem; j++) grow[pos + j] = base + j;
            }
            eloc++;
        } else if (b == bnd) {
            /* 分数低于阈值的边界块：只写前 rem 个 cell */
            int keep_eq = eq_before + eloc;
            if (keep_eq > eq_keep) keep_eq = eq_keep;
            const int pos = (gt_before + gloc + keep_eq) * block;
            const int base = b * block;
            for (int j = 0; j < rem; j++) grow[pos + j] = base + j;
        }
    }

    __syncthreads();
    if (tid == 0) {
        const int pos = kb * block + rem;
        const int base = nbid * block;
        for (int i = 0; i < tail; i++) grow[pos + i] = base + i;
    }
    #undef ACE_QSA_KEY
}

/* ---- 每行多 workgroup（decode 长上下文 128k）-------------------------------
 *
 * 128k 上下文时一行有 32768 个块，键放不进寄存器（每线程 32 个键在 1024 线程
 * 下会溢出 VGPR），而「一行一个 workgroup 读 6 遍」的代价是 0.13~0.18 ms。
 * 这里把一行的块切成 nchunk 段、每段一个 workgroup，一次调用里串 6 个内核：
 *
 *   hist(level 0..3) × 4 → count → emit
 *
 * hist(level)：合并上一级的分片直方图、选出本级要用的桶前缀（每个 workgroup
 * 冗余做同一份合并，结果一致，省掉一次「归约内核」），再统计本段的 8 位直方图
 * 写进自己那片 part[c][256]（普通写，不用原子）。
 * count：合并最后一级分片得到完整 32 位阈值，统计本段 key>thr / ==thr 的个数，
 * 以及「低于 thr 的最大键 + 它的最小块下标」（边界块用）。
 * emit：按段前缀算写位，升序写本段被选中的块。
 *
 * 跨内核的状态只有上一级前缀与已计数的更大键数，用双缓冲 state[2][2]：第 k 个
 * 内核读 state[k&1]、chunk 0 写 state[(k+1)&1]，避免同一次提交里读到自己写的值。
 */

/* 行参数：n_kv = N - M + 1 + row（与 builtin_attention_sel 的 cur+1 同口径） */
typedef struct {
    int nkv, nbid, tail, width, kb, rem;
} ace_qsa_row_t;

__device__ __forceinline__ ace_qsa_row_t ace_qsa_row_args(
    int M, int N, int row, int block, int top_k, int sel_stride) {
    ace_qsa_row_t r;
    r.nkv = N - M + 1 + row;
    r.nbid = (r.nkv > 0) ? (r.nkv / block) : 0;
    r.tail = r.nkv - r.nbid * block;
    r.width = r.nkv;
    const int wmax = top_k + block - 1;
    if (r.width > wmax) r.width = wmax;
    if (r.width > sel_stride) r.width = sel_stride;
    int fromb = r.width - r.tail;
    if (fromb < 0) fromb = 0;
    r.kb = fromb / block;
    r.rem = fromb - r.kb * block;
    return r;
}

/* 合并 nchunk 份 256 桶分片，选出「排名第 need 大」的桶（s_merge 是 256 个 int
 * 的 LDS 暂存）；s_pv / s_pgt 回填桶号与「更大的键数」。 */
template <int NT>
__device__ __forceinline__ void ace_qsa_merge_pick(
    const int* __restrict__ partPrev, int nchunk, int need,
    volatile int* s_pv, volatile int* s_pgt, int* s_merge) {
    /* 8 个累加器：nchunk 次读是连续 nchunk 个 1KB 的行，串行做的话每行一次
     * 全局延迟（实测这一段单独就占十几微秒）；展开成 8 路未完成读之后
     * 32 段只要 4 轮。 */
    const int* col = partPrev;
    for (int i = (int)threadIdx.x; i < 256; i += NT) {
        int v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
        int k = 0;
        for (; k + 7 < nchunk; k += 8) {
            v0 += col[(size_t)k * 256 + i];
            v1 += col[(size_t)(k + 1) * 256 + i];
            v2 += col[(size_t)(k + 2) * 256 + i];
            v3 += col[(size_t)(k + 3) * 256 + i];
            v4 += col[(size_t)(k + 4) * 256 + i];
            v5 += col[(size_t)(k + 5) * 256 + i];
            v6 += col[(size_t)(k + 6) * 256 + i];
            v7 += col[(size_t)(k + 7) * 256 + i];
        }
        for (; k < nchunk; k++) v0 += col[(size_t)k * 256 + i];
        s_merge[i] = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
    }
    __syncthreads();
    if ((int)threadIdx.x == 0) { s_pv[0] = 0; s_pgt[0] = 0; }
    __syncthreads();
    ace_qsa_pick_bucket(s_merge, need, s_pv, s_pgt);
    __syncthreads();
}

/* 直方图内核：grid = (nchunk, M)。 */
template <int NT>
__device__ __forceinline__ void ace_qsa_pw_hist_body(
    int M, int N, int block, int top_k, int nblk, int sstride, int sel_stride,
    const float* __restrict__ S, int* __restrict__ partCur,
    const int* __restrict__ partPrev, int nchunk, int level,
    int* __restrict__ statePrev, int* __restrict__ stateNext) {
    const int c = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (row >= M || c >= nchunk) return;
    const ace_qsa_row_t r = ace_qsa_row_args(M, N, row, block, top_k, sel_stride);
    if (r.nkv <= 0 || r.kb >= r.nbid) return;   /* 这两支由 emit 内核全权处理 */

    __shared__ int s_hist[256];
    __shared__ int s_merge[256];
    __shared__ volatile int s_pv;
    __shared__ volatile int s_pgt;

    /* 每行一份分片直方图与状态（grid 的第二维是查询行） */
    int* pc = partCur + ((size_t)row * (size_t)nchunk + (size_t)c) * 256;
    const int* pp = partPrev + (size_t)row * (size_t)nchunk * 256;
    int* stP = statePrev + (size_t)row * 2;
    int* stN = stateNext + (size_t)row * 2;

    unsigned int prefix = 0u;
    if (level == 0) {
        /* 第一级没有上一级可合并，但必须把「前缀 = 0、已计数 = 0」写给下一级，
         * 否则下一级读到上一次调用留下的脏值。 */
        if (c == 0 && tid == 0) { stN[0] = 0; stN[1] = 0; }
    } else {
        ace_qsa_merge_pick<NT>(pp, nchunk, r.kb - stP[1], &s_pv, &s_pgt, s_merge);
        prefix = (unsigned int)stP[0] | ((unsigned int)s_pv << (24 - 8 * (level - 1)));
        if (c == 0 && tid == 0) {
            stN[0] = (int)prefix;
            stN[1] = stP[1] + s_pgt;
        }
    }

    for (int i = tid; i < 256; i += NT) s_hist[i] = 0;
    __syncthreads();
    const int sh = 32 - 8 * level;
    const int bsh = 24 - 8 * level;
    const unsigned int pm = (level > 0) ? (prefix >> sh) : 0u;
    const int per = (r.nbid + nchunk - 1) / nchunk;
    int b0 = c * per, b1 = b0 + per;
    if (b0 > r.nbid) b0 = r.nbid;
    if (b1 > r.nbid) b1 = r.nbid;
    const float* srow = S + (size_t)row * (size_t)sstride;
    for (int b = b0 + tid; b < b1; b += NT) {
        const unsigned int key = ace_qsa_order_key(srow[b]);
        if (level == 0 || (key >> sh) == pm) atomicAdd(&s_hist[(key >> bsh) & 255u], 1);
    }
    __syncthreads();
    for (int i = tid; i < 256; i += NT) pc[i] = s_hist[i];
}

/* 计数内核：grid = (nchunk, M)。合并最后一级分片得到完整阈值并写 stateNext。
 * cnt[c*4 + 0..3] = {gt 个数, eq 个数, 低于 thr 的最大键, 该键的最小块下标}。 */
template <int NT>
__device__ __forceinline__ void ace_qsa_pw_count_body(
    int M, int N, int block, int top_k, int nblk, int sstride, int sel_stride,
    const float* __restrict__ S, const int* __restrict__ partPrev, int nchunk,
    int* __restrict__ statePrev, int* __restrict__ stateNext,
    int* __restrict__ cnt) {
    const int c = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (row >= M || c >= nchunk) return;
    const ace_qsa_row_t r = ace_qsa_row_args(M, N, row, block, top_k, sel_stride);
    if (r.nkv <= 0 || r.kb >= r.nbid) return;

    __shared__ int s_merge[256];
    __shared__ volatile int s_pv;
    __shared__ volatile int s_pgt;
    __shared__ volatile unsigned int s_red[NT / 32 + 1];
    __shared__ volatile int s_wave[NT / 32 + 1];
    __shared__ volatile int s_tot;

    const int* pp = partPrev + (size_t)row * (size_t)nchunk * 256;
    int* stP = statePrev + (size_t)row * 2;
    int* stN = stateNext + (size_t)row * 2;
    int* cn = cnt + ((size_t)row * (size_t)nchunk + (size_t)c) * 4;

    ace_qsa_merge_pick<NT>(pp, nchunk, r.kb - stP[1], &s_pv, &s_pgt, s_merge);
    const unsigned int thr = (unsigned int)stP[0] | (unsigned int)s_pv;
    if (c == 0 && tid == 0) {
        stN[0] = (int)thr;
        stN[1] = stP[1] + s_pgt;
    }

    const int per = (r.nbid + nchunk - 1) / nchunk;
    int b0 = c * per, b1 = b0 + per;
    if (b0 > r.nbid) b0 = r.nbid;
    if (b1 > r.nbid) b1 = r.nbid;
    const float* srow = S + (size_t)row * (size_t)sstride;
    int gtc = 0, eqc = 0;
    unsigned int best = 0u;
    for (int b = b0 + tid; b < b1; b += NT) {
        const unsigned int key = ace_qsa_order_key(srow[b]);
        if (key > thr) gtc++;
        else if (key == thr) eqc++;
        else if (key > best) best = key;
    }
    const unsigned int bkey = ace_qsa_block_maxu<NT>(best, s_red);
    unsigned int cand = (unsigned int)r.nbid;
    for (int b = b0 + tid; b < b1; b += NT) {
        const unsigned int key = ace_qsa_order_key(srow[b]);
        if (key == bkey && key < thr) { cand = (unsigned int)b; break; }
    }
    cand = ace_qsa_block_minu<NT>(cand, s_red);
    /* 段内求和（每个线程只数了自己那部分） */
    int gt_sum = 0, eq_sum = 0;
    ace_qsa_block_scan<NT>(gtc, s_wave, &s_tot, &gt_sum);
    __syncthreads();
    ace_qsa_block_scan<NT>(eqc, s_wave, &s_tot, &eq_sum);
    cn[0] = gt_sum;
    cn[1] = eq_sum;
    cn[2] = (int)bkey;
    cn[3] = (int)cand;
}

/* 输出内核：grid = (nchunk, M)。statePrev 里是阈值与「更大的键数」。 */
template <int NT>
__device__ __forceinline__ void ace_qsa_pw_emit_body(
    int M, int N, int block, int top_k, int nblk, int sstride, int sel_stride,
    const float* __restrict__ S, const int* __restrict__ cnt, int nchunk,
    const int* __restrict__ statePrev, int* __restrict__ cells,
    int* __restrict__ ncells) {
    const int c = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (row >= M || c >= nchunk) return;
    const ace_qsa_row_t r = ace_qsa_row_args(M, N, row, block, top_k, sel_stride);
    int* grow = cells + (size_t)row * (size_t)sel_stride;
    if (r.nkv <= 0) {
        if (c == 0 && tid == 0 && ncells) ncells[row] = 0;
        return;
    }
    if (r.kb >= r.nbid) {   /* 整行都进选择：恒等映射（chunk 0 全写） */
        if (c == 0) {
            for (int i = tid; i < r.width; i += NT) grow[i] = i;
            if (tid == 0 && ncells) ncells[row] = r.width;
        }
        return;
    }
    if (c == 0 && tid == 0 && ncells) ncells[row] = r.width;

    __shared__ volatile int s_wave[NT / 32 + 1];
    __shared__ volatile int s_tot;

    const int* cn = cnt + (size_t)row * (size_t)nchunk * 4;
    const int* stP = statePrev + (size_t)row * 2;
    const unsigned int thr = (unsigned int)stP[0];
    const int gt_all = stP[1];
    int eq_keep = r.kb - gt_all;
    if (eq_keep < 0) eq_keep = 0;

    /* 段前缀与全局边界块（nchunk 很小，每个 workgroup 自己算，不用原子） */
    int gt_before = 0, eq_before = 0, eq_all = 0;
    unsigned int bkey = 0u, bcand = (unsigned int)r.nbid;
    for (int k = 0; k < nchunk; k++) {
        const int g = cn[(size_t)k * 4 + 0];
        const int q = cn[(size_t)k * 4 + 1];
        if (k < c) { gt_before += g; eq_before += q; }
        eq_all += q;
        const unsigned int kk2 = (unsigned int)cn[(size_t)k * 4 + 2];
        if (kk2 > bkey) bkey = kk2;
    }
    for (int k = 0; k < nchunk; k++) {
        if ((unsigned int)cn[(size_t)k * 4 + 2] == bkey) {
            const unsigned int cd = (unsigned int)cn[(size_t)k * 4 + 3];
            if (cd < bcand) bcand = cd;
        }
    }

    const int per = (r.nbid + nchunk - 1) / nchunk;
    int b0 = c * per, b1 = b0 + per;
    if (b0 > r.nbid) b0 = r.nbid;
    if (b1 > r.nbid) b1 = r.nbid;
    const float* srow = S + (size_t)row * (size_t)sstride;

    /* 段内再按线程切一段连续区间：位置 = 段前缀 + 线程前缀 + 区间内计数。
     * 每个线程只扫自己的区间（早先版本让每个线程扫整段，是 O(段长^2)）。 */
    const int subper = (per + NT - 1) / NT;
    int t0 = b0 + tid * subper;
    int t1 = t0 + subper;
    if (t0 > b1) t0 = b1;
    if (t1 > b1) t1 = b1;
    int gtc = 0, eqc = 0;
    for (int b = t0; b < t1; b++) {
        const unsigned int key = ace_qsa_order_key(srow[b]);
        gtc += (key > thr) ? 1 : 0;
        eqc += (key == thr) ? 1 : 0;
    }
    int gt_sum = 0, eq_sum = 0;
    const int gt_tb = ace_qsa_block_scan<NT>(gtc, s_wave, &s_tot, &gt_sum);
    __syncthreads();
    const int eq_tb = ace_qsa_block_scan<NT>(eqc, s_wave, &s_tot, &eq_sum);

    /* 边界块：同分块没用完时是「全局同分序号 = eq_keep」的那个块，否则是
     * 「低于阈值的最大键」的全局最小下标块。找到的那个线程写进共享槽位。 */
    __shared__ volatile int s_bnd;
    if (tid == 0) s_bnd = -1;
    __syncthreads();
    if (r.rem > 0) {
        if (eq_keep < eq_all) {
            const int want = eq_keep - eq_before - eq_tb;
            if (want >= 0 && want < eqc) {
                int le = 0;
                for (int b = t0; b < t1; b++) {
                    if (ace_qsa_order_key(srow[b]) != thr) continue;
                    if (le == want) { s_bnd = b; break; }
                    le++;
                }
            }
        } else if (tid == 0) {
            s_bnd = (bcand < (unsigned int)r.nbid) ? (int)bcand : -1;
        }
    }
    __syncthreads();
    const int bnd = s_bnd;
    /* 整段都在边界块之后时，本段每个块都后移 rem */
    int shift_base = 0;
    if (r.rem > 0) {
        if (eq_keep < eq_all) {
            if (eq_keep < eq_before) shift_base = r.rem;
        } else if (bnd >= 0 && bnd < b0) {
            shift_base = r.rem;
        }
    }

    int gloc = 0, eloc = 0;
    for (int b = t0; b < t1; b++) {
        const unsigned int key = ace_qsa_order_key(srow[b]);
        /* 边界块只占 rem 个 cell，它之后的块整体后移 rem 个位置 */
        const int shift = shift_base + ((bnd >= 0 && b > bnd) ? r.rem : 0);
        if (key > thr) {
            int keep_eq = eq_before + eq_tb + eloc;
            if (keep_eq > eq_keep) keep_eq = eq_keep;
            const int pos = (gt_before + gt_tb + gloc + keep_eq) * block + shift;
            const int base = b * block;
            for (int j = 0; j < block; j++) grow[pos + j] = base + j;
            gloc++;
        } else if (key == thr) {
            const int eqi = eq_before + eq_tb + eloc;
            if (eqi < eq_keep) {
                const int pos = (gt_before + gt_tb + gloc + eqi) * block + shift;
                const int base = b * block;
                for (int j = 0; j < block; j++) grow[pos + j] = base + j;
            } else if (b == bnd) {
                const int pos = (gt_before + gt_tb + gloc + eq_keep) * block;
                const int base = b * block;
                for (int j = 0; j < r.rem; j++) grow[pos + j] = base + j;
            }
            eloc++;
        } else if (b == bnd) {
            int keep_eq = eq_before + eq_tb + eloc;
            if (keep_eq > eq_keep) keep_eq = eq_keep;
            const int pos = (gt_before + gt_tb + gloc + keep_eq) * block;
            const int base = b * block;
            for (int j = 0; j < r.rem; j++) grow[pos + j] = base + j;
        }
    }

    /* 尾部残余 cell 永远入选，写在整块之后（chunk 0 负责） */
    if (c == 0 && tid == 0) {
        const int pos = r.kb * block + r.rem;
        const int base = r.nbid * block;
        for (int i = 0; i < r.tail; i++) grow[pos + i] = base + i;
    }
}

#endif /* ACE_QSA_SELECT_DEVICE_H */
