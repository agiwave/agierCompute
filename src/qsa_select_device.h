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
#else
#define ACE_QSA_WS() 32
#define ACE_QSA_SHFL_DOWN(v, o) __shfl_down_sync(0xffffffffu, (v), (o))
#define ACE_QSA_SHFL_XOR(v, o) __shfl_xor_sync(0xffffffffu, (v), (o))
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

/* f32 -> 全序 uint 键（与 Strata 的 order_key 相同）：+0.0f 把 -0.0 折成 +0.0，
 * NaN 排到最小（永不被选中）。分数由 relu 求和而来，实际只会走非负分支。 */
__device__ __forceinline__ unsigned int ace_qsa_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const unsigned int b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/* 一行一个 block（256 线程）：4 级 8 位基数选择找第 kb 大的块分数，
 * 然后按下标升序输出整块 + 边界块前 rem 个 cell + 尾部残余 cell。
 *
 * 参数与 builtin_qsa_block_topk 的 ABI 一致；n_kv 由 N 与行号推出
 * （n_kv = N - M + 1 + row，与 builtin_attention_sel 的 cur+1 同口径）。 */
__device__ __forceinline__ void ace_qsa_block_topk_body(
    int M, int N, int block, int top_k, int nblk, int sstride,
    const float* __restrict__ S, int* __restrict__ cells,
    int* __restrict__ ncells, int sel_stride) {
    const int row = (int)(blockIdx.x);
    if (row >= M) return;
    const int nt = (int)(blockDim.x);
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
    __shared__ volatile int s_scan[257];
    __shared__ volatile int s_scan2[257];
    __shared__ volatile unsigned int s_thr;   /* 阈值前缀 */
    __shared__ volatile int s_above;
    __shared__ volatile int s_bnd;

    if (tid == 0) { s_above = 0; s_bnd = -1; s_thr = 0u; }
    __syncthreads();

    int above = 0;
    for (int level = 0; level < 4; level++) {
        for (int i = tid; i < 256; i += nt) s_hist[i] = 0;
        __syncthreads();
        const int sh = 32 - 8 * level;
        const int bsh = 24 - 8 * level;
        const unsigned int prefix = s_thr;
        /* 一次发起 4 个 block 的取数：一个 block 只有一个 workgroup 时（decode
         * M=1）全靠这 4 份未完成请求掩盖全局访存延迟，实测 topk 从 0.50 ms
         * 降到 0.12 ms（128k 上下文）。 */
        for (int b = tid; b < nbid; b += nt * 4) {
            const int b1 = b + nt, b2 = b + 2 * nt, b3 = b + 3 * nt;
            const unsigned int k0 = ace_qsa_order_key(srow[b]);
            const unsigned int k1 = (b1 < nbid) ? ace_qsa_order_key(srow[b1]) : 0u;
            const unsigned int k2 = (b2 < nbid) ? ace_qsa_order_key(srow[b2]) : 0u;
            const unsigned int k3 = (b3 < nbid) ? ace_qsa_order_key(srow[b3]) : 0u;
            int m0 = 1, m1 = (b1 < nbid) ? 1 : 0;
            int m2 = (b2 < nbid) ? 1 : 0, m3 = (b3 < nbid) ? 1 : 0;
            if (level > 0) {
                const unsigned int pm = prefix >> sh;
                m0 = ((k0 >> sh) == pm) ? 1 : 0;
                m1 = (m1 && (k1 >> sh) == pm) ? 1 : 0;
                m2 = (m2 && (k2 >> sh) == pm) ? 1 : 0;
                m3 = (m3 && (k3 >> sh) == pm) ? 1 : 0;
            }
            if (m0) atomicAdd(&s_hist[(k0 >> bsh) & 255u], 1);
            if (m1) atomicAdd(&s_hist[(k1 >> bsh) & 255u], 1);
            if (m2) atomicAdd(&s_hist[(k2 >> bsh) & 255u], 1);
            if (m3) atomicAdd(&s_hist[(k3 >> bsh) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            const int need = kb - above;
            int acc = 0, chosen = 0, gt = 0;
            for (int v = 255; v >= 0; v--) {
                const int c = s_hist[v];
                if (acc + c >= need) { chosen = v; gt = acc; break; }
                acc += c;
            }
            s_thr = prefix | ((unsigned int)chosen << bsh);
            s_above = above + gt;
        }
        __syncthreads();
        above = s_above;
    }
    const unsigned int thr = s_thr;

    /* 每线程一块区间：先统计 key > thr / key == thr 的个数并做前缀和，
     * 再按下标升序输出。输出位置 = 已保留的块数 × block，与块下标无关，
     * 因此升序扫描时两个计数器就够。（同分块的次序由前缀和 + 区间内计数
     * 决定，与设备上原子的到达顺序无关，跨后端一致。） */
    const int per = (nbid + nt - 1) / nt;
    int c0 = tid * per;
    int c1 = c0 + per;
    if (c0 > nbid) c0 = nbid;
    if (c1 > nbid) c1 = nbid;

    int gtc = 0, eqc = 0;
    {
        int b = c0;
        for (; b + 3 < c1; b += 4) {   /* 4 路展开：4 份未完成访存并行 */
            const unsigned int k0 = ace_qsa_order_key(srow[b]);
            const unsigned int k1 = ace_qsa_order_key(srow[b + 1]);
            const unsigned int k2 = ace_qsa_order_key(srow[b + 2]);
            const unsigned int k3 = ace_qsa_order_key(srow[b + 3]);
            gtc += (k0 > thr) + (k1 > thr) + (k2 > thr) + (k3 > thr);
            eqc += (k0 == thr) + (k1 == thr) + (k2 == thr) + (k3 == thr);
        }
        for (; b < c1; b++) {
            const unsigned int key = ace_qsa_order_key(srow[b]);
            if (key > thr) gtc++;
            else if (key == thr) eqc++;
        }
    }
    s_scan[tid] = gtc;
    s_scan2[tid] = eqc;
    __syncthreads();
    if (tid == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < nt; i++) {
            const int g = s_scan[i], e = s_scan2[i];
            s_scan[i] = ag;
            s_scan2[i] = ae;
            ag += g;
            ae += e;
        }
        s_scan[nt] = ag;
        s_scan2[nt] = ae;
    }
    __syncthreads();
    const int gt_all = s_scan[nt];
    int eq_keep = kb - gt_all;
    if (eq_keep < 0) eq_keep = 0;
    const int eq_all = s_scan2[nt];

    /* 边界块：排名第 kb（0 起）的那个块，只取它前 rem 个 cell。
     * 若还有同分块没用完，它就是下一个同分块（下标次序，恰有一个）；
     * 否则是同分块用尽后分数最大的那个块（分数相同取下标最小）。
     * 这里不用共享内存原子：gfx906 上 atomicMin/atomicMax 作用在 LDS 上实测
     * 无效（atomicAdd 正常），改成「每线程一个槽 + 线程 0 归约」，复用直方图
     * 的 256 个槽位，结果是确定的。 */
    if (rem > 0) {
        if (eq_keep < eq_all) {
            int local_eq = 0;
            for (int b = c0; b < c1; b++) {
                if (ace_qsa_order_key(srow[b]) != thr) continue;
                if (s_scan2[tid] + local_eq == eq_keep) { s_bnd = b; break; }
                local_eq++;
            }
        } else {
            unsigned int best = 0u;
            for (int b = c0; b < c1; b++) {
                const unsigned int key = ace_qsa_order_key(srow[b]);
                if (key < thr && key > best) best = key;
            }
            s_hist[tid] = (int)best;
            __syncthreads();
            if (tid == 0) {
                unsigned int b2 = 0u;
                for (int i = 0; i < nt; i++) {
                    const unsigned int v = (unsigned int)s_hist[i];
                    if (v > b2) b2 = v;
                }
                s_hist[0] = (int)b2;
            }
            __syncthreads();
            const unsigned int bkey = (unsigned int)s_hist[0];
            int cand = nbid;
            for (int b = c0; b < c1; b++) {
                const unsigned int key = ace_qsa_order_key(srow[b]);
                if (key == bkey && key < thr) { cand = b; break; }
            }
            s_hist[tid] = cand;
            __syncthreads();
            if (tid == 0) {
                int b2 = nbid;
                for (int i = 0; i < nt; i++) if (s_hist[i] < b2) b2 = s_hist[i];
                s_bnd = (b2 < nbid) ? b2 : -1;
            }
        }
    }

    int gloc = 0, eloc = 0;
    __syncthreads();
    const int bnd = s_bnd;
    for (int b = c0; b < c1; b++) {
        const unsigned int key = ace_qsa_order_key(srow[b]);
        /* 边界块只占 rem 个 cell，它之后的块整体后移 rem 个位置 */
        const int shift = (rem > 0 && bnd >= 0 && b > bnd) ? rem : 0;
        if (key > thr) {
            /* 本块之前的同分块里，被保留的个数 = min(同分前缀, eq_keep) */
            int keep_eq = s_scan2[tid] + eloc;
            if (keep_eq > eq_keep) keep_eq = eq_keep;
            const int pos = (s_scan[tid] + gloc + keep_eq) * block + shift;
            const int base = b * block;
            for (int j = 0; j < block; j++) grow[pos + j] = base + j;
            gloc++;
        } else if (key == thr) {
            const int eq_before = s_scan2[tid] + eloc;
            if (eq_before < eq_keep) {
                /* 保留的块数 = 更大的块 + 本块之前被保留的同分块 */
                const int pos = (s_scan[tid] + gloc + eq_before) * block + shift;
                const int base = b * block;
                for (int j = 0; j < block; j++) grow[pos + j] = base + j;
            } else if (b == bnd) {
                /* 同分块用尽的边界块：只写前 rem 个 cell */
                const int pos = (s_scan[tid] + gloc + eq_keep) * block;
                const int base = b * block;
                for (int j = 0; j < rem; j++) grow[pos + j] = base + j;
            }
            eloc++;
        } else if (b == bnd) {
            /* 分数低于阈值的边界块：只写前 rem 个 cell */
            int keep_eq = s_scan2[tid] + eloc;
            if (keep_eq > eq_keep) keep_eq = eq_keep;
            const int pos = (s_scan[tid] + gloc + keep_eq) * block;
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
}

#endif /* ACE_QSA_SELECT_DEVICE_H */
