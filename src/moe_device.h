/**
 * @file moe_device.h
 * @brief CUDA/HIP 共用的内置 MoE 内核设备端实现
 *
 * 由 cuda_builtin_moe.cu / hip_builtin_moe.cpp 在构建期静态编译为
 * fatbin / hsaco 并嵌入后端库，运行时不经过 NVRTC / HIPRTC。
 *
 * 包含：
 *   - builtin_topk_softmax  路由 top-k softmax（每 token 一行 logits）
 *   - builtin_moe_route     路由重排（counts -> offsets[E+1] + slot_map[T*K]）
 *   - builtin_moe_tile_alloc 专家 tile 动态分配（分组 GEMM 调度）
 *   - builtin_moe_gather    按 slot_map 重排激活与权重
 *   - builtin_moe_combine   专家输出加权聚合回 token
 *   - builtin_gemm          Q8_PACKED 权重 GEMM（T / INT8 量化激活）
 *   - builtin_moe_gemm      MoE 分组/变长 GEMM（T / INT8 量化激活）
 *
 * topk_softmax 语义（每 token 一行 logits[T, E] -> idx[T, K], weights[T, K]）：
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

/* 复用 gemv_quant_device.h 的 runtime 头与 float<->T 转换（ace_to_f32 /
 * ace_store_f32 / ace_bf16_t），与内置 GEMV/注意力保持同一套类型约定。 */
#include "gemv_quant_device.h"

/* 格式参数就是 ace_dtype_t 本身，不再有第二套 FMT 编号（一个 dtype 只有一份
 * 描述，见 docs/WEIGHT_LAYOUT_SPEC.md §2.1 与 BACKEND_CONTRACT.md §4）。
 * ace.h 在 `hipcc --genco` 下可编译：这里只用它的枚举与常量，不调用任何
 * host 内联函数。 */
#include "../include/ace.h"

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

/* ============================================================================
 * MoE 路由重排（builtin_moe_route）
 *
 * 参数 ABI：(int T, int K, int E, const int* idx, int* offsets, int* slot_map)
 *   idx[T*K] 为每 token 选中的专家下标；输出：
 *     offsets[E+1]  专家分组前缀和（offsets[0] = 0, offsets[E] = T*K）
 *     slot_map[T*K] 每个 (t,k) 在分组缓冲区中的槽位（组内按 (t,k) 扫描顺序）
 *
 * 单 block 实现：E <= 1024 时共享内存统计各专家计数，lid0 做前缀和，随后
 * 每个线程负责若干专家、按 (t,k) 顺序写 slot_map（确定性，与 CPU 一致）；
 * E > 1024 时退化为 lid0 串行完成，保证任意 E 都有实现。
 * ============================================================================ */
#define ACE_MOE_SHARED_E 1024

__device__ __forceinline__ void ace_moe_route_body(
    int T, int K, int E, const int* idx, int* offsets, int* slot_map) {
    int lid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int total = T * K;

    if (E <= ACE_MOE_SHARED_E) {
        __shared__ int sh_cnt[ACE_MOE_SHARED_E];
        __shared__ int sh_off[ACE_MOE_SHARED_E];
        for (int e = lid; e < E; e += bdim) {
            int c = 0;
            for (int pos = 0; pos < total; pos++) {
                if (idx[pos] == e) c++;
            }
            sh_cnt[e] = c;
        }
        __syncthreads();
        if (lid == 0) {
            int acc = 0;
            for (int e = 0; e < E; e++) {
                offsets[e] = acc;
                sh_off[e] = acc;
                acc += sh_cnt[e];
            }
            offsets[E] = acc;
        }
        __syncthreads();
        for (int e = lid; e < E; e += bdim) {
            int cur = sh_off[e];
            for (int pos = 0; pos < total; pos++) {
                if (idx[pos] == e) slot_map[pos] = cur++;
            }
        }
    } else if (lid == 0) {
        int cur = 0;
        for (int e = 0; e < E; e++) {
            offsets[e] = cur;
            for (int pos = 0; pos < total; pos++) {
                if (idx[pos] == e) slot_map[pos] = cur++;
            }
        }
        offsets[E] = cur;
    }
}

/* ============================================================================
 * 大词表两段式 top-K softmax（builtin_topk_softmax_p1 / _p2）
 *
 * 单 block 版（ace_topk_softmax_body）对 E=248320 的 LM head 采样在 MI50 上要
 * 1.38 ms：一个 block 的 128 个 lane 把 3 遍全词表扫描都串在一处，纯粹被内存
 * 延迟绑住（一次 248 KB 的读，但只有 128 个 lane 在等）。大词表采样其实只需要
 * 三件事，且都能按块并行：
 *
 *   P1（grid = nblk，block = BD）：每块只看自己那一段 logits（段内跨步）：
 *     pmax[b]  = 段 max
 *     psum[b]  = 段内 sum(exp(x - 段max))
 *     pval[b*K + k] / pidx[b*K + k] = 段内第 k 大（值降序、同值小下标优先）
 *   P2（grid = 1，block = BD）：
 *     gmax = max_b pmax[b]
 *     gsum = Σ_b psum[b] * exp(pmax[b] - gmax)   （数值上等于对全词表求和）
 *     在 nblk*K 个候选上做 K 轮归并，写 idx / weights；normalize 时再在 top-K 内
 *     重新归一化。
 *
 * 与单 block 版逐位一致：段内选候选与全局归并用同一个比较器（值降序、同值
 * 小下标优先），全局 top-K 必然落在各段的段内 top-K 里，归并后顺序不变。
 * 尾部空段（E 不是 nblk*BD 的整数倍）写 pmax=-FLT_MAX、psum=0、pval=-FLT_MAX、
 * pidx=INT_MAX，参与归并时贡献 0（exp(pmax-gmax) 下溢为 0）。
 * K <= E 与 T == 1 由调用方保证；K 很大时（> 64）仍走单 block 版。
 * ============================================================================ */
/* 蝶形交换与 lane 广播（HIP 的 __shfl 已含 sync 语义；CUDA 需要显式 mask） */
#if defined(__HIP__) || defined(__HIPCC__)
#define ACE_SHDX(v, d) __shfl_xor((v), (d))
#define ACE_SHDB(v, src) __shfl((v), (src))
#define ACE_BAL(p) __ballot(p)
#else
#define ACE_SHDX(v, d) __shfl_xor_sync(0xffffffffu, (v), (d))
#define ACE_SHDB(v, src) __shfl_sync(0xffffffffu, (v), (src))
#define ACE_BAL(p) __ballot_sync(0xffffffffu, (p))
#endif

/* ============================================================================
 * 单 wave 版 top-K softmax（builtin_topk_softmax_w，小 E 用）
 *
 * 2-wave（block=128）+ LDS 树的版本每轮 top-K 要 9 次 __syncthreads()，而
 * gfx906 上 128 线程（2 个 wavefront）的块内屏障实测约 0.18 us：E=256、K=8
 * 的 MoE 路由因此要 23 us（K=1 只要 8 us，空的内核地板是 8 us）。改成
 * **一个 wave 一个 token**，所有归约都用 __shfl_xor 蝶形完成，K 轮里一次
 * 屏障都没有（只在需要归一化时用一次 __syncthreads() 保证 lane 0 写的
 * weights 对其他 lane 可见）。语义与 LDS 版逐位一致（同一比较器）。
 *
 * 并行几何：grid = T，block = warpSize（一个 wave）。
 * RC > 0 时每 lane 先把 E <= ws*RC 个 logit 读进 RC 个寄存器（E 不足的部分填
 * -FLT_MAX），K 轮只在寄存器里比较——每一轮省掉 E/ws 次全局读，而 MoE 路由
 * 的 E=256 恰好是 ws=64 的 4 个/ lane、ws=32 的 8 个/ lane。RC == 0 是通用的
 * 全局读版本（E 任意）。
 *
 * 主体（ace_topk_softmax_wave_lane）按 lane 显式参数化，供两处共用：
 *   - 独立内核 builtin_topk_softmax_w（block = 一个 wave，t = blockIdx.x）；
 *   - GEMV 融合内核 builtin_gemv_topk 的收尾段（只有 block 里的第 0 个 wave
 *     执行，别的 wave 已返回，所以**全程不能用 __syncthreads**）。 */
/* NaN 兜底：logit 为 NaN 时所有比较都为 false，会让 K 轮选不出候选、下标停在
 * INT_MAX，调用方（MoE 的 gu/down 用它取专家行）就会越界。这里把 NaN 当成
 * -inf，正常输入（有限值）的结果逐位不变。 */
__device__ __forceinline__ float ace_topk_sane(float v) {
    return (v == v) ? v : -3.402823466e+38f;
}

template <int RC, typename TL>
__device__ __forceinline__ void ace_topk_softmax_wave_lane(
    int E, int K, int normalize, const TL* row, int lane, int ws,
    int* irow, float* wrow) {
    float xr[(RC > 0) ? RC : 1];

    if (RC > 0) {
        #pragma unroll
        for (int r = 0; r < RC; r++) {
            int e = lane + r * ws;
            xr[r] = (e < E) ? ace_topk_sane(ace_to_f32(row[e])) : -3.402823466e+38f;
        }
    }

    /* 1) max */
    float lmax = -3.402823466e+38f;
    if (RC > 0) {
        #pragma unroll
        for (int r = 0; r < RC; r++) if (xr[r] > lmax) lmax = xr[r];
    } else {
        for (int e = lane; e < E; e += ws) {
            float v = ace_topk_sane(ace_to_f32(row[e]));
            if (v > lmax) lmax = v;
        }
    }
    for (int off = ws >> 1; off > 0; off >>= 1) {
        float o = ACE_SHDX(lmax, off);
        if (o > lmax) lmax = o;
    }
    const float gmax = lmax;

    /* 2) sum of exp(logit - gmax) */
    float lsum = 0.0f;
    if (RC > 0) {
        #pragma unroll
        for (int r = 0; r < RC; r++) lsum += expf(xr[r] - gmax);
    } else {
        for (int e = lane; e < E; e += ws) lsum += expf(ace_topk_sane(ace_to_f32(row[e])) - gmax);
    }
    for (int off = ws >> 1; off > 0; off >>= 1) lsum += ACE_SHDX(lsum, off);
    const float inv_den = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;

    /* 3) K 轮 argmax（wave 内蝶形归约，无块内屏障） */
    float prev_v = 3.402823466e+38f;
    int prev_e = -1;
    float wsum = 0.0f;
    for (int k = 0; k < K; k++) {
        float bv = -3.402823466e+38f;
        int be = 0x7fffffff;
        if (RC > 0) {
            /* v1.38.0：值只做 float 蝶形，下标用 ballot+ffs 在整 wave 内一次定出。
             * 原先每步要同时蝶形 (float, int) 两个量：gfx906 上一次 __shfl 约 80
             * 个周期，K=8 的 8 轮 × 6 步因此要 5.8 us（顶掉整个内核的 6 成）。
             * 值蝶形之后每个 lane 都知道 bv，谁的值等于 bv、谁就是候选，同分
             * 取最小编号 —— 与原来的比较器 (值降序、同值小下标优先) 逐位一致。 */
            #pragma unroll
            for (int r = 0; r < RC; r++) {
                int e = lane + r * ws;
                float v = xr[r];
                int avail = (v < prev_v) || (v == prev_v && e > prev_e);
                if (!avail) continue;
                if (v > bv) bv = v;
            }
            for (int off = ws >> 1; off > 0; off >>= 1) {
                float ov = ACE_SHDX(bv, off);
                if (ov > bv) bv = ov;
            }
            #pragma unroll
            for (int r = RC - 1; r >= 0; r--) {
                int e = lane + r * ws;
                int hit = (e < E) && (xr[r] == bv) &&
                          ((xr[r] < prev_v) || (xr[r] == prev_v && e > prev_e));
                int l0 = (int)__ffsll((long long)ACE_BAL(hit)) - 1;
                if (l0 >= 0) be = l0 + r * ws;
            }
        } else {
            for (int e = lane; e < E; e += ws) {
                float v = ace_topk_sane(ace_to_f32(row[e]));
                int avail = (v < prev_v) || (v == prev_v && e > prev_e);
                if (!avail) continue;
                if (v > bv || (v == bv && e < be)) { bv = v; be = e; }
            }
            for (int off = ws >> 1; off > 0; off >>= 1) {
                float ov = ACE_SHDX(bv, off);
                int oe = (int)ACE_SHDX(be, off);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
        }
        prev_v = bv;
        prev_e = be;
        if (lane == 0) {
            irow[k] = be;
            float w = expf(bv - gmax) * inv_den;
            wrow[k] = w;
            wsum += w;
        }
    }

    /* 4) 可选重新归一化（lane 0 已在 K 轮里累加；由 lane 0 广播并整体重算，
     * 这样全程没有块内屏障——GEMV 融合内核里只剩一个 wave 在跑，屏障会挂住）。 */
    if (normalize) {
        float s = ACE_SHDB(wsum, 0);
        float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        if (lane == 0) {
            for (int k = 0; k < K; k++) wrow[k] *= inv;
        }
    }
}

/* 独立内核入口用的薄封装：一个 wave 一个 token。 */
template <int RC>
__device__ __forceinline__ void ace_topk_softmax_wave_body(
    int T, int E, int K, int normalize,
    const float* logits, int* idx, float* weights) {
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int lane = (int)threadIdx.x;
    const int ws = (int)warpSize;
    ace_topk_softmax_wave_lane<RC, float>(E, K, normalize, logits + (size_t)t * (size_t)E,
                                          lane, ws, idx + (size_t)t * (size_t)K,
                                          weights + (size_t)t * (size_t)K);
}

#define ACE_TOPK_SH 256   /* 两段的 block 上界（共享内存树归约） */

/* 段 max / 段 sumexp / 段内 top-K 的块内归约公共部分：
 * 写 sh_val[lid]、sh_idx[lid] 后调用，结果在 sh_val[0] / sh_idx[0]。 */
__device__ __forceinline__ void ace_topk_p1_reduce_max(
    int lid, int bdim, float* sh_val) {
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            float o = sh_val[lid + s];
            if (o > sh_val[lid]) sh_val[lid] = o;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void ace_topk_p1_reduce_sum(
    int lid, int bdim, float* sh_val) {
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (lid < s) sh_val[lid] += sh_val[lid + s];
        __syncthreads();
    }
}

__device__ __forceinline__ void ace_topk_p1_reduce_argmax(
    int lid, int bdim, float* sh_val, int* sh_idx) {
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
}

/* ABI：(int E, int K, int nblk, const float* logits,
 *       float* pmax, float* psum, float* pval, int* pidx) */
__device__ __forceinline__ void ace_topk_softmax_p1_body(
    int E, int K, int nblk, const float* logits,
    float* pmax, float* psum, float* pval, int* pidx) {
    const int b = (int)blockIdx.x;
    const int lid = (int)threadIdx.x;
    const int bdim = (int)blockDim.x;
    const int stride = nblk * bdim;
    const int base = b * bdim;

    __shared__ float sh_val[ACE_TOPK_SH];
    __shared__ int sh_idx[ACE_TOPK_SH];

    /* 1) 段 max */
    float lmax = -3.402823466e+38f;
    for (int e = base + lid; e < E; e += stride) {
        float v = logits[e];
        if (v > lmax) lmax = v;
    }
    sh_val[lid] = lmax;
    ace_topk_p1_reduce_max(lid, bdim, sh_val);
    const float bmax = sh_val[0];
    __syncthreads();   /* 读完 sh_val[0] 再复用共享内存 */

    /* 2) 段 sum(exp(x - 段max)) */
    float lsum = 0.0f;
    for (int e = base + lid; e < E; e += stride) lsum += expf(logits[e] - bmax);
    sh_val[lid] = lsum;
    ace_topk_p1_reduce_sum(lid, bdim, sh_val);
    const float bsum = sh_val[0];
    __syncthreads();

    /* 3) 段内 top-K（比较器与全局一致） */
    float prev_v = 3.402823466e+38f;
    int prev_e = -1;
    for (int k = 0; k < K; k++) {
        float bv = -3.402823466e+38f;
        int be = 0x7fffffff;
        for (int e = base + lid; e < E; e += stride) {
            float v = logits[e];
            int avail = (v < prev_v) || (v == prev_v && e > prev_e);
            if (!avail) continue;
            if (v > bv || (v == bv && e < be)) { bv = v; be = e; }
        }
        sh_val[lid] = bv;
        sh_idx[lid] = be;
        ace_topk_p1_reduce_argmax(lid, bdim, sh_val, sh_idx);
        if (lid == 0) {
            pval[(size_t)b * (size_t)K + (size_t)k] = sh_val[0];
            pidx[(size_t)b * (size_t)K + (size_t)k] = sh_idx[0];
        }
        prev_v = sh_val[0];
        prev_e = sh_idx[0];
        __syncthreads();
    }

    if (lid == 0) {
        pmax[b] = bmax;
        psum[b] = bsum;
    }
}

/* ABI：(int K, int nblk, int normalize, const float* pmax, const float* psum,
 *       const float* pval, const int* pidx, int* idx, float* weights) */
__device__ __forceinline__ void ace_topk_softmax_p2_body(
    int K, int nblk, int normalize, const float* pmax, const float* psum,
    const float* pval, const int* pidx, int* idx, float* weights) {
    const int lid = (int)threadIdx.x;
    const int bdim = (int)blockDim.x;
    __shared__ float sh_val[ACE_TOPK_SH];
    __shared__ int sh_idx[ACE_TOPK_SH];

    /* 1) 全局 max */
    float lmax = -3.402823466e+38f;
    for (int b = lid; b < nblk; b += bdim) {
        float v = pmax[b];
        if (v > lmax) lmax = v;
    }
    sh_val[lid] = lmax;
    ace_topk_p1_reduce_max(lid, bdim, sh_val);
    const float gmax = sh_val[0];
    __syncthreads();

    /* 2) 全局 sum：各段按自己的段 max 算的和，乘 exp(段max - 全局max) 折算 */
    float lsum = 0.0f;
    for (int b = lid; b < nblk; b += bdim) lsum += psum[b] * expf(pmax[b] - gmax);
    sh_val[lid] = lsum;
    ace_topk_p1_reduce_sum(lid, bdim, sh_val);
    const float gsum = sh_val[0];
    const float inv_den = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    __syncthreads();

    /* 3) K 轮归并 nblk*K 个候选 */
    const int ncand = nblk * K;
    float prev_v = 3.402823466e+38f;
    int prev_e = -1;
    for (int k = 0; k < K; k++) {
        float bv = -3.402823466e+38f;
        int be = 0x7fffffff;
        for (int c = lid; c < ncand; c += bdim) {
            float v = pval[c];
            int e = pidx[c];
            int avail = (v < prev_v) || (v == prev_v && e > prev_e);
            if (!avail) continue;
            if (v > bv || (v == bv && e < be)) { bv = v; be = e; }
        }
        sh_val[lid] = bv;
        sh_idx[lid] = be;
        ace_topk_p1_reduce_argmax(lid, bdim, sh_val, sh_idx);
        if (lid == 0) {
            idx[k] = sh_idx[0];
            weights[k] = expf(sh_val[0] - gmax) * inv_den;
        }
        prev_v = sh_val[0];
        prev_e = sh_idx[0];
        __syncthreads();
    }

    /* 4) 可选在 top-K 内重新归一化 */
    if (normalize) {
        float s = 0.0f;
        for (int k = lid; k < K; k += bdim) s += weights[k];
        sh_val[lid] = s;
        ace_topk_p1_reduce_sum(lid, bdim, sh_val);
        float inv = (sh_val[0] > 0.0f) ? (1.0f / sh_val[0]) : 0.0f;
        for (int k = lid; k < K; k += bdim) weights[k] *= inv;
    }
}

/* ============================================================================
 * 专家 tile 动态分配（builtin_moe_tile_alloc）
 *
 * 参数 ABI：(int E, int TM, const int* offsets,
 *            int* tile_expert, int* tile_row0, int* num_tiles)
 *   对每个专家 e，n_e = offsets[e+1]-offsets[e]，占用 ceil(n_e / TM) 个 tile；
 *   按专家顺序写出每个 tile 的专家号与分组缓冲区的起始行；
 *   num_tiles[0] = 总 tile 数（输出容量由调用方保证 >= E + (T*K)/TM）。
 *
 * v1.49.0：改成块内并行（原来是"只让 threadIdx.x == 0 做全部专家"）。prefill 下
 * 每层只算一次、56 us 被上百毫秒摊平，T=1 decode 下它是每层 54 us 的固定开销
 * （MI50 实测 54.3 us/层，占 decode 墙钟 28%）：单个线程查 256 次
 * offsets[e]/offsets[e+1] 是一串依赖的全局读，每次等满内存延迟。
 *   1) 线程 e（按 bdim 跨步）读自己那一段的行数，算 nt_e 写进共享内存；
 *   2) lid 0 在共享内存里做 E 项累加得到每个专家的 tile 起点（无访存依赖）；
 *   3) 线程 e 按自己的起点写 nt_e 个 tile。
 * 输出与串行版逐字节相同（同一 tile 顺序、同一内容、num_tiles 同一值）；E 超过
 * 共享内存容量（ACE_MOE_TILE_SH）时退回串行路径，任何 E 都有实现。
 * ============================================================================ */
#define ACE_MOE_TILE_SH 1024

__device__ __forceinline__ void ace_moe_tile_alloc_body(
    int E, int TM, const int* offsets,
    int* tile_expert, int* tile_row0, int* num_tiles) {
    const int lid = (int)threadIdx.x;
    const int bdim = (int)blockDim.x;
    if (E <= 0 || TM <= 0) {
        if (lid == 0) num_tiles[0] = 0;
        return;
    }
    if (bdim >= 32 && E <= ACE_MOE_TILE_SH) {
        __shared__ int sh_nt[ACE_MOE_TILE_SH];   /* 每个专家的 tile 数 */
        __shared__ int sh_t0[ACE_MOE_TILE_SH];   /* 每个专家的 tile 起点 */
        for (int e = lid; e < E; e += bdim) {
            const int n = offsets[e + 1] - offsets[e];
            sh_nt[e] = (n > 0) ? ((n + TM - 1) / TM) : 0;
        }
        __syncthreads();
        if (lid == 0) {
            int acc = 0;
            for (int e = 0; e < E; e++) {
                sh_t0[e] = acc;
                acc += sh_nt[e];
            }
            num_tiles[0] = acc;
        }
        __syncthreads();
        for (int e = lid; e < E; e += bdim) {
            const int row0 = offsets[e];
            int t = sh_t0[e];
            for (int j = 0; j < sh_nt[e]; j++) {
                tile_expert[t] = e;
                tile_row0[t] = row0 + j * TM;
                t++;
            }
        }
        return;
    }
    if (lid != 0) return;
    int t = 0;
    for (int e = 0; e < E; e++) {
        int row0 = offsets[e];
        int n = offsets[e + 1] - row0;
        int nt = (n + TM - 1) / TM;
        for (int j = 0; j < nt; j++) {
            tile_expert[t] = e;
            tile_row0[t] = row0 + j * TM;
            t++;
        }
    }
    num_tiles[0] = t;
}

/* ============================================================================
 * MoE 激活重排（builtin_moe_gather）
 *
 * 参数 ABI：(int T, int K, int D, const T* x, const int* slot_map,
 *            const float* weights, T* sorted_x, float* sorted_weights)
 *   对每个 pos = t*K + k：slot = slot_map[pos]；
 *   sorted_x[slot, :] = x[t, :]，sorted_weights[slot] = weights[pos]。
 * 并行几何：grid = T*K，一个 block 负责一个 pos，线程按 stride 复制 D 维。
 * ============================================================================ */
template <typename T>
__device__ __forceinline__ void ace_moe_gather_body(
    int Tn, int K, int D, const T* x, const int* slot_map, const float* weights,
    T* sorted_x, float* sorted_weights) {
    int pos = (int)blockIdx.x;
    if (pos >= Tn * K) return;
    int t = pos / K;
    int slot = slot_map[pos];
    int lid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    if (lid == 0) sorted_weights[slot] = weights[pos];
    const T* src = x + (size_t)t * (size_t)D;
    T* dst = sorted_x + (size_t)slot * (size_t)D;
    for (int d = lid; d < D; d += bdim) dst[d] = src[d];
}

/* ============================================================================
 * MoE 专家输出加权聚合（builtin_moe_combine）
 *
 * 参数 ABI：(int T, int K, int D, const T* sorted_y, const int* slot_map,
 *            const float* weights, T* out)
 *   out[t, d] = sum_k weights[t*K+k] * sorted_y[slot_map[t*K+k], d]
 * 并行几何：每线程一个输出元素 (t, d)，按 grid 步进覆盖 T*D。
 * ============================================================================ */
template <typename T>
__device__ __forceinline__ void ace_moe_combine_body(
    int Tn, int K, int D, const T* sorted_y, const int* slot_map,
    const float* weights, T* out) {
    int total = Tn * D;
    int stride = (int)gridDim.x * (int)blockDim.x;
    for (int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
         idx < total; idx += stride) {
        int t = idx / D;
        int d = idx - t * D;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            int pos = t * K + k;
            int slot = slot_map[pos];
            acc += weights[pos] * ace_to_f32(sorted_y[(size_t)slot * (size_t)D + d]);
        }
        ace_store_f32(&out[idx], acc);
    }
}

/* ============================================================================
 * GEMM（builtin_gemm, afmt=T）：Q8_PACKED 权重，缩放/反量化在加载时完成
 *
 * 参数 ABI：(int M, int N, int K, const T* x, const unsigned int* w,
 *            const float* sc, T* y)
 *   x[M, K] 激活（类型 T）；w 为 Q8_PACKED 打包权重（每 4 个 int8 一个
 *   unsigned int，每行 kw = (K+3)/4 个字）；sc[N, scw]（scw = (K+31)/32，
 *   每 32 个 K 元素一个 float 缩放）；y[M, N] = x * dequant(w)^T。
 *
 * 几何：block = 128 线程，每线程负责一个输出列 n 与 BM=4 个 token 行
 * （grid = (ceil(N/128), ceil(M/4))）；K 按 32 元素缩放块循环，权重解码
 * 一次服务 BM 个 token，激活经 L1 广播。
 * ============================================================================ */
template <typename T>
__device__ __forceinline__ void ace_gemm_i8_body(
    int M, int N, int K, const T* x, const unsigned int* w, const float* sc, T* y) {
    const int BM = 4;
    int n = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (n >= N) return;
    int m0 = (int)blockIdx.y * BM;
    if (m0 >= M) return;

    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    const unsigned int* wrow = w + (size_t)n * (size_t)kw;
    const float* srow = sc + (size_t)n * (size_t)scw;

    float acc[BM];
    for (int r = 0; r < BM; r++) acc[r] = 0.0f;

    for (int kb = 0; kb < scw; kb++) {
        float s = srow[kb];
        int k0 = kb << 5;
        int k1 = k0 + 32;
        if (k1 > K) k1 = K;
        for (int k = k0; k < k1; k++) {
            int q = (int)((wrow[k >> 2] >> ((k & 3) * 8)) & 0xFFu);
            if (q >= 128) q -= 256;
            float wv = (float)q * s;
            for (int r = 0; r < BM; r++) {
                int m = m0 + r;
                if (m < M) {
                    acc[r] += ace_to_f32(x[(size_t)m * (size_t)K + k]) * wv;
                }
            }
        }
    }
    for (int r = 0; r < BM; r++) {
        int m = m0 + r;
        if (m < M) ace_store_f32(&y[(size_t)m * (size_t)N + n], acc[r]);
    }
}


/* ============================================================================
 * INT8 点积辅助（builtin_gemm / builtin_moe_gemm 的 afmt=INT8 共用）
 *   CUDA sm_61+：__dp4a 一次完成 4 组 int8 点积；HIP gfx906/908/90a/90c：
 *   sdot4（v_dot4_i32_i8）；其余架构回退为 4 次标量乘加（结果一致）。
 * ============================================================================ */
__device__ __forceinline__ int ace_dp4a_i8(int a, int b, int c) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx90c__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    int s = c;
    for (int i = 0; i < 4; i++) {
        int sa = (int)(signed char)((a >> (8 * i)) & 0xFF);
        int sb = (int)(signed char)((b >> (8 * i)) & 0xFF);
        s += sa * sb;
    }
    return s;
#endif
#else
    return __dp4a(a, b, c);
#endif
}

/* ============================================================================
 * MoE 分组/变长 GEMM（builtin_moe_gemm, afmt=T）
 *
 * 参数 ABI：
 *   (int E, int N, int K, int TM, int cap,
 *    const int* tile_expert, const int* tile_row0, const int* offsets,
 *    const int* num_tiles,
 *    const T* sorted_x, const unsigned int* w, const float* sc, T* sorted_y)
 *
 *   tile 列表由 builtin_moe_tile_alloc 生成：num_tiles[0] 个有效 tile，
 *   tile t 处理专家 e = tile_expert[t] 的分组缓冲区行 [row0, min(row0+TM,
 *   offsets[e+1]))；cap 为调用方给出的 tile 容量（>= num_tiles[0]），用于
 *   固定启动网格，kernel 对 tile >= num_tiles[0] 直接返回。
 *   w 为按专家分片堆叠的 Q8_PACKED 权重：w[e, n, :] 位于
 *   ((size_t)e*N + n)*kw 字偏移；sc 同理位于 ((size_t)e*N + n)*scw。
 *   sorted_y[r, n] = sum_k sorted_x[r, k] * dequant(w[e,n,k]) * sc[e,n,k/32]。
 *
 * 几何：block = 128 线程；每线程负责输出列 n 与 tile 内 BM=4 行一组，
 * grid = (ceil(N/128), cap)；权重解码一次服务 4 行。
 *
 * 实现说明（v1.8.8）：T 激活在每个 32 元素缩放块内做对称 int8 量化
 * （块内 amax/127 动态缩放，round-to-nearest，饱和到 [-127,127]，与
 * ace_llm_quantize_q8 同语义），与解包后的权重 int8 用 dp4a/sdot4 做
 * int32 点积，块末统一乘 (块缩放 x 权重缩放)。权重本身即 int8 量化，
 * 激活量化引入的误差与 MoE int8 推理一致，因此结果与逐元素浮点参考在
 * int8 量化容差内等价（见测试容差说明）。
 *
 * 实现说明（v1.8.9，仅 blockDim.x == 128 的静态模板路径）：量化按
 * (行, 32 元素块) 分摊——block 内 128 个线程协作覆盖 TM x scw 个量化
 * 单元（线程 tid 负责单元 tid, tid+128, ...），量化结果（int8 值 + 块
 * 缩放）写入共享内存，__syncthreads 后每线程读取自己列 n 所需的全部
 * 量化激活做 dp4a/sdot4 点积。量化开销从每线程 O(TM*K) 降为 O(TM*K/128)，
 * 消除 v1.8.8 中 128 个列线程冗余量化同一批行的浪费。量化语义与
 * v1.8.8 逐位一致（同一 amax/127 量化、同一 int32 点积顺序）。
 * blockDim.x != 128 时（如四端回退的 64 线程扁平几何）自动退回 v1.8.8
 * 的每线程独立量化路径，保证任意启动几何下结果一致。
 * ============================================================================ */
/* 8 个 int8 对的点积（4 字 = 一个 32 元素块的权重，x 同量）。 */
__device__ __forceinline__ int ace_dot8_words(int4 xa, int4 xb, const int* w, int iacc) {
    iacc = ace_dp4a_i8(xa.x, w[0], iacc);
    iacc = ace_dp4a_i8(xa.y, w[1], iacc);
    iacc = ace_dp4a_i8(xa.z, w[2], iacc);
    iacc = ace_dp4a_i8(xa.w, w[3], iacc);
    iacc = ace_dp4a_i8(xb.x, w[4], iacc);
    iacc = ace_dp4a_i8(xb.y, w[5], iacc);
    iacc = ace_dp4a_i8(xb.z, w[6], iacc);
    iacc = ace_dp4a_i8(xb.w, w[7], iacc);
    return iacc;
}

__device__ __forceinline__ int ace_q8_from_scaled(float v, float inv) {
    float s = v * inv;
    int q = (int)(s >= 0.0f ? (s + 0.5f) : (s - 0.5f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

template <typename T>
__device__ __forceinline__ void ace_moe_gemm_i8_body(
    int E, int N, int K, int TM, int cap,
    const int* tile_expert, const int* tile_row0, const int* offsets,
    const int* num_tiles,
    const T* sorted_x, const unsigned int* w, const float* sc, T* sorted_y) {
    (void)E; (void)cap;
    int n = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int tile = (int)blockIdx.y;
    int nt = num_tiles[0];

    /* v1.9.1 修复：移除所有提前退出，确保所有线程一致参与 __syncthreads()。
     * AMD gfx906 上部分线程提前退出会导致屏障未定义行为（量化写入不可见）。
     * 改为：所有线程都到达屏障，仅在写输出时守卫 n < N 和 tile/row 有效性。 */
    int valid = 1;
    if (tile >= nt) valid = 0;
    int e = 0, row0 = 0, row_end = 0;
    if (valid) {
        e = tile_expert[tile];
        row0 = tile_row0[tile];
        row_end = row0 + TM;
        int lim = offsets[e + 1];
        if (row_end > lim) row_end = lim;
        if (row0 >= row_end) valid = 0;
    }

    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    size_t roww = (size_t)e * (size_t)N + (size_t)n;
    const unsigned int* wrow = w + roww * (size_t)kw;
    const float* srow = sc + roww * (size_t)scw;

    const int BM = 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300) || \
    defined(__HIP_DEVICE_COMPILE__)
    /* v1.9.0 staging 路径（仅 CUDA/HIP 设备编译；blockDim.x == 128 时生效，
     * 即静态模板几何 grid=(ceil(N/128), cap) x 128 线程）。
     *
     * v1.8.9 每次 32 元素块都要：BM 线程串行量化 + 两次 __syncthreads，
     * 128 线程中 124 个纯等待 —— prefill（每专家 ~128 行）下量化成本被
     * 放大 32 倍，实测仅 0.18 TFLOPS。
     *
     * v1.9.0 重写：
     *   1) 一次性量化整个 tile：量化单元 (行, 32 块) 共 TM*scw 个，按
     *      128 线程分摊（每单元 = 一次 amax/127 对称量化，与 v1.8.8 逐位
     *      一致，量化顺序不变 -> 结果逐位一致）。共享内存 = TM*scw*32 int8
     *      + TM*scw float（TM=8/scw=64 时 2 KB）。
     *   2) 权重行块 staging：每线程把整列权重 8 字节字 + 缩放一次性读入
     *      寄存器（TM 行组循环间复用，替代 TM/BM 次重复全局加载）。
     *   3) 计算循环零 __syncthreads：sdot4 int32 点积 + 块末 float 反量化。
     * TM > TM_MAX 时按 TM_MAX 分块重复 staging（正确性不变）。 */
    if ((int)blockDim.x == 128) {
        /* v1.9.3：共享内存从 36 KB 降到 18 KB（TM_MAX 16 -> 8），
         * gfx906 每 CU 64 KB LDS 因此可容纳 3 个 block（原来只有 1 个，
         * 128 线程/CU = 2 个 wave 分到 4 个 SIMD，一半 SIMD 空闲）。
         * 量化激活按 32 字节对齐存放（int 数组 + char 别名），计算阶段
         * 用一条 LDS 32 位字广播读取代替 4 次字节拼接。 */
        const int TM_MAX = 8;
        const int SCW_MAX = 64;                 /* 8*64*32 + 8*64*4 = 18 KB */
        __shared__ __align__(16) int sx_qw[TM_MAX * SCW_MAX * 8];
        __shared__ float sx_s[TM_MAX * SCW_MAX];
        signed char* sx_q = (signed char*)sx_qw;
        const int BM8 = 8;                      /* 一次 8 行共享同一份权重 */

        int kw_l = kw;
        int scw_l = scw;
        /* scw_l > SCW_MAX（K > 2048）时共享内存放不下整个 tile 的量化结果，
         * 退回 v1.8.9 的逐块 staging 语义（正确性优先）。 */
        if (scw_l > SCW_MAX) {
            __shared__ signed char sx_q2[BM * 32];
            __shared__ float sx_s2[BM];
            if (!valid) {
                /* v1.9.1: 所有线程参与屏障，避免 AMD UB */
                for (int kb = 0; kb < scw_l; kb++) {
                    __syncthreads();
                    __syncthreads();
                }
            } else
            for (int rb = 0; rb < TM; rb += BM) {
                int nr = row_end - (row0 + rb);
                if (nr > BM) nr = BM;
                float acc[BM];
                for (int r = 0; r < BM; r++) acc[r] = 0.0f;
                for (int kb = 0; kb < scw_l; kb++) {
                    int active = N - (int)blockIdx.x * 128;
                    if (active > 128) active = 128;
                    for (int rr = (int)threadIdx.x; rr < BM; rr += active) {
                        int gr = row0 + rb + rr;
                        int k0 = kb << 5;
                        int k1 = k0 + 32;
                        if (k1 > K) k1 = K;
                        int base = rr << 5;
                        if (gr < row_end) {
                            float amax = 0.0f;
                            for (int k = k0; k < k1; k++) {
                                float v = ace_to_f32(sorted_x[(size_t)gr * (size_t)K + k]);
                                float av = v < 0.0f ? -v : v;
                                if (av > amax) amax = av;
                            }
                            float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
                            float inv = 1.0f / scale;
                            sx_s2[rr] = scale;
                            for (int k = k0; k < k1; k++)
                                sx_q2[base + (k - k0)] = (signed char)ace_q8_from_scaled(
                                    ace_to_f32(sorted_x[(size_t)gr * (size_t)K + k]),
                                    inv);
                        } else {
                            sx_s2[rr] = 1.0f;
                        }
                    }
                    __syncthreads();
                    float s = srow[kb];
                    int k0 = kb << 5;
                    int k1 = k0 + 32;
                    if (k1 > K) k1 = K;
                    int idot[BM];
                    for (int r = 0; r < BM; r++) idot[r] = 0;
                    int k = k0;
                    for (; k + 4 <= k1; k += 4) {
                        unsigned int ww = wrow[k >> 2];
                        for (int r = 0; r < nr; r++) {
                            int bb = r << 5;
                            unsigned int xw = (unsigned int)((unsigned char)sx_q2[bb + (k - k0)] & 0xFFu)
                                | ((unsigned int)((unsigned char)sx_q2[bb + (k - k0) + 1] & 0xFFu) << 8)
                                | ((unsigned int)((unsigned char)sx_q2[bb + (k - k0) + 2] & 0xFFu) << 16)
                                | ((unsigned int)((unsigned char)sx_q2[bb + (k - k0) + 3] & 0xFFu) << 24);
                            idot[r] = ace_dp4a_i8((int)xw, (int)ww, idot[r]);
                        }
                    }
                    for (; k < k1; k++) {
                        int qw = (int)((wrow[k >> 2] >> ((k & 3) * 8)) & 0xFFu);
                        if (qw >= 128) qw -= 256;
                        for (int r = 0; r < nr; r++) {
                            int bb = r << 5;
                            idot[r] += (int)sx_q2[bb + (k - k0)] * qw;
                        }
                    }
                    __syncthreads();
                    for (int r = 0; r < nr; r++)
                        acc[r] += (float)idot[r] * sx_s2[r] * s;
                }
                if (n < N) {
                    for (int r = 0; r < nr; r++) {
                        ace_store_f32(&sorted_y[(size_t)(row0 + rb + r) * (size_t)N + n], acc[r]);
                    }
                }
            }
            return;
        }
        if (!valid) {
            /* v1.9.1: 所有线程参与一次屏障，避免 AMD UB；然后直接返回 */
            __syncthreads();
            return;
        }
        /* v1.9.3：权重按 32 字节（一个 sector）整体装订。每 lane 只读自己
         * 那一列的 8 个连续字，K % 16 == 0 时可走 int4 对齐读取，sector
         * 利用率从 4/32 提升到 32/32；否则退回逐字读取。 */
        const int fast_w = ((kw_l & 3) == 0) && (K == (scw_l << 5));

        for (int tb = row0; tb < row_end; tb += TM_MAX) {
            int rend = tb + TM_MAX;
            if (rend > row_end) rend = row_end;
            int rows = rend - tb;

            /* ---- 阶段 1：一次性量化整个 tile（128 线程分摊量化单元） ---- */
            {
                int units = rows * scw_l;       /* (行, 32 块) 单元数 */
                for (int u = (int)threadIdx.x; u < units; u += 128) {
                    int rr = u / scw_l;
                    int kb = u - rr * scw_l;
                    int k0 = kb << 5;
                    int k1 = k0 + 32;
                    if (k1 > K) k1 = K;
                    signed char* dst = sx_q + (u << 5);
                    const T* xr = sorted_x + (size_t)(tb + rr) * (size_t)K;
                    float amax = 0.0f;
                    for (int k = k0; k < k1; k++) {
                        float v = ace_to_f32(xr[k]);
                        float av = v < 0.0f ? -v : v;
                        if (av > amax) amax = av;
                    }
                    float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
                    float inv = 1.0f / scale;
                    sx_s[u] = scale;
                    for (int k = k0; k < k1; k++)
                        dst[k - k0] = (signed char)ace_q8_from_scaled(
                            ace_to_f32(xr[k]), inv);
                }
            }
            __syncthreads();

            /* ---- 阶段 2：计算（零 __syncthreads；8 行共享一次权重读取） ---- */
            for (int rb = 0; rb < rows; rb += BM8) {
                int nr = rows - rb;
                if (nr > BM8) nr = BM8;
                float acc[BM8];
                for (int r = 0; r < BM8; r++) acc[r] = 0.0f;
                int kb = 0;
                /* v1.9.3：每 lane 一次取 128 字节权重（4 个 32 元素块 = 一整条
                 * cache line），4 行累积器并行。原来每次只取 32 字节，同一
                 * 128 字节行被分 4 次取，L1 装不下时 DRAM 流量放大 4 倍。 */
                if (fast_w) {
                    for (; kb + 4 <= scw_l; kb += 4) {
                        union { int4 v[8]; int w[32]; } wu;
                        const int4* w4 = (const int4*)(wrow + (kb << 3));
                        for (int i = 0; i < 8; i++) wu.v[i] = w4[i];
                        float s0 = srow[kb], s1 = srow[kb + 1];
                        float s2 = srow[kb + 2], s3 = srow[kb + 3];
                        for (int r = 0; r < BM8; r++) {
                            if (r >= nr) continue;
                            const int* xbase = sx_qw + ((rb + r) * scw_l + kb) * 8;
                            int i0 = ace_dot8_words(((const int4*)xbase)[0],
                                                    ((const int4*)xbase)[1], wu.w + 0, 0);
                            int i1 = ace_dot8_words(((const int4*)(xbase + 8))[0],
                                                    ((const int4*)(xbase + 8))[1], wu.w + 8, 0);
                            int i2 = ace_dot8_words(((const int4*)(xbase + 16))[0],
                                                    ((const int4*)(xbase + 16))[1], wu.w + 16, 0);
                            int i3 = ace_dot8_words(((const int4*)(xbase + 24))[0],
                                                    ((const int4*)(xbase + 24))[1], wu.w + 24, 0);
                            int sb = (rb + r) * scw_l + kb;
                            acc[r] += (float)i0 * sx_s[sb] * s0
                                    + (float)i1 * sx_s[sb + 1] * s1
                                    + (float)i2 * sx_s[sb + 2] * s2
                                    + (float)i3 * sx_s[sb + 3] * s3;
                        }
                    }
                }
                for (; kb < scw_l; kb++) {
                    float s = srow[kb];
                    int k0 = kb << 5;
                    int k1 = k0 + 32;
                    if (k1 > K) k1 = K;
                    int idot[BM8];
                    for (int r = 0; r < BM8; r++) idot[r] = 0;
                    const int* wbase = (const int*)(wrow + (k0 >> 2));
                    if (fast_w && (k1 - k0) == 32) {
                        int4 a = ((const int4*)wbase)[0];
                        int4 b = ((const int4*)wbase)[1];
                        int ww[8];
                        ww[0] = a.x; ww[1] = a.y; ww[2] = a.z; ww[3] = a.w;
                        ww[4] = b.x; ww[5] = b.y; ww[6] = b.z; ww[7] = b.w;
                        for (int r = 0; r < nr; r++) {
                            /* 同一 wave 内所有 lane 读同一地址（广播），
                             * 因此一次 128 位 LDS 取 4 个字，8 个字只需 2 条指令。 */
                            const int* xw8 = sx_qw + ((rb + r) * scw_l + kb) * 8;
                            int4 xa = ((const int4*)xw8)[0];
                            int4 xb = ((const int4*)xw8)[1];
                            int v = idot[r];
                            v = ace_dp4a_i8(xa.x, ww[0], v);
                            v = ace_dp4a_i8(xa.y, ww[1], v);
                            v = ace_dp4a_i8(xa.z, ww[2], v);
                            v = ace_dp4a_i8(xa.w, ww[3], v);
                            v = ace_dp4a_i8(xb.x, ww[4], v);
                            v = ace_dp4a_i8(xb.y, ww[5], v);
                            v = ace_dp4a_i8(xb.z, ww[6], v);
                            v = ace_dp4a_i8(xb.w, ww[7], v);
                            idot[r] = v;
                        }
                    } else {
                        int nw = (k1 - k0) >> 2;
                        for (int wi = 0; wi < nw; wi++) {
                            int wword = wbase[wi];
                            for (int r = 0; r < nr; r++) {
                                const int* xw8 = sx_qw + ((rb + r) * scw_l + kb) * 8;
                                idot[r] = ace_dp4a_i8(xw8[wi], wword, idot[r]);
                            }
                        }
                        for (int k = k0 + (nw << 2); k < k1; k++) {
                            /* wbase 已偏移到 k0 所在字，尾部元素需用相对下标 */
                            int wword = wbase[(k - k0) >> 2];
                            int qw = (int)((unsigned int)(wword >> ((k & 3) * 8)) & 0xFFu);
                            if (qw >= 128) qw -= 256;
                            for (int r = 0; r < nr; r++) {
                                const signed char* xr8 = sx_q + (((rb + r) * scw_l + kb) << 5);
                                idot[r] += (int)xr8[k - k0] * qw;
                            }
                        }
                    }
                    for (int r = 0; r < nr; r++)
                        acc[r] += (float)idot[r] * sx_s[(rb + r) * scw_l + kb] * s;
                }
                if (n < N) {
                    for (int r = 0; r < nr; r++) {
                        ace_store_f32(&sorted_y[(size_t)(tb + rb + r) * (size_t)N + n], acc[r]);
                    }
                }
            }
            __syncthreads();   /* 下一 TM_MAX 块覆盖共享内存前等待本块读完 */
        }
        return;
    }
#endif
    /* 回退路径：任意 blockDim（如四端回退的 64 线程扁平几何），
     * 每线程独立量化，语义与 staging 路径逐位一致。
     * v1.9.1: 仅在 valid 且 n < N 时执行计算与写入。 */
    if (valid && n < N) {
    for (int r0 = row0; r0 < row_end; r0 += BM) {
        int nr = row_end - r0;
        if (nr > BM) nr = BM;
        float acc[BM];
        for (int r = 0; r < BM; r++) acc[r] = 0.0f;
        for (int kb = 0; kb < scw; kb++) {
            float s = srow[kb];
            int k0 = kb << 5;
            int k1 = k0 + 32;
            if (k1 > K) k1 = K;
            /* Per-(row, block) symmetric int8 activation quantization:
             * scale = amax/127 (amax == 0 -> scale 1), matching
             * ace_llm_quantize_q8. */
            float xsc[BM];
            int qx[BM][32];
            for (int r = 0; r < nr; r++) {
                float amax = 0.0f;
                for (int k = k0; k < k1; k++) {
                    float v = ace_to_f32(sorted_x[(size_t)(r0 + r) * (size_t)K + k]);
                    float av = v < 0.0f ? -v : v;
                    if (av > amax) amax = av;
                }
                float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
                float inv = 1.0f / scale;
                xsc[r] = scale;
                for (int k = k0; k < k1; k++)
                    qx[r][k - k0] = ace_q8_from_scaled(
                        ace_to_f32(sorted_x[(size_t)(r0 + r) * (size_t)K + k]),
                        inv);
            }
            int idot[BM];
            for (int r = 0; r < BM; r++) idot[r] = 0;
            int k = k0;
            for (; k + 4 <= k1; k += 4) {
                unsigned int ww = wrow[k >> 2];
                for (int r = 0; r < nr; r++) {
                    unsigned int xw = (unsigned int)((unsigned)qx[r][k - k0] & 0xFFu)
                        | ((unsigned int)((unsigned)qx[r][k - k0 + 1] & 0xFFu) << 8)
                        | ((unsigned int)((unsigned)qx[r][k - k0 + 2] & 0xFFu) << 16)
                        | ((unsigned int)((unsigned)qx[r][k - k0 + 3] & 0xFFu) << 24);
                    idot[r] = ace_dp4a_i8((int)xw, (int)ww, idot[r]);
                }
            }
            for (; k < k1; k++) {
                int qw = (int)((wrow[k >> 2] >> ((k & 3) * 8)) & 0xFFu);
                if (qw >= 128) qw -= 256;
                for (int r = 0; r < nr; r++)
                    idot[r] += qx[r][k - k0] * qw;
            }
            for (int r = 0; r < nr; r++) acc[r] += (float)idot[r] * xsc[r] * s;
        }
        for (int r = 0; r < nr; r++) {
            ace_store_f32(&sorted_y[(size_t)(r0 + r) * (size_t)N + n], acc[r]);
        }
    }
    } /* end if (valid && n < N) */
}

/* ============================================================================
 * 量化激活 GEMM（builtin_gemm, afmt=INT8）：int8 激活 x Q8_PACKED 权重
 *
 * 参数 ABI：
 *   (int M, int N, int K, const signed char* xq, const float* xsc,
 *    const unsigned int* w, const float* sc, T* y)
 *   xq[M, K] 为 int8 激活；xsc[M, scw]（scw=(K+31)/32）为每 32 个 K 元素
 *   一个 float 缩放；w/sc 与 afmt=T 路径布局相同（Q8_PACKED + 每 32
 *   元素缩放）。y[M,N] = sum_k xq[m,k]*dequant(w[n,k])*xsc[m,k/32]。
 *   每个 32 元素块内用 dp4a/sdot4 做 int32 点积累加，块末统一乘
 *   xsc*sc 转 float 累加，避免逐元素浮点乘。
 * 几何：block=128，每线程一列 n 与 BM=4 个 token 行，grid=(ceil(N/128),
 *   ceil(M/4))。
 * ============================================================================ */
template <typename T>
__device__ __forceinline__ void ace_gemm_i8_a8_body(
    int M, int N, int K, const signed char* xq, const float* xsc,
    const unsigned int* w, const float* sc, T* y) {
    const int BM = 4;
    int n = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (n >= N) return;
    int m0 = (int)blockIdx.y * BM;
    if (m0 >= M) return;

    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    const unsigned int* wrow = w + (size_t)n * (size_t)kw;
    const float* srow = sc + (size_t)n * (size_t)scw;

    float acc[BM];
    for (int r = 0; r < BM; r++) acc[r] = 0.0f;

    for (int kb = 0; kb < scw; kb++) {
        float sw = srow[kb];
        int k0 = kb << 5;
        int k1 = k0 + 32;
        if (k1 > K) k1 = K;
        int idot[BM];
        for (int r = 0; r < BM; r++) idot[r] = 0;
        int k = k0;
        for (; k + 4 <= k1; k += 4) {
            unsigned int ww = wrow[k >> 2];
            for (int r = 0; r < BM; r++) {
                int m = m0 + r;
                if (m < M) {
                    const signed char* xr = xq + (size_t)m * (size_t)K + k;
                    unsigned int xw = (unsigned int)(unsigned char)xr[0]
                        | ((unsigned int)(unsigned char)xr[1] << 8)
                        | ((unsigned int)(unsigned char)xr[2] << 16)
                        | ((unsigned int)(unsigned char)xr[3] << 24);
                    idot[r] = ace_dp4a_i8((int)xw, (int)ww, idot[r]);
                }
            }
        }
        for (; k < k1; k++) {
            int qw = (int)((wrow[k >> 2] >> ((k & 3) * 8)) & 0xFFu);
            if (qw >= 128) qw -= 256;
            for (int r = 0; r < BM; r++) {
                int m = m0 + r;
                if (m < M) {
                    idot[r] += (int)xq[(size_t)m * (size_t)K + k] * qw;
                }
            }
        }
        for (int r = 0; r < BM; r++) {
            int m = m0 + r;
            if (m < M) acc[r] += (float)idot[r] * xsc[(size_t)m * (size_t)scw + kb] * sw;
        }
    }
    for (int r = 0; r < BM; r++) {
        int m = m0 + r;
        if (m < M) ace_store_f32(&y[(size_t)m * (size_t)N + n], acc[r]);
    }
}

/* ============================================================================
 * MoE 分组/变长量化激活 GEMM（builtin_moe_gemm, afmt = ACE_ACT_FMT_INT8）
 *
 * 参数与 ace_moe_gemm_i8_body 相同，但激活为 int8 量化形式：
 *   sorted_xq[T*K, K]（signed char），sorted_xsc[T*K, scw]（float，每 32 个
 *   K 元素一个缩放）。每个 32 元素块内用 dp4a/sdot4 做 int32 点积，块末
 *   乘 sorted_xsc * sc 转 float 累加。
 * ============================================================================ */
template <typename T>
__device__ __forceinline__ void ace_moe_gemm_q8_a8_body(
    int E, int N, int K, int TM, int cap,
    const int* tile_expert, const int* tile_row0, const int* offsets,
    const int* num_tiles,
    const signed char* sorted_xq, const float* sorted_xsc,
    const unsigned int* w, const float* sc, T* sorted_y) {
    (void)E; (void)cap;
    int n = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int tile = (int)blockIdx.y;
    if (n >= N) return;
    if (tile >= num_tiles[0]) return;
    int e = tile_expert[tile];
    int row0 = tile_row0[tile];
    int row_end = row0 + TM;
    int lim = offsets[e + 1];
    if (row_end > lim) row_end = lim;
    if (row0 >= row_end) return;

    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    size_t roww = (size_t)e * (size_t)N + (size_t)n;
    const unsigned int* wrow = w + roww * (size_t)kw;
    const float* srow = sc + roww * (size_t)scw;

    const int BM = 8;
    /* v1.9.3：与 afmt=T 路径同构——每 lane 一次 128 字节权重 + 4 个并行
     * 累积器 + 8 行共享一次权重读取（原来每 32 元素取 32 字节、每 4 行重读）。 */
    const int fast = ((kw & 3) == 0) && (K == (scw << 5)) && ((K & 15) == 0);
    for (size_t r0 = row0; r0 < (size_t)row_end; r0 += BM) {
        int nr = row_end - (int)r0;
        if (nr > BM) nr = BM;
        float acc[BM];
        for (int r = 0; r < BM; r++) acc[r] = 0.0f;
        int kb = 0;
        if (fast) {
            for (; kb + 4 <= scw; kb += 4) {
                union { int4 v[8]; int w[32]; } wu;
                const int4* w4 = (const int4*)(wrow + (kb << 3));
                for (int i = 0; i < 8; i++) wu.v[i] = w4[i];
                float s0 = srow[kb], s1 = srow[kb + 1];
                float s2 = srow[kb + 2], s3 = srow[kb + 3];
                for (int r = 0; r < BM; r++) {
                    if (r >= nr) continue;
                    const signed char* xr = sorted_xq + (size_t)(r0 + r) * (size_t)K + ((size_t)kb << 5);
                    int i0 = ace_dot8_words(((const int4*)xr)[0], ((const int4*)(xr + 16))[0], wu.w + 0, 0);
                    int i1 = ace_dot8_words(((const int4*)(xr + 32))[0], ((const int4*)(xr + 48))[0], wu.w + 8, 0);
                    int i2 = ace_dot8_words(((const int4*)(xr + 64))[0], ((const int4*)(xr + 80))[0], wu.w + 16, 0);
                    int i3 = ace_dot8_words(((const int4*)(xr + 96))[0], ((const int4*)(xr + 112))[0], wu.w + 24, 0);
                    size_t sb = (r0 + r) * (size_t)scw + kb;
                    acc[r] += (float)i0 * sorted_xsc[sb] * s0
                            + (float)i1 * sorted_xsc[sb + 1] * s1
                            + (float)i2 * sorted_xsc[sb + 2] * s2
                            + (float)i3 * sorted_xsc[sb + 3] * s3;
                }
            }
        }
        for (; kb < scw; kb++) {
            float sw = srow[kb];
            int k0 = kb << 5;
            int k1 = k0 + 32;
            if (k1 > K) k1 = K;
            int idot[BM];
            for (int r = 0; r < BM; r++) idot[r] = 0;
            int k = k0;
            for (; k + 4 <= k1; k += 4) {
                unsigned int ww = wrow[k >> 2];
                for (int r = 0; r < nr; r++) {
                    const signed char* xr = sorted_xq + (size_t)(r0 + r) * (size_t)K + k;
                    unsigned int xw = (unsigned int)(unsigned char)xr[0]
                        | ((unsigned int)(unsigned char)xr[1] << 8)
                        | ((unsigned int)(unsigned char)xr[2] << 16)
                        | ((unsigned int)(unsigned char)xr[3] << 24);
                    idot[r] = ace_dp4a_i8((int)xw, (int)ww, idot[r]);
                }
            }
            for (; k < k1; k++) {
                int qw = (int)((wrow[k >> 2] >> ((k & 3) * 8)) & 0xFFu);
                if (qw >= 128) qw -= 256;
                for (int r = 0; r < nr; r++)
                    idot[r] += (int)sorted_xq[(size_t)(r0 + r) * (size_t)K + k] * qw;
            }
            for (int r = 0; r < nr; r++)
                acc[r] += (float)idot[r] * sorted_xsc[(size_t)(r0 + r) * (size_t)scw + kb] * sw;
        }
        for (int r = 0; r < nr; r++)
            ace_store_f32(&sorted_y[(size_t)(r0 + r) * (size_t)N + n], acc[r]);
    }
}

/* ============================================================================
 * 融合 gate/up + SwiGLU + H 量化的分组 GEMM（v1.41.0，形态借鉴 Strata-gfx906）
 *
 * 为什么需要（实测依据见 docs/QWEN4_ROOFLINE_2026-12.md §5e）：prefill 的专家
 * gate/up 是 ace 唯一显著落后 Strata 的一段（40 层口径 4K prompt 1129 ms 对
 * 482 ms、16K 4362 对 1683）。逐段对照给出的根因是 **tile 形态**而不是带宽：
 * 旧的 ace_moe_gemm_q8_a8_body 一个 tile 只覆盖 8 行（BM=8），而 4K prompt 下
 * 每个专家有约 128 行，同一份权重被读 16 次（16K 时 64 次）；同时 gate 与 up
 * 是两次发射，SwiGLU 与 H 的量化又是另外两次，H 还要落一遍内存再读回来。
 *
 * 本内核取 Strata `engine/src/kernels/cuda/i8_expert.cuh` 的 `i8b_kernel` 形态
 * （I8B_BM = 128、I8B_KS = 64、256 线程、LDS 双缓冲），按 ace 的权重与激活
 * 布局改写：
 *   - 一个 block 覆盖 **一个专家 tile 的 128 行 x 128 个输出特征**，其中
 *     128 个特征 = 64 个 gate 特征 + 同下标的 64 个 up 特征（一次做完两段）；
 *   - K 按 64 个值一个 stage 推进（= 2 个 32 元素缩放块），每个 stage 由线程
 *     协作把 128 行的权重与 128 行的激活各解一份进 LDS，双缓冲；
 *   - 每线程持 4 个权重行 x 16 个激活行（4x16 寄存器 tile），权重读一次服务
 *     16 行，激活读一次（同一 32 lane 组内同址广播）服务 4 行；
 *   - epilogue 直接做 SwiGLU 与 H 的对称 int8 量化：32 lane 恰好覆盖一个 32
 *     元素缩放块，amax 用 xor 蝶形归约，H 不落中间 buffer。
 *
 * 形状要求（host 侧判定，不满足就不走这条路径）：K % 64 == 0、N % 64 == 0、
 * 激活为 INT8 量化形式（与 ace_llm_quantize_q8 同语义）、block = 256 线程。
 *
 * 参数 ABI：
 *   (int E, int N, int K, int TM, int cap,
 *    const int* tile_expert, const int* tile_row0, const int* offsets,
 *    const int* num_tiles,
 *    const signed char* xq, const float* xsc,
 *    const unsigned int* gw, const float* gsc,
 *    const unsigned int* uw, const float* usc,
 *    signed char* hq, float* hsc,
 *    int fmt, int wblk_bytes)
 *   xq[T*K], xsc[T, scw]：分组后的 int8 激活与每 32 K 值的缩放（scw=(K+31)/32）；
 *   Q8_PACKED 时 gw/uw 为 [E, N, kw]（kw=(K+3)/4）、gsc/usc 为 [E, N, scw]；
 *   原始块（Q4_K/Q5_K 或将来别的块格式）时 gw/uw 为 GGUF 块原样
 *   [E, N, K/256, wblk_bytes]、gsc/usc 不用（缩放与最小值都在块内），块格式由
 *   fmt 在 stage 粒度分派；
 *   输出 hq[T*N]（int8）与 hsc[T, N/32]（每 32 个特征一个 float 缩放），语义等于
 *   "gate/up 两个分组 GEMM + swiglu + ace_llm_quantize_q8"。
 * ============================================================================ */
#define ACE_GU_LD 20        /* LDS 每行 dword 数：16 用 + 4 填充（16B 读无 bank 冲突） */
#define ACE_GU_BM 128       /* tile 的权重行数（64 gate + 64 up）与激活行数上限 */
#define ACE_GU_KS 64        /* 每 stage 的 K 值数（两个 32 元素缩放块） */
/* LDS（dword）：sw 2*128*20、sa 2*128*20、sws 2*2*128、sas 2*2*128 = 11264 个
 * dword = 45056 B，gfx906 每 CU 64 KB 只能放 1 个 block（与 Strata 的 53 KB 同量级）。 */
#define ACE_GU_LDS_BYTES (4 * ((2 * ACE_GU_BM * ACE_GU_LD * 2) + (2 * 2 * ACE_GU_BM * 2)))

/* ---- 原始 K-quant 块（Q4_K 144 B、Q5_K 176 B，都是 256 值一个块）在片上解成 int8 码 ----
 *
 * 依据：docs/WEIGHT_LAYOUT_SPEC.md §2.1（块 = 256 值，8 个 32 值子块；块首 16 字节
 * 是 fp16 d、fp16 dmin 与 12 字节的 6 位 sc/mn，之后是 128 字节的 4 位码）。
 * 解码逐字段照抄 Strata-gfx906 的 `i8b_kernel`（engine/src/kernels/cuda/
 * i8_expert.cuh 的 `i8_load_bp<12>` / `i8_pack<12>` / `i8_convert<12>`）：
 *
 *   q  = (码字节 >> (4*(ib&1))) & 15        —— 子块 ib 的半字节（0..15）
 *   sc = ib < 4 ? s[ib] & 63 : (s[ib+4] & 15) | ((s[ib-4] >> 6) << 4)
 *   m  = ib < 4 ? s[ib+4] & 63 : (s[ib+4] >> 4) | ((s[ib] >> 6) << 4)
 *   w  = d·sc·q − dmin·m
 *
 * 也就是「int8 码 + 每个 32 值三样标量（sc 整数、d 浮点、−dmin·m 浮点）」。
 * v1.48.2：记录里的第二个整数缩放槽启用（原本是 sc 的副本）：Q6_K 的 32 值子块
 * 有两个 int8 缩放（每 16 值一个），两半各用自己的；其余格式两个槽写同一个值，
 * 算术上与原式 (s0 + s1)·sc 逐位相同。
 * 进 LDS 之后与 Q8_PACKED 走同一个 dp4a 内层循环：
 *   Σ w x = d·sc·Σ q a + (−dmin·m)·Σ a，x = d_x·a
 * 其中 Σ a 是激活子块码和（激活侧在搬进 LDS 时用 dp4a 求一次，乘上 d_x 存下），
 * 与 Strata 的 s_as 完全一致。 一条 32 值子块只要 8 条 `(w >> pp) & 0x0F0F0F0F`
 * 就有 8 个 dword 的 int8 码，所以格式切换不改内层循环的算术形态。
 *
 * v1.47.0：同一份 tile 循环里加 Q5_K（176 B / 256 值，布局见 ace_q5k_stage32）。
 * 分派只在 stage 粒度（每 64 个 K 值一次）发生在解码原语上，循环与 epilogue
 * 共享；不为每种格式再实例化一份内核（C1 的"两套 tile 循环进同一内核"是反例）。 */

/* 块字节数。gate/up 的块字节数由 host 按唯一表下发（wblk_bytes），down 的 ABI
 * 里没有这个参数，所以这里留两种块格式的常量，并在 host 的
 * hip_builtin_moe_gemm_launch 里用 ace_dtype_pack_info 核对一遍：表若漂移，
 * 路由返回 NOT_SUPPORTED，不会按错的步长静默读错。 */
#define ACE_Q4K_BLK_BYTES 144
#define ACE_Q5K_BLK_BYTES 176
#define ACE_KQ_BLK_VALS 256     /* 形状类约束：原始块格式都是 256 个值一个块 */

/* 一个 32 值子块的片上形态：8 个 dword 的码（每字节一个 0..15 的码）+ 三个标量。
 * blk = 144 字节块的起点（16 字节对齐）；ib = 块内子块号 0..7。 */
__device__ __forceinline__ void ace_q4k_stage32(
    const unsigned char* blk, int ib, uint4& c0, uint4& c1,
    int& sc, float& base, float& mn) {
    const int pp = (ib & 1) ? 4 : 0;
    const uint4* const q = (const uint4*)(blk + 16 + ((ib >> 1) << 5));
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const uint4 v = q[k];
        uint4 o;
        o.x = (v.x >> pp) & 0x0F0F0F0Fu;
        o.y = (v.y >> pp) & 0x0F0F0F0Fu;
        o.z = (v.z >> pp) & 0x0F0F0F0Fu;
        o.w = (v.w >> pp) & 0x0F0F0F0Fu;
        if (k == 0) c0 = o; else c1 = o;
    }
    const unsigned int h0 = *(const unsigned int*)blk;          /* d | dmin << 16 */
    const unsigned int h1 = *(const unsigned int*)(blk + 4);    /* 6 位缩放的字节 0..3 */
    const unsigned int h2 = *(const unsigned int*)(blk + 8);    /* 字节 4..7 */
    const unsigned int h3 = *(const unsigned int*)(blk + 12);   /* 字节 8..11 */
    const int j = ib & 3;                                       /* 字节在 dword 内的位置 */
    int s;
    if (ib < 4) {
        s = (int)((h1 >> (8 * j)) & 63u);
        mn = (float)((h2 >> (8 * j)) & 63u);
    } else {
        const int s_hi = (int)((h1 >> (8 * j)) & 255u);         /* sb(ib - 4) */
        const int s_md = (int)((h2 >> (8 * j)) & 255u);         /* sb(ib)     */
        const int s_lo = (int)((h3 >> (8 * j)) & 255u);         /* sb(ib + 4) */
        s = (s_lo & 15) | ((s_hi >> 6) << 4);
        mn = (float)((s_lo >> 4) | ((s_md >> 6) << 4));
    }
    sc = s;
    base = ace_f16bits_to_f32((unsigned short)(h0 & 0xFFFFu));
    mn = -ace_f16bits_to_f32((unsigned short)(h0 >> 16)) * mn;
}

/* Q5_K 的同一个子块（176 字节块）。GGUF 的块布局：
 *   0..3   d(fp16) | dmin(fp16)        —— 与 Q4_K 逐字节相同
 *   4..15  12 字节 6 位 sc/mn          —— 与 Q4_K 逐字节相同（同一套打包）
 *   16..47 qh：每个元素一位高位，子块 s 的位号 p1 = 2*(s>>1) + (s&1)，
 *          字节号就是元素在子块内的下标（32 个字节各出一位）
 *   48..175 qs：每字节两个 4 位码，排列与 Q4_K 的 qs 一样
 * 所以解码只多两次 16 字节读与一次位提取，产出的形态（c0/c1 的 int8 码、sc、
 * base、mn）与 ace_q4k_stage32 完全一致：内层 dp4a 循环与 epilogue 不用改，
 * 格式切换只在 stage 粒度（每 64 个 K 值一次）选一个解码原语。 */
__device__ __forceinline__ void ace_q5k_stage32(
    const unsigned char* blk, int ib, uint4& c0, uint4& c1,
    int& sc, float& base, float& mn) {
    const int pp = (ib & 1) ? 4 : 0;
    const int p1 = 2 * (ib >> 1) + (ib & 1);
    const uint4* const q = (const uint4*)(blk + 48 + ((ib >> 1) << 5));
    const uint4* const h = (const uint4*)(blk + 16);
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const uint4 v = q[k];
        const uint4 hb = h[k];
        uint4 o;
        o.x = ((v.x >> pp) & 0x0F0F0F0Fu) | (((hb.x >> p1) & 0x01010101u) << 4);
        o.y = ((v.y >> pp) & 0x0F0F0F0Fu) | (((hb.y >> p1) & 0x01010101u) << 4);
        o.z = ((v.z >> pp) & 0x0F0F0F0Fu) | (((hb.z >> p1) & 0x01010101u) << 4);
        o.w = ((v.w >> pp) & 0x0F0F0F0Fu) | (((hb.w >> p1) & 0x01010101u) << 4);
        if (k == 0) c0 = o; else c1 = o;
    }
    const unsigned int h0 = *(const unsigned int*)blk;          /* d | dmin << 16 */
    const unsigned int h1 = *(const unsigned int*)(blk + 4);    /* 6 位缩放的字节 0..3 */
    const unsigned int h2 = *(const unsigned int*)(blk + 8);    /* 字节 4..7 */
    const unsigned int h3 = *(const unsigned int*)(blk + 12);   /* 字节 8..11 */
    const int j = ib & 3;                                       /* 字节在 dword 内的位置 */
    int s;
    if (ib < 4) {
        s = (int)((h1 >> (8 * j)) & 63u);
        mn = (float)((h2 >> (8 * j)) & 63u);
    } else {
        const int s_hi = (int)((h1 >> (8 * j)) & 255u);         /* sb(ib - 4) */
        const int s_md = (int)((h2 >> (8 * j)) & 255u);         /* sb(ib)     */
        const int s_lo = (int)((h3 >> (8 * j)) & 255u);         /* sb(ib + 4) */
        s = (s_lo & 15) | ((s_hi >> 6) << 4);
        mn = (float)((s_lo >> 4) | ((s_md >> 6) << 4));
    }
    sc = s;
    base = ace_f16bits_to_f32((unsigned short)(h0 & 0xFFFFu));
    mn = -ace_f16bits_to_f32((unsigned short)(h0 >> 16)) * mn;
}

/* IQ4_XS 的同一个子块（136 字节块）。GGUF 布局：
 *   0..1   d(fp16)     超块缩放
 *   2..3   scales_h    8 个子块各 2 位（高位）
 *   4..7   scales_l    8 个子块各 4 位（低位），子块 ib 的低 4 位在字节 ib/2 的
 *                      第 4*(ib&1) 位
 *   8..135 qs          每 32 值子块 16 字节：字节 j 的低 4 位 = 元素 j，
 *                      高 4 位 = 元素 j + 16
 * 码不是线性格点，而是 16 项非线性码本 kvalues_iq4nl 的**下标**，所以这里先查表
 * 得到 int8 码（值域 -127..113）；缩放是 6 位无符号整数 + fp16 d，没有 min 项
 * （mn = 0，内层对这 32 值的 min 项 fma 精确加 0）。产出的形态与 Q4_K/Q5_K 相同，
 * 内层 dp4a 循环与 epilogue 不用改。
 * 块字节数 136 = 8×17，块内码在 8 + 16*ib（≡ 8 mod 16），所以载荷一律按 32 位读，
 * 不能 16 字节整取（host 的 ace_dtype_align 对 IQ4_XS 给出 8，路由按它拒绝未对齐）。 */
#define ACE_IQ4XS_BLK_BYTES 136

/* kvalues_iq4nl（GGUF 的 IQ4_NL 码本）按 4 个小端 dword 放。 */
#define ACE_IQ4NL_T0 0xBFAD9881u   /* -127, -104, -83, -65 */
#define ACE_IQ4NL_T1 0xF6EADDCFu   /* -49, -35, -22, -10 */
#define ACE_IQ4NL_T2 0x26190D01u   /*   1,  13,  25,  38 */
#define ACE_IQ4NL_T3 0x71594535u   /*  53,  69,  89, 113 */

/* 8 字节查表：选择子每字节的低 3 位是字节号，0..3 取第二个操作数、4..7 取第一个。
 * HIP 上用一条 v_perm_b32（clang 内建）。注意位 3 及以上在本机 gfx906 上会让结果
 * 变成 0x00/0xFF（实测），所以调用方的下标都先 & 7。HIP 的 __byte_perm 是 CUDA
 * 兼容版、选择子按 4 位一组，语义不同，别混用。
 * 非 HIP 编译器（CUDA 的 cuda_builtin_moe.cu 也包含本文件）走逐字节的等价实现：
 * CUDA 后端没有原始块格式的表项，这条分支只为编译期存在。 */
#if defined(__HIPCC__) || defined(__HIP__)
#define ACE_PERM_B32(a, b, sel) __builtin_amdgcn_perm((a), (b), (sel))
#else
__device__ __forceinline__ unsigned int ace_perm_b32_portable(
    unsigned int a, unsigned int b, unsigned int sel) {
    const unsigned long long t = ((unsigned long long)a << 32) | b;
    unsigned int out = 0;
    for (int k = 0; k < 4; k++) {
        const int idx = (int)((sel >> (8 * k)) & 7u);
        out |= (unsigned int)((t >> (8 * idx)) & 0xFFu) << (8 * k);
    }
    return out;
}
#define ACE_PERM_B32(a, b, sel) ace_perm_b32_portable((a), (b), (sel))
#endif

/* 一个 dword 的 4 个下标（每字节一个 0..7 的字节号）→ 4 个 int8 码。
 * 16 项表分两半各一次查表，再按"下标 >= 8"逐字节混合；掩码同样由一次查表
 * 从全 0/全 1 里取。 */
__device__ __forceinline__ unsigned int ace_iq4nl4(
    unsigned int idx, unsigned int hi_half) {
    const unsigned int l = ACE_PERM_B32(ACE_IQ4NL_T1, ACE_IQ4NL_T0, idx);
    const unsigned int h = ACE_PERM_B32(ACE_IQ4NL_T3, ACE_IQ4NL_T2, idx);
    const unsigned int m = ACE_PERM_B32(0xFFFFFFFFu, 0u, hi_half);
    return l ^ ((l ^ h) & m);
}

__device__ __forceinline__ void ace_iq4xs_stage32(
    const unsigned char* blk, int ib, uint4& c0, uint4& c1,
    int& sc, float& base, float& mn) {
    const unsigned int* const q = (const unsigned int*)(blk + 8 + 16 * ib);
    const unsigned int v0 = q[0], v1 = q[1], v2 = q[2], v3 = q[3];
    /* 低 4 位 → 元素 0..15（c0），高 4 位 → 元素 16..31（c1） */
    c0.x = ace_iq4nl4(v0 & 0x07070707u, (v0 & 0x08080808u) >> 1);
    c0.y = ace_iq4nl4(v1 & 0x07070707u, (v1 & 0x08080808u) >> 1);
    c0.z = ace_iq4nl4(v2 & 0x07070707u, (v2 & 0x08080808u) >> 1);
    c0.w = ace_iq4nl4(v3 & 0x07070707u, (v3 & 0x08080808u) >> 1);
    c1.x = ace_iq4nl4((v0 >> 4) & 0x07070707u, (v0 & 0x80808080u) >> 5);
    c1.y = ace_iq4nl4((v1 >> 4) & 0x07070707u, (v1 & 0x80808080u) >> 5);
    c1.z = ace_iq4nl4((v2 >> 4) & 0x07070707u, (v2 & 0x80808080u) >> 5);
    c1.w = ace_iq4nl4((v3 >> 4) & 0x07070707u, (v3 & 0x80808080u) >> 5);
    const unsigned int hdr = *(const unsigned int*)blk;         /* d | scales_h << 16 */
    const unsigned int sl = *(const unsigned int*)(blk + 4);   /* scales_l */
    sc = (int)((sl >> (4 * (ib & 1) + 8 * (ib >> 1))) & 15u) |
         (int)(((hdr >> (16 + 2 * ib)) & 3u) << 4);
    base = ace_f16bits_to_f32((unsigned short)(hdr & 0xFFFFu));
    mn = 0.0f;
}

/* Q6_K 的同一个子块（210 字节块，GGUF 原样）。块内布局：
 *   0..127   ql：每字节两个 4 位低位码
 *   128..191 qh：每元素 2 位高位码，2 位的位置按子块分段 seg（(seg*2) 位起）
 *   192..207 int8 缩放 ×16：每 16 个值一个（子块 ib 的两个在 n*8 + seg*2 + 0/1）
 *   208..209 d（fp16，块尾）
 * 块内 8 个 32 值子块：n = ib>>2（块的前后 128 个值）、seg = ib&3；
 *   ql 字节在 n*64 + (seg&1)*32 + l，seg >= 2 取高半字节；
 *   qh 字节在 128 + n*32 + l。
 * 码 q = 低 4 位 | 高位 << 4（0..63），权重 w = d·sc·(q − 32)：没有 min 项，而
 * 「−32」落到码上（码存 q−32 的 int8，值域 −32..31，dp4a 按有符号乘），因此
 * 记录形态与 Q4_K/Q5_K/IQ4_XS 完全一致。一个 32 值子块有两个 int8 缩放（每 16
 * 值一个），记录里正好有两个缩放槽（sc / sc2）。
 * 210 = 2 mod 4，块只有 2 字节对齐保证，所以载荷按 32 位非对齐读。 */
#define ACE_Q6K_BLK_BYTES 210

__device__ __forceinline__ unsigned int ace_kq_ld_u32(const unsigned char* p) {
#if defined(__HIP__) || defined(__HIPCC__)
    unsigned int v;
    __builtin_memcpy(&v, p, 4);
    return v;
#else
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
           ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
#endif
}

/* 高位 2 位码（0..3）→ 码的高半字节：码 = hi*16 + lo − 32，所以高半字节是
 * (hi − 2) & 15 = 0xE / 0xF / 0x0 / 0x1，打成一个 4 字节表，用一条 v_perm_b32
 * 按字节取（选择子字节的低 3 位是字节号，0..3 取第二个操作数）。 */
#define ACE_Q6K_TOP_TBL 0x1000F0E0u   /* hi=0 → 0xE0，1 → 0xF0，2 → 0x00，3 → 0x10 */

/* 一个 32 位拼接：4 个 ql 字节的指定半字节 + 4 个 2 位高位码 → 4 个 int8 码。
 * QL/QH = 4 字节的 ql / qh 起点，NIB = 取哪半字节（0 或 4），SH = 高位码的位号。 */
#define ACE_Q6K_DW(QL, QH, NIB, SH, DST) do { \
    const unsigned int l = ace_kq_ld_u32(QL); \
    const unsigned int h = ace_kq_ld_u32(QH); \
    const unsigned int top = \
        ACE_PERM_B32(0u, ACE_Q6K_TOP_TBL, (h >> (SH)) & 0x03030303u); \
    DST = top | ((l >> (NIB)) & 0x0F0F0F0Fu); \
} while (0)

__device__ __forceinline__ void ace_q6k_stage32(
    const unsigned char* blk, int ib, uint4& c0, uint4& c1,
    int& sc, int& sc2, float& base, float& mn) {
    const int n = ib >> 2, seg = ib & 3;
    const unsigned char* const ql = blk + 32 * (2 * n + (seg & 1));
    const unsigned char* const qh = blk + 128 + 32 * n;
    const int nib = (seg >= 2) ? 4 : 0;           /* ql 里取高半字节还是低半字节 */
    const int sh = 2 * seg;                       /* qh 的 2 位位置 */
    ACE_Q6K_DW(ql + 0,  qh + 0,  nib, sh, c0.x);
    ACE_Q6K_DW(ql + 4,  qh + 4,  nib, sh, c0.y);
    ACE_Q6K_DW(ql + 8,  qh + 8,  nib, sh, c0.z);
    ACE_Q6K_DW(ql + 12, qh + 12, nib, sh, c0.w);
    ACE_Q6K_DW(ql + 16, qh + 16, nib, sh, c1.x);
    ACE_Q6K_DW(ql + 20, qh + 20, nib, sh, c1.y);
    ACE_Q6K_DW(ql + 24, qh + 24, nib, sh, c1.z);
    ACE_Q6K_DW(ql + 28, qh + 28, nib, sh, c1.w);
    const int si = 192 + n * 8 + seg * 2;
    sc = (int)(signed char)blk[si];
    sc2 = (int)(signed char)blk[si + 1];
    base = ace_f16bits_to_f32(
        (unsigned short)((unsigned int)blk[208] | ((unsigned int)blk[209] << 8)));
    mn = 0.0f;
}

/* stage 粒度的格式分派：解码原语的签名与产出形态相同，tile 循环只在这里
 * 产生一次分支（每 64 个 K 值一次，整块线程同向，无 lane 分歧）。
 * sc / sc2 = 这 32 个值两个 16 值半区的整数缩放（除 Q6_K 外两半相同）。 */
__device__ __forceinline__ void ace_kq_stage32(
    int kfmt, const unsigned char* blk, int ib, uint4& c0, uint4& c1,
    int& sc, int& sc2, float& base, float& mn) {
    if (kfmt == (int)ACE_DTYPE_Q6_K) {
        ace_q6k_stage32(blk, ib, c0, c1, sc, sc2, base, mn);
        return;
    }
    if (kfmt == (int)ACE_DTYPE_Q5_K)
        ace_q5k_stage32(blk, ib, c0, c1, sc, base, mn);
    else if (kfmt == (int)ACE_DTYPE_IQ4_XS)
        ace_iq4xs_stage32(blk, ib, c0, c1, sc, base, mn);
    else
        ace_q4k_stage32(blk, ib, c0, c1, sc, base, mn);
    sc2 = sc;
}

/* Q4_K 表项下 v1（128 行 tile）的 LDS：sw 2*128*20、权重记录 2*(2*128*4)、
 * sa 2*128*20、激活缩放 2*2*128、激活码和 2*2*128 = 13312 dword = 53248 B
 * （Strata 的 i8b_kernel 是 53776 B：它多一份解码表与源行表）。 */
#define ACE_GU_LDS_Q4K_BYTES \
    (4 * ((2 * ACE_GU_BM * ACE_GU_LD) + (2 * (2 * ACE_GU_BM * 4)) + \
          (2 * ACE_GU_BM * ACE_GU_LD) + (2 * 2 * ACE_GU_BM) + (2 * 2 * ACE_GU_BM)))

template <typename T, ace_dtype_t FMT = ACE_DTYPE_Q8_PACKED>
__device__ __forceinline__ void ace_moe_gemm_gu_body(
    int E, int N, int K, int TM, int cap,
    const int* tile_expert, const int* tile_row0, const int* offsets,
    const int* num_tiles,
    const signed char* xq, const float* xsc,
    const unsigned int* gw, const float* gsc,
    const unsigned int* uw, const float* usc,
    signed char* hq, float* hsc, int wblk_bytes, int kfmt) {
    (void)E; (void)cap;
    extern __shared__ __align__(16) unsigned int ace_gu_lds[];
    /* LDS 分块：权重码 | 权重侧标量（Q8 = 每 32 值一个 float；Q4_K = 16 B 一条记录）|
     * 激活码 | 激活缩放 | 激活码和（只有 Q4_K 用） */
    const int o_r = 2 * ACE_GU_BM * ACE_GU_LD;
    const int n_r = (FMT == ACE_DTYPE_Q8_PACKED) ? (2 * 2 * ACE_GU_BM) : (2 * (2 * ACE_GU_BM * 4));
    const int o_a = o_r + n_r;
    const int o_ad = o_a + 2 * ACE_GU_BM * ACE_GU_LD;
    const int o_as = o_ad + 2 * 2 * ACE_GU_BM;
    unsigned int* const sw = ace_gu_lds;
    unsigned int* const sr = sw + o_r;
    unsigned int* const sa = sw + o_a;
    float* const sws = (float*)sr;
    float* const sas = (float*)(sw + o_ad);
    float* const ssum = (float*)(sw + o_as);

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;                 /* 8 个 32 lane 组：每组 16 个激活行 */
    const int tile = (int)blockIdx.x;
    const int nb = (int)blockIdx.y;            /* 特征 tile：gate/up 各 64 列 */
    const int nt = num_tiles[0];

    int valid = (tile < nt) ? 1 : 0;
    int e = 0, row0 = 0, row_end = 0;
    if (valid) {
        e = tile_expert[tile];
        row0 = tile_row0[tile];
        row_end = row0 + TM;
        int lim = offsets[e + 1];
        if (row_end > lim) row_end = lim;
        if (row0 >= row_end) valid = 0;
    }
    const int nv = valid ? (row_end - row0) : 0;

    /* 死 tile（tile >= num_tiles，或这个 tile 的行全被上界截掉）直接整块返回。
     * 之前没有这一行：e/row0 停在 0，整个 128 行 x K 的 stage 循环照跑，只是不写
     * 输出——实测每个死 tile 约 10.5 us/层，cap 里的空位因此不是免费的
     * （docs/KERNEL_BENCH.md §9.14）。返回点是块内一致的（只看 blockIdx 与 tile
     * 表），且在所有 __syncthreads() 之前，所以不触发 gfx906 上"部分线程提前退出"
     * 的那条屏障告警（见 ace_moe_gemm_i8_body 的 v1.9.1 注释）。 */
    if (nv <= 0) return;

    const int kw = (K + 3) >> 2;
    const int scw = (K + 31) >> 5;
    const int rowb = (FMT == ACE_DTYPE_Q8_PACKED)
        ? 0 : (K / ACE_KQ_BLK_VALS) * wblk_bytes;   /* 原始块的行宽 */

    /* 权重：线程 (wr = tid>>1, wp = tid&1) 负责 tile 内第 wr 行权重、stage 的第 wp
     * 个 32 元素子块。wr < 64 是 gate 特征 nb*64+wr，wr >= 64 是 up 的同一特征。 */
    const int wr = tid >> 1, wp = tid & 1;
    const int nfeat = nb * 64 + (wr & 63);
    const size_t roww = (size_t)e * (size_t)N + (size_t)nfeat;
    const unsigned int* const base_w = (wr < 64 ? gw : uw);
    const float* const base_s = (wr < 64 ? gsc : usc);
    const unsigned int* const wrow = base_w + roww * (size_t)kw;
    const float* const srow = base_s + roww * (size_t)scw;
    const unsigned char* const wrow4 =
        (const unsigned char*)base_w + roww * (size_t)rowb;

    /* 激活：线程 (ea = tid>>1, ba = tid&1) 负责 tile 内第 ea 行、stage 的第 ba 个
     * 32 元素子块；ea >= nv 的行（该专家没有这么多行）不参与。 */
    const int ea = tid >> 1, ba = tid & 1;
    const int ea_v = (ea < nv) ? ea : 0;
    const int ast = (ea < nv) ? 1 : 0;
    const signed char* const arow = xq + (size_t)(row0 + ea_v) * (size_t)K;
    const float* const asrow = xsc + (size_t)(row0 + ea_v) * (size_t)scw;

    /* 不用数组：数组一旦被取地址（Q4_K 解码按引用写回）就会落到 scratch，
     * 实测 80 B/lane 的溢出就是这么来的（docs/KERNEL_BENCH.md §9）。 */
    uint4 wraw0, wraw1;
    uint4 araw0, araw1;
    float wsc = 1.0f, asc = 1.0f, asum = 0.0f;
    int wsc_i = 0, wsc_i2 = 0;
    float wbase = 0.0f, wmin = 0.0f;

    /* ---- stage 搬入（global -> 寄存器） ---- */
    auto load_stage = [&](int st) {
        if constexpr (FMT == ACE_DTYPE_Q8_PACKED) {
            const int wo = st * (ACE_GU_KS >> 2) + wp * 8;
            const uint4* p = (const uint4*)(wrow + wo);
            wraw0 = p[0];
            wraw1 = p[1];
            wsc = srow[st * 2 + wp];
        } else {
            /* 原始块：本 stage 的 64 个值 = 一个块内相邻的两个 32 值子块
             * （ib = 2*(st&3) + wp），两块共用同一份 32 字节码载荷。
             * 块格式只在 stage 粒度分派（ace_kq_stage32），tile 循环共享。 */
            const int k0 = st * ACE_GU_KS;
            const int ib = ((k0 & 255) >> 5) + wp;
            ace_kq_stage32(kfmt, wrow4 + (size_t)(k0 / ACE_KQ_BLK_VALS) * (size_t)wblk_bytes,
                           ib, wraw0, wraw1, wsc_i, wsc_i2, wbase, wmin);
        }
        if (ast) {
            /* 激活是 int8 行主序：偏移按字节算（st*64 个值 + ba 的 32 个值） */
            const int ao = st * ACE_GU_KS + ba * 32;
            const uint4* q = (const uint4*)(arow + ao);
            araw0 = q[0];
            araw1 = q[1];
            asc = asrow[st * 2 + ba];
            if constexpr (FMT == ACE_DTYPE_Q4_K) {
                /* 激活子块的码和（Σ a）：Q4_K 的 min 项要与它相乘，见文件头的
                 * 「Σ w x = d·sc·Σ q a + (−dmin·m)·Σ a」。 */
                int s = ace_dp4a_i8((int)araw0.x, 0x01010101, 0);
                s = ace_dp4a_i8((int)araw0.y, 0x01010101, s);
                s = ace_dp4a_i8((int)araw0.z, 0x01010101, s);
                s = ace_dp4a_i8((int)araw0.w, 0x01010101, s);
                s = ace_dp4a_i8((int)araw1.x, 0x01010101, s);
                s = ace_dp4a_i8((int)araw1.y, 0x01010101, s);
                s = ace_dp4a_i8((int)araw1.z, 0x01010101, s);
                s = ace_dp4a_i8((int)araw1.w, 0x01010101, s);
                asum = (float)s;
            }
        }
    };
    /* ---- 寄存器 -> LDS（写入 st 对应的缓冲） ---- */
    auto store_stage = [&](int st) {
        const int b = st & 1;
        uint4* d = (uint4*)(sw + b * (ACE_GU_BM * ACE_GU_LD) + wr * ACE_GU_LD + wp * 8);
        d[0] = wraw0;
        d[1] = wraw1;
        if constexpr (FMT == ACE_DTYPE_Q8_PACKED) {
            sws[b * (2 * ACE_GU_BM) + wp * ACE_GU_BM + wr] = wsc;
        } else {
            *(uint4*)(sr + b * (2 * ACE_GU_BM * 4) + (wp * ACE_GU_BM + wr) * 4) =
                make_uint4((unsigned int)wsc_i, (unsigned int)wsc_i2,
                           __float_as_uint(wbase), __float_as_uint(wmin));
        }
        if (ast) {
            uint4* q = (uint4*)(sa + b * (ACE_GU_BM * ACE_GU_LD) + ea * ACE_GU_LD + ba * 8);
            q[0] = araw0;
            q[1] = araw1;
            sas[b * (2 * ACE_GU_BM) + ba * ACE_GU_BM + ea] = asc;
            if constexpr (FMT == ACE_DTYPE_Q4_K)
                ssum[b * (2 * ACE_GU_BM) + ba * ACE_GU_BM + ea] = asc * asum;
        }
    };

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[j][i] = 0.0f;

    const int ns = K / ACE_GU_KS;
    /* E3：行到 wave 组交织（ej = j*8 + wave），8 个软件组都分到行。 */

    load_stage(0);
    store_stage(0);
    __syncthreads();

    for (int st = 0; st < ns; st++) {
        const int b = st & 1;
        if (st + 1 < ns) load_stage(st + 1);
        const unsigned int* const W = sw + b * (ACE_GU_BM * ACE_GU_LD);
        const unsigned int* const R = sr + b * (FMT == ACE_DTYPE_Q8_PACKED ? (2 * ACE_GU_BM) : (2 * ACE_GU_BM * 4));
        const unsigned int* const Ab = sa + b * (ACE_GU_BM * ACE_GU_LD);
        const float* const Da = sas + b * (2 * ACE_GU_BM);
        const float* const Sa = ssum + b * (2 * ACE_GU_BM);
        #pragma unroll 1
        for (int blk = 0; blk < 2; blk++) {
            uint4 wv[4][2];
            float rc[4];
            uint4 rc4[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int row = lane + 32 * i;
                const unsigned int* const p = W + row * ACE_GU_LD + blk * 8;
                wv[i][0] = *(const uint4*)p;
                wv[i][1] = *(const uint4*)(p + 4);
                if constexpr (FMT == ACE_DTYPE_Q8_PACKED) rc[i] = ((const float*)R)[blk * ACE_GU_BM + row];
                else rc4[i] = *(const uint4*)(R + (blk * ACE_GU_BM + row) * 4);
            }
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                const int ej = j * 8 + wave;
                if (ej < nv) {          /* 同一 32 lane 组内一致，无 lane 分歧 */
                    const float ax = Da[blk * ACE_GU_BM + ej];
                    float as = 0.0f;
                    if constexpr (FMT == ACE_DTYPE_Q4_K) as = Sa[blk * ACE_GU_BM + ej];
                    const unsigned int* const q = Ab + ej * ACE_GU_LD + blk * 8;
                    const uint4 a0 = *(const uint4*)q;
                    const uint4 a1 = *(const uint4*)(q + 4);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        /* 两条独立 dp4a 链（各 16 个值）给 ILP，块末一次 float fma */
                        int s0 = ace_dp4a_i8((int)wv[i][0].x, (int)a0.x, 0);
                        s0 = ace_dp4a_i8((int)wv[i][0].y, (int)a0.y, s0);
                        s0 = ace_dp4a_i8((int)wv[i][0].z, (int)a0.z, s0);
                        s0 = ace_dp4a_i8((int)wv[i][0].w, (int)a0.w, s0);
                        int s1 = ace_dp4a_i8((int)wv[i][1].x, (int)a1.x, 0);
                        s1 = ace_dp4a_i8((int)wv[i][1].y, (int)a1.y, s1);
                        s1 = ace_dp4a_i8((int)wv[i][1].z, (int)a1.z, s1);
                        s1 = ace_dp4a_i8((int)wv[i][1].w, (int)a1.w, s1);
                        if constexpr (FMT == ACE_DTYPE_Q8_PACKED) {
                            acc[j][i] = fmaf((float)(s0 + s1), rc[i] * ax, acc[j][i]);
                        } else {
                            /* 整数缩放走 mul24（两个因子都不超过 24 位）：两个 16 值
                             * 半区各用自己的缩放（除 Q6_K 外两个槽相同，与 (s0+s1)·sc
                             * 逐位相同）。再一次 float fma 乘 d·d_x、再一次 fma 加 min
                             * 项（Q6_K 的 min 是 0）。 */
                            const int t = __mul24(s0, (int)rc4[i].x) +
                                            __mul24(s1, (int)rc4[i].y);
                            acc[j][i] = fmaf((float)t, __uint_as_float(rc4[i].z) * ax, acc[j][i]);
                            acc[j][i] = fmaf(__uint_as_float(rc4[i].w), as, acc[j][i]);
                        }
                    }
                }
            }
        }
        if (st + 1 < ns) store_stage(st + 1);
        __syncthreads();
    }

    /* ---- epilogue：SwiGLU + H 的 32 元素块对称 int8 量化 ----
     * 线程的行 i = 0,1 是 gate 特征 (nb*64 + lane, +32)，i = 2,3 是 up 的同一特征；
     * 一个 32 lane 组恰好覆盖一个 32 元素的量化块。 */
    const int nq = N >> 5;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
                const int ej = j * 8 + wave;
        if (ej < nv) {
            const size_t gr = (size_t)(row0 + ej);
            /* 必须展开：`half` 一旦是运行期变量，`acc[j][half]` 就是动态下标，
             * 整个 acc（64 个 float）会被赶到 scratch 里，实测溢出 336 B/lane
             * （见 docs/KERNEL_BENCH.md §9）。展开后下标全是常量。 */
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                const float g = (half == 0) ? acc[j][0] : acc[j][1];
                const float u = (half == 0) ? acc[j][2] : acc[j][3];
                const float h = (g / (1.0f + expf(-g))) * u;
                float amax = fabsf(h);
                for (int off = 16; off > 0; off >>= 1) {
                    const float o = ACE_SHDX(amax, off);   /* 32 lane 组内蝶形，组不跨 */
                    if (o > amax) amax = o;
                }
                const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                const float inv = 1.0f / scale;
                const size_t hoff = gr * (size_t)N + (size_t)(nb * 64 + half * 32 + lane);
                hq[hoff] = (signed char)ace_q8_from_scaled(h, inv);
                if (lane == 0) hsc[gr * (size_t)nq + (size_t)(nb * 2 + half)] = scale;
            }
        }
    }
}

/* ============================================================================
 * 分组 GEMM 的 DOWN 段（i8b_kernel 的 !GU 分支，同一形态）
 *
 * 为什么需要：DOWN 段此前只有 `ace_moe_gemm_q8_a8_body`——一个线程一列、按 8 个
 * 激活行一组重读整条 K 行，4K prompt 下每专家 128 行要读 16 遍权重。Strata 的
 * `i8b_kernel<13,false>`（4K 的 moe_dn 335.2 ms）用的是与 gate/up 完全同一套
 * tile：128 个权重行 x 128 个 entry，K 按 64 值一个 stage 双缓冲，激活（int8 码
 * + 每 32 值缩放）在 LDS 里被 tile 的全部 entry 共享。本函数就是这个形状的移植，
 * 权重行数与 LDS 预算与它一致（13312 dword = 53248 B）。
 *
 * 与 gate/up 主体的差别只有两处：权重行是 down 的 128 个输出特征（没有 gate/up
 * 配对），epilogue 把 16 个 entry 的结果按 [entry, n] 直接写出（没有 SwiGLU）。
 * 形状要求：K % 256 == 0（原始块整块）或 K % 64 == 0（Q8_PACKED）、N % 128 == 0、
 * TM <= 128（一个 block 的 entry 上限）。
 * 原始块的种类（Q4_K 144 B / Q5_K 176 B）是运行期参数 kfmt，解码原语在 stage
 * 粒度分派（ace_kq_stage32），tile 循环与 epilogue 共享。 */
template <typename T, int FMT = 1>
__device__ __forceinline__ void ace_moe_gemm_dn_body(
    int E, int N, int K, int TM, int cap,
    const int* tile_expert, const int* tile_row0, const int* offsets,
    const int* num_tiles,
    const signed char* xq, const float* xsc,
    const unsigned int* w, const float* sc, T* y, int kfmt) {
    (void)E; (void)cap;
    extern __shared__ __align__(16) unsigned int ace_dn_lds[];
    const int o_r = 2 * ACE_GU_BM * ACE_GU_LD;
    const int n_r = (FMT == 0) ? (2 * 2 * ACE_GU_BM) : (2 * (2 * ACE_GU_BM * 4));
    const int o_a = o_r + n_r;
    const int o_ad = o_a + 2 * ACE_GU_BM * ACE_GU_LD;
    const int o_as = o_ad + 2 * 2 * ACE_GU_BM;
    unsigned int* const sw = ace_dn_lds;
    unsigned int* const sr = sw + o_r;
    unsigned int* const sa = sw + o_a;
    float* const sws = (float*)sr;
    float* const sas = (float*)(sw + o_ad);
    float* const ssum = (float*)(sw + o_as);

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;                 /* 8 组，每组 16 个 entry */
    const int tile = (int)blockIdx.x;
    const int nb = (int)blockIdx.y;            /* 128 个输出特征一块 */
    const int nt = num_tiles[0];

    int valid = (tile < nt) ? 1 : 0;
    int e = 0, row0 = 0, row_end = 0;
    if (valid) {
        e = tile_expert[tile];
        row0 = tile_row0[tile];
        row_end = row0 + TM;
        int lim = offsets[e + 1];
        if (row_end > lim) row_end = lim;
        if (row0 >= row_end) valid = 0;
    }
    const int nv = valid ? (row_end - row0) : 0;

    /* 与 gate/up 段同样的死 tile 提前返回（见 ace_moe_gemm_gu_body 的注释）：
     * 块内一致、在所有 __syncthreads() 之前，输出逐字节不变。 */
    if (nv <= 0) return;

    const int kw = (K + 3) >> 2;
    const int scw = (K + 31) >> 5;
    /* 原始块的行宽 = (K/256) * 块字节数。块字节数按格式取常量（这里的 ABI 里
     * 没有 wblk_bytes；host 在路由前用唯一表核对过，见 ACE_Q4K_BLK_BYTES）。 */
    const int wblk = (kfmt == (int)ACE_DTYPE_Q5_K) ? ACE_Q5K_BLK_BYTES
                   : (kfmt == (int)ACE_DTYPE_IQ4_XS) ? ACE_IQ4XS_BLK_BYTES
                   : (kfmt == (int)ACE_DTYPE_Q6_K) ? ACE_Q6K_BLK_BYTES
                   : ACE_Q4K_BLK_BYTES;
    const int rowb = (FMT == 0) ? 0 : (K / ACE_KQ_BLK_VALS) * wblk;

    /* 权重：线程 (wr = tid>>1, wp = tid&1) —— 128 行 x stage 的两个 32 值子块 */
    const int wr = tid >> 1, wp = tid & 1;
    const size_t roww = (size_t)e * (size_t)N + (size_t)(nb * ACE_GU_BM + wr);
    const unsigned int* const wrow = w + roww * (size_t)kw;
    const float* const srow = sc + roww * (size_t)scw;
    const unsigned char* const wrow4 = (const unsigned char*)w + roww * (size_t)rowb;

    /* 激活：线程 (ea = tid>>1, ba = tid&1) —— 128 个 entry x 两个子块 */
    const int ea = tid >> 1, ba = tid & 1;
    const int ea_v = (ea < nv) ? ea : 0;
    const int ast = (ea < nv) ? 1 : 0;
    const signed char* const arow = xq + (size_t)(row0 + ea_v) * (size_t)K;
    const float* const asrow = xsc + (size_t)(row0 + ea_v) * (size_t)scw;

    /* 不用数组：数组一旦被取地址（Q4_K 解码按引用写回）就会落到 scratch，
     * 实测 80 B/lane 的溢出就是这么来的（docs/KERNEL_BENCH.md §9）。 */
    uint4 wraw0, wraw1;
    uint4 araw0, araw1;
    float wsc = 1.0f, asc = 1.0f, asum = 0.0f;
    int wsc_i = 0, wsc_i2 = 0;
    float wbase = 0.0f, wmin = 0.0f;

    auto load_stage = [&](int st) {
        if constexpr (FMT == 0) {
            const int wo = st * (ACE_GU_KS >> 2) + wp * 8;
            const uint4* p = (const uint4*)(wrow + wo);
            wraw0 = p[0];
            wraw1 = p[1];
            wsc = srow[st * 2 + wp];
        } else {
            const int k0 = st * ACE_GU_KS;
            const int ib = ((k0 & 255) >> 5) + wp;
            ace_kq_stage32(kfmt, wrow4 + (size_t)(k0 / ACE_KQ_BLK_VALS) * (size_t)wblk,
                           ib, wraw0, wraw1, wsc_i, wsc_i2, wbase, wmin);
        }
        if (ast) {
            const int ao = st * ACE_GU_KS + ba * 32;
            const uint4* q = (const uint4*)(arow + ao);
            araw0 = q[0];
            araw1 = q[1];
            asc = asrow[st * 2 + ba];
            if constexpr (FMT == 1) {
                int s = ace_dp4a_i8((int)araw0.x, 0x01010101, 0);
                s = ace_dp4a_i8((int)araw0.y, 0x01010101, s);
                s = ace_dp4a_i8((int)araw0.z, 0x01010101, s);
                s = ace_dp4a_i8((int)araw0.w, 0x01010101, s);
                s = ace_dp4a_i8((int)araw1.x, 0x01010101, s);
                s = ace_dp4a_i8((int)araw1.y, 0x01010101, s);
                s = ace_dp4a_i8((int)araw1.z, 0x01010101, s);
                s = ace_dp4a_i8((int)araw1.w, 0x01010101, s);
                asum = (float)s;
            }
        }
    };
    auto store_stage = [&](int st) {
        const int b = st & 1;
        uint4* d = (uint4*)(sw + b * (ACE_GU_BM * ACE_GU_LD) + wr * ACE_GU_LD + wp * 8);
        d[0] = wraw0;
        d[1] = wraw1;
        if constexpr (FMT == 0) {
            sws[b * (2 * ACE_GU_BM) + wp * ACE_GU_BM + wr] = wsc;
        } else {
            *(uint4*)(sr + b * (2 * ACE_GU_BM * 4) + (wp * ACE_GU_BM + wr) * 4) =
                make_uint4((unsigned int)wsc_i, (unsigned int)wsc_i2,
                           __float_as_uint(wbase), __float_as_uint(wmin));
        }
        if (ast) {
            uint4* q = (uint4*)(sa + b * (ACE_GU_BM * ACE_GU_LD) + ea * ACE_GU_LD + ba * 8);
            q[0] = araw0;
            q[1] = araw1;
            sas[b * (2 * ACE_GU_BM) + ba * ACE_GU_BM + ea] = asc;
            if constexpr (FMT == 1)
                ssum[b * (2 * ACE_GU_BM) + ba * ACE_GU_BM + ea] = asc * asum;
        }
    };

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[j][i] = 0.0f;

    const int ns = K / ACE_GU_KS;
    /* E3：行到 wave 组交织（ej = j*8 + wave），8 个软件组都分到行。 */

    load_stage(0);
    store_stage(0);
    __syncthreads();

    for (int st = 0; st < ns; st++) {
        const int b = st & 1;
        if (st + 1 < ns) load_stage(st + 1);
        const unsigned int* const W = sw + b * (ACE_GU_BM * ACE_GU_LD);
        const unsigned int* const R = sr + b * (FMT == 0 ? (2 * ACE_GU_BM) : (2 * ACE_GU_BM * 4));
        const unsigned int* const Ab = sa + b * (ACE_GU_BM * ACE_GU_LD);
        const float* const Da = sas + b * (2 * ACE_GU_BM);
        const float* const Sa = ssum + b * (2 * ACE_GU_BM);
        #pragma unroll 1
        for (int blk = 0; blk < 2; blk++) {
            uint4 wv[4][2];
            float rc[4];
            uint4 rc4[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int row = lane + 32 * i;
                const unsigned int* const p = W + row * ACE_GU_LD + blk * 8;
                wv[i][0] = *(const uint4*)p;
                wv[i][1] = *(const uint4*)(p + 4);
                if constexpr (FMT == 0) rc[i] = ((const float*)R)[blk * ACE_GU_BM + row];
                else rc4[i] = *(const uint4*)(R + (blk * ACE_GU_BM + row) * 4);
            }
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                const int ej = j * 8 + wave;
                if (ej < nv) {
                    const float ax = Da[blk * ACE_GU_BM + ej];
                    float as = 0.0f;
                    if constexpr (FMT == 1) as = Sa[blk * ACE_GU_BM + ej];
                    const unsigned int* const q = Ab + ej * ACE_GU_LD + blk * 8;
                    const uint4 a0 = *(const uint4*)q;
                    const uint4 a1 = *(const uint4*)(q + 4);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int s0 = ace_dp4a_i8((int)wv[i][0].x, (int)a0.x, 0);
                        s0 = ace_dp4a_i8((int)wv[i][0].y, (int)a0.y, s0);
                        s0 = ace_dp4a_i8((int)wv[i][0].z, (int)a0.z, s0);
                        s0 = ace_dp4a_i8((int)wv[i][0].w, (int)a0.w, s0);
                        int s1 = ace_dp4a_i8((int)wv[i][1].x, (int)a1.x, 0);
                        s1 = ace_dp4a_i8((int)wv[i][1].y, (int)a1.y, s1);
                        s1 = ace_dp4a_i8((int)wv[i][1].z, (int)a1.z, s1);
                        s1 = ace_dp4a_i8((int)wv[i][1].w, (int)a1.w, s1);
                        if constexpr (FMT == 0) {
                            acc[j][i] = fmaf((float)(s0 + s1), rc[i] * ax, acc[j][i]);
                        } else {
                            const int t = __mul24(s0, (int)rc4[i].x) +
                                            __mul24(s1, (int)rc4[i].y);
                            acc[j][i] = fmaf((float)t, __uint_as_float(rc4[i].z) * ax, acc[j][i]);
                            acc[j][i] = fmaf(__uint_as_float(rc4[i].w), as, acc[j][i]);
                        }
                    }
                }
            }
        }
        if (st + 1 < ns) store_stage(st + 1);
        __syncthreads();
    }

    /* ---- epilogue：16 个 entry 的结果直接写出（N 方向 128 个特征一块） ---- */
    const int n0 = nb * ACE_GU_BM + lane;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
                const int ej = j * 8 + wave;
        if (ej < nv) {
            T* const o = y + (size_t)(row0 + ej) * (size_t)N + (size_t)n0;
            #pragma unroll
            for (int i = 0; i < 4; i++) ace_store_f32(&o[32 * i], acc[j][i]);
        }
    }
}

/* ============================================================================
 * MoE decode 快路径（v1.10.0）
 *
 * 背景：v1.9.x 几何是"每线程一列 n、串行走完整条 K"，一个 tile 只有 1~2 行
 * 时每线程只有 1~2 条互不相关的 int32 点积链，dp4a/sdot4 的长延迟完全暴露，
 * 而权重流量并不小：MI50 实测 E=64/N=768/K=2048、32 个槽位（每专家 ~0.5 行）
 * 只有 0.404 ms、约 124 GB/s，同形状的权重流量下限约 0.075 ms。
 *
 * v1.10.0 改成"一组 32 线程负责一个输出列，K 按 32 元素缩放块切给各 lane"：
 *   - lane l 负责 kb = l, l+32, ...；一个 32 元素块恰好等于一个缩放块，因此
 *     afmt=T 的块内 amax/127 量化完全在 lane 内完成，不需要共享内存、也不需要
 *     任何 __syncthreads（老路径要先把整个 tile 量化进 LDS 再广播）；
 *   - 权重按 32 字节（一个 sector）整块读入，同一 wave 的 32 个 lane 恰好覆盖
 *     整条 K 行，sector 利用率 32/32；
 *   - 同一 lane 内 RQ 行（<=4）的累积器互不相关，dp4a 链的 ILP 从 1~2 提到 4；
 *   - 块末 32 lane 做 width=32 的 shuffle 归约（不跨 wave/sub-wave），只有
 *     lane 0 回写，写出流量与老路径相同。
 *
 * 几何自洽：kernel 用扁平 block id 在 (tile, 列组) 虚拟空间上 grid-stride，
 * 因此任意启动网格（host 的 2D gx/gy、四端回退的 1D 扁平几何）都能覆盖全部
 * 输出，host 侧不需要第二套启动参数。选路由 ace_moe_decode_mode 在设备端
 * 判定（与 host 无关），prefill 仍走 v1.9.x 的 staging 路径。
 * ============================================================================ */
#if defined(__HIP__) || defined(__HIPCC__)
#define ACE_SHDN32(v, d) __shfl_down((v), (d), 32)
#define ACE_SHFL_XOR32(v, d) __shfl_xor((v), (d), 32)
#else
#define ACE_SHDN32(v, d) __shfl_down_sync(0xffffffffu, (v), (d), 32)
#define ACE_SHFL_XOR32(v, d) __shfl_xor_sync(0xffffffffu, (v), (d), 32)
#endif

/* 每专家平均行数上界 = (cap - E) * TM / E；<= 2 行视为 decode 形态。
 * cap 是 tile 容量（>= num_tiles[0]），因此该比较是偏保守的：prefill
 * （每专家几十行）不会被误判。 */
__device__ __forceinline__ int ace_moe_decode_mode(int E, int TM, int cap) {
    if (E <= 0 || TM <= 0 || cap <= 0) return 0;
    long rows_ub = (cap > E) ? (long)(cap - E) * (long)TM : 0L;
    return (rows_ub <= 2L * (long)E) ? 1 : 0;
}

template <typename T, int AFMT>
__device__ __forceinline__ void ace_moe_gemm_decode_body(
    int E, int N, int K, int TM, int cap,
    const int* tile_expert, const int* tile_row0, const int* offsets,
    const int* num_tiles,
    const T* sorted_x, const signed char* sorted_xq, const float* sorted_xsc,
    const unsigned int* w, const float* sc, T* sorted_y) {
    (void)E; (void)cap;
    const int GS = 32;      /* 一组的线程数（一个 wave 的子组），负责一列 */
    /* 一组同时处理的连续输出列数。列数越多，摊薄的块量化越多，但同时打开的
     * 权重流也越多、互相抢 DRAM 行；两个方向的最优点随激活元素宽度变：
     * 实测（MI50，E=64 N=768 K=2048 rows=32）F32 用 2 列 0.157 ms（4 列
     * 0.194、1 列 0.209），F16 用 4 列 0.236（2 列 0.249、1 列 0.360）。
     * afmt=INT8 只省激活读，取 1（8 会因同时打开过多 DRAM 行变慢：
     * I8 0.120 -> 0.188 ms）。 */
    const int NC = (AFMT == 1) ? 1 : ((sizeof(T) >= 4) ? 2 : 4);
    const int RQ = 2;       /* 一次处理的 tile 行数（权重读取在行间复用） */
    int lane = (int)threadIdx.x & (GS - 1);
    int grp = (int)threadIdx.x / GS;
    int gpb = (int)blockDim.x / GS;
    if (gpb < 1) gpb = 1;

    int nt = num_tiles[0];
    if (nt <= 0 || N <= 0 || K <= 0) return;

    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    /* K 能被 32 整除且权重行 16 字节对齐时才做 int4 整块读取（与 v1.9.3 同条件） */
    const int fast = ((kw & 3) == 0) && (K == (scw << 5));

    int nper = gpb * NC;                          /* 一个 block 覆盖的列数 */
    int cg = (N + nper - 1) / nper;               /* 列组数 */
    long total_jobs = (long)nt * (long)cg;
    long nblk = (long)gridDim.x * (long)gridDim.y;
    long bid = (long)blockIdx.x + (long)gridDim.x * (long)blockIdx.y;
    if (nblk <= 0) return;

    for (long job = bid; job < total_jobs; job += nblk) {
        int tile = (int)(job / cg);
        int colg = (int)(job - (long)tile * (long)cg);
        int nb0 = (colg * gpb + grp) * NC;        /* 本组的起始列 */
        if (nb0 >= N) continue;                   /* 同组 32 lane 一起跳过 */
        if (tile >= nt) continue;

        int e = tile_expert[tile];
        int row0 = tile_row0[tile];
        int lim = offsets[e + 1];
        int row_end = row0 + TM;
        if (row_end > lim) row_end = lim;
        int rows = row_end - row0;
        if (rows <= 0) continue;
        int nc = N - nb0;
        if (nc > NC) nc = NC;

        const unsigned int* wrow0 = w + ((size_t)e * (size_t)N + (size_t)nb0) * (size_t)kw;
        const float* srow0 = sc + ((size_t)e * (size_t)N + (size_t)nb0) * (size_t)scw;

        for (int rb = 0; rb < rows; rb += RQ) {
            int nr = rows - rb;
            if (nr > RQ) nr = RQ;
            float acc[RQ][NC];
            for (int r = 0; r < RQ; r++)
                for (int c = 0; c < NC; c++) acc[r][c] = 0.0f;

            /* 每 lane 负责一个完整的 32 元素缩放块（32 字节权重 = 8 个字）：
             * afmt=T 的块内 amax/127 量化因此在 lane 内闭合，不需要任何跨 lane
             * 通信；同一 wave 的 32 个 lane 合起来覆盖整条 K 行。 */
            for (int kb = lane; kb < scw; kb += GS) {
                int k0 = kb << 5;
                int k1 = k0 + 32;
                if (k1 > K) k1 = K;

                /* 激活：本 lane 的 32 元素块逐行准备一次，被 NC 个输出列复用。 */
                int qx[RQ][8];
                float xs[RQ];
                for (int r = 0; r < RQ; r++) {
                    if (r >= nr) break;
                    int gr = row0 + rb + r;
                    if (AFMT == 1) {
                        xs[r] = sorted_xsc[(size_t)gr * (size_t)scw + kb];
                        const signed char* xr = sorted_xq + (size_t)gr * (size_t)K + k0;
                        if (fast) {
                            const int4* x4 = (const int4*)xr;
                            int4 xa = x4[0], xb = x4[1];
                            qx[r][0] = xa.x; qx[r][1] = xa.y;
                            qx[r][2] = xa.z; qx[r][3] = xa.w;
                            qx[r][4] = xb.x; qx[r][5] = xb.y;
                            qx[r][6] = xb.z; qx[r][7] = xb.w;
                        } else {
                            for (int i = 0; i < 8; i++) {
                                unsigned int u = 0u;
                                for (int bb = 0; bb < 4; bb++) {
                                    int k = (i << 2) + bb;
                                    if (k0 + k < k1)
                                        u |= ((unsigned int)(xr[k] & 0xFF)) << (bb << 3);
                                }
                                qx[r][i] = (int)u;
                            }
                        }
                    } else {
                        const T* xr = sorted_x + (size_t)gr * (size_t)K;
                        float xv[32];
                        float amax = 0.0f;
                        if (fast) {
                            for (int i = 0; i < 4; i++)
                                AceXLoader<T>::load(xr, k0 + (i << 3), xv + (i << 3));
                            for (int k = 0; k < 32; k++) {
                                float av = xv[k] < 0.0f ? -xv[k] : xv[k];
                                if (av > amax) amax = av;
                            }
                        } else {
                            for (int k = 0; k < 32; k++) {
                                float v = (k0 + k < k1) ? ace_to_f32(xr[k0 + k]) : 0.0f;
                                xv[k] = v;
                                float av = v < 0.0f ? -v : v;
                                if (av > amax) amax = av;
                            }
                        }
                        xs[r] = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                        float inv = 1.0f / xs[r];
                        for (int i = 0; i < 8; i++) {
                            int q0 = ace_q8_from_scaled(xv[(i << 2) + 0], inv);
                            int q1 = ace_q8_from_scaled(xv[(i << 2) + 1], inv);
                            int q2 = ace_q8_from_scaled(xv[(i << 2) + 2], inv);
                            int q3 = ace_q8_from_scaled(xv[(i << 2) + 3], inv);
                            qx[r][i] = (int)(((unsigned int)(q0 & 0xFF))
                                           | (((unsigned int)(q1 & 0xFF)) << 8)
                                           | (((unsigned int)(q2 & 0xFF)) << 16)
                                           | (((unsigned int)(q3 & 0xFF)) << 24));
                        }
                    }
                }

                for (int c = 0; c < NC; c++) {
                    if (c >= nc) break;
                    const unsigned int* wrow = wrow0 + (size_t)c * (size_t)kw;
                    int ww[8];
                    if (fast) {
                        const int4* w4 = (const int4*)(wrow + (k0 >> 2));
                        int4 wa = w4[0], wb = w4[1];
                        ww[0] = wa.x; ww[1] = wa.y; ww[2] = wa.z; ww[3] = wa.w;
                        ww[4] = wb.x; ww[5] = wb.y; ww[6] = wb.z; ww[7] = wb.w;
                    } else {
                        for (int i = 0; i < 8; i++) {
                            unsigned int u = 0u;
                            for (int bb = 0; bb < 4; bb++) {
                                int k = k0 + (i << 2) + bb;
                                if (k < k1) {
                                    int q = (int)((wrow[k >> 2] >> ((k & 3) << 3)) & 0xFFu);
                                    if (q >= 128) q -= 256;
                                    u |= ((unsigned int)(q & 0xFF)) << (bb << 3);
                                }
                            }
                            ww[i] = (int)u;
                        }
                    }
                    float ws = srow0[(size_t)c * (size_t)scw + kb];
                    for (int r = 0; r < RQ; r++) {
                        if (r >= nr) break;
                        int idot = 0;
                        for (int i = 0; i < 8; i++)
                            idot = ace_dp4a_i8(qx[r][i], ww[i], idot);
                        acc[r][c] += (float)idot * xs[r] * ws;
                    }
                }
            }

            for (int r = 0; r < RQ; r++) {
                if (r >= nr) break;
                for (int c = 0; c < NC; c++) {
                    if (c >= nc) break;
                    float v = acc[r][c];
                    for (int o = GS >> 1; o > 0; o >>= 1) v += ACE_SHDN32(v, o);
                    if (lane == 0)
                        ace_store_f32(&sorted_y[(size_t)(row0 + rb + r) * (size_t)N
                                                + (size_t)(nb0 + c)], v);
                }
            }
        }
    }
}

/* ============================================================================
 * MoE decode 快路径 v1.11.0：整 wave 一列 + 激活量化进 LDS
 *
 * v1.10.0（下面 ace_moe_gemm_decode_body）的几何是"32 lane 一组负责一列、
 * 每组 NC 列同时算"。它的两个瓶颈在 MI50 上实测可分开：
 *   - lane 只覆盖半个 wave，K 行被切成 2 次迭代，每次 wave 只有 1 KB 在飞；
 *   - 激活量化跟着"列组"走：N=768、每组 8 列时同一 (行, tile) 要量化 96 次，
 *     激活的重复读放大到权重流量的 3 倍以上（F32），把带宽压在 361 GB/s
 *     （0.157 ms；同形状 32 个活跃专家的权重 56.6 MB，线性读实测 0.059 ms）。
 *
 * v1.11.0 的几何：
 *   - 整 wave（ACE_WAVEFRONT_SIZE，gfx906 = 64，其他 32）负责一列：lane 负责
 *     该列的一个 32 元素 sector（一个 32 字节权重 sector + 一个缩放），一次
 *     迭代覆盖整条 K 行；K 更大时按 wave 宽度续步。scw 不足一个 wave 时
 *     （K < 2048）按 LPC = 16/32 拆 wave，一个 wave 同时算 WS/LPC 列，避免
 *     一半以上 lane 空转。
 *   - 激活先按 32 元素块量化（afmt=T 的 amax/127；afmt=INT8 直接搬 int8）写进
 *     LDS，block 内所有列复用。量化/搬运的重复次数从"每列一次"降到"每 block
 *     一次"（block 覆盖 hw/WS*LPW*CPW 列）。
 *   - 每个 lane 一次把 CPW 列在当前 sector 的 8 字权重全部取进寄存器，行循环
 *     在寄存器内复用权重（decode 每 tile 通常 1~2 行，ACE_MOE_DEC_RQ = 2）。
 *   - 块末在 LPC lane 内做 width=LPC 的 shuffle 归约，只有 sl == 0 回写。
 *
 * 实测（MI50，E=64 N=768 K=2048 rows=32，32 个活跃专家 = 56.6 MB）：
 *   F32 0.157 -> 0.085 ms（361 -> 666 GB/s），INT8 激活 0.120 -> 0.073 ms
 *   （780 GB/s）。LDS 取 2 行而非 TM 行是刻意的：18 KB LDS 会把每 CU 的
 *   block 数压到 3，实测掉到 369 GB/s。
 *
 * 前提：K % 32 == 0（一个 32 元素块完整落在 K 内，权重 sector 读不越界）。
 * 否则由 ace_moe_gemm_decode_entry 回落到 v1.10.0 的几何。
 * ============================================================================ */
#define ACE_MOE_DEC_RQ 2   /* LDS 一次暂存的行数 */

#if defined(__HIP__) || defined(__HIPCC__)
#define ACE_SHDN_W(v, d, w) __shfl_down((v), (d), (w))
#define ACE_SHFL_XOR_W(v, d, w) __shfl_xor((v), (d), (w))
#else
#define ACE_SHDN_W(v, d, w) __shfl_down_sync(0xffffffffu, (v), (d), (w))
#define ACE_SHFL_XOR_W(v, d, w) __shfl_xor_sync(0xffffffffu, (v), (d), (w))
#endif

/* 列内 lane 数（LPC）与 block 覆盖列数的规划，host 侧（hip/cuda builtin_kernels.c
 * 的启动参数）按同一式复算，改这里必须同步改那两处。
 *   lpc = 64（gfx9xx wave64 且 scw >= 64）/ 32 / 16
 *   lpcols = (WS / lpc) * CPW，CPW = 2
 * 同时给出 LDS 字节数 = RQ * K + RQ * scw * 4。 */
#define ACE_MOE_DEC_CPW 2

template <typename T, int AFMT, int LPC>
__device__ __forceinline__ void ace_moe_gemm_decode2_body(
    int E, int N, int K, int TM, int cap,
    const int* tile_expert, const int* tile_row0, const int* offsets,
    const int* num_tiles,
    const T* sorted_x, const signed char* sorted_xq, const float* sorted_xsc,
    const unsigned int* w, const float* sc, T* sorted_y) {
    (void)E; (void)cap;
    const int WS = ACE_WAVEFRONT_SIZE;
    const int CPW = ACE_MOE_DEC_CPW;
    const int LPW = WS / LPC;          /* 一个 wave 同时算的列数 */

    int nt = num_tiles[0];
    int tile = (int)blockIdx.y;
    if (tile >= nt) return;            /* block 内一致：可安全提前返回 */

    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;

    extern __shared__ __align__(16) signed char ace_moe_dec_lds[];
    signed char* sq = ace_moe_dec_lds;                       /* RQ 行 int8 */
    float* ssc = (float*)(ace_moe_dec_lds + (size_t)ACE_MOE_DEC_RQ * (size_t)K);

    int e = tile_expert[tile];
    int row0 = tile_row0[tile];
    int row_end = row0 + TM;
    int lim = offsets[e + 1];
    if (row_end > lim) row_end = lim;
    int rows = row_end - row0;
    if (rows <= 0) return;             /* block 内一致 */

    int lane = (int)threadIdx.x % WS;
    int wv = (int)threadIdx.x / WS;
    int nw = (int)blockDim.x / WS;
    if (nw < 1) nw = 1;
    int sub = lane / LPC;              /* wave 内第几列 */
    int sl = lane % LPC;               /* 列内 sector 号 */
    int c0 = ((int)blockIdx.x * nw + wv) * (LPW * CPW) + sub;

    const unsigned int* wexp = w + (size_t)e * (size_t)N * (size_t)kw;
    const float* sexp = sc + (size_t)e * (size_t)N * (size_t)scw;
    int bdim = (int)blockDim.x;

    for (int rb = 0; rb < rows; rb += ACE_MOE_DEC_RQ) {
        int rq = rows - rb;
        if (rq > ACE_MOE_DEC_RQ) rq = ACE_MOE_DEC_RQ;

        /* ---- 阶段 1：rq 行的激活按 32 元素块量化/搬运进 LDS ----
         * afmt=INT8 只是一次拷贝：一个线程搬 32 字节（2 个 uint4），寄存器用得少。
         * afmt=T 要算 amax 再量化：4 个 lane 合作一个 32 元素块（各 8 元素），
         * amax 用 width=4 的 butterfly 归约，写 LDS 时每 lane 8 字节。每线程只让
         * 8 个浮点值活着（32 个全活着时 dec2_f32 要 78 VGPR，每 CU 只剩 6 个
         * block；改成 8 个之后实测 0.109 -> 0.098 ms）。 */
        int units = rq * scw;                 /* 32 元素块数 */
        if (AFMT == 1) {
            for (int u = (int)threadIdx.x; u < units; u += bdim) {
                int r = u / scw;
                int kb = u - r * scw;
                int gr = row0 + rb + r;
                const uint4* s4 = (const uint4*)(sorted_xq + (size_t)gr * (size_t)K
                                                 + (size_t)(kb << 5));
                uint4* d4 = (uint4*)(sq + (size_t)r * (size_t)K + (size_t)(kb << 5));
                uint4 a = s4[0], b = s4[1];
                d4[0] = a;
                d4[1] = b;
                ssc[u] = sorted_xsc[(size_t)gr * (size_t)scw + kb];
            }
        } else {
            /* 所有线程走同样的迭代轮数：越界线程只把 amax 置 0 参与 butterfly，
             * 不做访存/写回。CUDA 的 __shfl_xor_sync(0xffffffff, ...) 要求 mask
             * 里的 lane 全部到达这条指令，按 u4 < units*4 让部分 lane 提前跳过
             * 会让整个 warp 卡死在 shuffle 上（实测 CUDA 上 GPU 100% 自旋、同步
             * 永不返回；AMD 的 sub-warp shuffle 没有这个约束，所以只有 CUDA 挂）。 */
            int lim4 = units * 4;
            int iters = (lim4 + bdim - 1) / bdim;
            for (int it = 0; it < iters; it++) {
                int u4 = it * bdim + (int)threadIdx.x;
                int u = u4 >> 2;                  /* 块号 */
                int g8 = u4 & 3;                  /* 块内第几个 8 元素组 */
                bool act = u4 < lim4;
                int uu = act ? u : 0;
                int r = uu / scw;
                int kb = uu - r * scw;
                int k0 = (kb << 5) + (g8 << 3);
                int gr = row0 + rb + r;
                signed char* dst = sq + (size_t)r * (size_t)K + (size_t)k0;
                const T* srow = sorted_x + (size_t)gr * (size_t)K + (size_t)k0;
                float xv[8];
                float amax = 0.0f;
                if (act) {
                    for (int i = 0; i < 8; i++) {
                        float v = ace_to_f32(srow[i]);
                        xv[i] = v;
                        float av = v < 0.0f ? -v : v;
                        if (av > amax) amax = av;
                    }
                }
                /* 32 元素块的 amax：4 个 lane 各 8 个，butterfly 两轮即全部一致 */
                float o1 = ACE_SHFL_XOR_W(amax, 1, 4);
                float o2 = ACE_SHFL_XOR_W(amax, 2, 4);
                float t1 = ACE_SHFL_XOR_W(o1, 2, 4);
                amax = fmaxf(fmaxf(amax, o1), fmaxf(o2, t1));
                if (!act) continue;
                float xs = amax > 0.0f ? (amax / 127.0f) : 1.0f;
                float inv = 1.0f / xs;
                if (g8 == 0) ssc[u] = xs;
                int q[8];
                for (int i = 0; i < 8; i++) q[i] = ace_q8_from_scaled(xv[i], inv) & 0xFF;
                ((int*)dst)[0] = (int)((unsigned)q[0] | ((unsigned)q[1] << 8)
                                     | ((unsigned)q[2] << 16) | ((unsigned)q[3] << 24));
                ((int*)dst)[1] = (int)((unsigned)q[4] | ((unsigned)q[5] << 8)
                                     | ((unsigned)q[6] << 16) | ((unsigned)q[7] << 24));
            }
        }
        __syncthreads();

        /* ---- 阶段 2：整 wave 一列，本 sector 的 CPW 列权重一次取齐 ---- */
        float acc[ACE_MOE_DEC_RQ][CPW];
        for (int r = 0; r < ACE_MOE_DEC_RQ; r++)
            for (int c = 0; c < CPW; c++) acc[r][c] = 0.0f;

        for (int kb = sl; kb < scw; kb += LPC) {
            int ww[CPW][8];
            float wsc[CPW];
            int nc = 0;
            for (int c = 0; c < CPW; c++) {
                int col = c0 + c * LPW;
                if (col >= N) break;
                nc = c + 1;
                const int4* w4 = (const int4*)(wexp + (size_t)col * (size_t)kw
                                               + (size_t)(kb << 3));
                int4 a = w4[0], b = w4[1];
                ww[c][0] = a.x; ww[c][1] = a.y; ww[c][2] = a.z; ww[c][3] = a.w;
                ww[c][4] = b.x; ww[c][5] = b.y; ww[c][6] = b.z; ww[c][7] = b.w;
                wsc[c] = sexp[(size_t)col * (size_t)scw + kb];
            }
            /* 行/列循环用常量上界 + 判断（而不是运行时的 rq/nc）：数组下标必须是
             * 编译期常量，否则 acc[][] 会落到 scratch，每次累加都变成一次全局
             * 读写（实测 32 B scratch 让 F32 decode 从 666 GB/s 掉到 360）。 */
            for (int r = 0; r < ACE_MOE_DEC_RQ; r++) {
                if (r >= rq) continue;
                int qx[8];
                const int* xb = (const int*)(sq + (size_t)r * (size_t)K + (size_t)(kb << 5));
                for (int i = 0; i < 8; i++) qx[i] = xb[i];
                float xs = ssc[r * scw + kb];
                for (int c = 0; c < CPW; c++) {
                    if (c >= nc) continue;
                    int idot = 0;
                    for (int i = 0; i < 8; i++) idot = ace_dp4a_i8(qx[i], ww[c][i], idot);
                    acc[r][c] += (float)idot * xs * wsc[c];
                }
            }
        }

        for (int r = 0; r < ACE_MOE_DEC_RQ; r++) {
            if (r >= rq) continue;         /* rq 是 block 内一致量，提前跳过安全 */
            for (int c = 0; c < CPW; c++) {
                int col = c0 + c * LPW;
                /* 归约必须所有 lane 一起做（col >= N 的列累加器是 0，不写回即可）：
                 * 在这里 break 会让 CUDA 的 __shfl_down_sync(0xffffffff) 缺 lane。 */
                float v = acc[r][c];
                for (int o = LPC >> 1; o > 0; o >>= 1) v += ACE_SHDN_W(v, o, LPC);
                if (sl == 0 && col < N)
                    ace_store_f32(&sorted_y[(size_t)(row0 + rb + r) * (size_t)N
                                            + (size_t)col], v);
            }
        }
        __syncthreads();   /* 下一轮覆盖 LDS 前等待 */
    }
}

/* v1.11.0 独立入口（独立内核符号）：只含 decode2 的三个 LPC 变体。
 * 与 v1.10.0 的 decode 内核分开编译符号是必要的——实测把两条路径编进同一个
 * kernel 时，寄存器分配取两者最大值（124 VGPR + 32 B scratch），每 CU 只剩
 * 4 个 block，带宽从 666 GB/s 掉到 340 GB/s 量级。 */
template <typename T>
__device__ __forceinline__ void ace_moe_gemm_decode2_entry(
    int E, int N, int K, int TM, int cap, int fmt, int afmt,
    const int* tile_expert, const int* tile_row0, const int* offsets,
    const int* num_tiles,
    const T* sorted_x, const signed char* sorted_xq, const float* sorted_xsc,
    const unsigned int* w, const float* sc, T* sorted_y) {
    if (fmt != 10) return;
    int scw = (K + 31) >> 5;
    int lpc = (ACE_WAVEFRONT_SIZE >= 64 && scw >= 64) ? 64 : (scw >= 32 ? 32 : 16);
    if (afmt == 1) {
        if (lpc == 64)
            ace_moe_gemm_decode2_body<T, 1, 64>(E, N, K, TM, cap, tile_expert,
                tile_row0, offsets, num_tiles, sorted_x, sorted_xq, sorted_xsc,
                w, sc, sorted_y);
        else if (lpc == 32)
            ace_moe_gemm_decode2_body<T, 1, 32>(E, N, K, TM, cap, tile_expert,
                tile_row0, offsets, num_tiles, sorted_x, sorted_xq, sorted_xsc,
                w, sc, sorted_y);
        else
            ace_moe_gemm_decode2_body<T, 1, 16>(E, N, K, TM, cap, tile_expert,
                tile_row0, offsets, num_tiles, sorted_x, sorted_xq, sorted_xsc,
                w, sc, sorted_y);
    } else {
        if (lpc == 64)
            ace_moe_gemm_decode2_body<T, 0, 64>(E, N, K, TM, cap, tile_expert,
                tile_row0, offsets, num_tiles, sorted_x, sorted_xq, sorted_xsc,
                w, sc, sorted_y);
        else if (lpc == 32)
            ace_moe_gemm_decode2_body<T, 0, 32>(E, N, K, TM, cap, tile_expert,
                tile_row0, offsets, num_tiles, sorted_x, sorted_xq, sorted_xsc,
                w, sc, sorted_y);
        else
            ace_moe_gemm_decode2_body<T, 0, 16>(E, N, K, TM, cap, tile_expert,
                tile_row0, offsets, num_tiles, sorted_x, sorted_xq, sorted_xsc,
                w, sc, sorted_y);
    }
}

/* ============================================================================
 * 统一入口分发（builtin_gemm / builtin_moe_gemm）
 *   fmt  : 权重格式（ace_dtype_t；当前 10 = ACE_DTYPE_Q8_PACKED）
 *   afmt : 激活格式（0 = ACE_ACT_FMT_T，1 = ACE_ACT_FMT_INT8）
 * 新增格式只需在对应后端扩展分支，不再新增内核名。
 * ============================================================================ */
template <typename T>
__device__ __forceinline__ void ace_gemm_body(
    int M, int N, int K, int fmt, int afmt,
    const T* x, const signed char* xq, const float* xsc,
    const unsigned int* w, const float* sc, T* y) {
    if (fmt != 10) return;
    if (afmt == 1) ace_gemm_i8_a8_body<T>(M, N, K, xq, xsc, w, sc, y);
    else ace_gemm_i8_body<T>(M, N, K, x, w, sc, y);
}

template <typename T>
__device__ __forceinline__ void ace_moe_gemm_body(
    int E, int N, int K, int TM, int cap, int fmt, int afmt,
    const int* tile_expert, const int* tile_row0, const int* offsets,
    const int* num_tiles,
    const T* sorted_x, const signed char* sorted_xq, const float* sorted_xsc,
    const unsigned int* w, const float* sc, T* sorted_y) {
    if (fmt != 10) return;
    if (afmt == 1)
        ace_moe_gemm_q8_a8_body<T>(E, N, K, TM, cap, tile_expert, tile_row0,
                                   offsets, num_tiles, sorted_xq, sorted_xsc,
                                   w, sc, sorted_y);
    else
        ace_moe_gemm_i8_body<T>(E, N, K, TM, cap, tile_expert, tile_row0,
                                offsets, num_tiles, sorted_x, w, sc, sorted_y);
}

/* v1.10.0 独立入口：decode 快路径单独一个内核符号，不进入 ace_moe_gemm_body，
 * 这样 v1.9.x 的 prefill 内核寄存器分配与发布版本保持一致（实测把两条路径
 * 编进同一个 kernel 会让 prefill 的 f16 形状从 1.34 ms 退到 1.56 ms）。
 * v1.11.0 的整 wave 一列几何是另一个符号（ace_moe_gemm_decode2_entry）。 */
template <typename T>
__device__ __forceinline__ void ace_moe_gemm_decode_entry(
    int E, int N, int K, int TM, int cap, int fmt, int afmt,
    const int* tile_expert, const int* tile_row0, const int* offsets,
    const int* num_tiles,
    const T* sorted_x, const signed char* sorted_xq, const float* sorted_xsc,
    const unsigned int* w, const float* sc, T* sorted_y) {
    if (fmt != 10) return;
    if (afmt == 1)
        ace_moe_gemm_decode_body<T, 1>(E, N, K, TM, cap, tile_expert, tile_row0,
                                       offsets, num_tiles, sorted_x, sorted_xq,
                                       sorted_xsc, w, sc, sorted_y);
    else
        ace_moe_gemm_decode_body<T, 0>(E, N, K, TM, cap, tile_expert, tile_row0,
                                       offsets, num_tiles, sorted_x, sorted_xq,
                                       sorted_xsc, w, sc, sorted_y);
}


/* ============================================================================
 * v1.20.0：T=1 专家 FFN 的两段（decode 专用）
 *
 *   ace_moe_dec_gu_body  ：gate/up + SwiGLU。每 wavefront 处理同一专家的
 *                          2 行输出（gate/up 各 2 行读同一段激活），lane 内
 *                          16 元素，wavefront 归约后 lane 0 写 2 个 act 值。
 *   ace_moe_dec_down_body：down + combine。每 wavefront 一行输出，K_top 个专家
 *                          行逐个与各自 slot 的 act 点积并按路由权重累加；
 *                          归约是线性的，权重提前乘进 lane 局部和、全部 slot
 *                          累加完只做一次归约，combine 因此不需要单独启动。
 *
 * 与 src/builtin_rtc_src.h 的 ACE_BUILTIN_MOE_GU_SRC / _DOWN_SRC 是同一算法：
 * 那份走运行期 RTC（小形状下受 VGPR 预算与无 __launch_bounds__ 影响，MI50
 * 实测只有 75/89 GB/s），这里走构建期 hipcc/nvcc 静态编译并由入口声明
 * __launch_bounds__(256)，与内置 GEMV 同一待遇。
 * 权重按 Q8_PACKED 的字节布局当 int8 行主序读。
 * ============================================================================ */

/* TAIL = 1（默认）保留"末尾不足 8 个元素"的标量补齐循环，任意 H 都有实现；
 * TAIL = 0 时省掉它（调用方保证 H % 8 == 0），单独编一个入口符号。
 *
 * 为什么值得单独编：H=2048 时那段尾部循环一次都不执行，但它让编译器把两个
 * 累加器、三个行指针与缩放指针都保活到循环之后，主循环的发射也跟着变差。
 * MI50 实测（Ktop=8、H=2048、I=512，同一个 hsaco 加载器，300 次×3 轮）：
 *   保留尾部 40.8 us（63 寄存器）→ 省掉 36.7 us（59 寄存器），后 12%。
 * 省掉的那份要求 H % 8 == 0，host 只在满足时选它（见 hip/cuda 的入口选择）。 */
template <typename T, int TAIL = 1>
__device__ __forceinline__ void ace_moe_dec_gu_body(
    int Ktop, int H, int I, const T* x, const int* idx,
    const unsigned int* gate_w, const float* gate_sc,
    const unsigned int* up_w, const float* up_sc, T* act) {
    const int ws = (int)warpSize;
    const int lane = (int)threadIdx.x % ws;
    const int wid = (int)threadIdx.x / ws;
    const int nw = (int)blockDim.x / ws;
    const int kw = (H + 3) >> 2;
    const int scw = (H + 31) >> 5;
    const int total = Ktop * I;
    const int gstride = (int)gridDim.x * nw;

    for (int row = (int)blockIdx.x * nw + wid; row < total; row += gstride) {
        const int slot = row / I;
        const int r = row - slot * I;
        const int e = idx ? idx[slot] : 0;
        if (e < 0) continue;
        const size_t wrow = (size_t)e * I + r;
        const unsigned int* gp = gate_w + wrow * kw;
        const unsigned int* up = up_w + wrow * kw;
        const float* fg = gate_sc + wrow * scw;
        const float* fu = up_sc + wrow * scw;

        float sg = 0.0f;
        float su = 0.0f;
        for (int k0 = lane << 3; k0 + 7 < H; k0 += ws << 3) {
            const int wi = k0 >> 2;
            const int sb = k0 >> 5;
            const float mg = fg[sb];
            const float mu = fu[sb];
            const uint2 gv = *(const uint2*)(gp + wi);
            const uint2 uv = *(const uint2*)(up + wi);
            float xv[8];
            AceXLoader<T>::load_aligned(x, k0, xv);
            float a = 0.0f, b = 0.0f;
            for (int j = 0; j < 4; j++) {
                const int sl = 24 - (j << 3);
                /* 有符号字节解包用"左移 24-js 再算术右移 24"：2 条指令/元素，
                 * 比"掩码 + 条件减法"少一次比较和一次条件减。MI50 实测
                 * 36.78 → 33.25 us（59 → 54 寄存器），值完全相同。 */
                int q0 = ((int)(gv.x << sl)) >> 24;
                int q1 = ((int)(gv.y << sl)) >> 24;
                int p0 = ((int)(uv.x << sl)) >> 24;
                int p1 = ((int)(uv.y << sl)) >> 24;
                a += xv[j] * (float)q0 + xv[4 + j] * (float)q1;
                b += xv[j] * (float)p0 + xv[4 + j] * (float)p1;
            }
            sg += a * mg;
            su += b * mu;
        }
        if (TAIL) {
            for (int k = ((H >> 3) << 3) + lane; k < H; k += ws) {
                const int sb = k >> 5;
                const int sl = 24 - ((k & 3) << 3);
                int q0 = ((int)(gp[k >> 2] << sl)) >> 24;
                int p0 = ((int)(up[k >> 2] << sl)) >> 24;
                const float xq = ace_to_f32(x[k]);
                sg += xq * (float)q0 * fg[sb];
                su += xq * (float)p0 * fu[sb];
            }
        }
        for (int off = ws >> 1; off > 0; off >>= 1) {
            sg += ACE_SHDN(sg, off);
            su += ACE_SHDN(su, off);
        }
        if (lane == 0)
            ace_store_f32(&act[row], sg / (1.0f + expf(-sg)) * su);
    }
}

/* KFIX > 0 时把 top-K 循环上界变成编译期常量，编译器才能展开这 8 次
 * "读权重行 + 点积"并把 8 个加载交错发射；否则 Ktop 是运行时值，每次
 * 都要等一次内存延迟（MI50 上 down 只有 190 GB/s 的主因）。 */
template <typename T, int KFIX = 0>
__device__ __forceinline__ void ace_moe_dec_down_body(
    int Ktop, int H, int I, const T* act, const int* idx, const float* wt,
    const unsigned int* down_w, const float* down_sc, T* out) {
    const int ws = (int)warpSize;
    const int lane = (int)threadIdx.x % ws;
    const int wid = (int)threadIdx.x / ws;
    const int nw = (int)blockDim.x / ws;
    const int kw = (I + 3) >> 2;
    const int scw = (I + 31) >> 5;
    const int hstride = (int)gridDim.x * nw;
    const int nfull = (I >> 3) << 3;

    const int ks = (KFIX > 0) ? KFIX : Ktop;
    for (int h = (int)blockIdx.x * nw + wid; h < H; h += hstride) {
        float dsum = 0.0f;
        for (int s = 0; s < ks; s++) {
            const int e = idx ? idx[s] : 0;
            if (e < 0) continue;
            const size_t wrow = (size_t)e * H + h;
            const unsigned int* p = down_w + wrow * kw;
            const float* sc = down_sc + wrow * scw;
            const T* av = act + s * I;
            float d = 0.0f;
            for (int k0 = lane << 3; k0 < nfull; k0 += ws << 3) {
                const int wi = k0 >> 2;
                const float f = sc[k0 >> 5];
                float xv[8];
                AceXLoader<T>::load_aligned(av, k0, xv);
                unsigned int w0 = p[wi], w1 = p[wi + 1];
                for (int j = 0; j < 4; j++) {
                    const int sl = 24 - (j << 3);
                    int q0 = ((int)(w0 << sl)) >> 24;
                    int q1 = ((int)(w1 << sl)) >> 24;
                    d += (xv[j] * (float)q0 + xv[4 + j] * (float)q1) * f;
                }
            }
            for (int k = nfull + lane; k < I; k += ws) {
                const int sl = 24 - ((k & 3) << 3);
                int q0 = ((int)(p[k >> 2] << sl)) >> 24;
                d += ace_to_f32(av[k]) * (float)q0 * sc[k >> 5];
            }
            dsum += (wt ? wt[s] : 1.0f) * d;
        }
        for (int off = ws >> 1; off > 0; off >>= 1) dsum += ACE_SHDN(dsum, off);
        if (lane == 0) ace_store_f32(&out[h], dsum);
    }
}


/* down + combine 的 16 元素/lane 版本（I 为 16 的倍数、wave >= 64 时用）。
 *
 * 为什么：8 元素/lane 版每个 wavefront 只处理一行输出，每 lane 每次只读 8 字节
 * 权重；同一专家的相邻两行在内存里连续，所以让 32 个 lane 负责一行、wavefront
 * 的另外 32 个 lane 负责下一行，就能把每个 slot 的读写变成 1 KB 连续（两行
 * 相邻），同时每 lane 用一条 16 字节读。MI50 实测 190 -> 见文档。
 * 语义与 8 元素版逐位一致（同一缩放块内的 16 个元素一起累加）。 */
template <typename T, int KFIX = 0>
__device__ __forceinline__ void ace_moe_dec_down16_body(
    int Ktop, int H, int I, const T* act, const int* idx, const float* wt,
    const unsigned int* down_w, const float* down_sc, T* out) {
    const int ws = (int)warpSize;
    const int lane = (int)threadIdx.x % ws;
    const int wid = (int)threadIdx.x / ws;
    const int nw = (int)blockDim.x / ws;
    const int kw = (I + 3) >> 2;
    const int scw = (I + 31) >> 5;
    const int ks = (KFIX > 0) ? KFIX : Ktop;
    const int half = (lane >= 32) ? 1 : 0;   /* 每个 wavefront 处理 2 行 */
    const int lid32 = lane & 31;
    const int nlp = I / (32 * 16);           /* 每 lane 16 元素、32 lane 一行 */
    const int hstep = (int)gridDim.x * nw * 2;

    for (int h0 = (int)blockIdx.x * nw * 2 + wid * 2; h0 < H; h0 += hstep) {
        const int h = h0 + half;
        if (h >= H) continue;
        float dsum = 0.0f;
        for (int s = 0; s < ks; s++) {
            const int e = idx ? idx[s] : 0;
            if (e < 0) continue;
            const size_t wrow = (size_t)e * H + h;
            const unsigned int* p = down_w + wrow * kw;
            const float* sc = down_sc + wrow * scw;
            const T* av = act + s * I;
            float d = 0.0f;
            for (int it = 0; it < nlp; it++) {
                const int k0 = (it * 32 + lid32) << 4;
                const uint4 wv = *(const uint4*)(p + (k0 >> 2));
                float xv[16];
                AceXLoader<T>::load_aligned(av, k0, xv);
                AceXLoader<T>::load_aligned(av, k0 + 8, xv + 8);
                float dd = 0.0f;
                for (int j = 0; j < 4; j++) {
                    const int sl = 24 - (j << 3);
                    int q0 = ((int)(wv.x << sl)) >> 24;
                    int q1 = ((int)(wv.y << sl)) >> 24;
                    int q2 = ((int)(wv.z << sl)) >> 24;
                    int q3 = ((int)(wv.w << sl)) >> 24;
                    dd += xv[j] * (float)q0 + xv[4 + j] * (float)q1;
                    dd += xv[8 + j] * (float)q2 + xv[12 + j] * (float)q3;
                }
                d += dd * sc[k0 >> 5];
            }
            dsum += (wt ? wt[s] : 1.0f) * d;
        }
        for (int off = 16; off > 0; off >>= 1) dsum += ACE_SHDN(dsum, off);
        if (lid32 == 0) ace_store_f32(&out[h], dsum);
    }
}

/* v1.37.0：down 的"每 lane 2 行"版（每个 wavefront 4 行，I % 16 == 0、Ktop 固定 8）。
 *
 * 为什么：dn16 每个 (行, 专家) 都要把 16 个元素的激活读一遍，I=512 时一行权重
 * 正好 512 B、一行激活也是 512 个元素，两个流字节数 1:1 地争同一个 LSU 端口；
 * 而且相邻两行在权重里是连续的（每专家每行 512 B），一个 wavefront 只覆盖
 * 2 行时每专家的连续段只有 1 KB。这里让半个 wavefront（32 lane）承担 2 行：
 * 激活只读一次被两行复用，每个专家的连续段变成 2 KB。
 * 每行的累加顺序与 dn16 完全相同（同一个 16 元素/lane、同一个缩放块），
 * 输出逐位一致。 */
template <typename T, int KFIX = 0>
__device__ __forceinline__ void ace_moe_dec_down16x2_body(
    int Ktop, int H, int I, const T* act, const int* idx, const float* wt,
    const unsigned int* down_w, const float* down_sc, T* out) {
    const int ws = (int)warpSize;
    const int lane = (int)threadIdx.x % ws;
    const int wid = (int)threadIdx.x / ws;
    const int nw = (int)blockDim.x / ws;
    const int kw = (I + 3) >> 2;
    const int scw = (I + 31) >> 5;
    const int ks = (KFIX > 0) ? KFIX : Ktop;
    const int half = (lane >= 32) ? 1 : 0;   /* 每个 wavefront 4 行：half * 2 + {0,1} */
    const int lid32 = lane & 31;
    const int nlp = I / (32 * 16);
    const int hstep = (int)gridDim.x * nw * 4;

    for (int h0 = (int)blockIdx.x * nw * 4 + wid * 4; h0 < H; h0 += hstep) {
        const int ha = h0 + half * 2;
        if (ha >= H) continue;
        const bool has_b = (ha + 1 < H);
        float dsum_a = 0.0f, dsum_b = 0.0f;
        for (int s = 0; s < ks; s++) {
            const int e = idx ? idx[s] : 0;
            if (e < 0) continue;
            const size_t wrow = (size_t)e * H + ha;
            const unsigned int* pa = down_w + wrow * kw;
            const unsigned int* pb = has_b ? (pa + kw) : pa;
            const float* sca = down_sc + wrow * scw;
            const float* scb = has_b ? (sca + scw) : sca;
            const T* av = act + s * I;
            const float w = wt ? wt[s] : 1.0f;
            float da = 0.0f, db = 0.0f;
            for (int it = 0; it < nlp; it++) {
                const int k0 = (it * 32 + lid32) << 4;
                const uint4 wa = *(const uint4*)(pa + (k0 >> 2));
                const uint4 wb = *(const uint4*)(pb + (k0 >> 2));
                float xv[16];
                AceXLoader<T>::load_aligned(av, k0, xv);
                AceXLoader<T>::load_aligned(av, k0 + 8, xv + 8);
                float dda = 0.0f, ddb = 0.0f;
                for (int j = 0; j < 4; j++) {
                    const int sl = 24 - (j << 3);
                    const float x0 = xv[j], x1 = xv[4 + j];
                    const float x2 = xv[8 + j], x3 = xv[12 + j];
                    dda += x0 * (float)(((int)(wa.x << sl)) >> 24) +
                           x1 * (float)(((int)(wa.y << sl)) >> 24);
                    dda += x2 * (float)(((int)(wa.z << sl)) >> 24) +
                           x3 * (float)(((int)(wa.w << sl)) >> 24);
                    ddb += x0 * (float)(((int)(wb.x << sl)) >> 24) +
                           x1 * (float)(((int)(wb.y << sl)) >> 24);
                    ddb += x2 * (float)(((int)(wb.z << sl)) >> 24) +
                           x3 * (float)(((int)(wb.w << sl)) >> 24);
                }
                const int bt = k0 >> 5;
                da += dda * sca[bt];
                db += ddb * scb[bt];
            }
            dsum_a += w * da;
            dsum_b += w * db;
        }
        for (int off = 16; off > 0; off >>= 1) {
            dsum_a += ACE_SHDN(dsum_a, off);
            dsum_b += ACE_SHDN(dsum_b, off);
        }
        if (lid32 == 0) {
            ace_store_f32(&out[ha], dsum_a);
            if (has_b) ace_store_f32(&out[ha + 1], dsum_b);
        }
    }
}


/* ============================================================================
 * v1.38.0：down 的 int8 激活 + sdot4 版
 *
 * 为什么：dn16 每个 (行, 专家) 都把 16 个元素逐元素做「左移 24 + 算术右移 24」
 * 的符号扩展再 float FMA（16 元素约 8 条解包 + 16 条 FMA），而权重本来就是
 * int8。改成 dp4a（gfx906 的 v_dot4_i32_i8 / sm_61 的 __dp4a）后 16 元素只要
 * 4 条点积，激活也一起变成 int8（字节数减半）。MI50、H=2048 I=512 Ktop=8、
 * F16 激活的同日 A/B：21.8 us / 433 GB/s -> 19.5 us / 485 GB/s（含下面的
 * 量化开销；不含量化时 17.0 us / 557 GB/s，说明量化这一次多块重复读是主要
 * 代价）。
 *
 * 激活量化放在本内核的块首：一个 block 覆盖 8 个 h 行、8 个 slot，需要全部
 * Ktop*I 个激活；量化一次写进 LDS（Ktop*I 字节 + Ktop*scw 个 float 缩放），
 * 主循环从 LDS 读 int8。这样不增加内核启动（单独一个量化内核要一次 3.9 us 的
 * 发射，比这里省下的还多），也不改调用方 ABI。
 *
 * 前提：I % 512 == 0（与 dn16 相同）、Ktop*I <= ACE_MOE_DOWN_I8_MAXV，
 * 不满足时由 host 侧回退到 dn16。数值上激活多了一次 int8 量化（每 32 元素
 * 一个缩放），与 builtin_moe_gemm 的 afmt=INT8 路径同一约定。
 * ============================================================================ */
#define ACE_MOE_DOWN_I8_MAXV 4096

template <typename T>
__device__ __forceinline__ void ace_moe_dec_down16_i8_body(
    int Ktop, int H, int I, const T* act, const int* idx, const float* wt,
    const unsigned int* down_w, const float* down_sc, T* out) {
    const int ws = (int)warpSize;
    const int lane = (int)threadIdx.x % ws;
    const int wid = (int)threadIdx.x / ws;
    const int nw = (int)blockDim.x / ws;
    const int bdim = (int)blockDim.x;
    const int kw = (I + 3) >> 2;
    const int scw = (I + 31) >> 5;
    const int half = (lane >= 32) ? 1 : 0;   /* 每个 wavefront 处理 2 行 */
    const int lid32 = lane & 31;
    const int nlp = I / (32 * 16);           /* 每 lane 16 元素、32 lane 一行 */
    const int hstep = (int)gridDim.x * nw * 2;
    const int units = (Ktop * I) >> 5;       /* 32 元素块数 */

    __shared__ __align__(16) signed char aq[ACE_MOE_DOWN_I8_MAXV];
    __shared__ float asq[ACE_MOE_DOWN_I8_MAXV / 32];

    /* 阶段 0：Ktop*I 个激活按 32 元素块量化成 int8 写 LDS。
     * 4 个 lane 合作一个块（各 8 元素），amax 用 width=4 的蝶形两轮求全。 */
    int lim4 = units * 4;
    int iters = (lim4 + bdim - 1) / bdim;
    for (int it = 0; it < iters; it++) {
        int u4 = it * bdim + (int)threadIdx.x;
        int u = u4 >> 2;
        int g8 = u4 & 3;
        bool on = u4 < lim4;
        int k0 = ((on ? u : 0) << 5) + (g8 << 3);
        float xv[8];
        float amax = 0.0f;
        if (on) {
            for (int i = 0; i < 8; i++) {
                float v = ace_to_f32(act[k0 + i]);
                xv[i] = v;
                float av = v < 0.0f ? -v : v;
                if (av > amax) amax = av;
            }
        }
        float o1 = ACE_SHFL_XOR_W(amax, 1, 4);
        float o2 = ACE_SHFL_XOR_W(amax, 2, 4);
        float t1 = ACE_SHFL_XOR_W(o1, 2, 4);
        amax = fmaxf(fmaxf(amax, o1), fmaxf(o2, t1));
        if (!on) continue;
        float xs = amax > 0.0f ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / xs;
        if (g8 == 0) asq[u] = xs;
        int q[8];
        for (int i = 0; i < 8; i++) q[i] = ace_q8_from_scaled(xv[i], inv) & 0xFF;
        ((int*)&aq[k0])[0] = (int)((unsigned)q[0] | ((unsigned)q[1] << 8)
                                 | ((unsigned)q[2] << 16) | ((unsigned)q[3] << 24));
        ((int*)&aq[k0])[1] = (int)((unsigned)q[4] | ((unsigned)q[5] << 8)
                                 | ((unsigned)q[6] << 16) | ((unsigned)q[7] << 24));
    }
    __syncthreads();

    for (int h0 = (int)blockIdx.x * nw * 2 + wid * 2; h0 < H; h0 += hstep) {
        const int h = h0 + half;
        if (h >= H) continue;
        float dsum = 0.0f;
        for (int s = 0; s < Ktop; s++) {
            const int e = idx ? idx[s] : 0;
            if (e < 0) continue;
            const size_t wrow = (size_t)e * H + h;
            const unsigned int* p = down_w + wrow * kw;
            const float* sc = down_sc + wrow * scw;
            const signed char* av = aq + s * I;
            const float* asc = asq + s * scw;
            float d = 0.0f;
            for (int it = 0; it < nlp; it++) {
                const int k0 = (it * 32 + lid32) << 4;
                const uint4 wv = *(const uint4*)(p + (k0 >> 2));
                const int4 xq = *(const int4*)(av + k0);
                int dd = ace_dp4a_i8(xq.x, (int)wv.x, 0);
                dd = ace_dp4a_i8(xq.y, (int)wv.y, dd);
                dd = ace_dp4a_i8(xq.z, (int)wv.z, dd);
                dd = ace_dp4a_i8(xq.w, (int)wv.w, dd);
                const int bt = k0 >> 5;
                d += (float)dd * sc[bt] * asc[bt];
            }
            dsum += (wt ? wt[s] : 1.0f) * d;
        }
        for (int off = 16; off > 0; off >>= 1) dsum += ACE_SHDN(dsum, off);
        if (lid32 == 0) ace_store_f32(&out[h], dsum);
    }
}


/* ============================================================================
 * v1.40.0：K-quant（Q4_K/Q5_K/Q6_K）专家 decode（gu / down）
 *
 * 为什么需要：真实 Qwen4-35B-A3B 的 UD-Q4_K_M 权重里，专家张量是 GGUF 原始
 * K-quant 块（每个 256 元素 144/176/210 字节），每元素 0.56~0.82 字节；而此前
 * 专家 FFN 只有 Q8_PACKED 一条路（每元素 1.156 字节 + 每 32 元素一个 float
 * 缩放），token 的专家权重流量是真实权重的 2 倍。decode 是纯权重带宽题，
 * 这一项的差距直接等于端到端差距。
 *
 * 解码器复用 gemv_quant_device.h 的 AceQ4KFastDec / AceQ5KFastDec /
 * AceQ6KFastDec：每 lane 一次处理 32 个元素（正好是一个 K-quant 子块），
 * 块内布局（子块号、量化字偏移、半字节/位位置、6 位缩放位置）在 init 里按
 * lane 算一次，热循环里只做点积 + 一次 W = A*q + C 的线性化。
 *
 * 几何：
 *   gu  ：一个 wavefront 一次处理同一 (slot, r) 的 gate 行与 up 行，两行共享
 *         同一份 32 元素激活（Σx 每轮只算一次）；要求 H % 256 == 0。
 *   down：一个行用 I/32 个 lane（I=512 → 16 lane），于是一个 wavefront 同时
 *         推进 ws / (I/32) 行；要求 I % 256 == 0 且 I/32 <= ws。
 * 两者的行字节数 = (K/256)*BLK_BYTES，块首 16 字节是 d/dmin 与 6 位缩放，
 * 同一子块的 8 个 lane 读同一份（L1 广播）。
 * ============================================================================ */

/* 每个 wavefront 一次推进多少行（激活只读一次）。K 量化权重每元素 0.56~0.82
 * 字节，一份激活要摊到足够多的行上，否则激活读取的请求数会盖过权重。 */
#ifndef ACE_MOE_KQ_GU_RQ
#define ACE_MOE_KQ_GU_RQ 1
#endif
#ifndef ACE_MOE_KQ_DOWN_RQ
#define ACE_MOE_KQ_DOWN_RQ 2
#endif

/* 32 个元素：4 次 8 元素对齐加载（F16/BF16 一次 uint4）。 */
template <typename T, typename Dec>
__device__ __forceinline__ float ace_moe_load32(const T* p, int k0, float* xv) {
    AceXLoader<T>::load_aligned(p, k0, xv);
    AceXLoader<T>::load_aligned(p, k0 + 8, xv + 8);
    AceXLoader<T>::load_aligned(p, k0 + 16, xv + 16);
    AceXLoader<T>::load_aligned(p, k0 + 24, xv + 24);
    float sx = 0.0f;
#pragma unroll
    for (int i = 0; i < Dec::ELEMS; i++) sx += xv[i];
    return sx;
}

template <typename T, typename Dec, int RQ>
__device__ __forceinline__ void ace_moe_dec_gu_kq_body(
    int Ktop, int H, int I, const T* x, const int* idx,
    const unsigned char* gate_w, const unsigned char* up_w, T* act) {
    const int ws = (int)warpSize;
    const int lane = (int)threadIdx.x % ws;
    const int wid = (int)threadIdx.x / ws;
    const int nw = (int)blockDim.x / ws;
    const int per = I / RQ;                      /* 一次迭代算 RQ 行 */
    const int total = Ktop * per;
    const int gstride = (int)gridDim.x * nw;
    const int rowb = (H >> 8) * Dec::BLK_BYTES;
    const int kstep = ws * Dec::ELEMS;

    Dec dec;
    dec.init(lane);

    for (int it = (int)blockIdx.x * nw + wid; it < total; it += gstride) {
        const int slot = it / per;
        const int r = (it - slot * per) * RQ;
        const int e = idx ? idx[slot] : 0;
        if (e < 0) continue;
        const size_t wrow = (size_t)e * I + r;
        const unsigned char* g0 = gate_w + wrow * (size_t)rowb;
        const unsigned char* u0 = up_w + wrow * (size_t)rowb;

        float sg[RQ];
        float su[RQ];
#pragma unroll
        for (int i = 0; i < RQ; i++) { sg[i] = 0.0f; su[i] = 0.0f; }

        for (int k0 = lane * Dec::ELEMS; k0 < H; k0 += kstep) {
            float xv[Dec::ELEMS];
            const float sx = ace_moe_load32<T, Dec>(x, k0, xv);
            const size_t boff = (size_t)(k0 >> 8) * Dec::BLK_BYTES;
#pragma unroll
            for (int i = 0; i < RQ; i++) {
                const size_t roff = (size_t)i * (size_t)rowb + boff;
                sg[i] += dec.row(g0 + roff, xv, sx);
                su[i] += dec.row(u0 + roff, xv, sx);
            }
        }
        for (int off = ws >> 1; off > 0; off >>= 1) {
#pragma unroll
            for (int i = 0; i < RQ; i++) {
                sg[i] += ACE_SHDN(sg[i], off);
                su[i] += ACE_SHDN(su[i], off);
            }
        }
        if (lane == 0) {
            const int base = slot * I + r;
#pragma unroll
            for (int i = 0; i < RQ; i++)
                ace_store_f32(&act[base + i], sg[i] / (1.0f + expf(-sg[i])) * su[i]);
        }
    }
}

template <typename T, typename Dec, int RQ>
__device__ __forceinline__ void ace_moe_dec_down_kq_body(
    int Ktop, int H, int I, const T* act, const int* idx, const float* wt,
    const unsigned char* down_w, T* out) {
    /* 激活先按块搬进 LDS（Ktop × I × sizeof(T)，Qwen4 是 8 KB）：K 量化权重
     * 每元素只有半个字节，若每个行都从全局重新读一遍激活，激活的请求数会盖过
     * 权重本身（I=512 时每行 1 KB 激活、只有 288 B 权重）。搬一次、所有行共用。 */
    extern __shared__ unsigned char ace_kq_lds[];
    const int ws = (int)warpSize;
    const int lane = (int)threadIdx.x % ws;
    const int wid = (int)threadIdx.x / ws;
    const int nw = (int)blockDim.x / ws;
    const int lpr = I / Dec::ELEMS;          /* 每行 lane 数 */
    const int grp = lane / lpr;              /* wavefront 内第几个行组 */
    const int lr = lane % lpr;               /* 行内 lane 序号 */
    const int gpr = ws / lpr;                /* 每个 wavefront 的行组数 */
    const int rowb = (I >> 8) * Dec::BLK_BYTES;
    const int kstep = lpr * Dec::ELEMS;
    const int block_rows = nw * gpr * RQ;
    const int hstep = (int)gridDim.x * block_rows;

    {
        const int per = (int)(sizeof(uint4) / sizeof(T));   /* 一次搬 16 字节 */
        const int nelem = Ktop * I;
        for (int i = (int)threadIdx.x * per; i < nelem; i += (int)blockDim.x * per)
            *(uint4*)(ace_kq_lds + (size_t)i * sizeof(T)) = *(const uint4*)(act + i);
    }
    __syncthreads();

    Dec dec;
    dec.init(lr);

    for (int h0 = (int)blockIdx.x * block_rows + wid * gpr * RQ; h0 < H; h0 += hstep) {
        const int ha = h0 + grp * RQ;
        if (ha >= H) continue;
        float acc[RQ];
#pragma unroll
        for (int i = 0; i < RQ; i++) acc[i] = 0.0f;
        for (int s = 0; s < Ktop; s++) {
            const int e = idx ? idx[s] : 0;
            if (e < 0) continue;
            const size_t wrow = (size_t)e * H + ha;
            const unsigned char* p0 = down_w + wrow * (size_t)rowb;
            const T* av = (const T*)ace_kq_lds + s * I;
            const float w = wt ? wt[s] : 1.0f;
            float d[RQ];
#pragma unroll
            for (int i = 0; i < RQ; i++) d[i] = 0.0f;
            for (int k0 = lr * Dec::ELEMS; k0 < I; k0 += kstep) {
                float xv[Dec::ELEMS];
                const float sx = ace_moe_load32<T, Dec>(av, k0, xv);
                const size_t boff = (size_t)(k0 >> 8) * Dec::BLK_BYTES;
#pragma unroll
                for (int i = 0; i < RQ; i++)
                    d[i] += dec.row(p0 + (size_t)i * (size_t)rowb + boff, xv, sx);
            }
#pragma unroll
            for (int i = 0; i < RQ; i++) acc[i] += w * d[i];
        }
        for (int off = lpr >> 1; off > 0; off >>= 1) {
#pragma unroll
            for (int i = 0; i < RQ; i++) acc[i] += ACE_SHDN(acc[i], off);
        }
        if (lr == 0) {
#pragma unroll
            for (int i = 0; i < RQ; i++) ace_store_f32(&out[ha + i], acc[i]);
        }
    }
}

/* ============================================================================
 * v1.49.0：T=1 decode 的"K 按 lane 分摊、一个 warp 出一行"路径（阶段 ABI 内）
 *
 * 为什么另写一条：v1.46 的 gu/dn 是 **prefill 形状**（128 行 tile、K 按 64 值
 * 双缓冲、激活共享在 LDS 里、每 stage 两次块内屏障）。T=1 时一个 tile 只有 1
 * 行有效，内层 16 个"32 lane 组"里只有 1 组在产出，其余 15 组只是把 LDS 填满；
 * 每 block 32 个 stage 就是 64 次 __syncthreads()。MI50 真实路由实测 decode
 * 12.94 ms/位置 / 48.7 GB/s（docs/KERNEL_BENCH.md §9.14）。
 *
 * 这一条的几何（与 prefill 那些内核完全分开：prefill 的内核体一个字节不改）：
 *   - **LPC 个 lane 分摊一行输出的 K**：lane 一次取一个 32 值子块，
 *     `k = li; k < K/32; k += LPC`，行内蝶形归约后由 li == 0 写出；
 *   - 一个 warp 出 32/LPC 行，8 个 warp 一个 block（256 线程）；
 *   - **0 B LDS、0 个 __syncthreads()**：唯一的跨 lane 依赖是行内归约与写出。
 *     这也是选这个几何的原因：块内没有共享数据，就不需要屏障，也就不受
 *     gfx906 "部分线程提前返回 + 屏障"那条限制（见 ace_moe_gemm_i8_body）。
 *   - 权重行按"行主序连续"流式读：一行 K 个值在 warp 内被 32 个 lane 一次取完
 *     （每 lane 32 字节），是同一条 1 KB 左右的连续读。
 *   - 数据格式仍是运行期参数：原始块格式只经 ace_kq_stage32 分派（Q4_K / Q5_K /
 *     Q6_K / IQ4_XS 四个原语全部编进来，不按格式开宏），打包 int8 走它自己的
 *     码面；两条数据面的差别只有"解码四行"。
 *
 * gu 段（gate/up + SwiGLU）与 dn 段共用这套几何，差别只有"读几个权重张量"。
 * gu 的 h 量化**不在本内核里**：h 的 int8 缩放是每 32 个特征一个，而一个 warp
 * 只出一行输出（1 个特征），凑齐 32 个特征要跨 warp（= LDS 或屏障）。IFF=512
 * 时"一个 warp 管 32 个特征"只剩 8 个 tile 行 x 16 个特征块 = 128 个 warp，
 * 60 个 CU 分不到 3 个 warp/CU（实测这一档只有 ~65 GB/s 的在飞字节数），所以
 * 这里选择"一个 warp 一行 + 单独一次量化"，量化用现成的 ace_llm_quantize_q8。
 * ============================================================================ */

/* 行 -> 专家：offsets[0..E] 是 route 内核写的前缀和（单调不减），二分找到最后
 * 一个 offsets[e] <= row 的 e。row 是分组缓冲里的行号（T*K 行），block 内一致。
 * 越界或前缀和被破坏时返回 -1（调用方整块返回，不产出半截结果）。 */
__device__ __forceinline__ int ace_moe_row_expert(const int* offsets, int E, int row) {
    if (!offsets || E <= 0 || row < 0) return -1;
    if (row >= offsets[E]) return -1;
    int lo = 0, hi = E;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (offsets[mid] <= row) lo = mid; else hi = mid;
    }
    return lo;
}

/* 一个 uint4（16 个 int8）的点积。与 tile 内核内层的两条 dp4a 链逐条相同。 */
__device__ __forceinline__ int ace_dec_dot4(const uint4& w, const uint4& a) {
    int s = ace_dp4a_i8((int)w.x, (int)a.x, 0);
    s = ace_dp4a_i8((int)w.y, (int)a.y, s);
    s = ace_dp4a_i8((int)w.z, (int)a.z, s);
    s = ace_dp4a_i8((int)w.w, (int)a.w, s);
    return s;
}

/* 激活子块的码和（Σ a）：Q4_K/Q5_K 的 min 项要与它相乘，见文件头的
 * 「Σ w x = d·sc·Σ q a + (−dmin·m)·Σ a」。 */
__device__ __forceinline__ int ace_dec_asum(const uint4& a0, const uint4& a1) {
    int s = ace_dp4a_i8((int)a0.x, 0x01010101, 0);
    s = ace_dp4a_i8((int)a0.y, 0x01010101, s);
    s = ace_dp4a_i8((int)a0.z, 0x01010101, s);
    s = ace_dp4a_i8((int)a0.w, 0x01010101, s);
    s = ace_dp4a_i8((int)a1.x, 0x01010101, s);
    s = ace_dp4a_i8((int)a1.y, 0x01010101, s);
    s = ace_dp4a_i8((int)a1.z, 0x01010101, s);
    s = ace_dp4a_i8((int)a1.w, 0x01010101, s);
    return s;
}

/* 行内归约：LPC 个 lane 蝶形相加（warp 内各行的 lane 组互不交叉）。 */
template <int LPC>
__device__ __forceinline__ void ace_dec_row_reduce(float& a, float& b) {
    #pragma unroll
    for (int off = LPC >> 1; off > 0; off >>= 1) {
        a += ACE_SHFL_XOR_W(a, off, LPC);
        b += ACE_SHFL_XOR_W(b, off, LPC);
    }
}

template <int LPC>
__device__ __forceinline__ void ace_dec_row_reduce1(float& a) {
    #pragma unroll
    for (int off = LPC >> 1; off > 0; off >>= 1) a += ACE_SHFL_XOR_W(a, off, LPC);
}

template <typename T, int LPC>
__device__ __forceinline__ void ace_moe_dec_row_gu_body(
    int rows, int E, int N, int K, int kfmt, int wblk,
    const int* offsets,
    const signed char* xq, const float* xsc,
    const unsigned int* gw, const float* gsc,
    const unsigned int* uw, const float* usc,
    T* h) {
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int nw = (int)blockDim.x >> 5;
    const int NFW = 32 / LPC;              /* 一个 warp 出几行输出 */
    const int fi = lane / LPC;             /* 本 lane 负责 warp 内第几行 */
    const int li = lane - fi * LPC;        /* 行内 lane 号 = 首个 32 值子块 */
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int e = ace_moe_row_expert(offsets, E, row);
    if (e < 0) return;

    /* 越界列只跳过写回，读用第 0 列（同 warp 内另一半仍在归约里，不能提前返回）。 */
    const int col = ((int)blockIdx.y * nw + warp) * NFW + fi;
    const int colv = (col < N) ? col : 0;
    const int packed = (kfmt == (int)ACE_DTYPE_Q8_PACKED);
    const int hmin = (kfmt == (int)ACE_DTYPE_Q4_K) || (kfmt == (int)ACE_DTYPE_Q5_K);
    const int kq = K >> 5;                          /* 32 值子块数 */
    const int rowb = (K / ACE_KQ_BLK_VALS) * wblk;  /* 原始块每行字节数 */
    const size_t roww = (size_t)e * (size_t)N + (size_t)colv;
    const unsigned int* const gp = gw + roww * (size_t)(K >> 2);
    const unsigned int* const up = uw + roww * (size_t)(K >> 2);
    const unsigned char* const gb = (const unsigned char*)gw + roww * (size_t)rowb;
    const unsigned char* const ub = (const unsigned char*)uw + roww * (size_t)rowb;
    const float* const gs = gsc ? (gsc + roww * (size_t)kq) : gsc;
    const float* const us = usc ? (usc + roww * (size_t)kq) : usc;
    const signed char* const arow = xq + (size_t)row * (size_t)K;
    const float* const asrow = xsc + (size_t)row * (size_t)kq;

    float accg = 0.0f, accu = 0.0f;
    for (int kk = li; kk < kq; kk += LPC) {
        const signed char* const ap = arow + (kk << 5);
        const uint4 a0 = *(const uint4*)ap;
        const uint4 a1 = *(const uint4*)(ap + 16);
        const float ax = asrow[kk];
        if (packed) {
            const uint4 gw0 = *(const uint4*)(gp + (kk << 3));
            const uint4 gw1 = *(const uint4*)(gp + (kk << 3) + 4);
            const uint4 uw0 = *(const uint4*)(up + (kk << 3));
            const uint4 uw1 = *(const uint4*)(up + (kk << 3) + 4);
            const int tg = ace_dec_dot4(gw0, a0) + ace_dec_dot4(gw1, a1);
            const int tu = ace_dec_dot4(uw0, a0) + ace_dec_dot4(uw1, a1);
            accg = fmaf((float)tg, gs[kk] * ax, accg);
            accu = fmaf((float)tu, us[kk] * ax, accu);
        } else {
            uint4 gw0, gw1, uw0, uw1;
            int gsc_i, gsc_i2, usc_i, usc_i2;
            float gbase, gmn, ubase, umn;
            const size_t bo = (size_t)(kk >> 3) * (size_t)wblk;
            ace_kq_stage32(kfmt, gb + bo, kk & 7, gw0, gw1, gsc_i, gsc_i2, gbase, gmn);
            ace_kq_stage32(kfmt, ub + bo, kk & 7, uw0, uw1, usc_i, usc_i2, ubase, umn);
            const int tg = __mul24(ace_dec_dot4(gw0, a0), gsc_i) +
                           __mul24(ace_dec_dot4(gw1, a1), gsc_i2);
            const int tu = __mul24(ace_dec_dot4(uw0, a0), usc_i) +
                           __mul24(ace_dec_dot4(uw1, a1), usc_i2);
            accg = fmaf((float)tg, gbase * ax, accg);
            accu = fmaf((float)tu, ubase * ax, accu);
            if (hmin) {
                const float axa = ax * (float)ace_dec_asum(a0, a1);
                accg = fmaf(gmn, axa, accg);
                accu = fmaf(umn, axa, accu);
            }
        }
    }
    ace_dec_row_reduce<LPC>(accg, accu);
    if (li == 0 && col < N) {
        const float g = accg;
        ace_store_f32(&h[(size_t)row * (size_t)N + (size_t)col],
                      (g / (1.0f + expf(-g))) * accu);
    }
}

/* down 段：同一几何，一个权重张量、不融合 SwiGLU（combine 仍由调用方的 combine
 * 内核做，阶段语义与 prefill 那条一致：输出按行分组，不在这里乘路由权重）。 */
template <typename T, int LPC>
__device__ __forceinline__ void ace_moe_dec_row_dn_body(
    int rows, int E, int N, int K, int kfmt, int wblk,
    const int* offsets,
    const signed char* xq, const float* xsc,
    const unsigned int* w, const float* sc,
    T* y) {
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int nw = (int)blockDim.x >> 5;
    const int NFW = 32 / LPC;
    const int fi = lane / LPC;
    const int li = lane - fi * LPC;
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int e = ace_moe_row_expert(offsets, E, row);
    if (e < 0) return;

    const int col = ((int)blockIdx.y * nw + warp) * NFW + fi;
    const int colv = (col < N) ? col : 0;
    const int packed = (kfmt == (int)ACE_DTYPE_Q8_PACKED);
    const int hmin = (kfmt == (int)ACE_DTYPE_Q4_K) || (kfmt == (int)ACE_DTYPE_Q5_K);
    const int kq = K >> 5;
    const int rowb = (K / ACE_KQ_BLK_VALS) * wblk;
    const size_t roww = (size_t)e * (size_t)N + (size_t)colv;
    const unsigned int* const wp = w + roww * (size_t)(K >> 2);
    const unsigned char* const wb = (const unsigned char*)w + roww * (size_t)rowb;
    const float* const wsp = sc ? (sc + roww * (size_t)kq) : sc;
    const signed char* const arow = xq + (size_t)row * (size_t)K;
    const float* const asrow = xsc + (size_t)row * (size_t)kq;

    float acc = 0.0f;
    for (int kk = li; kk < kq; kk += LPC) {
        const signed char* const ap = arow + (kk << 5);
        const uint4 a0 = *(const uint4*)ap;
        const uint4 a1 = *(const uint4*)(ap + 16);
        const float ax = asrow[kk];
        if (packed) {
            const uint4 w0 = *(const uint4*)(wp + (kk << 3));
            const uint4 w1 = *(const uint4*)(wp + (kk << 3) + 4);
            const int t = ace_dec_dot4(w0, a0) + ace_dec_dot4(w1, a1);
            acc = fmaf((float)t, wsp[kk] * ax, acc);
        } else {
            uint4 w0, w1;
            int sc_i, sc_i2;
            float base, mn;
            ace_kq_stage32(kfmt, wb + (size_t)(kk >> 3) * (size_t)wblk, kk & 7,
                           w0, w1, sc_i, sc_i2, base, mn);
            const int t = __mul24(ace_dec_dot4(w0, a0), sc_i) +
                          __mul24(ace_dec_dot4(w1, a1), sc_i2);
            acc = fmaf((float)t, base * ax, acc);
            if (hmin) acc = fmaf(mn, ax * (float)ace_dec_asum(a0, a1), acc);
        }
    }
    ace_dec_row_reduce1<LPC>(acc);
    if (li == 0 && col < N) ace_store_f32(&y[(size_t)row * (size_t)N + (size_t)col], acc);
}

#endif /* ACE_MOE_DEVICE_H */
