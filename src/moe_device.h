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
 * 专家 tile 动态分配（builtin_moe_tile_alloc）
 *
 * 参数 ABI：(int E, int TM, const int* offsets,
 *            int* tile_expert, int* tile_row0, int* num_tiles)
 *   对每个专家 e，n_e = offsets[e+1]-offsets[e]，占用 ceil(n_e / TM) 个 tile；
 *   按专家顺序写出每个 tile 的专家号与分组缓冲区的起始行；
 *   num_tiles[0] = 总 tile 数（输出容量由调用方保证 >= E + (T*K)/TM）。
 * 单线程执行（E 很小，串行即可；结果与 CPU/OpenCL/Vulkan 完全一致）。
 * ============================================================================ */
__device__ __forceinline__ void ace_moe_tile_alloc_body(
    int E, int TM, const int* offsets,
    int* tile_expert, int* tile_row0, int* num_tiles) {
    if ((int)threadIdx.x != 0) return;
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

#endif /* ACE_MOE_DEVICE_H */
