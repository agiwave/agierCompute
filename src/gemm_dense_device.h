/**
 * @file gemm_dense_device.h
 * @brief 自研稠密 GEMM 设备端实现（CUDA/HIP 静态编译，供 builtin_gemm 稠密格式使用）
 *
 *   C[M, N] = A[M, K] * B[N, K]^T        （trans_b = 1，权重布局 [N, K]）
 *   C[M, N] = A[M, K] * B[K, N]          （trans_b = 0）
 *   全部行主序，累加 FP32，输出按 T 保存。
 *
 * 设计（对照 rocBLAS 的 Cijk 风格）：
 *   - 块 tile 128x64，K 方向 BK = 32，block = 512 线程（gfx906 为 8 个 wave）；
 *   - 每线程 4x4 个输出，累加器常驻寄存器，K 方向无跨 lane 归约；
 *   - 共享内存双缓冲：算当前 BK 的同时预取下一块，每块只有 1 次块屏障
 *     （原 k_gemm_tile HIP F16 路径是「载入→屏障→计算→屏障」串行）；
 *   - 载入分两条路径：完整 tile（无越界）走 16 字节向量读写；边界 tile 走
 *     带守卫的标量路径，保证任意 M/N/K；
 *   - 计算阶段一次读 8 字节（4 个 K 元素）→ 每个 (行,列) 对做 2 条 dot2；
 *   - FLOAT16 用 gfx906 的 v_dot2_f32_f16（amd_mixed_dot，FP32 累加），
 *     FLOAT32 用普通 FMA。
 *
 * LDS 行尾填充 4 个元素（一行 36 half = 72 字节，8 字节对齐）。
 */
#ifndef ACE_GEMM_DENSE_DEVICE_H
#define ACE_GEMM_DENSE_DEVICE_H

#include "gemv_quant_device.h"

#define ACE_GD_BM 128
#define ACE_GD_BN 64
#define ACE_GD_PAD 4
#define ACE_GD_THREADS 512

/* BK 按元素宽度选择：FLOAT16/FLOAT32 的 LDS 占用不同（F32 是 2 倍） */
template <typename T> struct ace_gd_cfg { static const int BK = 16; };
template <> struct ace_gd_cfg<float> { static const int BK = 16; };
#define ACE_GD_BK (ace_gd_cfg<T>::BK)
#define ACE_GD_LK (ace_gd_cfg<T>::BK + ACE_GD_PAD)
/* 每线程 4 行/4 列，行/列按 4 组均匀铺开（lane 间隔 = 组大小） */
#define ACE_GD_ASTEP (ACE_GD_BM / 4)
#define ACE_GD_BSTEP (ACE_GD_BN / 4)

/* 4 个 T 的向量（FLOAT16 为 8 字节） */
template <typename T>
struct ace_gd_v4 { T x[4]; };

/* 标量转 FP32 */
template <typename T>
__device__ __forceinline__ float ace_gd_f32(T v);

template <>
__device__ __forceinline__ float ace_gd_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ float ace_gd_f32<__half>(__half v) { return __half2float(v); }

/* FP32 结果写回 T */
template <typename T>
__device__ __forceinline__ void ace_gd_store(T* p, float v);

template <>
__device__ __forceinline__ void ace_gd_store<float>(float* p, float v) { *p = v; }

template <>
__device__ __forceinline__ void ace_gd_store<__half>(__half* p, float v) {
    *p = __float2half(v);
}

/* 一对相邻 K 元素的乘加（FLOAT16 走 v_dot2_f32_f16） */
template <typename T>
__device__ __forceinline__ float ace_gd_mac2(const T* a2, const T* b2, float acc) {
    return acc + ace_gd_f32<T>(a2[0]) * ace_gd_f32<T>(b2[0]) +
                 ace_gd_f32<T>(a2[1]) * ace_gd_f32<T>(b2[1]);
}

template <>
__device__ __forceinline__ float ace_gd_mac2<__half>(const __half* a2, const __half* b2,
                                                     float acc) {
    __half2 av = *reinterpret_cast<const __half2*>(a2);
    __half2 bv = *reinterpret_cast<const __half2*>(b2);
    return amd_mixed_dot(av, bv, acc, false);
}

/* 载入一个 BK 阶段到 LDS（完整 tile：16 字节向量读写） */
template <typename T>
__device__ __forceinline__ void ace_gd_load_full(T* dst, int lid,
                                                 const T* src, int gbase, int ldb,
                                                 int nrows, int k0, int trans_b) {
    /* 每行 BK 个元素，按 4 个一组（8 字节）：chunks_per_row = BK/4 */
    const int chunks_per_row = ACE_GD_BK >> 2;
    const int total = nrows * chunks_per_row;
    const int per_thread = total / ACE_GD_THREADS;
    for (int e = 0; e < per_thread; e++) {
        int idx = lid + e * ACE_GD_THREADS;
        int r = idx / chunks_per_row;
        int c4 = idx - r * chunks_per_row;
        int gn = gbase + r;
        int gk = k0 + c4 * 4;
        if (trans_b) {
            const T* s = src + (size_t)gn * (size_t)ldb + gk;
            *(ace_gd_v4<T>*)(dst + r * ACE_GD_LK + c4 * 4) = *(const ace_gd_v4<T>*)s;
        } else {
            const T* s = src + (size_t)gk * (size_t)ldb + gn;
            T* d = dst + r * ACE_GD_LK + c4 * 4;
            for (int i = 0; i < 4; i++) d[i] = s[(size_t)i * (size_t)ldb];
        }
    }
}

/* 载入一个 BK 阶段到 LDS（边界 tile：带守卫的标量路径） */
template <typename T>
__device__ __forceinline__ void ace_gd_load_edge(T* dst, int lid,
                                                 const T* src, int gbase, int ldb,
                                                 int nrows, int limit_n,
                                                 int k0, int K, int trans_b) {
    const int per_row = ACE_GD_BK >> 1;                           /* 32 个 half2 */
    const int total = nrows * per_row;
    const int per_thread = total / ACE_GD_THREADS;
    for (int e = 0; e < per_thread; e++) {
        int idx = lid + e * ACE_GD_THREADS;
        int r = idx / per_row;
        int c2 = idx - r * per_row;
        int gn = gbase + r;
        int gk = k0 + (c2 << 1);
        T v0 = (T)0, v1 = (T)0;
        if (gn < limit_n) {
            if (trans_b) {
                const T* row = src + (size_t)gn * (size_t)ldb;
                if (gk < K) v0 = row[gk];
                if (gk + 1 < K) v1 = row[gk + 1];
            } else {
                if (gk < K) v0 = src[(size_t)gk * (size_t)ldb + gn];
                if (gk + 1 < K) v1 = src[(size_t)(gk + 1) * (size_t)ldb + gn];
            }
        }
        dst[r * ACE_GD_LK + c2 * 2] = v0;
        dst[r * ACE_GD_LK + c2 * 2 + 1] = v1;
    }
}

template <typename T>
__device__ __forceinline__ void ace_gemm_dense_body(
    int M, int N, int K, int trans_b, const T* A, const T* Bm, T* C) {
    const int LK = ACE_GD_LK;
    __shared__ T As[2][ACE_GD_BM * ACE_GD_LK];
    __shared__ T Bs[2][ACE_GD_BN * ACE_GD_LK];

    int lid = (int)threadIdx.x;
    int tx = lid & 15;                    /* N 方向：每线程 4 列 */
    int ty = lid >> 4;                    /* M 方向：每线程 4 行 */
    int bm = (int)blockIdx.y * ACE_GD_BM;
    int bn = (int)blockIdx.x * ACE_GD_BN;

    const int lda = K;
    const int ldb = trans_b ? K : N;
    /* 整 tile 无越界时走向量路径（常见情形） */
    int full = (bm + ACE_GD_BM <= M) && (bn + ACE_GD_BN <= N) && (K % ACE_GD_BK == 0);

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

#define ACE_GD_LOAD(buf, kk0)                                                   \
    do {                                                                        \
        if (full) {                                                             \
            ace_gd_load_full<T>(&As[buf][0], lid, A, bm, lda, ACE_GD_BM, (kk0), trans_b); \
            ace_gd_load_full<T>(&Bs[buf][0], lid, Bm, bn, ldb, ACE_GD_BN, (kk0), trans_b); \
        } else {                                                                \
            ace_gd_load_edge<T>(&As[buf][0], lid, A, bm, lda, ACE_GD_BM, M, (kk0), K, trans_b); \
            ace_gd_load_edge<T>(&Bs[buf][0], lid, Bm, bn, ldb, ACE_GD_BN, N, (kk0), K, trans_b); \
        }                                                                       \
    } while (0)

    ACE_GD_LOAD(0, 0);

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += ACE_GD_BK) {
        __syncthreads();
        int nxt = cur ^ 1;
        if (k0 + ACE_GD_BK < K) ACE_GD_LOAD(nxt, k0 + ACE_GD_BK);

        /* 每线程的 4 行/4 列按 stride 16 取（不是相邻取）：
         * LDS 行距 LK 个 half（18 字），lane 间隔 18 字与 32 个 bank 互质，
         * 16 个 lane 的 8 字节读正好铺满 32 个 bank（无 bank 冲突）。
         * 若改成相邻 4 行，lane 间隔为 4*18=72 字 ≡ 8 (mod 32)，会造成 8 路冲突。 */
        const T* as = &As[cur][0] + ty * LK;
        const T* bs = &Bs[cur][0] + tx * LK;
        #pragma unroll 4
        for (int kk = 0; kk < ACE_GD_BK; kk += 4) {
            ace_gd_v4<T> av[4], bv[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                av[i] = *(const ace_gd_v4<T>*)(as + i * ACE_GD_ASTEP * LK + kk);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                bv[j] = *(const ace_gd_v4<T>*)(bs + j * ACE_GD_BSTEP * LK + kk);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[i][j] = ace_gd_mac2<T>(av[i].x + 0, bv[j].x + 0, acc[i][j]);
                    acc[i][j] = ace_gd_mac2<T>(av[i].x + 2, bv[j].x + 2, acc[i][j]);
                }
        }
        cur = nxt;
    }
#undef ACE_GD_LOAD

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int gm = bm + ty + i * ACE_GD_ASTEP;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int gn = bn + tx + j * ACE_GD_BSTEP;
            if (gn < N) ace_gd_store<T>(&C[(size_t)gm * (size_t)N + gn], acc[i][j]);
        }
    }
}

/* ============================================================================
 * split-K 变体：M 小（prompt chunk 128~512 行）时块数不足以填满 GPU。
 * 把 K 切成 ksplit 段，每段一个 block 写 float 部分和到 scratch
 * （布局 [kslice][M][N]），再由 ace_gemm_dense_reduce_body 归约并转回 T。
 * ============================================================================ */
template <typename T>
__device__ __forceinline__ void ace_gemm_dense_split_body(
    int M, int N, int K, int trans_b, int ksplit, const T* A, const T* Bm,
    float* scratch) {
    const int LK = ACE_GD_LK;
    __shared__ T As[2][ACE_GD_BM * ACE_GD_LK];
    __shared__ T Bs[2][ACE_GD_BN * ACE_GD_LK];

    int lid = (int)threadIdx.x;
    int tx = lid & 15;
    int ty = lid >> 4;
    int bm = (int)blockIdx.y * ACE_GD_BM;
    int bn = (int)blockIdx.x * ACE_GD_BN;
    int ks = (int)blockIdx.z;
    if (ks >= ksplit) return;

    const int lda = K;
    const int ldb = trans_b ? K : N;
    const int BK = ACE_GD_BK;

    int per = (K + ksplit - 1) / ksplit;
    per = ((per + BK - 1) / BK) * BK;
    int k_lo = ks * per;
    int k_hi = k_lo + per;
    if (k_hi > K) k_hi = K;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    int full = (bm + ACE_GD_BM <= M) && (bn + ACE_GD_BN <= N) &&
               ((k_hi - k_lo) % BK == 0);

#define ACE_GD_SPLIT_LOAD(buf, kk0)                                             \
    do {                                                                        \
        if (full) {                                                             \
            ace_gd_load_full<T>(&As[buf][0], lid, A, bm, lda, ACE_GD_BM, (kk0), trans_b); \
            ace_gd_load_full<T>(&Bs[buf][0], lid, Bm, bn, ldb, ACE_GD_BN, (kk0), trans_b); \
        } else {                                                                \
            ace_gd_load_edge<T>(&As[buf][0], lid, A, bm, lda, ACE_GD_BM, M, (kk0), K, trans_b); \
            ace_gd_load_edge<T>(&Bs[buf][0], lid, Bm, bn, ldb, ACE_GD_BN, N, (kk0), K, trans_b); \
        }                                                                       \
    } while (0)

    if (k_lo < k_hi) ACE_GD_SPLIT_LOAD(0, k_lo);

    int cur = 0;
    for (int k0 = k_lo; k0 < k_hi; k0 += BK) {
        __syncthreads();
        int nxt = cur ^ 1;
        if (k0 + BK < k_hi) ACE_GD_SPLIT_LOAD(nxt, k0 + BK);

        const T* as = &As[cur][0] + ty * LK;
        const T* bs = &Bs[cur][0] + tx * LK;
        #pragma unroll 4
        for (int kk = 0; kk < BK; kk += 4) {
            ace_gd_v4<T> av[4], bv[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                av[i] = *(const ace_gd_v4<T>*)(as + i * ACE_GD_ASTEP * LK + kk);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                bv[j] = *(const ace_gd_v4<T>*)(bs + j * ACE_GD_BSTEP * LK + kk);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[i][j] = ace_gd_mac2<T>(av[i].x + 0, bv[j].x + 0, acc[i][j]);
                    acc[i][j] = ace_gd_mac2<T>(av[i].x + 2, bv[j].x + 2, acc[i][j]);
                }
        }
        cur = nxt;
    }
#undef ACE_GD_SPLIT_LOAD

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int gm = bm + ty + i * ACE_GD_ASTEP;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int gn = bn + tx + j * ACE_GD_BSTEP;
            if (gn < N) scratch[((size_t)ks * M + gm) * N + gn] = acc[i][j];
        }
    }
}

template <typename T>
__device__ __forceinline__ void ace_gemm_dense_reduce_body(
    int M, int N, int ksplit, const float* scratch, T* C) {
    size_t total = (size_t)M * (size_t)N;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
         idx < total; idx += stride) {
        float s = 0.0f;
        for (int k = 0; k < ksplit; k++) s += scratch[(size_t)k * total + idx];
        ace_gd_store<T>(&C[idx], s);
    }
}

#endif /* ACE_GEMM_DENSE_DEVICE_H */
