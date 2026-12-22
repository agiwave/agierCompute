/**
 * @file attention_flash_device.h
 * @brief 融合式（flash）GQA+int8-KV 注意力设备端模板（CUDA/HIP 共用）
 *
 * 对应 docs/ATTN_FLASH_DESIGN.md：
 *   - 一个 block =（M tile 32 行 token × 最多 4 个 q head = 128 行）× 一个
 *     KV head；KV 方向按 nsplit 分片，每片写部分 (mx, den, acc[D]) 到
 *     scratch[split][M*H][D+2]，末尾由既有 builtin_attention_combine_* 合并。
 *   - block = 512 线程（gfx906 wave64 为 8 个 wave）：
 *       tx = threadIdx.x & 15（16 组，负责列/KV token 方向）
 *       ty = threadIdx.x >> 4（32 组，负责行/query token 方向）
 *     每线程负责 4 行（r = ty + i*32）：
 *       分数 S 阶段：每行 2 个 KV 列（c = tx + j*16），共 4x2 个分数；
 *       在线 softmax：跨 16 个 lane（tx 组）用 xor shuffle 做 tile 内 max/sum
 *         归约，每个 KV tile 只归约一次；
 *       PV 阶段：每行 8 个 D 列（d = tx + j*16），acc[4][8] 常驻寄存器。
 *   - LDS（D<=128 时约 58 KB，一档）：Q 128x132 half、K 32x132 half、
 *     Vt 128x34 half（V 转置，供 dot2 相邻取值）、P 128x34 half。
 *   - 计算用 half2 + FP32 累加（HIP 走 v_dot2_f32_f16 / amd_mixed_dot），
 *     与既有 fp16 分数 GEMM 路径精度一致。
 *   - 中间结果 S / P 全部留在寄存器与 LDS，不落显存。
 */
#ifndef ACE_ATTENTION_FLASH_DEVICE_H
#define ACE_ATTENTION_FLASH_DEVICE_H

#include "gemv_quant_device.h"

#if defined(__HIP__) || defined(__HIPCC__)
#define ACE_FA_DOT2(a, b, c) amd_mixed_dot((a), (b), (c), false)
#define ACE_FA_SHFL_XOR(v, m) __shfl_xor((v), (m))
#else
__device__ __forceinline__ float ace_fa_dot2f(__half2 a, __half2 b, float c) {
    float2 af = __half22float2(a);
    float2 bf = __half22float2(b);
    return c + af.x * bf.x + af.y * bf.y;
}
#define ACE_FA_DOT2(a, b, c) ace_fa_dot2f((a), (b), (c))
#define ACE_FA_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#endif

#define ACE_FA_BQ 32
#define ACE_FA_BK 32
#define ACE_FA_HW 4
#define ACE_FA_R (ACE_FA_BQ * ACE_FA_HW)   /* 128 行 */
#define ACE_FA_LQ 132                      /* Q/K 行距（half），8 字节对齐 */
#define ACE_FA_LV 34                       /* Vt/P 行距（half），4 字节对齐 + 无冲突 */
#define ACE_FA_LP 34
#define ACE_FA_THREADS 512
#define ACE_FA_NEG (-1.0e30f)

/* 一个 block 需要的 LDS 总量（half 个数）：CUDA 侧要用它申请动态共享内存
 * （sm_86 静态 LDS 上限 48 KB，而这里要约 58 KB）。 */
#define ACE_FA_SMEM_HALVES \
    (ACE_FA_R * ACE_FA_LQ + ACE_FA_BK * ACE_FA_LQ + \
     128 * ACE_FA_LV + ACE_FA_R * ACE_FA_LP)

/* ---- Q 载入辅助：8 元素 → 8 个 half（16 字节对齐时走向量读） ---- */
__device__ __forceinline__ void ace_fa_store_h8(__half* dst, const __half hv[8]) {
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(&hv[0]);
    *reinterpret_cast<uint2*>(dst + 4) = *reinterpret_cast<const uint2*>(&hv[4]);
}

__device__ __forceinline__ void ace_fa_load_q8(const __half* src, int cnt, __half* dst) {
    __half hv[8];
    if (cnt == 8 && (((size_t)src) & 15u) == 0u) {
        uint4 raw = *reinterpret_cast<const uint4*>(src);
        union { uint2 u; __half h[4]; } a, b;
        a.u = make_uint2(raw.x, raw.y);
        b.u = make_uint2(raw.z, raw.w);
        hv[0] = a.h[0]; hv[1] = a.h[1]; hv[2] = a.h[2]; hv[3] = a.h[3];
        hv[4] = b.h[0]; hv[5] = b.h[1]; hv[6] = b.h[2]; hv[7] = b.h[3];
    } else {
        #pragma unroll
        for (int i = 0; i < 8; i++)
            hv[i] = (i < cnt) ? src[i] : __float2half(0.0f);
    }
    ace_fa_store_h8(dst, hv);
}

__device__ __forceinline__ void ace_fa_load_q8(const ace_bf16_t* src, int cnt, __half* dst) {
    __half hv[8];
    if (cnt == 8 && (((size_t)src) & 15u) == 0u) {
        uint4 raw = *reinterpret_cast<const uint4*>(src);
        unsigned int w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned int lo = w[i] & 0xffffu, hi = w[i] >> 16;
            hv[2 * i] = __float2half(__uint_as_float(lo << 16));
            hv[2 * i + 1] = __float2half(__uint_as_float(hi << 16));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; i++)
            hv[i] = (i < cnt) ? __float2half(ace_to_f32(src[i])) : __float2half(0.0f);
    }
    ace_fa_store_h8(dst, hv);
}

__device__ __forceinline__ void ace_fa_load_q8(const float* src, int cnt, __half* dst) {
    __half hv[8];
    if (cnt == 8 && (((size_t)src) & 15u) == 0u) {
        float4 a = *reinterpret_cast<const float4*>(src);
        float4 b = *reinterpret_cast<const float4*>(src + 4);
        hv[0] = __float2half(a.x); hv[1] = __float2half(a.y);
        hv[2] = __float2half(a.z); hv[3] = __float2half(a.w);
        hv[4] = __float2half(b.x); hv[5] = __float2half(b.y);
        hv[6] = __float2half(b.z); hv[7] = __float2half(b.w);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; i++)
            hv[i] = (i < cnt) ? __float2half(src[i]) : __float2half(0.0f);
    }
    ace_fa_store_h8(dst, hv);
}

template <typename T>
__device__ __forceinline__ void ace_attention_flash_body(
    int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
    const T* Q, const signed char* Kq, const signed char* Vq,
    const float* Ksc, const float* Vsc, float* scratch, int nsplit,
    char* smem = 0) {
#if defined(ACE_FA_DYNAMIC_SMEM)
    /* CUDA：LDS 由调用方按 ACE_FA_SMEM_BYTES 申请（见 cuda_builtin_attention.cu），
     * 四段依次排布，与下面静态版本的顺序/大小一致。 */
    __half* qs = (__half*)smem;
    __half* ks = qs + ACE_FA_R * ACE_FA_LQ;
    __half* vt = ks + ACE_FA_BK * ACE_FA_LQ;
    __half* ps = vt + 128 * ACE_FA_LV;
#else
    __shared__ __half qs[ACE_FA_R * ACE_FA_LQ];
    __shared__ __half ks[ACE_FA_BK * ACE_FA_LQ];
    __shared__ __half vt[128 * ACE_FA_LV];
    __shared__ __half ps[ACE_FA_R * ACE_FA_LP];
#endif

    int lid = (int)threadIdx.x;
    int tx = lid & 15;
    int ty = lid >> 4;

    int gq = H / Hkv;
    int ngroups = (gq + ACE_FA_HW - 1) / ACE_FA_HW;
    int gidx = (int)blockIdx.x;
    int split = (int)blockIdx.y;

    int group = gidx % ngroups;
    int tmp = gidx / ngroups;
    int hk = tmp % Hkv;
    int mt = tmp / Hkv;
    int m0 = mt * ACE_FA_BQ;
    int h0 = hk * gq + group * ACE_FA_HW;
    int hw = gq - group * ACE_FA_HW;
    if (hw > ACE_FA_HW) hw = ACE_FA_HW;
    if (hw < 0) hw = 0;
    int tcnt = M - m0;
    if (tcnt > ACE_FA_BQ) tcnt = ACE_FA_BQ;
    if (tcnt < 0) tcnt = 0;

    /* 整个 block 需要覆盖的 KV 区间：token tile 首行 lo 取最小、末行 hi 取最大 */
    int cur0 = N - M + m0;
    int cur1 = cur0 + (tcnt > 0 ? tcnt - 1 : 0);
    int lo_min = 0;
    if (winsz > 0) {
        lo_min = cur0 - winsz + 1;
        if (lo_min < 0) lo_min = 0;
    }
    int hi_max = N;
    if (causal && cur1 + 1 < hi_max) hi_max = cur1 + 1;
    if (hi_max < lo_min) hi_max = lo_min;

    int len = hi_max - lo_min;
    int chunk = (len > 0) ? ((len + nsplit - 1) / nsplit) : 0;
    int slo = lo_min + split * chunk;
    int shi = slo + chunk;
    if (slo > hi_max) slo = hi_max;
    if (shi > hi_max) shi = hi_max;
    if (shi < slo) shi = slo;

    /* ---- 载入 Q tile → LDS（half，行距 132，d>=D 及无效行补 0）----
     * 512 线程 = 32 行 × 16 段（每段 8 元素）；4 轮覆盖 128 行。
     * 同一 wave 内 16 lane 读同一行的连续 256 字节，向量化、合并访问。 */
    {
        int lane16 = lid & 15;
        int d0 = lane16 * 8;
        int row0 = lid >> 4;
        __half zero8[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) zero8[i] = __float2half(0.0f);
        for (int rr = 0; rr < 4; rr++) {
            int row = row0 + rr * 32;
            int h_loc = row >> 5;
            int t = row & 31;
            int mq = m0 + t;
            int hq = h0 + h_loc;
            bool rvalid = (h_loc < hw) && (mq < M) && (hq < H) && (d0 < D);
            __half* dst = qs + row * ACE_FA_LQ + d0;
            if (rvalid) {
                int cnt = D - d0;
                if (cnt > 8) cnt = 8;
                const T* src = Q + ((size_t)mq * H + hq) * D + d0;
                ace_fa_load_q8(src, cnt, dst);
            } else {
                ace_fa_store_h8(dst, zero8);
            }
        }
    }

    /* ---- 每线程 4 行的在线 softmax 状态与 PV 累加器 ---- */
    int m = m0 + ty;
    int row_valid = (ty < tcnt) && (m < M);
    int row_lo = 0, row_hi = 0, row_bidx = 0;
    if (row_valid) {
        int cur = N - M + m;
        row_hi = N;
        if (causal && cur + 1 < row_hi) row_hi = cur + 1;
        if (winsz > 0) {
            int wl = cur - winsz + 1;
            if (wl > row_lo) row_lo = wl;
        }
        if (row_lo < 0) row_lo = 0;
        if (row_hi < row_lo) row_hi = row_lo;
        row_bidx = m * H;
    }

    float mx[4], den[4], acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        mx[i] = ACE_FA_NEG;
        den[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    }

    for (int kt0 = slo; kt0 < shi; kt0 += ACE_FA_BK) {
        /* ---- 载入 K tile → LDS（half，行距 132）
         * 512 线程 = 32 token × 16 段，每线程 8 个元素：一次 8 字节全局读
         * + 一次 scale 读，两次 8 字节 LDS 写。 ---- */
        {
            int nl = lid >> 4;
            int d0 = (lid & 15) * 8;
            int n = kt0 + nl;
            __half hv[8];
            if (n < shi && d0 < D) {
                size_t b = (size_t)n * Hkv + hk;
                int cnt = D - d0;
                if (cnt > 8) cnt = 8;
                float sc = Ksc[b];
                const signed char* src = Kq + b * D + d0;
                if (cnt == 8 && ((D & 7) == 0)) {
                    uint2 raw = *reinterpret_cast<const uint2*>(src);
                    int b0 = (int)(raw.x & 0xffu), b1 = (int)((raw.x >> 8) & 0xffu);
                    int b2 = (int)((raw.x >> 16) & 0xffu), b3 = (int)((raw.x >> 24) & 0xffu);
                    int b4 = (int)(raw.y & 0xffu), b5 = (int)((raw.y >> 8) & 0xffu);
                    int b6 = (int)((raw.y >> 16) & 0xffu), b7 = (int)((raw.y >> 24) & 0xffu);
                    if (b0 >= 128) b0 -= 256; if (b1 >= 128) b1 -= 256;
                    if (b2 >= 128) b2 -= 256; if (b3 >= 128) b3 -= 256;
                    if (b4 >= 128) b4 -= 256; if (b5 >= 128) b5 -= 256;
                    if (b6 >= 128) b6 -= 256; if (b7 >= 128) b7 -= 256;
                    hv[0] = __float2half((float)b0 * sc); hv[1] = __float2half((float)b1 * sc);
                    hv[2] = __float2half((float)b2 * sc); hv[3] = __float2half((float)b3 * sc);
                    hv[4] = __float2half((float)b4 * sc); hv[5] = __float2half((float)b5 * sc);
                    hv[6] = __float2half((float)b6 * sc); hv[7] = __float2half((float)b7 * sc);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; i++)
                        hv[i] = (i < cnt) ? __float2half((float)src[i] * sc)
                                          : __float2half(0.0f);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; i++) hv[i] = __float2half(0.0f);
            }
            __half* dst = ks + nl * ACE_FA_LQ + d0;
            *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(&hv[0]);
            *reinterpret_cast<uint2*>(dst + 4) = *reinterpret_cast<const uint2*>(&hv[4]);
        }
        /* ---- 载入 V tile 并转置 → Vt[d][nl]（行距 34） ---- */
        {
            int nl = lid >> 4;
            int d0 = (lid & 15) * 8;
            int n = kt0 + nl;
            __half hv[8];
            if (n < shi && d0 < D) {
                size_t b = (size_t)n * Hkv + hk;
                int cnt = D - d0;
                if (cnt > 8) cnt = 8;
                float sc = Vsc[b];
                const signed char* src = Vq + b * D + d0;
                if (cnt == 8 && ((D & 7) == 0)) {
                    uint2 raw = *reinterpret_cast<const uint2*>(src);
                    int b0 = (int)(raw.x & 0xffu), b1 = (int)((raw.x >> 8) & 0xffu);
                    int b2 = (int)((raw.x >> 16) & 0xffu), b3 = (int)((raw.x >> 24) & 0xffu);
                    int b4 = (int)(raw.y & 0xffu), b5 = (int)((raw.y >> 8) & 0xffu);
                    int b6 = (int)((raw.y >> 16) & 0xffu), b7 = (int)((raw.y >> 24) & 0xffu);
                    if (b0 >= 128) b0 -= 256; if (b1 >= 128) b1 -= 256;
                    if (b2 >= 128) b2 -= 256; if (b3 >= 128) b3 -= 256;
                    if (b4 >= 128) b4 -= 256; if (b5 >= 128) b5 -= 256;
                    if (b6 >= 128) b6 -= 256; if (b7 >= 128) b7 -= 256;
                    hv[0] = __float2half((float)b0 * sc); hv[1] = __float2half((float)b1 * sc);
                    hv[2] = __float2half((float)b2 * sc); hv[3] = __float2half((float)b3 * sc);
                    hv[4] = __float2half((float)b4 * sc); hv[5] = __float2half((float)b5 * sc);
                    hv[6] = __float2half((float)b6 * sc); hv[7] = __float2half((float)b7 * sc);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; i++)
                        hv[i] = (i < cnt) ? __float2half((float)src[i] * sc)
                                          : __float2half(0.0f);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; i++) hv[i] = __float2half(0.0f);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) vt[(d0 + i) * ACE_FA_LV + nl] = hv[i];
        }
        __syncthreads();

        /* ---- S = Q · K^T：每线程 4 行 × 2 列（c = tx + j*16） ---- */
        float s[4][2];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            s[i][0] = 0.0f;
            s[i][1] = 0.0f;
        }
        {
            const __half* qrow[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) qrow[i] = qs + (ty + i * 32) * ACE_FA_LQ;
            const __half* krow0 = ks + (tx) * ACE_FA_LQ;
            const __half* krow1 = ks + (tx + 16) * ACE_FA_LQ;
            for (int k = 0; k < D; k += 4) {
                __half2 k00 = *reinterpret_cast<const __half2*>(krow0 + k);
                __half2 k01 = *reinterpret_cast<const __half2*>(krow0 + k + 2);
                __half2 k10 = *reinterpret_cast<const __half2*>(krow1 + k);
                __half2 k11 = *reinterpret_cast<const __half2*>(krow1 + k + 2);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    __half2 q0 = *reinterpret_cast<const __half2*>(qrow[i] + k);
                    __half2 q1 = *reinterpret_cast<const __half2*>(qrow[i] + k + 2);
                    s[i][0] = ACE_FA_DOT2(q0, k00, s[i][0]);
                    s[i][0] = ACE_FA_DOT2(q1, k01, s[i][0]);
                    s[i][1] = ACE_FA_DOT2(q0, k10, s[i][1]);
                    s[i][1] = ACE_FA_DOT2(q1, k11, s[i][1]);
                }
            }
        }

        /* ---- 在线 softmax（每 KV tile 一次跨 16 lane 归约） + 写 P 到 LDS ---- */
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int n0 = kt0 + tx;
            int n1 = kt0 + tx + 16;
            bool ok0 = row_valid && (n0 >= row_lo) && (n0 < row_hi) && (n0 < shi);
            bool ok1 = row_valid && (n1 >= row_lo) && (n1 < row_hi) && (n1 < shi);
            float sv0 = ok0 ? s[i][0] * scale : ACE_FA_NEG;
            float sv1 = ok1 ? s[i][1] * scale : ACE_FA_NEG;
            float tmax = fmaxf(sv0, sv1);
            tmax = fmaxf(tmax, ACE_FA_SHFL_XOR(tmax, 8));
            tmax = fmaxf(tmax, ACE_FA_SHFL_XOR(tmax, 4));
            tmax = fmaxf(tmax, ACE_FA_SHFL_XOR(tmax, 2));
            tmax = fmaxf(tmax, ACE_FA_SHFL_XOR(tmax, 1));
            float nmx = fmaxf(mx[i], tmax);
            float a = (mx[i] > ACE_FA_NEG * 0.5f) ? __expf(mx[i] - nmx) : 0.0f;
            float p0 = ok0 ? __expf(sv0 - nmx) : 0.0f;
            float p1 = ok1 ? __expf(sv1 - nmx) : 0.0f;
            float tsum = p0 + p1;
            tsum += ACE_FA_SHFL_XOR(tsum, 8);
            tsum += ACE_FA_SHFL_XOR(tsum, 4);
            tsum += ACE_FA_SHFL_XOR(tsum, 2);
            tsum += ACE_FA_SHFL_XOR(tsum, 1);
            den[i] = den[i] * a + tsum;
            mx[i] = nmx;
            #pragma unroll
            for (int j = 0; j < 8; j++) acc[i][j] *= a;
            int r = ty + i * 32;
            ps[r * ACE_FA_LP + tx] = __float2half(p0);
            ps[r * ACE_FA_LP + tx + 16] = __float2half(p1);
        }
        /* ps 仅被写它的同一线程在 PV 中读取，无需跨线程同步。 */

        /* ---- PV：acc[i][j] += sum_kk P[r][kk] * V[kk][d] ---- */
        {
            const __half* prow[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) prow[i] = ps + (ty + i * 32) * ACE_FA_LP;
            const __half* vrow[8];
            #pragma unroll
            for (int j = 0; j < 8; j++) vrow[j] = vt + (tx + j * 16) * ACE_FA_LV;
            #pragma unroll 4
            for (int kk = 0; kk < ACE_FA_BK; kk += 2) {
                __half2 pv[4];
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    pv[i] = *reinterpret_cast<const __half2*>(prow[i] + kk);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    __half2 vv = *reinterpret_cast<const __half2*>(vrow[j] + kk);
                    #pragma unroll
                    for (int i = 0; i < 4; i++)
                        acc[i][j] = ACE_FA_DOT2(pv[i], vv, acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    /* ---- 写部分在线 softmax 状态到 scratch[split][M*H][D+2] ---- */
    if (row_valid) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            if (i < hw) {
                size_t sb = ((size_t)split * (size_t)(M * H) +
                             (size_t)(row_bidx + h0 + i)) * (size_t)(D + 2);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    int d = tx + j * 16;
                    if (d < D) scratch[sb + d] = acc[i][j];
                }
                if (tx == 0) {
                    scratch[sb + D] = mx[i];
                    scratch[sb + D + 1] = den[i];
                }
            }
        }
    }
}

#endif /* ACE_ATTENTION_FLASH_DEVICE_H */
