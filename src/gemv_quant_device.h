/**
 * @file gemv_quant_device.h
 * @brief CUDA/HIP 共用的内置量化 GEMV 设备端模板实现
 *
 * 由 cuda_builtin_gemv.cu 与 hip_builtin_gemv.cpp 在构建期静态编译为
 * fatbin / hsaco 并嵌入后端库，运行时不经过 NVRTC / HIPRTC。
 *
 * 几何与访存布局：
 *   - 每个 wave 处理 4 行输出（batch 路径 2 行），lane 负责 K 维上 8 元素分块
 *     c = lane, lane + wave, ...；x 的 8 元素块只加载一次、被 4 行共享。
 *   - 权重按格式做 8 元素向量化解码（Q4_K/Q5_K 一次 uint4+uint2 加载，
 *     Q6_K/Q4_0/Q8_0 用非对齐 32 位拼字），块缩放/最小值在寄存器内线性化
 *     w = A*q + C。
 *   - wave 内用 shuffle 归约，无共享内存、无块屏障（Q8_PACKED 每 block 一行，
 *     用共享内存做块内归约）。
 *   - K 末尾不足 8 元素的尾部由 lane 0 标量解码补齐。
 *
 * 逐元素解码语义与 src/ace_gemv_dsl.h 完全一致（Q4_K/Q5_K/Q6_K/Q4_0/Q8_0）。
 */
#ifndef ACE_GEMV_QUANT_DEVICE_H
#define ACE_GEMV_QUANT_DEVICE_H

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
typedef __hip_bfloat16 ace_bf16_t;
#define ACE_SHDN(v, d) __shfl_down((v), (d))
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
typedef __nv_bfloat16 ace_bf16_t;
#define ACE_SHDN(v, d) __shfl_down_sync(0xffffffffu, (v), (d))
#endif

/* ---- 类型转换 ---- */
__device__ __forceinline__ float ace_to_f32(float v) { return v; }
__device__ __forceinline__ float ace_to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float ace_to_f32(ace_bf16_t v) { return __bfloat162float(v); }

__device__ __forceinline__ void ace_store_f32(float* p, float v) { *p = v; }
__device__ __forceinline__ void ace_store_f32(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void ace_store_f32(ace_bf16_t* p, float v) {
    *p = __float2bfloat16(v);
}

__device__ __forceinline__ float ace_f16bits_to_f32(unsigned short u) {
    union { unsigned short u; __half h; } c;
    c.u = u;
    return __half2float(c.h);
}

__device__ __forceinline__ float ace_bf16bits_to_f32(unsigned short u) {
    return __uint_as_float(((unsigned int)u) << 16);
}

/* ---- 字节/半精度读取（与 DSL 的 _acegByteAt / _acegHalfAt 一致） ---- */
__device__ __forceinline__ int ace_byte_at(const unsigned int* w, int off) {
    return (int)((w[off >> 2] >> ((off & 3) * 8)) & 255u);
}

/* 编译期架构宏检测 wavefront 大小（hipcc 下 __AMDGCN_WAVEFRONT_SIZE 未定义）。
 * 必须在 device 编译路径使用；host 路径回退到 32。 */
#define ACE_WAVEFRONT_SIZE_DEFAULT 32
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx900__) || defined(__gfx902__) || defined(__gfx904__) || \
    defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || \
    defined(__gfx90c__) || defined(__gfx1010__) || defined(__gfx1012__) || \
    defined(__gfx1030__) || defined(__gfx1100__) || defined(__gfx1102__)
#define ACE_WAVEFRONT_SIZE 64
#else
#define ACE_WAVEFRONT_SIZE 32
#endif
#else
#define ACE_WAVEFRONT_SIZE 32
#endif

__device__ __forceinline__ float ace_half_at(const unsigned int* w, int off) {
    unsigned int h = (unsigned int)(ace_byte_at(w, off) | (ace_byte_at(w, off + 1) << 8));
    return ace_f16bits_to_f32((unsigned short)h);
}

/* 非对齐 32 位字读取：safe_last 时按字节拼装，避免越过权重缓冲区末尾。 */
__device__ __forceinline__ unsigned int ace_ldw_unaligned(const unsigned int* w, int boff,
                                                          bool safe_last) {
    int wi = boff >> 2;
    int sh = (boff & 3) * 8;
    if (sh == 0) return w[wi];
    unsigned int lo = w[wi];
    unsigned int hi = 0u;
    if (safe_last) {
        int nb = sh >> 3;
        int bo = boff + 4 - (boff & 3);
        if (nb > 0) hi |= (unsigned int)ace_byte_at(w, bo);
        if (nb > 1) hi |= ((unsigned int)ace_byte_at(w, bo + 1)) << 8;
        if (nb > 2) hi |= ((unsigned int)ace_byte_at(w, bo + 2)) << 16;
    } else {
        hi = w[wi + 1];
    }
    return (lo >> sh) | (hi << (32 - sh));
}

/* ---- x 的 8 元素向量加载 ---- */
template <typename T>
struct AceXLoader {
    static __device__ __forceinline__ void load(const T* p, int k0, float* x) {
        for (int i = 0; i < 8; i++) x[i] = ace_to_f32(p[k0 + i]);
    }
};

template <>
struct AceXLoader<float> {
    static __device__ __forceinline__ void load(const float* p, int k0, float* x) {
        const float* q = p + k0;
        if ((((size_t)q) & 15u) == 0u) {
            const float4* v = (const float4*)q;
            float4 a = v[0], b = v[1];
            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
            x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        } else {
            for (int i = 0; i < 8; i++) x[i] = q[i];
        }
    }
};

template <>
struct AceXLoader<__half> {
    static __device__ __forceinline__ void load(const __half* p, int k0, float* x) {
        const __half* q = p + k0;
        if ((((size_t)q) & 15u) == 0u) {
            const __half2* v = (const __half2*)q;
            __half2 a = v[0], b = v[1], c = v[2], d = v[3];
            x[0] = __half2float(a.x); x[1] = __half2float(a.y);
            x[2] = __half2float(b.x); x[3] = __half2float(b.y);
            x[4] = __half2float(c.x); x[5] = __half2float(c.y);
            x[6] = __half2float(d.x); x[7] = __half2float(d.y);
        } else {
            for (int i = 0; i < 8; i++) x[i] = __half2float(q[i]);
        }
    }
};

template <>
struct AceXLoader<ace_bf16_t> {
    static __device__ __forceinline__ void load(const ace_bf16_t* p, int k0, float* x) {
        const ace_bf16_t* q = p + k0;
        if ((((size_t)q) & 15u) == 0u) {
            uint4 v = *((const uint4*)q);
            x[0] = ace_bf16bits_to_f32((unsigned short)(v.x & 0xFFFFu));
            x[1] = ace_bf16bits_to_f32((unsigned short)(v.x >> 16));
            x[2] = ace_bf16bits_to_f32((unsigned short)(v.y & 0xFFFFu));
            x[3] = ace_bf16bits_to_f32((unsigned short)(v.y >> 16));
            x[4] = ace_bf16bits_to_f32((unsigned short)(v.z & 0xFFFFu));
            x[5] = ace_bf16bits_to_f32((unsigned short)(v.z >> 16));
            x[6] = ace_bf16bits_to_f32((unsigned short)(v.w & 0xFFFFu));
            x[7] = ace_bf16bits_to_f32((unsigned short)(v.w >> 16));
        } else {
            for (int i = 0; i < 8; i++) x[i] = ace_to_f32(q[i]);
        }
    }
};

/* ---- 权重格式策略：load8 / ext4 / tail ---- */
struct AceFmtQ4K {
    static __device__ __forceinline__ void load8(const unsigned int* wq, int row, int N, int K,
                                                 int k0, float& A, float& C,
                                                 unsigned int& w0, unsigned int& w1,
                                                 unsigned int& h0, unsigned int& h1,
                                                 int& p0, int& p1) {
        (void)N;
        int nb = (K + 255) >> 8;
        int b = k0 >> 8;
        int kk = k0 & 255;
        int j = kk >> 5;
        const unsigned int* bp = wq + (row * nb + b) * 36;
        uint4 hd = *((const uint4*)bp);
        unsigned int dd = hd.x, s0 = hd.y, s1 = hd.z, s2 = hd.w;
        int sc, mn;
        if (j < 4) {
            sc = (int)((s0 >> (j * 8)) & 63u);
            mn = (int)((s1 >> (j * 8)) & 63u);
        } else {
            int j4 = j - 4;
            int sj = (int)((s2 >> (j4 * 8)) & 255u);
            int sm = (int)((s0 >> (j4 * 8)) & 255u);
            int sp = (int)((s1 >> (j4 * 8)) & 255u);
            sc = (sj & 15) | ((sm >> 6) << 4);
            mn = (sj >> 4) | ((sp >> 6) << 4);
        }
        A = ace_f16bits_to_f32((unsigned short)(dd & 0xFFFFu)) * (float)sc;
        C = -ace_f16bits_to_f32((unsigned short)(dd >> 16)) * (float)mn;
        int g = kk >> 6;
        int l0 = kk & 31;
        const uint2* wp = (const uint2*)(bp + 4 + 8 * g + (l0 >> 2));
        uint2 w2 = *wp;
        w0 = w2.x;
        w1 = w2.y;
        h0 = 0u;
        h1 = 0u;
        p0 = (j & 1) ? 4 : 0;
        p1 = 0;
    }
    static __device__ __forceinline__ void ext4(int& q0, int& q1, int& q2, int& q3,
                                                unsigned int w, unsigned int h,
                                                int p0, int p1) {
        (void)h; (void)p1;
        q0 = (int)((w >> (p0 + 0)) & 15u);
        q1 = (int)((w >> (p0 + 8)) & 15u);
        q2 = (int)((w >> (p0 + 16)) & 15u);
        q3 = (int)((w >> (p0 + 24)) & 15u);
    }
    static __device__ __forceinline__ float tail(const unsigned int* wq, int row, int K, int k) {
        int nb = (K + 255) >> 8;
        int b = k >> 8;
        int kk = k & 255;
        int base = (row * nb + b) * 144;
        int j = kk >> 5;
        int sc, mn;
        if (j < 4) {
            sc = ace_byte_at(wq, base + 4 + j) & 63;
            mn = ace_byte_at(wq, base + 8 + j) & 63;
        } else {
            sc = (ace_byte_at(wq, base + 8 + j) & 15) |
                 ((ace_byte_at(wq, base + j) >> 6) << 4);
            mn = (ace_byte_at(wq, base + 8 + j) >> 4) |
                 ((ace_byte_at(wq, base + 4 + j) >> 6) << 4);
        }
        int g = kk >> 6;
        int l = kk & 31;
        int q = ace_byte_at(wq, base + 16 + 32 * g + l);
        q = (j & 1) ? (q >> 4) : (q & 15);
        return ace_half_at(wq, base) * (float)sc * (float)q
             - ace_half_at(wq, base + 2) * (float)mn;
    }
};

struct AceFmtQ5K {
    static __device__ __forceinline__ void load8(const unsigned int* wq, int row, int N, int K,
                                                 int k0, float& A, float& C,
                                                 unsigned int& w0, unsigned int& w1,
                                                 unsigned int& h0, unsigned int& h1,
                                                 int& p0, int& p1) {
        (void)N;
        int nb = (K + 255) >> 8;
        int b = k0 >> 8;
        int kk = k0 & 255;
        int j = kk >> 5;
        const unsigned int* bp = wq + (row * nb + b) * 44;
        uint4 hd = *((const uint4*)bp);
        unsigned int dd = hd.x, s0 = hd.y, s1 = hd.z, s2 = hd.w;
        int sc, mn;
        if (j < 4) {
            sc = (int)((s0 >> (j * 8)) & 63u);
            mn = (int)((s1 >> (j * 8)) & 63u);
        } else {
            int j4 = j - 4;
            int sj = (int)((s2 >> (j4 * 8)) & 255u);
            int sm = (int)((s0 >> (j4 * 8)) & 255u);
            int sp = (int)((s1 >> (j4 * 8)) & 255u);
            sc = (sj & 15) | ((sm >> 6) << 4);
            mn = (sj >> 4) | ((sp >> 6) << 4);
        }
        A = ace_f16bits_to_f32((unsigned short)(dd & 0xFFFFu)) * (float)sc;
        C = -ace_f16bits_to_f32((unsigned short)(dd >> 16)) * (float)mn;
        int g = kk >> 6;
        int l0 = kk & 31;
        uint2 w2 = *((const uint2*)(bp + 12 + 8 * g + (l0 >> 2)));
        uint2 h2 = *((const uint2*)(bp + 4 + (l0 >> 2)));
        w0 = w2.x;
        w1 = w2.y;
        h0 = h2.x;
        h1 = h2.y;
        p0 = (j & 1) ? 4 : 0;
        p1 = 2 * g + (j & 1);
    }
    static __device__ __forceinline__ void ext4(int& q0, int& q1, int& q2, int& q3,
                                                unsigned int w, unsigned int h,
                                                int p0, int p1) {
        q0 = (int)((w >> (p0 + 0)) & 15u) + 16 * (int)((h >> (p1 + 0)) & 1u);
        q1 = (int)((w >> (p0 + 8)) & 15u) + 16 * (int)((h >> (p1 + 8)) & 1u);
        q2 = (int)((w >> (p0 + 16)) & 15u) + 16 * (int)((h >> (p1 + 16)) & 1u);
        q3 = (int)((w >> (p0 + 24)) & 15u) + 16 * (int)((h >> (p1 + 24)) & 1u);
    }
    static __device__ __forceinline__ float tail(const unsigned int* wq, int row, int K, int k) {
        int nb = (K + 255) >> 8;
        int b = k >> 8;
        int kk = k & 255;
        int bb = (row * nb + b) * 176;
        int j = kk >> 5;
        int sc, mn;
        if (j < 4) {
            sc = ace_byte_at(wq, bb + 4 + j) & 63;
            mn = ace_byte_at(wq, bb + 8 + j) & 63;
        } else {
            sc = (ace_byte_at(wq, bb + 8 + j) & 15) |
                 ((ace_byte_at(wq, bb + j) >> 6) << 4);
            mn = (ace_byte_at(wq, bb + 8 + j) >> 4) |
                 ((ace_byte_at(wq, bb + 4 + j) >> 6) << 4);
        }
        int g = kk >> 6;
        int nib = (kk >> 5) & 1;
        int l = kk & 31;
        int ql = ace_byte_at(wq, bb + 48 + g * 32 + l);
        int lo = nib ? (ql >> 4) : (ql & 15);
        int qh = ace_byte_at(wq, bb + 16 + l);
        int bit = (qh >> (2 * g + nib)) & 1;
        int q = lo + (bit ? 16 : 0);
        return ace_half_at(wq, bb) * (float)sc * (float)q
             - ace_half_at(wq, bb + 2) * (float)mn;
    }
};

struct AceFmtQ6K {
    static __device__ __forceinline__ void load8(const unsigned int* wq, int row, int N, int K,
                                                 int k0, float& A, float& C,
                                                 unsigned int& w0, unsigned int& w1,
                                                 unsigned int& h0, unsigned int& h1,
                                                 int& p0, int& p1) {
        int nb = (K + 255) >> 8;
        int b = k0 >> 8;
        int kk = k0 & 255;
        int bi = row * nb + b;
        int base = bi * 210;
        bool last = ((N * nb - 1) == bi);
        int n = kk >> 7;
        int seg = (kk >> 5) & 3;
        int l0 = kk & 31;
        int qlo = base + 2 + n * 64 + (seg & 1) * 32 + l0;
        int qho = base + 130 + n * 32 + l0;
        w0 = ace_ldw_unaligned(wq, qlo, last);
        w1 = ace_ldw_unaligned(wq, qlo + 4, last);
        h0 = ace_ldw_unaligned(wq, qho, last);
        h1 = ace_ldw_unaligned(wq, qho + 4, last);
        int si = n * 8 + seg * 2 + (l0 >> 4);
        int sb = ace_byte_at(wq, base + 194 + si);
        int sc = (sb >= 128) ? (sb - 256) : sb;
        float d = ace_half_at(wq, base);
        A = d * (float)sc;
        C = -32.0f * A;
        p0 = (seg >> 1) * 4;
        p1 = seg * 2;
    }
    static __device__ __forceinline__ void ext4(int& q0, int& q1, int& q2, int& q3,
                                                unsigned int w, unsigned int h,
                                                int p0, int p1) {
        q0 = (int)((w >> (p0 + 0)) & 15u) | ((int)((h >> (p1 + 0)) & 3u) << 4);
        q1 = (int)((w >> (p0 + 8)) & 15u) | ((int)((h >> (p1 + 8)) & 3u) << 4);
        q2 = (int)((w >> (p0 + 16)) & 15u) | ((int)((h >> (p1 + 16)) & 3u) << 4);
        q3 = (int)((w >> (p0 + 24)) & 15u) | ((int)((h >> (p1 + 24)) & 3u) << 4);
    }
    static __device__ __forceinline__ float tail(const unsigned int* wq, int row, int K, int k) {
        int nb = (K + 255) >> 8;
        int b = k >> 8;
        int kk = k & 255;
        int bb = (row * nb + b) * 210;
        int n = kk >> 7;
        int seg = (kk >> 5) & 3;
        int l = kk & 31;
        int ql = ace_byte_at(wq, bb + 2 + n * 64 + (seg & 1) * 32 + l);
        int lo = (seg >> 1) ? (ql >> 4) : (ql & 15);
        int qh = ace_byte_at(wq, bb + 130 + n * 32 + l);
        int hi = (qh >> (seg * 2)) & 3;
        int q = lo | (hi << 4);
        int si = n * 8 + seg * 2 + (l >> 4);
        int sb = ace_byte_at(wq, bb + 194 + si);
        int sc = (sb >= 128) ? (sb - 256) : sb;
        return ace_half_at(wq, bb) * (float)sc * (float)(q - 32);
    }
};

struct AceFmtQ40 {
    static __device__ __forceinline__ void load8(const unsigned int* wq, int row, int N, int K,
                                                 int k0, float& A, float& C,
                                                 unsigned int& w0, unsigned int& w1,
                                                 unsigned int& h0, unsigned int& h1,
                                                 int& p0, int& p1) {
        int nb = (K + 31) >> 5;
        int b = k0 >> 5;
        int kk = k0 & 31;
        int bi = row * nb + b;
        int base = bi * 18;
        bool last = ((N * nb - 1) == bi);
        float d = ace_half_at(wq, base);
        int off = base + 2 + (kk & 15);
        w0 = ace_ldw_unaligned(wq, off, last);
        w1 = ace_ldw_unaligned(wq, off + 4, last);
        h0 = 0u;
        h1 = 0u;
        A = d;
        C = -8.0f * d;
        p0 = (kk < 16) ? 0 : 4;
        p1 = 0;
    }
    static __device__ __forceinline__ void ext4(int& q0, int& q1, int& q2, int& q3,
                                                unsigned int w, unsigned int h,
                                                int p0, int p1) {
        (void)h; (void)p1;
        q0 = (int)((w >> (p0 + 0)) & 15u);
        q1 = (int)((w >> (p0 + 8)) & 15u);
        q2 = (int)((w >> (p0 + 16)) & 15u);
        q3 = (int)((w >> (p0 + 24)) & 15u);
    }
    static __device__ __forceinline__ float tail(const unsigned int* wq, int row, int K, int k) {
        int nb = (K + 31) >> 5;
        int b = k >> 5;
        int kk = k & 31;
        int bb = (row * nb + b) * 18;
        int qb = ace_byte_at(wq, bb + 2 + (kk & 15));
        int q = (kk < 16) ? (qb & 15) : (qb >> 4);
        return ace_half_at(wq, bb) * (float)(q - 8);
    }
};

struct AceFmtQ80 {
    static __device__ __forceinline__ void load8(const unsigned int* wq, int row, int N, int K,
                                                 int k0, float& A, float& C,
                                                 unsigned int& w0, unsigned int& w1,
                                                 unsigned int& h0, unsigned int& h1,
                                                 int& p0, int& p1) {
        int nb = (K + 31) >> 5;
        int b = k0 >> 5;
        int kk = k0 & 31;
        int bi = row * nb + b;
        int base = bi * 34;
        bool last = ((N * nb - 1) == bi);
        float d = ace_half_at(wq, base);
        int off = base + 2 + kk;
        w0 = ace_ldw_unaligned(wq, off, last);
        w1 = ace_ldw_unaligned(wq, off + 4, last);
        h0 = 0u;
        h1 = 0u;
        A = d;
        C = 0.0f;
        p0 = 0;
        p1 = 0;
    }
    static __device__ __forceinline__ void ext4(int& q0, int& q1, int& q2, int& q3,
                                                unsigned int w, unsigned int h,
                                                int p0, int p1) {
        (void)h; (void)p0; (void)p1;
        int s0 = (int)(w & 255u);       q0 = s0 - ((s0 & 128) << 1);
        int s1 = (int)((w >> 8) & 255u); q1 = s1 - ((s1 & 128) << 1);
        int s2 = (int)((w >> 16) & 255u); q2 = s2 - ((s2 & 128) << 1);
        int s3 = (int)((w >> 24) & 255u); q3 = s3 - ((s3 & 128) << 1);
    }
    static __device__ __forceinline__ float tail(const unsigned int* wq, int row, int K, int k) {
        int nb = (K + 31) >> 5;
        int b = k >> 5;
        int kk = k & 31;
        int bb = (row * nb + b) * 34;
        int qb = ace_byte_at(wq, bb + 2 + kk);
        int q = (qb >= 128) ? (qb - 256) : qb;
        return ace_half_at(wq, bb) * (float)q;
    }
};

/* 4 行共享一个 x 块：解码一行权重并累加到 acc。 */
template <typename FMT>
__device__ __forceinline__ void ace_gemv_row_acc(float& acc, const unsigned int* wq,
                                                 int row, int N, int K, int k0,
                                                 const float* xv) {
    float A, C;
    unsigned int w0, w1, h0, h1;
    int p0, p1;
    FMT::load8(wq, row, N, K, k0, A, C, w0, w1, h0, h1, p0, p1);
    int q0, q1, q2, q3, q4, q5, q6, q7;
    FMT::ext4(q0, q1, q2, q3, w0, h0, p0, p1);
    FMT::ext4(q4, q5, q6, q7, w1, h1, p0, p1);
    acc += xv[0] * (A * (float)q0 + C) + xv[1] * (A * (float)q1 + C)
         + xv[2] * (A * (float)q2 + C) + xv[3] * (A * (float)q3 + C)
         + xv[4] * (A * (float)q4 + C) + xv[5] * (A * (float)q5 + C)
         + xv[6] * (A * (float)q6 + C) + xv[7] * (A * (float)q7 + C);
}

/* 解码一行权重的 8 个浮点权重（batch 路径，供多行 x 复用）。 */
template <typename FMT>
__device__ __forceinline__ void ace_gemv_row_weights(const unsigned int* wq, int row,
                                                     int N, int K, int k0, float* wv) {
    float A, C;
    unsigned int w0, w1, h0, h1;
    int p0, p1;
    FMT::load8(wq, row, N, K, k0, A, C, w0, w1, h0, h1, p0, p1);
    int q0, q1, q2, q3, q4, q5, q6, q7;
    FMT::ext4(q0, q1, q2, q3, w0, h0, p0, p1);
    FMT::ext4(q4, q5, q6, q7, w1, h1, p0, p1);
    wv[0] = A * (float)q0 + C; wv[1] = A * (float)q1 + C;
    wv[2] = A * (float)q2 + C; wv[3] = A * (float)q3 + C;
    wv[4] = A * (float)q4 + C; wv[5] = A * (float)q5 + C;
    wv[6] = A * (float)q6 + C; wv[7] = A * (float)q7 + C;
}

__device__ __forceinline__ void ace_warp_reduce4(float& s0, float& s1, float& s2, float& s3) {
    if ((int)warpSize >= 64) {
        s0 += ACE_SHDN(s0, 32); s1 += ACE_SHDN(s1, 32);
        s2 += ACE_SHDN(s2, 32); s3 += ACE_SHDN(s3, 32);
    }
    s0 += ACE_SHDN(s0, 16); s1 += ACE_SHDN(s1, 16);
    s2 += ACE_SHDN(s2, 16); s3 += ACE_SHDN(s3, 16);
    s0 += ACE_SHDN(s0, 8);  s1 += ACE_SHDN(s1, 8);
    s2 += ACE_SHDN(s2, 8);  s3 += ACE_SHDN(s3, 8);
    s0 += ACE_SHDN(s0, 4);  s1 += ACE_SHDN(s1, 4);
    s2 += ACE_SHDN(s2, 4);  s3 += ACE_SHDN(s3, 4);
    s0 += ACE_SHDN(s0, 2);  s1 += ACE_SHDN(s1, 2);
    s2 += ACE_SHDN(s2, 2);  s3 += ACE_SHDN(s3, 2);
    s0 += ACE_SHDN(s0, 1);  s1 += ACE_SHDN(s1, 1);
    s2 += ACE_SHDN(s2, 1);  s3 += ACE_SHDN(s3, 1);
}

/* ---- 单向量 GEMV：每 wave 4 行，grid = ceil(N / rows_per_block) ---- */
template <typename T, typename FMT>
__device__ __forceinline__ void ace_gemv_quant_body(const T* x, const unsigned int* wq,
                                                    T* y, int N, int K) {
    int ws = (int)warpSize;
    int lid = (int)threadIdx.x;
    int lane = lid % ws;
    int wid = lid / ws;
    int nwarps = (int)blockDim.x / ws;
    int row0 = ((int)blockIdx.x * nwarps + wid) * 4;
    if (row0 >= N) return;
    int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
    int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
    int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int nch = K >> 3;
    for (int c = lane; c < nch; c += ws) {
        int k0 = c << 3;
        float xv[8];
        AceXLoader<T>::load(x, k0, xv);
        ace_gemv_row_acc<FMT>(s0, wq, row0, N, K, k0, xv);
        ace_gemv_row_acc<FMT>(s1, wq, r1, N, K, k0, xv);
        ace_gemv_row_acc<FMT>(s2, wq, r2, N, K, k0, xv);
        ace_gemv_row_acc<FMT>(s3, wq, r3, N, K, k0, xv);
    }
    if (lane == 0) {
        for (int kt = nch << 3; kt < K; kt++) {
            float xt = ace_to_f32(x[kt]);
            s0 += xt * FMT::tail(wq, row0, K, kt);
            s1 += xt * FMT::tail(wq, r1, K, kt);
            s2 += xt * FMT::tail(wq, r2, K, kt);
            s3 += xt * FMT::tail(wq, r3, K, kt);
        }
    }
    ace_warp_reduce4(s0, s1, s2, s3);
    if (lane == 0) {
        ace_store_f32(&y[row0], s0);
        if (row0 + 1 < N) ace_store_f32(&y[row0 + 1], s1);
        if (row0 + 2 < N) ace_store_f32(&y[row0 + 2], s2);
        if (row0 + 3 < N) ace_store_f32(&y[row0 + 3], s3);
    }
}

/* ---- small-M GEMV：每 wave 2 行权重 × 最多 8 行激活共享解码 ---- */
template <typename T, typename FMT>
__device__ __forceinline__ void ace_gemv_quant_batch_body(const T* x, const unsigned int* wq,
                                                          T* y, int N, int K, int M) {
    int ws = (int)warpSize;
    int lid = (int)threadIdx.x;
    int lane = lid % ws;
    int wid = lid / ws;
    int nwarps = (int)blockDim.x / ws;
    int row_step = (int)gridDim.x * nwarps * 2;
    for (int row0 = ((int)blockIdx.x * nwarps + wid) * 2; row0 < N; row0 += row_step) {
        int hasB = (row0 + 1 < N);
        int r1 = hasB ? (row0 + 1) : row0;
        int nch = K >> 3;
        for (int mb = 0; mb < M; mb += 8) {
            int mc = M - mb;
            if (mc > 8) mc = 8;
            float accA[8], accC[8];
            #pragma unroll
            for (int m = 0; m < 8; m++) { accA[m] = 0.0f; accC[m] = 0.0f; }
            for (int c = lane; c < nch; c += ws) {
                int k0 = c << 3;
                float va[8], vb[8];
                ace_gemv_row_weights<FMT>(wq, row0, N, K, k0, va);
                ace_gemv_row_weights<FMT>(wq, r1, N, K, k0, vb);
                #pragma unroll
                for (int m = 0; m < 8; m++) {
                    if (m < mc) {
                        float xv[8];
                        AceXLoader<T>::load(x + (size_t)(mb + m) * K, k0, xv);
                        float da = 0.0f, dc = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; i++) {
                            da += xv[i] * va[i];
                            dc += xv[i] * vb[i];
                        }
                        accA[m] += da;
                        accC[m] += dc;
                    }
                }
            }
            if (lane == 0) {
                for (int kt = nch << 3; kt < K; kt++) {
                    float tw = FMT::tail(wq, row0, K, kt);
                    float tu = FMT::tail(wq, r1, K, kt);
                    #pragma unroll
                    for (int m = 0; m < 8; m++) {
                        if (m < mc) {
                            float xt = ace_to_f32(x[(size_t)(mb + m) * K + kt]);
                            accA[m] += xt * tw;
                            accC[m] += xt * tu;
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; m++) {
                if (m < mc) {
                    float a = accA[m], c = accC[m];
                    if (ws >= 64) {
                        a += ACE_SHDN(a, 32);
                        c += ACE_SHDN(c, 32);
                    }
                    a += ACE_SHDN(a, 16); c += ACE_SHDN(c, 16);
                    a += ACE_SHDN(a, 8);  c += ACE_SHDN(c, 8);
                    a += ACE_SHDN(a, 4);  c += ACE_SHDN(c, 4);
                    a += ACE_SHDN(a, 2);  c += ACE_SHDN(c, 2);
                    a += ACE_SHDN(a, 1);  c += ACE_SHDN(c, 1);
                    if (lane == 0) {
                        ace_store_f32(&y[(size_t)(mb + m) * N + row0], a);
                        if (hasB) ace_store_f32(&y[(size_t)(mb + m) * N + r1], c);
                    }
                }
            }
        }
    }
}

/* ---- Q8_PACKED：向量化加载 + warp 归约（对标 Strata native_q8_0_packed_wave） ----
 *
 * 旧实现每线程每次只处理 1 个 int8（逐字节拆包 + 共享内存树归约），decode
 * 单行 GEMV 仅 ~76 GB/s（MI50 实测）。新实现：
 *   - 每线程一次加载 1 个 unsigned int（4 个 int8 权重）+ 4 个连续激活
 *     （AceXLoader 在对齐时走 16 字节向量化加载）；
 *   - 主循环处理完整 32 元素缩放块（K>=32 时），K<32 或 K%32!=0 的尾部由
 *     标量路径逐元素补齐（与旧实现语义一致）；
 *   - 归约改为 warp 内 xor shuffle（无共享内存树、无块屏障），warp0 汇总各
 *     warp 部分和（经共享工作区，一次 __syncthreads）。
 * 累加顺序与旧实现不同（每线程先累加 4 个连续元素再跨步归约），浮点结果在
 * 测试容差内一致（GEMV_Q8_Test 覆盖 K=1/33/70/256 尾部形状）。 */
template <typename T>
__device__ __forceinline__ void ace_gemv_q8_body(const T* x, const unsigned int* wq,
                                                 const float* sc, T* y, int N, int K) {
    int row = (int)blockIdx.x;
    if (row >= N) return;
    int lid = (int)threadIdx.x;
    int bsize = (int)blockDim.x;
    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    const unsigned int* wr = wq + (size_t)row * (size_t)kw;
    const float* sr = sc + (size_t)row * (size_t)scw;

    /* 主路径：处理完整 32 元素缩放块。每块包含 8 个 4 元素字（32 元素）。
     * K>=32 时 kb_full=K/32 个完整块，kw_full=kb_full*8 个字；K<32 时
     * kb_full=0，全部由标量尾路径处理。 */
    int kb_full = K >> 5;                   /* 完整 32 元素块数 */
    int kw_full = kb_full << 3;             /* 完整块覆盖的字数（每块 8 个字） */
    float sum = 0.0f;
    if (kw_full > 0) {
        for (int wi = lid; wi < kw_full; wi += bsize) {
            unsigned int word = wr[wi];
            int k0 = wi << 2;
            float xv[4];
            /* 使用标量加载避免 AceXLoader 的 8 元素向量化加载导致越界读取 */
            for (int i = 0; i < 4; i++) xv[i] = ace_to_f32(x[k0 + i]);
            float s = sr[k0 >> 5];
            int q0 = (int)(word & 0xFFu); if (q0 > 127) q0 -= 256;
            int q1 = (int)((word >> 8) & 0xFFu); if (q1 > 127) q1 -= 256;
            int q2 = (int)((word >> 16) & 0xFFu); if (q2 > 127) q2 -= 256;
            int q3 = (int)((word >> 24) & 0xFFu); if (q3 > 127) q3 -= 256;
            sum += xv[0] * (float)q0 * s;
            sum += xv[1] * (float)q1 * s;
            sum += xv[2] * (float)q2 * s;
            sum += xv[3] * (float)q3 * s;
        }
    }
    /* 尾路径：处理 K%32 != 0 的剩余元素（K<32 时处理所有元素） */
    int k_tail0 = kb_full << 5;
    for (int k = k_tail0 + lid; k < K; k += bsize) {
        unsigned int word = wr[k >> 2];
        int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
        if (q >= 128) q -= 256;
        sum += ace_to_f32(x[k]) * (float)q * sr[k >> 5];
    }
    /* 两级归约：wavefront 内 xor shuffle（wave32/wave64 均适用），再跨
     * wavefront 经共享内存汇总。wavefront 大小使用编译期宏 ACE_WAVEFRONT_SIZE，
     * 该宏在 gfx906 等 AMD GCN 架构上为 64，NVIDIA/其余为 32。
     * 注意：运行时 warpSize 在 gfx906 上可能返回错误值（32 而非 64），
     * 导致归约不完整，因此必须用编译期架构宏而非运行时检测。
     * block=256 时 gfx906 为 4 个 wavefront，跨 wavefront 的部分和必须
     * 经共享内存（ACE_SHDN 是 down-shuffle，只在同一 wavefront 内有效）。 */
#pragma unroll
    for (int off = ACE_WAVEFRONT_SIZE >> 1; off > 0; off >>= 1)
        sum += ACE_SHDN(sum, off);

    int lane = lid & (ACE_WAVEFRONT_SIZE - 1);
    int warp = lid / ACE_WAVEFRONT_SIZE;
    int nwarps = bsize / ACE_WAVEFRONT_SIZE;
    __shared__ float work[256];
    if (lane == 0) work[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        /* 跨 wavefront 汇总：nwarps <= 8（block<=256, ws>=32），lane0 串行
         * 求和前缀和即可，无需再 shuffle。 */
        float t = 0.0f;
        for (int w = 0; w < nwarps; w++) t += work[w];
        if (lane == 0) ace_store_f32(&y[row], t);
    }
}

/* ---- fmt 运行期分发（block 内一致，分支开销可忽略；各分支编译期特化） ---- */
template <typename T>
__device__ __forceinline__ void ace_gemv_dispatch(const T* x, const unsigned int* wq,
                                                  const float* sc, T* y, int N, int K, int fmt) {
    if (fmt == 10) {  /* ACE_DTYPE_Q8_PACKED */
        ace_gemv_q8_body<T>(x, wq, sc, y, N, K);
        return;
    }
    switch (fmt) {
        case 11: ace_gemv_quant_body<T, AceFmtQ4K>(x, wq, y, N, K); break;
        case 14: ace_gemv_quant_body<T, AceFmtQ5K>(x, wq, y, N, K); break;
        case 15: ace_gemv_quant_body<T, AceFmtQ6K>(x, wq, y, N, K); break;
        case 12: ace_gemv_quant_body<T, AceFmtQ40>(x, wq, y, N, K); break;
        case 13: ace_gemv_quant_body<T, AceFmtQ80>(x, wq, y, N, K); break;
        default: break;
    }
}

template <typename T>
__device__ __forceinline__ void ace_gemv_batch_dispatch(const T* x, const unsigned int* wq,
                                                        T* y, int N, int K, int M, int fmt) {
    switch (fmt) {
        case 11: ace_gemv_quant_batch_body<T, AceFmtQ4K>(x, wq, y, N, K, M); break;
        case 14: ace_gemv_quant_batch_body<T, AceFmtQ5K>(x, wq, y, N, K, M); break;
        case 15: ace_gemv_quant_batch_body<T, AceFmtQ6K>(x, wq, y, N, K, M); break;
        case 12: ace_gemv_quant_batch_body<T, AceFmtQ40>(x, wq, y, N, K, M); break;
        case 13: ace_gemv_quant_batch_body<T, AceFmtQ80>(x, wq, y, N, K, M); break;
        default: break;
    }
}

#endif /* ACE_GEMV_QUANT_DEVICE_H */
