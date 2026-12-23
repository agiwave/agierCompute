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
 *     Q6_K/Q4_0 用非对齐 32 位拼字），块缩放/最小值在寄存器内线性化
 *     w = A*q + C。
 *   - Q8_0 与 Q8_PACKED 另有专用快路径：lane 一次处理 16 个元素，Q8_0 的
 *     34 字节块用 2 字节对齐的 32 位读，wavefront 内按行组复用激活。
 *   - wave 内用 shuffle 归约，无共享内存、无块屏障（Q8_PACKED 每 block 一行，
 *     用共享内存做块内归约）。
 *   - v1.17.0：单列（M=1）的 F32 路径在 block 起始把整行激活搬进 LDS
 *     （`ace_gemv_stage_x_f32`，16KB 上限 ACE_GEMV_Q80_LDS_MAXK），主循环从
 *     LDS 读激活，不再与权重流争 L1 端口；F16/BF16 与 batch 路径不受影响。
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
typedef __hip_bfloat162 ace_bf16x2_t;
#define ACE_SHDN(v, d) __shfl_down((v), (d))
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
typedef __nv_bfloat16 ace_bf16_t;
typedef __nv_bfloat162 ace_bf16x2_t;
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
    /* v1.13.0：改走编译器内建转换。原先的 uint_as_float(u << 16) 在 gfx906 上
     * 展开成逐元素移位/掩码序列，batch GEMV（M=8, Q4_K, N=K=4096）实测
     * 166 us，而内建转换 119 us（f16/f32 同为 118 us）；bf16 与 fp16 位宽不同，
     * 编译器能把内建转换两两打包。语义完全一致（bf16 -> f32 无损）。 */
    ace_bf16_t v;
    __builtin_memcpy(&v, &u, 2);
    return __bfloat162float(v);
}

/* 一次转换两个 bf16（bf16 只有 2 字节，逐元素调用时编译器难以把两个转换打包） */
__device__ __forceinline__ float2 ace_bf16x2_to_f32x2(unsigned int u) {
    ace_bf16x2_t v;
    __builtin_memcpy(&v, &u, 4);
    return __bfloat1622float2(v);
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
    static __device__ __forceinline__ void load_aligned(const T* p, int k0, float* x) {
        load(p, k0, x);
    }
};

template <>
struct AceXLoader<float> {
    static __device__ __forceinline__ void load(const float* p, int k0, float* x) {
        const float* q = p + k0;
        if ((((size_t)q) & 15u) == 0u) {
            load_aligned(p, k0, x);
        } else {
            for (int i = 0; i < 8; i++) x[i] = q[i];
        }
    }
    static __device__ __forceinline__ void load_aligned(const float* p, int k0, float* x) {
        const float4* v = (const float4*)(p + k0);
        float4 a = v[0], b = v[1];
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    }
};

template <>
struct AceXLoader<__half> {
    static __device__ __forceinline__ void load(const __half* p, int k0, float* x) {
        const __half* q = p + k0;
        if ((((size_t)q) & 15u) == 0u) {
            load_aligned(p, k0, x);
        } else {
            for (int i = 0; i < 8; i++) x[i] = __half2float(q[i]);
        }
    }
    static __device__ __forceinline__ void load_aligned(const __half* p, int k0, float* x) {
        const __half* q = p + k0;
        union { uint4 u; __half2 h[4]; } hv;
        hv.u = *((const uint4*)q);
        float2 f0 = __half22float2(hv.h[0]);
        float2 f1 = __half22float2(hv.h[1]);
        float2 f2 = __half22float2(hv.h[2]);
        float2 f3 = __half22float2(hv.h[3]);
        x[0] = f0.x; x[1] = f0.y;
        x[2] = f1.x; x[3] = f1.y;
        x[4] = f2.x; x[5] = f2.y;
        x[6] = f3.x; x[7] = f3.y;
    }
};

template <>
struct AceXLoader<ace_bf16_t> {
    static __device__ __forceinline__ void load(const ace_bf16_t* p, int k0, float* x) {
        const ace_bf16_t* q = p + k0;
        if ((((size_t)q) & 15u) == 0u) {
            load_aligned(p, k0, x);
        } else {
            for (int i = 0; i < 8; i++) x[i] = ace_to_f32(q[i]);
        }
    }
    static __device__ __forceinline__ void load_aligned(const ace_bf16_t* p, int k0, float* x) {
        const ace_bf16_t* q = p + k0;
        uint4 v = *((const uint4*)q);
        float2 f0 = ace_bf16x2_to_f32x2(v.x);
        float2 f1 = ace_bf16x2_to_f32x2(v.y);
        float2 f2 = ace_bf16x2_to_f32x2(v.z);
        float2 f3 = ace_bf16x2_to_f32x2(v.w);
        x[0] = f0.x; x[1] = f0.y;
        x[2] = f1.x; x[3] = f1.y;
        x[4] = f2.x; x[5] = f2.y;
        x[6] = f3.x; x[7] = f3.y;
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
        int qlo = base + n * 64 + (seg & 1) * 32 + l0;
        int qho = base + 128 + n * 32 + l0;
        w0 = ace_ldw_unaligned(wq, qlo, last);
        w1 = ace_ldw_unaligned(wq, qlo + 4, last);
        h0 = ace_ldw_unaligned(wq, qho, last);
        h1 = ace_ldw_unaligned(wq, qho + 4, last);
        int si = n * 8 + seg * 2 + (l0 >> 4);
        int sb = ace_byte_at(wq, base + 192 + si);
        int sc = (sb >= 128) ? (sb - 256) : sb;
        float d = ace_half_at(wq, base + 208);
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
        int ql = ace_byte_at(wq, bb + n * 64 + (seg & 1) * 32 + l);
        int lo = (seg >> 1) ? (ql >> 4) : (ql & 15);
        int qh = ace_byte_at(wq, bb + 128 + n * 32 + l);
        int hi = (qh >> (seg * 2)) & 3;
        int q = lo | (hi << 4);
        int si = n * 8 + seg * 2 + (l >> 4);
        int sb = ace_byte_at(wq, bb + 192 + si);
        int sc = (sb >= 128) ? (sb - 256) : sb;
        return ace_half_at(wq, bb + 208) * (float)sc * (float)(q - 32);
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
__device__ __forceinline__ float ace_q8_dot8(unsigned int w0, unsigned int w1,
                                             const float* xv) {
    /* 有符号字节符号扩展用"左移 24-js + 算术右移 24"：2 条指令/元素，值逐位
     * 不变。v1.23.0 复测（MI50，bench_gemv_q8，K=4096，同一份代码只换这 8 行）：
     *   N=8192  F32 452 -> 537、F16 470 -> 531、BF16 460 -> 570 GB/s；
     *   N=4096  F32 366 -> 388、F16 372 -> 379、BF16 360 -> 385 GB/s。
     * 早期（v1.10 时代、还没有 LDS 激活暂存）A/B 过掩码+条件减法更快（F16
     * N=4096 374 vs 364），那个结论在现在这版代码上已经不成立，按新数字取移位。 */
    int q0 = ((int)(w0 << 24)) >> 24;
    int q1 = ((int)(w0 << 16)) >> 24;
    int q2 = ((int)(w0 << 8)) >> 24;
    int q3 = (int)w0 >> 24;
    int q4 = ((int)(w1 << 24)) >> 24;
    int q5 = ((int)(w1 << 16)) >> 24;
    int q6 = ((int)(w1 << 8)) >> 24;
    int q7 = (int)w1 >> 24;
    float d = xv[0] * (float)q0;
    d += xv[1] * (float)q1;
    d += xv[2] * (float)q2;
    d += xv[3] * (float)q3;
    d += xv[4] * (float)q4;
    d += xv[5] * (float)q5;
    d += xv[6] * (float)q6;
    d += xv[7] * (float)q7;
    return d;
}

__device__ __forceinline__ int ace_gemv_q8_rows_per_wave(int N, int K) {
    if ((K & 15) != 0) return 1;
    /* RQ=2 在 N>=4096 时 grid/wave 数充足且激活复用收益最大；
     * N=2048 时大 K（Grid 只有 256 blocks）反而比 RQ=1 慢，只在
     * 小 K（K<=1024）保留 RQ=2。RQ=4 在中等 N 上因寄存器/调度反而
     * 更慢（实测 N=8192 RQ=4 300 GB/s vs RQ=2 500 GB/s），已移除。 */
    if (N >= 4096 && (N & 1) == 0) return 2;
    if (N >= 2048 && (N & 1) == 0 && K <= 1024) return 2;
    return 1;
}

/* F32 激活的 LDS 暂存上限（元素数）：16KB 静态 LDS。gfx906 每 CU 有 64KB
 * LDS，持久 grid 只有 2 个 block/CU，占用率不受影响；K 超过上限时回退
 * 全局路径（激活仍从 L1 读）。 */
#define ACE_GEMV_Q80_LDS_MAXK 4096

/* block 起始把整行 F32 激活搬进 LDS（16 字节为单位；调用点已保证 K%16==0
 * 且 x 16 字节对齐）。暂存区由内核入口声明（`__shared__ float xs[MAXK]`），
 * 只传给 F32 入口，F16/BF16 入口传 NULL，不占 LDS。 */
__device__ __forceinline__ void ace_gemv_stage_x_f32(const float* x, int K, float* xs_lds,
                                                     int lid, int nthr) {
    const float4* src = (const float4*)x;
    float4* dst = (float4*)xs_lds;
    const int n4 = K >> 2;
    for (int i = lid; i < n4; i += nthr) dst[i] = src[i];
    __syncthreads();
}

/* K%16==0 且指针 16B 对齐的快路径：每个 wavefront 一次处理 RQ 行。
 * RQ 为编译期常量，使编译器把 RQ 个 uint4 权重/scale 载入先发射再计算
 * （提高 MLP），并且激活 x 的 16 个元素只加载一次、在 RQ 行间复用。
 * 模板内无共享内存、无 __syncthreads，仅 wavefront 内 shuffle 归约
 * （LDS=true 时例外：见下面的 xs_lds 说明，只用于 F32）。 */
template <typename T, int RQ, bool LDS>
__device__ __forceinline__ void ace_gemv_q8_fast(const T* x, const unsigned int* wq,
                                                 const float* sc, T* y, int N, int K,
                                                 int lane, int gstart, int gstride,
                                                 const float* xs_lds) {
    const int W = ACE_WAVEFRONT_SIZE;
    const bool use_lds = LDS && sizeof(T) == 4;   /* 与 Q8_0 同一判据/同一上限 */
    const int kw = K >> 2;
    const int scw = (K + 31) >> 5;
    const int qfull = K >> 4;             /* uint4 组数（每组 16 元素） */
    const int ngroups = N / RQ;
    for (int g = gstart; g < ngroups; g += gstride) {
        int row0 = g * RQ;
        const uint4* wbase = (const uint4*)(wq + (size_t)row0 * (size_t)kw);
        const float* sbase = sc + (size_t)row0 * (size_t)scw;
        float sum[RQ];
#pragma unroll
        for (int r = 0; r < RQ; r++) sum[r] = 0.0f;
        for (int qi = lane; qi < qfull; qi += W) {
            int k0 = qi << 4;
            float xa[8], xb[8];
            if (use_lds) {
                const float4* p = (const float4*)(xs_lds + k0);
                float4 a = p[0], b = p[1];
                xa[0] = a.x; xa[1] = a.y; xa[2] = a.z; xa[3] = a.w;
                xa[4] = b.x; xa[5] = b.y; xa[6] = b.z; xa[7] = b.w;
                xb[0] = p[2].x; xb[1] = p[2].y; xb[2] = p[2].z; xb[3] = p[2].w;
                xb[4] = p[3].x; xb[5] = p[3].y; xb[6] = p[3].z; xb[7] = p[3].w;
            } else {
                AceXLoader<T>::load_aligned(x, k0, xa);
                AceXLoader<T>::load_aligned(x, k0 + 8, xb);
            }
            int sb = k0 >> 5;
            uint4 wv[RQ];
            float scv[RQ];
#pragma unroll
            for (int r = 0; r < RQ; r++) {
                wv[r] = wbase[(size_t)r * qfull + qi];
                scv[r] = sbase[(size_t)r * scw + sb];
            }
#pragma unroll
            for (int r = 0; r < RQ; r++) {
                float d = ace_q8_dot8(wv[r].x, wv[r].y, xa);
                d += ace_q8_dot8(wv[r].z, wv[r].w, xb);
                sum[r] += d * scv[r];
            }
        }
#pragma unroll
        for (int off = W >> 1; off > 0; off >>= 1) {
#pragma unroll
            for (int r = 0; r < RQ; r++) sum[r] += ACE_SHDN(sum[r], off);
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RQ; r++) ace_store_f32(&y[row0 + r], sum[r]);
        }
    }
}

/* ---- Q8_0（GGUF 34 字节块）：与 Q8_PACKED 同几何的对齐读快路径 ----
 *
 * 旧路径（ace_gemv_quant_body<AceFmtQ80>）每 8 个元素都要重算 super-block
 * 基址、用两条非对齐 32 位拼字读 8 个权重、再用两条字节读拼出块头 d，
 * MI50 实测 2048x8192 F32 只有 201 GB/s，而同形状的 Q8_PACKED 快路径
 * 532 GB/s。差距来自每 8 元素 ~6 条访存指令与十余条地址/拼装 ALU。
 *
 * 新路径（K%16==0 时启用）：
 *   - 每 lane 一次处理 16 个元素（半个 32 元素块）：一个块内 16 个载荷字节
 *     正好是 8 个 ushort，全部 2 字节对齐。GGUF 块只有 2 字节对齐保证
 *     （34 字节步长），4/8/16 字节读会跨块，所以只能用 16 位读；
 *   - 16 个元素共用一次块头 d 读取（d 在块首，2 字节对齐）；
 *   - 每 wavefront 处理 RQ 行（行数选择与 Q8_PACKED 共用同一套规则），
 *     激活 16 个元素只加载一次、在 RQ 行间复用；
 *   - 无共享内存、无 __syncthreads，只做 wavefront 内 shuffle 归约。
 * 逐元素语义与 AceFmtQ80 完全一致（d * int8），只有求和顺序不同。 */
/* GGUF 块内载荷只有 2 字节对齐保证（34 字节步长）。AMD 目标允许非对齐 32 位
 * 全局读，一次 32 位读顶两次 16 位读（MI50 2048x8192 F16 实测 430 -> 479 GB/s）；
 * CUDA 硬件要求自然对齐，退回两次 16 位读拼字。 */
__device__ __forceinline__ unsigned int ace_ld_u32_b2(const unsigned short* p) {
#if defined(__HIP__) || defined(__HIPCC__)
    unsigned int v;
    __builtin_memcpy(&v, p, 4);
    return v;
#else
    return (unsigned int)p[0] | ((unsigned int)p[1] << 16);
#endif
}

__device__ __forceinline__ float ace_q8_0_dot16(const unsigned short* p, const float* xv) {
    /* 复用 ace_q8_dot8（同样的符号扩展与逐条 `d +=` 累加形式）：gfx906 上把两项
     * 乘积写进一个表达式（d += a*q0 + b*q1）会被 hipcc 优化成 0，逐条累加不会。 */
    unsigned int a0 = ace_ld_u32_b2(p);
    unsigned int a1 = ace_ld_u32_b2(p + 2);
    unsigned int a2 = ace_ld_u32_b2(p + 4);
    unsigned int a3 = ace_ld_u32_b2(p + 6);
    return ace_q8_dot8(a0, a1, xv) + ace_q8_dot8(a2, a3, xv + 8);
}

/* 每 wavefront 处理 RQ 行，RQ 由 ace_gemv_q8_rows_per_wave 选定（上限 2：
 * 实测 RQ=4 在 fp16/bf16 上因寄存器压力反而慢 30%，fp32 只快 5%）。
 *
 * LDS=true（仅 F32 且 K<=ACE_GEMV_Q80_LDS_MAXK 时启用）：block 起始把整行
 * 激活搬进 LDS，主循环的激活读走 LDS 而不是全局/L1。F32 每个元素 4 字节，
 * RQ=2 时每个行组要把整行 x 读一遍，激活读的字节数是权重流（Q8_0 每 32 个
 * 元素 34 字节）的近 2 倍，且每次重复读都落在 L1 上与权重流争同一个端口；
 * 搬到 LDS 后这部分流量不再抢 L1。暂存量按行算，K 超过上限时回退全局路径。
 * F16/BF16 的激活只有一半字节，实测无收益，故不启用。 */
template <typename T, int RQ, bool LDS>
__device__ __forceinline__ void ace_gemv_q8_0_fast(const T* x, const unsigned int* wq,
                                                   T* y, int N, int K, int lane,
                                                   int gstart, int gstride,
                                                   const float* xs_lds) {
    const int W = ACE_WAVEFRONT_SIZE;
    const bool use_lds = LDS && sizeof(T) == 4;
    const int nb = K >> 5;                 /* 每行块数 */
    const int nhalf = K >> 4;              /* 每行 16 元素组数 */
    const int ngroups = N / RQ;
    const size_t rowus = (size_t)nb * 17u; /* 每行 ushort 数（34 字节/块） */
    const unsigned short* wus = (const unsigned short*)wq;
    for (int g = gstart; g < ngroups; g += gstride) {
        int row0 = g * RQ;
        const unsigned short* wr[RQ];
#pragma unroll
        for (int r = 0; r < RQ; r++) wr[r] = wus + (size_t)(row0 + r) * rowus;
        float sum[RQ];
#pragma unroll
        for (int r = 0; r < RQ; r++) sum[r] = 0.0f;
        for (int qi = lane; qi < nhalf; qi += W) {
            const int k0 = qi << 4;
            const int boff = (qi >> 1) * 17;              /* 块首（d）ushort 偏移 */
            const int poff = boff + 1 + ((qi & 1) << 3);   /* 16 元素载荷起点 */
            float xv[16];
            if (use_lds) {
                const float4* p = (const float4*)(xs_lds + k0);
                float4 a = p[0], b = p[1], c = p[2], d = p[3];
                xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
                xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
                xv[8] = c.x; xv[9] = c.y; xv[10] = c.z; xv[11] = c.w;
                xv[12] = d.x; xv[13] = d.y; xv[14] = d.z; xv[15] = d.w;
            } else {
                AceXLoader<T>::load_aligned(x, k0, xv);
                AceXLoader<T>::load_aligned(x, k0 + 8, xv + 8);
            }
#pragma unroll
            for (int r = 0; r < RQ; r++) {
                float s = ace_q8_0_dot16(wr[r] + poff, xv);
                sum[r] += ace_f16bits_to_f32(wr[r][boff]) * s;
            }
        }
#pragma unroll
        for (int off = W >> 1; off > 0; off >>= 1) {
#pragma unroll
            for (int r = 0; r < RQ; r++) sum[r] += ACE_SHDN(sum[r], off);
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RQ; r++) ace_store_f32(&y[row0 + r], sum[r]);
        }
    }
}

/* Q8_0 单行 GEMV 主体：快路径（K%16==0）与通用尾路径都按 wave grid-stride
 * 取行，因此 host 侧可以像 Q8_PACKED 一样把 grid 限制成持久块。 */
template <typename T>
__device__ __forceinline__ void ace_gemv_q8_0_body(const T* x, const unsigned int* wq,
                                                   T* y, int N, int K, float* xs_lds) {
    int lid = (int)threadIdx.x;
    int W = ACE_WAVEFRONT_SIZE;
    int lane = lid & (W - 1);
    int wave = lid / W;
    int nwaves = (int)blockDim.x / W;
    int gstride = (int)gridDim.x * nwaves;
    int gstart = (int)blockIdx.x * nwaves + wave;

    if ((K & 15) == 0 && K >= 32 && ((((size_t)x) & 15u) == 0u)) {
        int rq = ace_gemv_q8_rows_per_wave(N, K);
        bool lds = (sizeof(T) == 4) && xs_lds && (K <= ACE_GEMV_Q80_LDS_MAXK);
        if (lds) ace_gemv_stage_x_f32((const float*)x, K, xs_lds, lid, (int)blockDim.x);
        const float* xs = lds ? xs_lds : NULL;
        if (lds && rq == 2)
            ace_gemv_q8_0_fast<T, 2, true>(x, wq, y, N, K, lane, gstart, gstride, xs);
        else if (lds)
            ace_gemv_q8_0_fast<T, 1, true>(x, wq, y, N, K, lane, gstart, gstride, xs);
        else if (rq == 2)
            ace_gemv_q8_0_fast<T, 2, false>(x, wq, y, N, K, lane, gstart, gstride, NULL);
        else
            ace_gemv_q8_0_fast<T, 1, false>(x, wq, y, N, K, lane, gstart, gstride, NULL);
        return;
    }

    /* 通用路径（K%16!=0）：每 wavefront 一行，8 元素分组 + 标量尾部，
     * 逐元素解码与 AceFmtQ80 一致。 */
    int nch = K >> 3;
    for (int row = gstart; row < N; row += gstride) {
        float sum = 0.0f;
        for (int c = lane; c < nch; c += W) {
            float xv[8];
            AceXLoader<T>::load(x, c << 3, xv);
            ace_gemv_row_acc<AceFmtQ80>(sum, wq, row, N, K, c << 3, xv);
        }
        if (lane == 0) {
            for (int kt = nch << 3; kt < K; kt++)
                sum += ace_to_f32(x[kt]) * AceFmtQ80::tail(wq, row, K, kt);
        }
#pragma unroll
        for (int off = W >> 1; off > 0; off >>= 1) sum += ACE_SHDN(sum, off);
        if (lane == 0) ace_store_f32(&y[row], sum);
    }
}

/* ---- Q8_0 的 small-M batch：LDS 激活分块 + lane 协作读权重（v1.36.0） ------
 *
 * 旧路径（ace_gemv_quant_batch_body<AceFmtQ80>）每 wave 只做 2 行权重，其余
 * 每一列都要把整行激活重读一遍：M=6、K=2048 时每读 68 字节权重就要读 192 字节
 * 激活（11 倍），MI50 上 2048->8192 的 6 列是 261 us（engine/docs/ACE_INTEGRATION.md），
 * 比 Strata 的 native_mmvq 慢 3.6 倍。两份原因叠在一起：
 *
 *   1) 激活重复读：每个行组（2 行）把 M 行激活各读一遍，K=2048、M=6、N=8192 时
 *      激活流量 201 MB，是权重 17.8 MB 的 11 倍，全部打 L2。
 *   2) Q8_0 的通用解码：AceFmtQ80::load8 用 ace_ldw_unaligned 逐字节拼 32 位字
 *      （每 8 元素 6 次以上带分支的字节读），而 GGUF 块的首地址虽然是 2 字节
 *      对齐，AMD 允许非对齐 32 位读——单列快路径 ace_q8_0_dot16 就是这么读的。
 *      v1.27.0 把 Q8_PACKED 的 LDS 分块搬过来仍慢，原因就是只换了 (1)、
 *      没换 (2)。
 *
 * 这一版两件一起做，几何沿用 ace_gemv_quant_batch_lds_body（lane 在 K 上协作、
 * 权重读合并成整行连续读，激活按 SLAB 切片搬进 LDS）：
 *   - 每个 wave 出 R 行，MPAD 列累加器常驻寄存器；
 *   - block 内协作把 M 行激活的当前切片转成 fp32 写进 LDS，切片内的重复读全部
 *     落在 LDS（gfx906 约 13 TB/s），激活的全局流量降到「每个 block 一遍」；
 *   - 每 8 元素块：R 行各 2 次 32 位载荷读 + 1 次块头读，解码后 M 列共享；
 *   - 结束时每个 (行, 列) 一次 wave 内归约。
 * 逐元素语义与 AceFmtQ80 一致（d * int8），只有求和顺序不同。K%32==0 才走这里，
 * 其余形状由调用点回退通用 batch 路径。 */
/* LDS 激活切片长度（元素）；一个 wave 在该切片内每 lane 处理
 * ACE_GEMV_BATCH_SLAB / (8 * ws) 个 8 元素块 */
#define ACE_GEMV_BATCH_SLAB 512
/* 通用 batch LDS 路径每个 wave 负责的输出行数（host 的 grid 公式需与此一致：
 * rows_per_block = (block/ws) * ACE_GEMV_BATCH_ROWS） */
#define ACE_GEMV_BATCH_ROWS 2
/* 每个 wave 负责的行数：R 越大激活越省，但 wv[R][8] 与 acc[R][MPAD] 一起吃
 * 寄存器（R=4、MPAD=6 时约 65 个），R 与 host 的 grid 公式无关（行组在设备端
 * grid-stride），所以这里只影响性能。 */
#define ACE_GEMV_Q80_ROWS 4

template <typename T, int MPAD, int R>
__device__ __forceinline__ void ace_gemv_q8_0_batch_lds_body(
    const T* x, const unsigned int* wq, T* y, int N, int K, int M, float* xs) {
    const int SLAB = ACE_GEMV_BATCH_SLAB;
    const int ws = (int)warpSize;
    const int lid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const int lane = lid % ws;
    const int wid = lid / ws;
    const int nwarps = nthreads / ws;
    const int rows_per_block = nwarps * R;
    const int ntiles = (N + rows_per_block - 1) / rows_per_block;
    const int nb = K >> 5;                        /* 调用点保证 K%32==0 */
    const size_t rowus = (size_t)nb * 17u;        /* 每行 ushort 数（34 字节/块） */
    const unsigned short* wus = (const unsigned short*)wq;
    for (int tile = (int)blockIdx.x; tile < ntiles; tile += (int)gridDim.x) {
        /* 行号在整个 block 内按下标算出：块屏障要求所有 warp 走同样的路径，
         * 超出 N 的 warp 收敛到最后一行冗余计算，只是不写回。 */
        const int rbase = (tile * rows_per_block + wid * R < N)
                              ? (tile * rows_per_block + wid * R)
                              : (N - 1);
        const unsigned short* wr[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int rr = (rbase + r < N) ? (rbase + r) : rbase;
            wr[r] = wus + (size_t)rr * rowus;
        }
        float acc[R][MPAD];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int m = 0; m < MPAD; m++) acc[r][m] = 0.0f;
        for (int kb = 0; kb < K; kb += SLAB) {
            const int ns = (K - kb < SLAB) ? (K - kb) : SLAB;
            __syncthreads();
            /* MPAD 行激活的当前切片 → LDS（fp32，8 元素一次向量读写） */
            const int nvec = (MPAD * ns) >> 3;
            for (int i = lid; i < nvec; i += nthreads) {
                const int mr = (i << 3) / ns;
                const int k = (i << 3) - mr * ns;
                float xv[8];
                AceXLoader<T>::load(x + (size_t)((mr < M) ? mr : (M - 1)) * K + kb + k, 0, xv);
                float4* dst = (float4*)(xs + mr * SLAB + k);
                dst[0] = make_float4(xv[0], xv[1], xv[2], xv[3]);
                dst[1] = make_float4(xv[4], xv[5], xv[6], xv[7]);
            }
            __syncthreads();
            for (int c = lane; (c << 3) < ns; c += ws) {
                const int k0 = kb + (c << 3);          /* 全局 K 下标（8 的倍数） */
                const int b = k0 >> 5;                 /* Q8_0 块号 */
                const int j = (k0 >> 3) & 3;           /* 块内第几个 8 元素 */
                float wv[R][8];
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const float d = ace_f16bits_to_f32(wr[r][b * 17]);
                    const unsigned short* pl = wr[r] + b * 17 + 1 + (j << 2);
                    const unsigned int a0 = ace_ld_u32_b2(pl);
                    const unsigned int a1 = ace_ld_u32_b2(pl + 2);
                    wv[r][0] = d * (float)(((int)(a0 << 24)) >> 24);
                    wv[r][1] = d * (float)(((int)(a0 << 16)) >> 24);
                    wv[r][2] = d * (float)(((int)(a0 << 8)) >> 24);
                    wv[r][3] = d * (float)((int)a0 >> 24);
                    wv[r][4] = d * (float)(((int)(a1 << 24)) >> 24);
                    wv[r][5] = d * (float)(((int)(a1 << 16)) >> 24);
                    wv[r][6] = d * (float)(((int)(a1 << 8)) >> 24);
                    wv[r][7] = d * (float)((int)a1 >> 24);
                }
                const float4* px = (const float4*)(xs + (c << 3));
#pragma unroll
                for (int m = 0; m < MPAD; m++) {
                    const float4 xa = px[0];
                    const float4 xb = px[1];
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        float s = xa.x * wv[r][0];
                        s += xa.y * wv[r][1];
                        s += xa.z * wv[r][2];
                        s += xa.w * wv[r][3];
                        s += xb.x * wv[r][4];
                        s += xb.y * wv[r][5];
                        s += xb.z * wv[r][6];
                        s += xb.w * wv[r][7];
                        acc[r][m] += s;
                    }
                    px += SLAB / 4;   /* 下一列激活：尾地址算术 */
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (rbase + r < N) {
#pragma unroll
                for (int m = 0; m < MPAD; m++) {
                    if (m < M) {
                        float v = acc[r][m];
                        for (int off = ws >> 1; off > 0; off >>= 1) v += ACE_SHDN(v, off);
                        if (lane == 0) ace_store_f32(&y[(size_t)m * N + rbase + r], v);
                    }
                }
            }
        }
    }
}

/* batch 入口：按 M 选编译期列数（MPAD 只影响累加器个数，多出来的列被跳过）。
 * 形状不满足快路径时回退 v1.12.0 的通用 batch 路径，语义不变。 */
template <typename T>
__device__ __forceinline__ void ace_gemv_q8_0_batch_lds_entry(
    const T* x, const unsigned int* wq, T* y, int N, int K, int M, float* xs) {
    const int R = ACE_GEMV_Q80_ROWS;
    if ((K & 31) != 0 || M < 1 || M > 8) {
        ace_gemv_quant_batch_body<T, AceFmtQ80>(x, wq, y, N, K, M);
        return;
    }
    if (M <= 2)
        ace_gemv_q8_0_batch_lds_body<T, 2, R>(x, wq, y, N, K, M, xs);
    else if (M <= 4)
        ace_gemv_q8_0_batch_lds_body<T, 4, R>(x, wq, y, N, K, M, xs);
    else if (M <= 6)
        ace_gemv_q8_0_batch_lds_body<T, 6, R>(x, wq, y, N, K, M, xs);
    else
        ace_gemv_q8_0_batch_lds_body<T, 8, R>(x, wq, y, N, K, M, xs);
}

/* ---- v1.14.0/v1.15.0：K 量化（Q4_K / Q5_K / Q6_K）单列快路径 ----
 *
 * 旧路径（ace_gemv_quant_body<AceFmt*>）每 8 个元素都要重算 super-block 基址、
 * b/kk/j/g 与量化字偏移，再用非对齐拼字读出载荷，最后在寄存器里逐元素合成
 * w = A*q + C 再乘激活。MI50 实测 N=8192、K=4096、M=1、F16：Q4_K 205.8、
 * Q5_K 167.0、Q6_K 90.1 GB/s（同形状 Q8_PACKED 484 GB/s）。
 *
 * 新路径（K%256==0、K>=1024、K/E 至少一个 wavefront、x/wq 16 字节对齐）：
 *   - 每 lane 一次处理 E=32 个元素。因为 waveSize*32 是 256 的倍数，lane 在
 *     super-block 内的布局（子块 j、量化字偏移、半字节/位位置）与 K 循环无关，
 *     全部提到循环外（每个格式一个解码器结构体，见下面三个 FastDec）；
 *   - Q4_K/Q5_K 的块步长 144/176 字节都是 16 的倍数，块内载荷是 16 字节对齐的
 *     uint4 读；Q6_K 的 210 字节步长只保证 2 字节对齐，沿用 32 位拼字读；
 *   - 用点积形式代替逐元素合成：y += A*Σ(x·q) + C*Σx。Σx 每轮只算一次、RQ 行
 *     共享，每元素只剩 移位/掩码 + 转 float + FMA；
 *   - 每 wavefront 处理 RQ 行，激活加载一次在行间复用 —— K 量化每元素只有
 *     0.56~0.82 字节权重，F16 激活是权重流量的 2.4~3.5 倍（F32 为 5~7 倍）；
 *   - 快路径与通用回退都是行组 grid-stride，host 侧可把 grid 限制成持久块。
 * 逐元素语义与对应 AceFmt* 完全一致，只有求和顺序不同。 */

/* 每 wavefront 处理的行数。上限由寄存器压力决定：点积形式下每行只多 2 个
 * 累加器（旧的 w 合成写法每行要 8 个权重寄存器）。 */
__device__ __forceinline__ int ace_gemv_kquant_rows_per_wave(int N, int K) {
    if (K < 1024 || (K & 255) != 0) return 1;
    if (N >= 4096 && (N & 3) == 0) return 4;
    if (N >= 512 && (N & 1) == 0) return 2;
    return 1;
}

/* 16 个 4 位量化值与激活的点积：q 的 16 个字节各取 pp0（0 或 4）起的半字节。
 * gfx906 上把两项乘积写进同一个表达式（d += a*q0 + b*q1）会被 hipcc 优化成 0，
 * 必须逐条累加（同 ace_q8_dot8）。 */
__device__ __forceinline__ void ace_q4k_dot16(uint4 q, const float* xv, int pp0, float& dq) {
    dq += xv[0]  * (float)((q.x >> (pp0 +  0)) & 15u);
    dq += xv[1]  * (float)((q.x >> (pp0 +  8)) & 15u);
    dq += xv[2]  * (float)((q.x >> (pp0 + 16)) & 15u);
    dq += xv[3]  * (float)((q.x >> (pp0 + 24)) & 15u);
    dq += xv[4]  * (float)((q.y >> (pp0 +  0)) & 15u);
    dq += xv[5]  * (float)((q.y >> (pp0 +  8)) & 15u);
    dq += xv[6]  * (float)((q.y >> (pp0 + 16)) & 15u);
    dq += xv[7]  * (float)((q.y >> (pp0 + 24)) & 15u);
    dq += xv[8]  * (float)((q.z >> (pp0 +  0)) & 15u);
    dq += xv[9]  * (float)((q.z >> (pp0 +  8)) & 15u);
    dq += xv[10] * (float)((q.z >> (pp0 + 16)) & 15u);
    dq += xv[11] * (float)((q.z >> (pp0 + 24)) & 15u);
    dq += xv[12] * (float)((q.w >> (pp0 +  0)) & 15u);
    dq += xv[13] * (float)((q.w >> (pp0 +  8)) & 15u);
    dq += xv[14] * (float)((q.w >> (pp0 + 16)) & 15u);
    dq += xv[15] * (float)((q.w >> (pp0 + 24)) & 15u);
}

/* Q5_K 每个字节的量化值是「qs 的半字节 + qh 的一位」，先在整字里合成 4 个
 * 4+1 位的值（一条移位/掩码/拼接覆盖 4 个元素），再逐元素转 float。 */
__device__ __forceinline__ void ace_q5k_dot4(unsigned int qs, unsigned int qh,
                                            const float* xv, int pp0, int p1, float& dq) {
    unsigned int q = ((qs >> pp0) & 0x0F0F0F0Fu) | (((qh >> p1) & 0x01010101u) << 4);
    dq += xv[0] * (float)((q >>  0) & 31u);
    dq += xv[1] * (float)((q >>  8) & 31u);
    dq += xv[2] * (float)((q >> 16) & 31u);
    dq += xv[3] * (float)((q >> 24) & 31u);
}

__device__ __forceinline__ void ace_q5k_dot16(uint4 qs, uint4 qh, const float* xv,
                                             int pp0, int p1, float& dq) {
    ace_q5k_dot4(qs.x, qh.x, xv +  0, pp0, p1, dq);
    ace_q5k_dot4(qs.y, qh.y, xv +  4, pp0, p1, dq);
    ace_q5k_dot4(qs.z, qh.z, xv +  8, pp0, p1, dq);
    ace_q5k_dot4(qs.w, qh.w, xv + 12, pp0, p1, dq);
}

/* Q6_K 的 ql/qh 只有 2 字节对齐保证（210 字节步长），用 32 位拼字读
 * （HIP 允许非对齐；CUDA 由 ace_ld_u32_b2 拼两次 16 位读）。 */
__device__ __forceinline__ void ace_q6k_dot4(const unsigned char* ql, const unsigned char* qh,
                                            const float* xv, int p0, int p1, float& dq) {
    unsigned int a = ace_ld_u32_b2((const unsigned short*)ql);
    unsigned int b = ace_ld_u32_b2((const unsigned short*)qh);
    unsigned int q = ((a >> p0) & 0x0F0F0F0Fu) | (((b >> p1) & 0x03030303u) << 4);
    dq += xv[0] * (float)((q >>  0) & 63u);
    dq += xv[1] * (float)((q >>  8) & 63u);
    dq += xv[2] * (float)((q >> 16) & 63u);
    dq += xv[3] * (float)((q >> 24) & 63u);
}

__device__ __forceinline__ void ace_q6k_dot16(const unsigned char* ql, const unsigned char* qh,
                                             const float* xv, int p0, int p1, float& dq) {
#pragma unroll
    for (int i = 0; i < 4; i++)
        ace_q6k_dot4(ql + 4 * i, qh + 4 * i, xv + 4 * i, p0, p1, dq);
}

/* ---- 三个格式的解码器（每个 lane 的块内布局在 init 里算一次） ---- */
struct AceQ4KFastDec {
    static const int ELEMS = 32;
    static const int BLK_BYTES = 144;
    static const int MAX_RQ = 4;
    int pp0, jj, jm, qoff, sbidx;
    __device__ __forceinline__ void init(int lane) {
        int kk = (lane * ELEMS) & 255;
        jj = kk >> 5;                       /* 32 元素子块号 */
        jm = jj & 3;
        pp0 = (jj & 1) ? 4 : 0;
        qoff = 16 + 32 * (kk >> 6) + (kk & 31);   /* 量化载荷字节偏移（16B 对齐） */
        sbidx = (lane * ELEMS) >> 8;
    }
    __device__ __forceinline__ float row(const unsigned char* sb, const float* xv,
                                        float sx) const {
        uint4 hd = *(const uint4*)sb;        /* d、dmin 与 8 组 6 位 sc/mn */
        int s0j = (int)((hd.y >> (jm * 8)) & 255u);
        int s1j = (int)((hd.z >> (jm * 8)) & 255u);
        int sj = (int)((hd.w >> (jm * 8)) & 255u);
        int sc = (jj < 4) ? (s0j & 63) : ((sj & 15) | ((s0j >> 6) << 4));
        int mn = (jj < 4) ? (s1j & 63) : ((sj >> 4) | ((s1j >> 6) << 4));
        float A = ace_f16bits_to_f32((unsigned short)(hd.x & 0xFFFFu)) * (float)sc;
        float C = -ace_f16bits_to_f32((unsigned short)(hd.x >> 16)) * (float)mn;
        float dq = 0.0f;
        ace_q4k_dot16(*(const uint4*)(sb + qoff), xv, pp0, dq);
        ace_q4k_dot16(*(const uint4*)(sb + qoff + 16), xv + 16, pp0, dq);
        return A * dq + C * sx;
    }
};

struct AceQ5KFastDec {
    static const int ELEMS = 32;
    static const int BLK_BYTES = 176;
    static const int MAX_RQ = 4;
    int pp0, p1, jj, jm, qoff, hoff, sbidx;
    __device__ __forceinline__ void init(int lane) {
        int kk = (lane * ELEMS) & 255;
        jj = kk >> 5;
        jm = jj & 3;
        pp0 = (jj & 1) ? 4 : 0;
        p1 = 2 * (kk >> 6) + ((kk >> 5) & 1);     /* qh 里的位号（0..7） */
        qoff = 48 + 32 * (kk >> 6) + (kk & 31);   /* qs 字节偏移 */
        hoff = 16 + (kk & 31);                    /* qh 字节偏移 */
        sbidx = (lane * ELEMS) >> 8;
    }
    __device__ __forceinline__ float row(const unsigned char* sb, const float* xv,
                                        float sx) const {
        uint4 hd = *(const uint4*)sb;
        int s0j = (int)((hd.y >> (jm * 8)) & 255u);
        int s1j = (int)((hd.z >> (jm * 8)) & 255u);
        int sj = (int)((hd.w >> (jm * 8)) & 255u);
        int sc = (jj < 4) ? (s0j & 63) : ((sj & 15) | ((s0j >> 6) << 4));
        int mn = (jj < 4) ? (s1j & 63) : ((sj >> 4) | ((s1j >> 6) << 4));
        float A = ace_f16bits_to_f32((unsigned short)(hd.x & 0xFFFFu)) * (float)sc;
        float C = -ace_f16bits_to_f32((unsigned short)(hd.x >> 16)) * (float)mn;
        float dq = 0.0f;
        ace_q5k_dot16(*(const uint4*)(sb + qoff), *(const uint4*)(sb + hoff), xv, pp0, p1, dq);
        ace_q5k_dot16(*(const uint4*)(sb + qoff + 16), *(const uint4*)(sb + hoff + 16),
                      xv + 16, pp0, p1, dq);
        return A * dq + C * sx;
    }
};

struct AceQ6KFastDec {
    static const int ELEMS = 32;
    static const int BLK_BYTES = 210;
    static const int MAX_RQ = 4;
    int p0, p1, qloff, qhoff, schalf, sbidx;
    __device__ __forceinline__ void init(int lane) {
        int kk = (lane * ELEMS) & 255;
        int n = kk >> 7;
        int seg = (kk >> 5) & 3;
        p0 = (seg >> 1) * 4;
        p1 = seg * 2;
        qloff = 64 * n + 32 * (seg & 1);
        qhoff = 128 + 32 * n;
        schalf = 192 + n * 8 + seg * 2;   /* 每 16 元素一个 int8 缩放 */
        sbidx = (lane * ELEMS) >> 8;
    }
    __device__ __forceinline__ float row(const unsigned char* sb, const float* xv,
                                        float sx) const {
        float d = ace_f16bits_to_f32(
            (unsigned short)((unsigned int)sb[208] | ((unsigned int)sb[209] << 8)));
        float sc0 = (float)(int)(signed char)sb[schalf];
        float sc1 = (float)(int)(signed char)sb[schalf + 1];
        float sx0 = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; i++) sx0 += xv[i];
        float dq0 = 0.0f, dq1 = 0.0f;
        ace_q6k_dot16(sb + qloff, sb + qhoff, xv, p0, p1, dq0);
        ace_q6k_dot16(sb + qloff + 16, sb + qhoff + 16, xv + 16, p0, p1, dq1);
        /* w = d*sc*(q - 32)，C 项折进每个 16 元素半区 */
        return d * (sc0 * (dq0 - 32.0f * sx0) + sc1 * (dq1 - 32.0f * (sx - sx0)));
    }
};

/* 共用骨架：行组 grid-stride，RQ 行共享一次激活加载与 Σx。
 * LDS=true（仅 F32，暂存区非空且 K 在上限内）：激活从 LDS 读，理由同
 * Q8_0 —— K 量化每元素权重只有 0.56~0.82 字节，F32 激活的字节数是权重流
 * 的 5~7 倍，重复读全落在 L1 上与权重流争端口。 */
template <typename T, typename DEC, int RQ, bool LDS>
__device__ __forceinline__ void ace_gemv_kquant_fast(const T* x, const unsigned char* wq,
                                                     T* y, int N, int K,
                                                     const float* xs_lds) {
    const int W = ACE_WAVEFRONT_SIZE;
    const int E = DEC::ELEMS;
    const bool use_lds = LDS && sizeof(T) == 4;
    const int lid = (int)threadIdx.x;
    const int lane = lid & (W - 1);
    const int wave = lid / W;
    const int nwaves = (int)blockDim.x / W;
    const int gstride = (int)gridDim.x * nwaves;
    const int gstart = (int)blockIdx.x * nwaves + wave;
    const int nchunk = K / E;                    /* 每 lane 的 E 元素块数 */
    const int ngroups = N / RQ;
    const size_t rowstride = (size_t)(K >> 8) * DEC::BLK_BYTES;
    const int sbstep = (W * E >> 8) * DEC::BLK_BYTES;   /* 每轮前进的字节数 */
    DEC dec;
    dec.init(lane);

    for (int g = gstart; g < ngroups; g += gstride) {
        const int row0 = g * RQ;
        const unsigned char* sbp[RQ];
        float sum[RQ];
#pragma unroll
        for (int r = 0; r < RQ; r++) {
            sbp[r] = wq + (size_t)(row0 + r) * rowstride +
                     (size_t)dec.sbidx * DEC::BLK_BYTES;
            sum[r] = 0.0f;
        }
        for (int qi = lane; qi < nchunk; qi += W) {
            const int k0 = qi * E;
            float xv[E];
            if (use_lds) {
                const float4* p = (const float4*)(xs_lds + k0);
#pragma unroll
                for (int i = 0; i < E / 4; i++) {
                    float4 v = p[i];
                    xv[4 * i + 0] = v.x; xv[4 * i + 1] = v.y;
                    xv[4 * i + 2] = v.z; xv[4 * i + 3] = v.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < E; i += 8) AceXLoader<T>::load_aligned(x, k0 + i, xv + i);
            }
            float sx = 0.0f;
#pragma unroll
            for (int i = 0; i < E; i++) sx += xv[i];
#pragma unroll
            for (int r = 0; r < RQ; r++) {
                sum[r] += dec.row(sbp[r], xv, sx);
                sbp[r] += sbstep;
            }
        }
#pragma unroll
        for (int off = W >> 1; off > 0; off >>= 1) {
#pragma unroll
            for (int r = 0; r < RQ; r++) sum[r] += ACE_SHDN(sum[r], off);
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RQ; r++) ace_store_f32(&y[row0 + r], sum[r]);
        }
    }
}

/* 通用路径（K%256!=0、K 太小或非对齐）：每 wavefront 一行，逐 8 元素块 +
 * 标量尾部，逐元素解码与对应 AceFmt* 完全一致。 */
template <typename T, typename FMT>
__device__ __forceinline__ void ace_gemv_kquant_rows(const T* x, const unsigned int* wq,
                                                     T* y, int N, int K) {
    const int W = ACE_WAVEFRONT_SIZE;
    const int lid = (int)threadIdx.x;
    const int lane = lid & (W - 1);
    const int nwaves = (int)blockDim.x / W;
    const int gstride = (int)gridDim.x * nwaves;
    const int gstart = (int)blockIdx.x * nwaves + lid / W;
    const int nch = K >> 3;
    for (int row = gstart; row < N; row += gstride) {
        float sum = 0.0f;
        for (int c = lane; c < nch; c += W) {
            float xv[8];
            AceXLoader<T>::load(x, c << 3, xv);
            ace_gemv_row_acc<FMT>(sum, wq, row, N, K, c << 3, xv);
        }
        if (lane == 0) {
            for (int kt = nch << 3; kt < K; kt++)
                sum += ace_to_f32(x[kt]) * FMT::tail(wq, row, K, kt);
        }
#pragma unroll
        for (int off = W >> 1; off > 0; off >>= 1) sum += ACE_SHDN(sum, off);
        if (lane == 0) ace_store_f32(&y[row], sum);
    }
}

/* K 量化单列主体：条件满足走快路径，否则回落通用路径。两条都是行组
 * grid-stride，因此 host 侧可把 grid 限制成持久块。
 * 注意：三种格式都内联进同一个内核入口，实例数与寄存器压力会互相影响
 * （AQ4_K F32/BF16 实测会掉到 230/250 GB/s）。 */
template <typename T, typename DEC, typename FMT>
__device__ __forceinline__ void ace_gemv_kquant_body(const T* x, const unsigned int* wq,
                                                     T* y, int N, int K, float* xs_lds) {
    const int W = ACE_WAVEFRONT_SIZE;
    if (K >= 1024 && (K & 255) == 0 && (K / DEC::ELEMS) >= W &&
        ((((size_t)x) & 15u) == 0u) && ((((size_t)wq) & 15u) == 0u)) {
        int rq = ace_gemv_kquant_rows_per_wave(N, K);
        if (rq > DEC::MAX_RQ) rq = DEC::MAX_RQ;
        const unsigned char* wb = (const unsigned char*)wq;
        bool lds = (sizeof(T) == 4) && xs_lds && (K <= ACE_GEMV_Q80_LDS_MAXK);
        if (lds)
            ace_gemv_stage_x_f32((const float*)x, K, xs_lds, (int)threadIdx.x,
                                 (int)blockDim.x);
        const float* xs = lds ? xs_lds : NULL;
        if (lds && rq == 4)
            ace_gemv_kquant_fast<T, DEC, 4, true>(x, wb, y, N, K, xs);
        else if (lds && rq == 2)
            ace_gemv_kquant_fast<T, DEC, 2, true>(x, wb, y, N, K, xs);
        else if (lds)
            ace_gemv_kquant_fast<T, DEC, 1, true>(x, wb, y, N, K, xs);
        else if (rq == 4)
            ace_gemv_kquant_fast<T, DEC, 4, false>(x, wb, y, N, K, NULL);
        else if (rq == 2)
            ace_gemv_kquant_fast<T, DEC, 2, false>(x, wb, y, N, K, NULL);
        else
            ace_gemv_kquant_fast<T, DEC, 1, false>(x, wb, y, N, K, NULL);
        return;
    }
    ace_gemv_kquant_rows<T, FMT>(x, wq, y, N, K);
}

template <typename T>
__device__ __forceinline__ void ace_gemv_q8_body(const T* x, const unsigned int* wq,
                                                 const float* sc, T* y, int N, int K,
                                                 float* xs_lds) {
    /* v1.10.0：K%16==0 且 x/wq 16B 对齐时进入向量化快路径：
     *   - 每线程每次读一个 uint4（16 个 int8 权重）+ 两个 8 元素向量激活；
     *   - 每 wavefront 处理 RQ 行（2/1，按 N/K 选择），激活在行间复用；
     *   - 持久 grid（host 把 grid 限制在 <=512 blocks），wave grid-stride
     *     遍历行组，避免极大 grid 的调度开销。
     * 其余 K（非 16 倍数 / 非对齐）退回落后的逐 32 元素块 + 标量尾路径，
     * 语义与旧实现一致。 */
    int lid = (int)threadIdx.x;
    int bsize = (int)blockDim.x;
    int W = ACE_WAVEFRONT_SIZE;
    int lane = lid & (W - 1);
    int wave = lid / W;
    int nwaves = bsize / W;
    int gstride = (int)gridDim.x * nwaves;
    int gstart = (int)blockIdx.x * nwaves + wave;

    if ((K & 15) == 0 && ((((size_t)x) & 15u) == 0u) &&
        ((((size_t)wq) & 15u) == 0u)) {
        int rq = ace_gemv_q8_rows_per_wave(N, K);
        bool lds = (sizeof(T) == 4) && xs_lds && (K <= ACE_GEMV_Q80_LDS_MAXK);
        if (lds) ace_gemv_stage_x_f32((const float*)x, K, xs_lds, lid, bsize);
        const float* xs = lds ? xs_lds : NULL;
        if (lds && rq == 2)
            ace_gemv_q8_fast<T, 2, true>(x, wq, sc, y, N, K, lane, gstart, gstride, xs);
        else if (lds)
            ace_gemv_q8_fast<T, 1, true>(x, wq, sc, y, N, K, lane, gstart, gstride, xs);
        else if (rq == 2)
            ace_gemv_q8_fast<T, 2, false>(x, wq, sc, y, N, K, lane, gstart, gstride, NULL);
        else
            ace_gemv_q8_fast<T, 1, false>(x, wq, sc, y, N, K, lane, gstart, gstride, NULL);
        return;
    }

    /* 通用路径（尾形状 / 非对齐）：每 wavefront 一行，逐 32 块 + 标量尾部。 */
    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    for (int row = gstart; row < N; row += gstride) {
        const unsigned int* wr = wq + (size_t)row * (size_t)kw;
        const float* sr = sc + (size_t)row * (size_t)scw;
        float sum = 0.0f;
        int kb_full = K >> 5;
        int kw_full = kb_full << 3;
        if (kw_full > 0) {
            for (int wi = lane; wi < kw_full; wi += W) {
                unsigned int word = wr[wi];
                int k0 = wi << 2;
                float xv[4];
                for (int i = 0; i < 4; i++) xv[i] = ace_to_f32(x[k0 + i]);
                float s = sr[k0 >> 5];
                int q0 = ((int)(word << 24)) >> 24;
                int q1 = ((int)(word << 16)) >> 24;
                int q2 = ((int)(word << 8)) >> 24;
                int q3 = ((int)word) >> 24;
                sum += xv[0] * (float)q0 * s;
                sum += xv[1] * (float)q1 * s;
                sum += xv[2] * (float)q2 * s;
                sum += xv[3] * (float)q3 * s;
            }
        }
        int k_tail0 = kb_full << 5;
        for (int k = k_tail0 + lane; k < K; k += W) {
            unsigned int word = wr[k >> 2];
            int q = ((int)(word << (24 - ((k & 3) * 8)))) >> 24;
            sum += ace_to_f32(x[k]) * (float)q * sr[k >> 5];
        }
#pragma unroll
        for (int off = W >> 1; off > 0; off >>= 1)
            sum += ACE_SHDN(sum, off);
        if (lane == 0) ace_store_f32(&y[row], sum);
    }
}

/* ---- v1.12.0：small-M batch GEMV 的 LDS 分块快路径 ----
 * 旧实现（ace_gemv_quant_batch_body）每个行组都从全局/L1 重读一遍 M 行激活：
 * K=4096、M=7 时激活读取量约为权重字节的 12 倍，而 gfx906 的 L1 只有 16KB，
 * 装不下 M×K 的激活，只能反复打 L2。MI50 实测 M=7 只有 33~48 GB/s
 * （同形状单行 168 GB/s），rocprofv3 显示寄存器只有 2 waves/SIMD、
 * 内存单元 31% 的周期在停等。
 *
 * 新实现把激活按 SLAB=512 元素切片搬进 LDS（fp32），权重仍从全局流式读取、
 * 每个字节只读一次，激活的重复读取全部落在 LDS（gfx906 约 13 TB/s 量级）：
 *   - 每个 wave 负责 R 行输出，MPAD 行激活的累加器跨整个 K 保留；
 *   - block 内线程协作把 M×ns 个激活转成 fp32 写进 LDS（每次 8 元素向量化）；
 *   - 每 8 元素块：解码 R 行权重（FMT::load8 + ext4，与单行路径同一段代码），
 *     读 MPAD 行激活（float4 ×2 = 2 条 LDS.128），做 R×MPAD×8 次 FMA；
 *   - 结束时 wave 内 shuffle 归约 R×MPAD 个部分和。
 * 逐元素语义与单行/旧 batch 路径完全一致（同一 load8/ext4 与 A*q+C），只有
 * 求和顺序不同。K%8!=0 或 M>8 时回退旧实现。
 *
 * xs 由 kernel 入口静态分配、按参数下传：fmt 分发里若各分支自行声明 __shared__
 * 数组，LDS 会按实例数累加（3 MPAD × 5 fmt × 16KB），可能越过 64KB 上限。 */
/* Q8 small-M 的分块：v1.26.0 单独一档，用 32KB LDS 换一半的屏障次数 */
#define ACE_GEMV_Q8_SLAB 1024

template <typename T, typename FMT, int MPAD, int R>
__device__ __forceinline__ void ace_gemv_quant_batch_lds_body(const T* x, const unsigned int* wq,
                                                              T* y, int N, int K, int M,
                                                              float* xs) {
    const int SLAB = ACE_GEMV_BATCH_SLAB;
    int ws = (int)warpSize;
    int lid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;
    int lane = lid % ws;
    int wid = lid / ws;
    int nwarps = nthreads / ws;
    int rows_per_block = nwarps * R;
    int ntiles = (N + rows_per_block - 1) / rows_per_block;
    for (int tile = (int)blockIdx.x; tile < ntiles; tile += (int)gridDim.x) {
        /* 行号在整个 block 内按下标算出：块屏障要求所有 warp 走同样的路径，
         * 因此超出 N 的 warp 收敛到 N-1 行冗余计算，只是不写回。 */
        int rbase = tile * rows_per_block + wid * R;
        if (rbase >= N) rbase = N - 1;
        float acc[R][MPAD];
        #pragma unroll
        for (int r = 0; r < R; r++)
            #pragma unroll
            for (int m = 0; m < MPAD; m++) acc[r][m] = 0.0f;
        for (int kb = 0; kb < K; kb += SLAB) {
            int ns = (K - kb < SLAB) ? (K - kb) : SLAB;
            __syncthreads();
            /* 装载 MPAD 行（M<MPAD 时多出的行填最后一行，省掉计算期的行号钳位） */
            int nvec = (MPAD * ns) >> 3;
            for (int i = lid; i < nvec; i += nthreads) {
                int mr = (i << 3) / ns;
                int k = (i << 3) - mr * ns;
                float xv[8];
                AceXLoader<T>::load(x + (size_t)((mr < M) ? mr : (M - 1)) * K + kb + k, 0, xv);
                float4* dst = (float4*)(xs + mr * SLAB + k);
                dst[0] = make_float4(xv[0], xv[1], xv[2], xv[3]);
                dst[1] = make_float4(xv[4], xv[5], xv[6], xv[7]);
            }
            __syncthreads();
            for (int c = lane; (c << 3) < ns; c += ws) {
                int k0 = c << 3;
                float wv[R][8];
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    int rr = (rbase + r < N) ? (rbase + r) : rbase;
                    ace_gemv_row_weights<FMT>(wq, rr, N, K, kb + k0, wv[r]);
                }
                const float4* px = (const float4*)(xs + k0);
                #pragma unroll
                for (int m = 0; m < MPAD; m++) {
                    float4 a0 = px[0];
                    float4 a1 = px[1];
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        float d = a0.x * wv[r][0] + a0.y * wv[r][1] + a0.z * wv[r][2] +
                                  a0.w * wv[r][3] + a1.x * wv[r][4] + a1.y * wv[r][5] +
                                  a1.z * wv[r][6] + a1.w * wv[r][7];
                        acc[r][m] += d;
                    }
                    px += SLAB / 4;   /* 下一行激活：尾地址算术，避免每行的乘法+钳位 */
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; r++) {
            if (rbase + r < N) {
                #pragma unroll
                for (int m = 0; m < MPAD; m++) {
                    if (m < M) {
                        float v = acc[r][m];
                        for (int off = ws >> 1; off > 0; off >>= 1) v += ACE_SHDN(v, off);
                        if (lane == 0) ace_store_f32(&y[(size_t)m * N + rbase + r], v);
                    }
                }
            }
        }
    }
}

/* ---- v1.13.0：Q4_K 专用 batch 快路径（布局量提到 K 循环外 + 无分支取缩放） ----
 *
 * v1.12.0 的通用 LDS 分块路径每个 8 元素块都要重算 super-block 基址、b/kk/j
 * 与 q 偏移，并对 j<4 / j>=4 走两条缩放取法。rocprofv3（SQ_INSTS_VALU）实测
 * MI50 M=8 每个 8 元素块 422 条指令里只有 128 条是真正的 FMA（3.3 条/MAC）。
 * 这里把每个 (lane, 输出行) 的 super-block 基址与 j/g/l0/p0 在 K 循环外算一次，
 * 块内只剩“基址 + 常量偏移”的 16B/8B 两次读取，缩放用 cndmask 合成而非分支。
 *
 * 几何：SLAB = 8*waveSize（wave64 为 512），每个 lane 在每片内正好处理一个
 * 8 元素块，因此 compute 段没有内层循环。 */
template <typename T, int MPAD, int R>
__device__ __forceinline__ void ace_gemv_q4k_batch_lds_body(const T* x, const unsigned int* wq,
                                                            T* y, int N, int K, int M, float* xs) {
    const int SLAB = 8 * (int)warpSize;
    int ws = (int)warpSize;
    int lid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;
    int lane = lid % ws;
    int wid = lid / ws;
    int nwarps = nthreads / ws;
    int rows_per_block = nwarps * R;
    int ntiles = (N + rows_per_block - 1) / rows_per_block;
    int nb = (K + 255) >> 8;
    /* 每个 lane 在 super-block 内的固定布局（与 K 循环无关） */
    int kk = (lane << 3) & 255;
    int jj = kk >> 5;
    int pp0 = (jj & 1) ? 4 : 0;
    int qoff = 4 + 8 * (kk >> 6) + ((kk & 31) >> 2);
    int sbidx = (lane << 3) >> 8;
    int sbstep = (SLAB >> 8) * 36;
    for (int tile = (int)blockIdx.x; tile < ntiles; tile += (int)gridDim.x) {
        int rbase = tile * rows_per_block + wid * R;
        if (rbase >= N) rbase = N - 1;
        const unsigned int* sbp[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            int rr = (rbase + r < N) ? (rbase + r) : rbase;
            sbp[r] = wq + ((size_t)rr * (size_t)nb + sbidx) * 36;
        }
        float acc[R][MPAD];
        #pragma unroll
        for (int r = 0; r < R; r++)
            #pragma unroll
            for (int m = 0; m < MPAD; m++) acc[r][m] = 0.0f;
        for (int kb = 0; kb < K; kb += SLAB) {
            int ns = (K - kb < SLAB) ? (K - kb) : SLAB;
            __syncthreads();
            /* 装载 MPAD 行激活（M<MPAD 时多出的行填最后一行，计算期不再钳位） */
            int nvec = (MPAD * ns) >> 3;
            for (int i = lid; i < nvec; i += nthreads) {
                int mr = (i << 3) / ns;
                int k = (i << 3) - mr * ns;
                float xv[8];
                AceXLoader<T>::load(x + (size_t)((mr < M) ? mr : (M - 1)) * K + kb + k, 0, xv);
                float4* dst = (float4*)(xs + mr * SLAB + k);
                dst[0] = make_float4(xv[0], xv[1], xv[2], xv[3]);
                dst[1] = make_float4(xv[4], xv[5], xv[6], xv[7]);
            }
            __syncthreads();
            if ((lane << 3) < ns) {
                /* 该 lane 的 8 元素块：R 行权重各一次 16B 头 + 8B 量化读取，
                 * 解码结果在 MPAD 行激活间复用。 */
                float wv[R][8];
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    uint4 hd = *(const uint4*)sbp[r];
                    unsigned int dd = hd.x, s0 = hd.y, s1 = hd.z, s2 = hd.w;
                    int jm = jj & 3;
                    int sj = (int)((s2 >> (jm * 8)) & 255u);
                    int scA = (int)((s0 >> (jm * 8)) & 63u);
                    int mnA = (int)((s1 >> (jm * 8)) & 63u);
                    int scB = (sj & 15) | (((int)((s0 >> (jm * 8)) & 255u) >> 6) << 4);
                    int mnB = (sj >> 4) | (((int)((s1 >> (jm * 8)) & 255u) >> 6) << 4);
                    float A = ace_f16bits_to_f32((unsigned short)(dd & 0xFFFFu)) *
                              (float)((jj < 4) ? scA : scB);
                    float C = -ace_f16bits_to_f32((unsigned short)(dd >> 16)) *
                              (float)((jj < 4) ? mnA : mnB);
                    uint2 w2 = *(const uint2*)(sbp[r] + qoff);
                    wv[r][0] = A * (float)((w2.x >> (pp0 + 0)) & 15u) + C;
                    wv[r][1] = A * (float)((w2.x >> (pp0 + 8)) & 15u) + C;
                    wv[r][2] = A * (float)((w2.x >> (pp0 + 16)) & 15u) + C;
                    wv[r][3] = A * (float)((w2.x >> (pp0 + 24)) & 15u) + C;
                    wv[r][4] = A * (float)((w2.y >> (pp0 + 0)) & 15u) + C;
                    wv[r][5] = A * (float)((w2.y >> (pp0 + 8)) & 15u) + C;
                    wv[r][6] = A * (float)((w2.y >> (pp0 + 16)) & 15u) + C;
                    wv[r][7] = A * (float)((w2.y >> (pp0 + 24)) & 15u) + C;
                }
                const float4* px = (const float4*)(xs + (lane << 3));
                #pragma unroll
                for (int m = 0; m < MPAD; m++) {
                    float4 a0 = px[0];
                    float4 a1 = px[1];
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        acc[r][m] += a0.x * wv[r][0] + a0.y * wv[r][1] + a0.z * wv[r][2] +
                                     a0.w * wv[r][3] + a1.x * wv[r][4] + a1.y * wv[r][5] +
                                     a1.z * wv[r][6] + a1.w * wv[r][7];
                    }
                    px += SLAB / 4;
                }
            }
            /* 所有 lane 一起前进到下一个 slab 的 super-block（循环外推进，
             * 避免末片被掩掉的 lane 指针不同步） */
            #pragma unroll
            for (int r = 0; r < R; r++) sbp[r] += sbstep;
        }
        #pragma unroll
        for (int r = 0; r < R; r++) {
            if (rbase + r < N) {
                #pragma unroll
                for (int m = 0; m < MPAD; m++) {
                    if (m < M) {
                        float v = acc[r][m];
                        for (int off = ws >> 1; off > 0; off >>= 1) v += ACE_SHDN(v, off);
                        if (lane == 0) ace_store_f32(&y[(size_t)m * N + rbase + r], v);
                    }
                }
            }
        }
    }
}

/* ---- v1.25.0：Q8_PACKED 的 small-M batch 快路径（MTP / 投机解码验证窗口）----
 *
 * 与上面 Q4_K 的 LDS 分块路径同构（激活按 SLAB 切片进 LDS、每 wave R 行、
 * 每 8 元素块解 R 行权重后对 MPAD 行激活做 FMA），差异只在权重解码：
 * Q8_PACKED 的行是 K 个 int8（每字 4 个）+ 每 32 元素一个 float 缩放，所以
 *   - 一个 8 元素块正好是 2 个字（8 字节），一次 uint2 读；
 *   - 整块共用一个缩放（块内 8 元素落在同一个 32 元素缩放块里，SLAB 与 32 对齐）；
 *   - 符号扩展用“左移 24 + 算术右移 24”，与单列快路径同一套指令。
 * 要求 K%8==0 且 wq 8 字节对齐（uint2 读）；其余形状回退
 * ace_gemv_q8_batch_rows（每 wave 一行、M 行循环、标量尾）。 */
/* V16=1 时每个 lane 一次处理 16 个元素（一次 uint4 读 = 16 个 int8），
 * 未完成访存请求翻倍、指令数减半。这解决了中小 N 的带宽问题：v1.25.0 的
 * 8 元素版本在 N=2048 只有 158 GB/s（每 wave 每轮只发起 8 字节读，K 循环
 * 无法流水），N=248320 却有 527 GB/s。16 元素块不跨 32 元素的缩放块，
 * 所以整块仍共用一个缩放（索引 k0>>1）。要求 K%16==0 且 wq 16 字节对齐。 */
template <typename T, int MPAD, int R, int V16 = 0, int SLABV = ACE_GEMV_BATCH_SLAB>
__device__ __forceinline__ void ace_gemv_q8_batch_lds_body(const T* x, const unsigned int* wq,
                                                           const float* sc, T* y, int N, int K,
                                                           int M, float* xs) {
    /* SLABV 是 host 按 N 选的：小 N 用 1024（屏障次数减半，MI50 实测
     * N=256 0.023->0.017 ms、N=2048 0.060->0.052），大 N 用 512（1024 的
     * 32KB LDS 会把每 CU 的 block 数压到 2，head 1.085->1.365 ms）。 */
    const int SLAB = SLABV;
    int ws = (int)warpSize;
    int lid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;
    int lane = lid % ws;
    int wid = lid / ws;
    int nwarps = nthreads / ws;
    int rows_per_block = nwarps * R;
    int ntiles = (N + rows_per_block - 1) / rows_per_block;
    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    for (int tile = (int)blockIdx.x; tile < ntiles; tile += (int)gridDim.x) {
        int rbase = tile * rows_per_block + wid * R;
        if (rbase >= N) rbase = N - 1;
        const unsigned int* wp[R];
        const float* sp[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            int rr = (rbase + r < N) ? (rbase + r) : rbase;
            wp[r] = wq + (size_t)rr * (size_t)kw;
            sp[r] = sc + (size_t)rr * (size_t)scw;
        }
        float acc[R][MPAD];
        #pragma unroll
        for (int r = 0; r < R; r++)
            #pragma unroll
            for (int m = 0; m < MPAD; m++) acc[r][m] = 0.0f;
        for (int kb = 0; kb < K; kb += SLAB) {
            int ns = (K - kb < SLAB) ? (K - kb) : SLAB;
            __syncthreads();
            /* 装载 MPAD 行激活（M<MPAD 时多出的行填最后一行，计算期不再钳位） */
            int nvec = (MPAD * ns) >> 3;
            for (int i = lid; i < nvec; i += nthreads) {
                int mr = (i << 3) / ns;
                int k = (i << 3) - mr * ns;
                float xv[8];
                AceXLoader<T>::load(x + (size_t)((mr < M) ? mr : (M - 1)) * K + kb + k, 0, xv);
                float4* dst = (float4*)(xs + mr * SLAB + k);
                dst[0] = make_float4(xv[0], xv[1], xv[2], xv[3]);
                dst[1] = make_float4(xv[4], xv[5], xv[6], xv[7]);
            }
            __syncthreads();
            if (V16) {
                /* 每 lane 16 个元素：一次 uint4 读 16 个 int8，缩放索引 k0>>1
                 * （16 元素块不跨 32 元素的缩放块），LDS 侧读 4 个 float4。 */
                for (int c = lane; (c << 4) < ns; c += ws) {
                    int k0 = (kb >> 4) + c;
                    float wv[R][16];
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        uint4 w4 = *(const uint4*)(wp[r] + (k0 << 2));
                        float s = sp[r][k0 >> 1];
                        unsigned int w[4] = {w4.x, w4.y, w4.z, w4.w};
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            wv[r][j * 4 + 0] = (float)(((int)(w[j] << 24)) >> 24) * s;
                            wv[r][j * 4 + 1] = (float)(((int)(w[j] << 16)) >> 24) * s;
                            wv[r][j * 4 + 2] = (float)(((int)(w[j] << 8)) >> 24) * s;
                            wv[r][j * 4 + 3] = (float)(((int)w[j]) >> 24) * s;
                        }
                    }
                    const float4* px = (const float4*)(xs + (c << 4));
                    #pragma unroll
                    for (int m = 0; m < MPAD; m++) {
                        float4 a0 = px[0];
                        float4 a1 = px[1];
                        float4 a2 = px[2];
                        float4 a3 = px[3];
                        #pragma unroll
                        for (int r = 0; r < R; r++) {
                            acc[r][m] += a0.x * wv[r][0] + a0.y * wv[r][1] +
                                         a0.z * wv[r][2] + a0.w * wv[r][3] +
                                         a1.x * wv[r][4] + a1.y * wv[r][5] +
                                         a1.z * wv[r][6] + a1.w * wv[r][7] +
                                         a2.x * wv[r][8] + a2.y * wv[r][9] +
                                         a2.z * wv[r][10] + a2.w * wv[r][11] +
                                         a3.x * wv[r][12] + a3.y * wv[r][13] +
                                         a3.z * wv[r][14] + a3.w * wv[r][15];
                        }
                        px += SLAB / 4;
                    }
                }
            } else
            for (int c = lane; (c << 3) < ns; c += ws) {
                int k0 = (kb >> 3) + c;          /* 该 lane 的 8 元素块序号 */
                float wv[R][8];
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    uint2 w2 = *(const uint2*)(wp[r] + (k0 << 1));
                    float s = sp[r][k0 >> 2];
                    int q0 = ((int)(w2.x << 24)) >> 24;
                    int q1 = ((int)(w2.x << 16)) >> 24;
                    int q2 = ((int)(w2.x << 8)) >> 24;
                    int q3 = ((int)w2.x) >> 24;
                    int q4 = ((int)(w2.y << 24)) >> 24;
                    int q5 = ((int)(w2.y << 16)) >> 24;
                    int q6 = ((int)(w2.y << 8)) >> 24;
                    int q7 = ((int)w2.y) >> 24;
                    wv[r][0] = (float)q0 * s; wv[r][1] = (float)q1 * s;
                    wv[r][2] = (float)q2 * s; wv[r][3] = (float)q3 * s;
                    wv[r][4] = (float)q4 * s; wv[r][5] = (float)q5 * s;
                    wv[r][6] = (float)q6 * s; wv[r][7] = (float)q7 * s;
                }
                const float4* px = (const float4*)(xs + (c << 3));
                #pragma unroll
                for (int m = 0; m < MPAD; m++) {
                    float4 a0 = px[0];
                    float4 a1 = px[1];
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        acc[r][m] += a0.x * wv[r][0] + a0.y * wv[r][1] + a0.z * wv[r][2] +
                                     a0.w * wv[r][3] + a1.x * wv[r][4] + a1.y * wv[r][5] +
                                     a1.z * wv[r][6] + a1.w * wv[r][7];
                    }
                    px += SLAB / 4;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; r++) {
            if (rbase + r < N) {
                #pragma unroll
                for (int m = 0; m < MPAD; m++) {
                    if (m < M) {
                        float v = acc[r][m];
                        for (int off = ws >> 1; off > 0; off >>= 1) v += ACE_SHDN(v, off);
                        if (lane == 0) ace_store_f32(&y[(size_t)m * N + rbase + r], v);
                    }
                }
            }
        }
    }
}

/* Q8_PACKED batch 的通用回退：每 wave 一行、M 行顺序、逐 8 元素块 + 标量尾。
 * 语义与 ace_gemv_q8_body 的通用路径逐元素一致（同一布局与同一缩放索引）。 */
template <typename T>
__device__ __forceinline__ void ace_gemv_q8_batch_rows(const T* x, const unsigned int* wq,
                                                       const float* sc, T* y, int N, int K, int M) {
    int W = ACE_WAVEFRONT_SIZE;
    int lid = (int)threadIdx.x;
    int lane = lid & (W - 1);
    int nwaves = (int)blockDim.x / W;
    int gstride = (int)gridDim.x * nwaves;
    int gstart = (int)blockIdx.x * nwaves + lid / W;
    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    int nch = K >> 3;
    for (int row = gstart; row < N; row += gstride) {
        const unsigned int* wr = wq + (size_t)row * (size_t)kw;
        const float* sr = sc + (size_t)row * (size_t)scw;
        for (int m = 0; m < M; m++) {
            const T* xm = x + (size_t)m * K;
            float sum = 0.0f;
            for (int c = lane; c < nch; c += W) {
                int k0 = c << 3;
                unsigned int w0 = wr[k0 >> 2];
                unsigned int w1 = wr[(k0 >> 2) + 1];
                float s = sr[k0 >> 5];
                float xv[8];
                AceXLoader<T>::load(xm, k0, xv);
                int q0 = ((int)(w0 << 24)) >> 24;
                int q1 = ((int)(w0 << 16)) >> 24;
                int q2 = ((int)(w0 << 8)) >> 24;
                int q3 = ((int)w0) >> 24;
                int q4 = ((int)(w1 << 24)) >> 24;
                int q5 = ((int)(w1 << 16)) >> 24;
                int q6 = ((int)(w1 << 8)) >> 24;
                int q7 = ((int)w1) >> 24;
                sum += xv[0] * (float)q0 * s + xv[1] * (float)q1 * s +
                       xv[2] * (float)q2 * s + xv[3] * (float)q3 * s +
                       xv[4] * (float)q4 * s + xv[5] * (float)q5 * s +
                       xv[6] * (float)q6 * s + xv[7] * (float)q7 * s;
            }
#pragma unroll
            for (int off = W >> 1; off > 0; off >>= 1) sum += ACE_SHDN(sum, off);
            if (lane == 0) {
                for (int k = nch << 3; k < K; k++) {
                    unsigned int word = wr[k >> 2];
                    int q = ((int)(word << (24 - ((k & 3) * 8)))) >> 24;
                    sum += ace_to_f32(xm[k]) * (float)q * sr[k >> 5];
                }
                ace_store_f32(&y[(size_t)m * N + row], sum);
            }
        }
    }
}

/* MPAD 由 host 侧按 M 选定（2/4/8），R 固定 4 行/wave */template <typename T, typename FMT, int MPAD>
__device__ __forceinline__ void ace_gemv_batch_lds_fmt(const T* x, const unsigned int* wq,
                                                       T* y, int N, int K, int M, float* xs) {
    ace_gemv_quant_batch_lds_body<T, FMT, MPAD, ACE_GEMV_BATCH_ROWS>(x, wq, y, N, K, M, xs);
}
template <typename T, int MPAD>
__device__ __forceinline__ void ace_gemv_batch_lds(const T* x, const unsigned int* wq,
                                                   T* y, int N, int K, int M, int fmt,
                                                   float* xs) {
    switch (fmt) {
        case 11:
            /* MPAD<=4 用 Q4_K 专用快路径（布局量外提 + 无分支缩放，寄存器够用）；
             * MPAD=8 时专用路径的 ~54 个活跃寄存器在 4 waves/SIMD 目标下退化成
             * 大量 spill（实测 0.117 -> 0.344 ms），仍走通用 LDS 分块路径。 */
            if (MPAD >= 8)
                ace_gemv_batch_lds_fmt<T, AceFmtQ4K, MPAD>(x, wq, y, N, K, M, xs);
            else
                ace_gemv_q4k_batch_lds_body<T, MPAD, 2>(x, wq, y, N, K, M, xs);
            break;
        case 14: ace_gemv_batch_lds_fmt<T, AceFmtQ5K, MPAD>(x, wq, y, N, K, M, xs); break;
        case 15: ace_gemv_batch_lds_fmt<T, AceFmtQ6K, MPAD>(x, wq, y, N, K, M, xs); break;
        default: break;
    }
}

/* ---- fmt 运行期分发（block 内一致，分支开销可忽略；各分支编译期特化） ----
 * xs_lds：F32 入口传入的整行激活 LDS 暂存区（ACE_GEMV_Q80_LDS_MAXK 个 float），
 * F16/BF16 入口传 NULL —— Q8_0/Q8_PACKED 的单列快路径只在 F32 用它。 */
template <typename T>
__device__ __forceinline__ void ace_gemv_dispatch(const T* x, const unsigned int* wq,
                                                  const float* sc, T* y, int N, int K, int fmt,
                                                  float* xs_lds) {
    if (fmt == 10) {  /* ACE_DTYPE_Q8_PACKED */
        ace_gemv_q8_body<T>(x, wq, sc, y, N, K, xs_lds);
        return;
    }
    if (fmt == 13) {  /* ACE_DTYPE_Q8_0：块内联布局，走对齐 16 位读快路径 */
        ace_gemv_q8_0_body<T>(x, wq, y, N, K, xs_lds);
        return;
    }
    if (fmt == 11) {  /* ACE_DTYPE_Q4_K：对齐读 + 点积形式快路径 */
        ace_gemv_kquant_body<T, AceQ4KFastDec, AceFmtQ4K>(x, wq, y, N, K, xs_lds);
        return;
    }
    /* Q5_K/Q6_K 的快路径在独立入口 ace_gemv_k56_dispatch 里（见下），
     * 这里只保留正确性兜底：host 未按 fmt 选入口时仍能算对。 */
    if (fmt == 14) { ace_gemv_kquant_rows<T, AceFmtQ5K>(x, wq, y, N, K); return; }
    if (fmt == 15) { ace_gemv_kquant_rows<T, AceFmtQ6K>(x, wq, y, N, K); return; }
    switch (fmt) {
        case 12: ace_gemv_quant_body<T, AceFmtQ40>(x, wq, y, N, K); break;
        default: break;
    }
}

/* ---- Q5_K/Q6_K 单列专用入口 ----
 *
 * 三种 K 量化的快路径如果都内联进同一个内核入口，寄存器分配会取三者的并集：
 * MI50 实测 Q4_K F32/BF16 从 317/344 掉到 230/250 GB/s（F16 不受影响），
 * Q6_K 的 F16 从 455 掉到 360。因此 host 按 fmt 选入口，每个入口只带一种
 * 格式的快路径 + 通用兜底。 */
template <typename T, typename DEC, typename FMT>
__device__ __forceinline__ void ace_gemv_kfmt_entry(const T* x, const unsigned int* wq,
                                                    T* y, int N, int K, float* xs_lds) {
    ace_gemv_kquant_body<T, DEC, FMT>(x, wq, y, N, K, xs_lds);
}

template <typename T>
__device__ __forceinline__ void ace_gemv_batch_dispatch(const T* x, const unsigned int* wq,
                                                        T* y, int N, int K, int M, int fmt,
                                                        float* xs) {
    /* v1.12.0：M<=8 且 K%8==0 走 LDS 分块快路径（仅 K-quant：Q4_K/Q5_K/Q6_K，
     * Q4_0/Q8_0 的 batch 用量极小，留在旧实现以压低寄存器压力）；其余回退。
     * v1.27.0 试过给 Q8_0（fmt 13）也写一版 LDS 分块，实测退步，没有留下：
     * 每 wave 一行权重、MPAD 列并行时，LDS 每列都要重读同一段激活，
     * M=4/6 反而更慢（2048->512 的 4 列 28.9->20.5 GB/s、6 列 68.2->55.0）。
     * Q8_0 的多列要赢，得换几何（每 lane 一行、激活用寄存器/shuffle 广播），
     * 不是把 Q8_PACKED 的分块搬过来。 */
    if ((fmt == 11 || fmt == 14 || fmt == 15) && (K & 7) == 0 && M >= 1 && M <= 8) {
        if (M <= 2) {
            ace_gemv_batch_lds<T, 2>(x, wq, y, N, K, M, fmt, xs);
        } else if (M <= 4) {
            ace_gemv_batch_lds<T, 4>(x, wq, y, N, K, M, fmt, xs);
        } else {
            ace_gemv_batch_lds<T, 8>(x, wq, y, N, K, M, fmt, xs);
        }
        return;
    }
    switch (fmt) {
        case 11: ace_gemv_quant_batch_body<T, AceFmtQ4K>(x, wq, y, N, K, M); break;
        case 14: ace_gemv_quant_batch_body<T, AceFmtQ5K>(x, wq, y, N, K, M); break;
        case 15: ace_gemv_quant_batch_body<T, AceFmtQ6K>(x, wq, y, N, K, M); break;
        case 12: ace_gemv_quant_batch_body<T, AceFmtQ40>(x, wq, y, N, K, M); break;
        case 13: ace_gemv_quant_batch_body<T, AceFmtQ80>(x, wq, y, N, K, M); break;
        default: break;
    }
}

/* Q8_PACKED 的 batch 入口分发（builtin_gemv_batch_q8）：M<=8、K%8==0、
 * wq 8 字节对齐时走 LDS 分块快路径，其余走通用回退。 */
template <typename T, int SLABV = ACE_GEMV_BATCH_SLAB>
__device__ __forceinline__ void ace_gemv_batch_q8_dispatch(const T* x, const unsigned int* wq,
                                                           const float* sc, T* y, int N, int K,
                                                           int M, float* xs) {
    if (sc && (K & 7) == 0 && ((((size_t)wq) & 7u) == 0u) && M >= 1 && M <= 8) {
        /* MPAD 按 M 精确选（1/2/3/4/8）：MPAD 决定每个 8 元素块的 FMA 次数，
         * 用大一档就是白算。MI50 实测 12352x2048 F16 M=1 用 MPAD=2 是
         * 0.087 ms，用 MPAD=1 是 0.062 ms（与单列内核持平）。
         * V16（每 lane 16 元素）实测全面退步（MI50：12352x2048 M=1
         * 360->268 GB/s、head 527->374），原因是 wv[16]+4 个 float4 让寄存器
         * 溢出，所以默认一律走 8 元素。 */
        if (M <= 1) {
            ace_gemv_q8_batch_lds_body<T, 1, ACE_GEMV_BATCH_ROWS, 0, SLABV>(x, wq, sc, y, N, K, M, xs);
        } else if (M <= 2) {
            ace_gemv_q8_batch_lds_body<T, 2, ACE_GEMV_BATCH_ROWS, 0, SLABV>(x, wq, sc, y, N, K, M, xs);
        } else if (M <= 3) {
            ace_gemv_q8_batch_lds_body<T, 3, ACE_GEMV_BATCH_ROWS, 0, SLABV>(x, wq, sc, y, N, K, M, xs);
        } else if (M <= 4) {
            ace_gemv_q8_batch_lds_body<T, 4, ACE_GEMV_BATCH_ROWS, 0, SLABV>(x, wq, sc, y, N, K, M, xs);
        } else {
            ace_gemv_q8_batch_lds_body<T, 8, ACE_GEMV_BATCH_ROWS, 0, SLABV>(x, wq, sc, y, N, K, M, xs);
        }
        return;
    }
    ace_gemv_q8_batch_rows<T>(x, wq, sc, y, N, K, M);
}

/* Q8_PACKED batch 的小 N 变体（v1.26.0）：SLAB=1024。
 *
 * 中小 N 的瓶颈是 LDS 分块带来的屏障次数与并行度，而不是指令：N=2048 只有
 * 256 个 block。分块翻倍后 K=2048 只剩 2 次屏障，MI50 实测 N=256
 * 0.023->0.017 ms、N=2048x4096 0.060->0.052 ms；但 32KB 的静态 LDS 会把每
 * CU 的 block 数压到 2，N 大时反而慢（head 1.085->1.365 ms），所以 host 只在
 * N<=4096 时选这个入口。 */
template <typename T>
__device__ __forceinline__ void ace_gemv_batch_q8_dispatch_s1024(const T* x,
                                                                 const unsigned int* wq,
                                                                 const float* sc, T* y,
                                                                 int N, int K, int M, float* xs) {
    ace_gemv_batch_q8_dispatch<T, ACE_GEMV_Q8_SLAB>(x, wq, sc, y, N, K, M, xs);
}

#endif /* ACE_GEMV_QUANT_DEVICE_H */
