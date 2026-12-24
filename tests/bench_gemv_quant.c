/**
 * @file bench_gemv_quant.c
 * @brief 自定义量化 GEMV 内核性能测试
 *        （原内置 k_gemv_q8 / q8_0 / q4_0 / q4k / q5k / q6k 逐个移出为测试用例）
 *
 * 所有内核都是普通用户级 ACE_KERNEL 源码，只使用公开原语：
 *   ACE_SHARED + k_reduce_sum（shuffle 快速路径）+ k_to_float / k_from_float。
 * 每个格式先做小形状正确性校验（含 K 非对齐尾部），再做解码吞吐计时。
 *
 * 用法: bench_gemv_quant [device_type]   例如 bench_gemv_quant CUDA
 * 输出: 各量化格式的等效权重带宽（GB/s）与 GFLOPS。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"
#include "qwen4_kernels.h"

/* ============================================================================
 * 内核：每 block 计算一行输出，block=256 线程，grid=(N,1,1)
 * ============================================================================ */

/* 自定义打包 Q8_PACKED：unsigned int 中 4 个 int8 + 每 32 元素 float 缩放 */
ACE_KERNEL(bench_gemv_q8,
    void bench_gemv_q8(int N, int K, T* x, unsigned int* wq, float* sc, T* y) {
        ACE_SHARED(float, work, 256);
        int row = BID_X;
        if (row < N) {
            int kw = (K + 3) >> 2;
            int scw = (K + 31) >> 5;
            float sum = 0.0f;
            for (int k = LID; k < K; k += BSIZE) {
                unsigned int word = wq[row * kw + (k >> 2)];
                int q = (int)((word >> ((k & 3) * 8)) & 255u);
                if (q >= 128) q -= 256;
                float s = sc[row * scw + (k >> 5)];
                sum += k_to_float(x[k]) * (float)q * s;
            }
            k_reduce_sum(sum, work);
            if (LID == 0) y[row] = k_from_float(work[0]);
        }
    }
)

/* GGUF Q8_0：34 B / 32 元素（fp16 d + 32 个 int8） */
ACE_KERNEL(bench_gemv_q8_0,
    void bench_gemv_q8_0(int N, int K, T* x, unsigned char* wq, T* y) {
        ACE_SHARED(float, work, 256);
        int row = BID_X;
        if (row < N) {
            int nb = (K + 31) >> 5;
            float sum = 0.0f;
            for (int k = LID; k < K; k += BSIZE) {
                int b = k >> 5;
                int kk = k & 31;
                size_t base = ((size_t)row * nb + b) * 34;
                int hb = (int)wq[base + 0] | ((int)wq[base + 1] << 8);
                int sgn = (hb >> 15) & 1;
                int ex = (hb >> 10) & 31;
                int man = hb & 1023;
                float d;
                if (ex == 0) d = (float)man * 5.9604644775390625e-8f;
                else {
                    union { unsigned int u; float f; } cv;
                    cv.u = ((unsigned int)sgn << 31) | ((unsigned int)(ex + 112) << 23) |
                           ((unsigned int)man << 13);
                    d = cv.f;
                }
                int q = (int)wq[base + 2 + kk];
                if (q >= 128) q -= 256;
                sum += k_to_float(x[k]) * d * (float)q;
            }
            k_reduce_sum(sum, work);
            if (LID == 0) y[row] = k_from_float(work[0]);
        }
    }
)

/* GGUF Q4_0：18 B / 32 元素（fp16 d + 16 字节 nibble） */
ACE_KERNEL(bench_gemv_q4_0,
    void bench_gemv_q4_0(int N, int K, T* x, unsigned char* wq, T* y) {
        ACE_SHARED(float, work, 256);
        int row = BID_X;
        if (row < N) {
            int nb = (K + 31) >> 5;
            float sum = 0.0f;
            for (int k = LID; k < K; k += BSIZE) {
                int b = k >> 5;
                int kk = k & 31;
                size_t base = ((size_t)row * nb + b) * 18;
                int hb = (int)wq[base + 0] | ((int)wq[base + 1] << 8);
                int sgn = (hb >> 15) & 1;
                int ex = (hb >> 10) & 31;
                int man = hb & 1023;
                float d;
                if (ex == 0) d = (float)man * 5.9604644775390625e-8f;
                else {
                    union { unsigned int u; float f; } cv;
                    cv.u = ((unsigned int)sgn << 31) | ((unsigned int)(ex + 112) << 23) |
                           ((unsigned int)man << 13);
                    d = cv.f;
                }
                int qb = (int)wq[base + 2 + (kk & 15)];
                int q = (kk < 16) ? (qb & 15) : (qb >> 4);
                sum += k_to_float(x[k]) * d * (float)(q - 8);
            }
            k_reduce_sum(sum, work);
            if (LID == 0) y[row] = k_from_float(work[0]);
        }
    }
)

/* GGUF Q4_K：144 B / 256 元素（d/dmin fp16 + 12B 缩放 + 128B nibble） */
ACE_KERNEL(bench_gemv_q4k,
    void bench_gemv_q4k(int N, int K, T* x, unsigned char* wq, T* y) {
        ACE_SHARED(float, work, 256);
        int row = BID_X;
        if (row < N) {
            int nb = (K + 255) >> 8;
            float sum = 0.0f;
            for (int k = LID; k < K; k += BSIZE) {
                int b = k >> 8;
                int kk = k & 255;
                size_t base = ((size_t)row * nb + b) * 144;
                int hb = (int)wq[base + 0] | ((int)wq[base + 1] << 8);
                int mb = (int)wq[base + 2] | ((int)wq[base + 3] << 8);
                int s1 = (hb >> 15) & 1;
                int e1 = (hb >> 10) & 31;
                int m1 = hb & 1023;
                int s2 = (mb >> 15) & 1;
                int e2 = (mb >> 10) & 31;
                int m2 = mb & 1023;
                float d;
                float dmin;
                if (e1 == 0) d = (float)m1 * 5.9604644775390625e-8f;
                else {
                    union { unsigned int u; float f; } cv;
                    cv.u = ((unsigned int)s1 << 31) | ((unsigned int)(e1 + 112) << 23) |
                           ((unsigned int)m1 << 13);
                    d = cv.f;
                }
                if (e2 == 0) dmin = (float)m2 * 5.9604644775390625e-8f;
                else {
                    union { unsigned int u; float f; } cv;
                    cv.u = ((unsigned int)s2 << 31) | ((unsigned int)(e2 + 112) << 23) |
                           ((unsigned int)m2 << 13);
                    dmin = cv.f;
                }
                int j = kk >> 5;
                int sc;
                int mn;
                if (j < 4) {
                    sc = wq[base + 4 + j] & 63;
                    mn = wq[base + 8 + j] & 63;
                } else {
                    sc = (wq[base + 8 + j] & 15) | ((wq[base + j] >> 6) << 4);
                    mn = (wq[base + 8 + j] >> 4) | ((wq[base + 4 + j] >> 6) << 4);
                }
                int g = kk >> 6;
                int l = kk & 31;
                int q = wq[base + 16 + 32 * g + l];
                q = (j & 1) ? (q >> 4) : (q & 15);
                sum += k_to_float(x[k]) * (d * (float)sc * (float)q - dmin * (float)mn);
            }
            k_reduce_sum(sum, work);
            if (LID == 0) y[row] = k_from_float(work[0]);
        }
    }
)

/* GGUF Q5_K：176 B / 256 元素（d/dmin fp16 + 12B 缩放 + 32B qh + 128B ql） */
ACE_KERNEL(bench_gemv_q5k,
    void bench_gemv_q5k(int N, int K, T* x, unsigned char* wq, T* y) {
        ACE_SHARED(float, work, 256);
        int row = BID_X;
        if (row < N) {
            int nb = (K + 255) >> 8;
            float sum = 0.0f;
            for (int k = LID; k < K; k += BSIZE) {
                int b = k >> 8;
                int kk = k & 255;
                size_t base = ((size_t)row * nb + b) * 176;
                int hb = (int)wq[base + 0] | ((int)wq[base + 1] << 8);
                int mb = (int)wq[base + 2] | ((int)wq[base + 3] << 8);
                int s1 = (hb >> 15) & 1;
                int e1 = (hb >> 10) & 31;
                int m1 = hb & 1023;
                int s2 = (mb >> 15) & 1;
                int e2 = (mb >> 10) & 31;
                int m2 = mb & 1023;
                float d;
                float dmin;
                if (e1 == 0) d = (float)m1 * 5.9604644775390625e-8f;
                else {
                    union { unsigned int u; float f; } cv;
                    cv.u = ((unsigned int)s1 << 31) | ((unsigned int)(e1 + 112) << 23) |
                           ((unsigned int)m1 << 13);
                    d = cv.f;
                }
                if (e2 == 0) dmin = (float)m2 * 5.9604644775390625e-8f;
                else {
                    union { unsigned int u; float f; } cv;
                    cv.u = ((unsigned int)s2 << 31) | ((unsigned int)(e2 + 112) << 23) |
                           ((unsigned int)m2 << 13);
                    dmin = cv.f;
                }
                int j = kk >> 5;
                int sc;
                int mn;
                if (j < 4) {
                    sc = wq[base + 4 + j] & 63;
                    mn = wq[base + 8 + j] & 63;
                } else {
                    sc = (wq[base + 8 + j] & 15) | ((wq[base + j] >> 6) << 4);
                    mn = (wq[base + 8 + j] >> 4) | ((wq[base + 4 + j] >> 6) << 4);
                }
                int g = kk >> 6;
                int nib = (kk >> 5) & 1;
                int l = kk & 31;
                int ql = wq[base + 48 + g * 32 + l];
                int lo = nib ? (ql >> 4) : (ql & 15);
                int qh = wq[base + 16 + l];
                int bit = (qh >> (2 * g + nib)) & 1;
                int q = lo + (bit ? 16 : 0);
                sum += k_to_float(x[k]) * (d * (float)sc * (float)q - dmin * (float)mn);
            }
            k_reduce_sum(sum, work);
            if (LID == 0) y[row] = k_from_float(work[0]);
        }
    }
)

/* GGUF Q6_K：210 B / 256 元素（d fp16 + 128B ql + 64B qh + 16B int8 缩放） */
ACE_KERNEL(bench_gemv_q6k,
    void bench_gemv_q6k(int N, int K, T* x, unsigned char* wq, T* y) {
        ACE_SHARED(float, work, 256);
        int row = BID_X;
        if (row < N) {
            int nb = (K + 255) >> 8;
            float sum = 0.0f;
            for (int k = LID; k < K; k += BSIZE) {
                int b = k >> 8;
                int kk = k & 255;
                size_t base = ((size_t)row * nb + b) * 210;
                int hb = (int)wq[base + 0] | ((int)wq[base + 1] << 8);
                int sgn = (hb >> 15) & 1;
                int ex = (hb >> 10) & 31;
                int man = hb & 1023;
                float d;
                if (ex == 0) d = (float)man * 5.9604644775390625e-8f;
                else {
                    union { unsigned int u; float f; } cv;
                    cv.u = ((unsigned int)sgn << 31) | ((unsigned int)(ex + 112) << 23) |
                           ((unsigned int)man << 13);
                    d = cv.f;
                }
                int n = kk >> 7;
                int seg = (kk >> 5) & 3;
                int l = kk & 31;
                int ql = wq[base + 2 + n * 64 + (seg & 1) * 32 + l];
                int lo = (seg >> 1) ? (ql >> 4) : (ql & 15);
                int qh = wq[base + 130 + n * 32 + l];
                int hi = (qh >> (seg * 2)) & 3;
                int q = lo | (hi << 4);
                int si = n * 8 + seg * 2 + (l >> 4);
                int sb = wq[base + 194 + si];
                int sc = (sb >= 128) ? (sb - 256) : sb;
                sum += k_to_float(x[k]) * d * (float)sc * (float)(q - 32);
            }
            k_reduce_sum(sum, work);
            if (LID == 0) y[row] = k_from_float(work[0]);
        }
    }
)

/* ============================================================================
 * 测试驱动
 * ============================================================================ */
static const char* dev_type_name(ace_device_type_t t) {
    switch (t) {
        case ACE_DEVICE_CPU: return "CPU";
        case ACE_DEVICE_CUDA: return "CUDA";
        case ACE_DEVICE_OPENCL: return "OPENCL";
        case ACE_DEVICE_VULKAN: return "VULKAN";
        case ACE_DEVICE_HIP: return "HIP";
        default: return "GPU";
    }
}

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tolerance;
} gemv_cfg_t;

static gemv_cfg_t g_cfgs[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1e-3f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 0.25f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 0.75f},
};

static float host_read(const unsigned char* raw, int idx, const gemv_cfg_t* cfg) {
    const unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        float v; memcpy(&v, p, sizeof(v)); return v;
    }
    uint16_t h; memcpy(&h, p, sizeof(h));
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? ace_float16_to_float(h) : ace_bfloat16_to_float(h);
}

static void host_write(unsigned char* raw, int idx, const gemv_cfg_t* cfg, float v) {
    unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) { memcpy(p, &v, sizeof(v)); return; }
    uint16_t h = (cfg->dtype == ACE_DTYPE_FLOAT16) ? ace_float_to_float16(v)
                                                    : ace_float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

static float host_half(const unsigned char* p) {
    uint16_t h; memcpy(&h, p, sizeof(h));
    return ace_float16_to_float((ace_float16_t)h);
}

/* ---- 各格式参考解码（与内核语义一致） ---- */
static float decode_q8packed(const unsigned int* wq, const float* sc, int row, int kw, int scw, int k) {
    unsigned int word = wq[row * kw + (k >> 2)];
    int q = (int)((word >> ((k & 3) * 8)) & 255u);
    if (q >= 128) q -= 256;
    return (float)q * sc[row * scw + (k >> 5)];
}

static float decode_q8_0(const unsigned char* hw, int row, int nb, int k) {
    int b = k >> 5, kk = k & 31;
    const unsigned char* blk = hw + (size_t)(row * nb + b) * 34;
    int q = (int)blk[2 + kk];
    if (q >= 128) q -= 256;
    return host_half(blk) * (float)q;
}

static float decode_q4_0(const unsigned char* hw, int row, int nb, int k) {
    int b = k >> 5, kk = k & 31;
    const unsigned char* blk = hw + (size_t)(row * nb + b) * 18;
    int qb = blk[2 + (kk & 15)];
    int q = (kk < 16) ? (qb & 15) : (qb >> 4);
    return host_half(blk) * (float)(q - 8);
}

static float decode_q4k(const unsigned char* hw, int row, int nb, int k) {
    int b = k >> 8, kk = k & 255;
    const unsigned char* blk = hw + (size_t)(row * nb + b) * 144;
    float d = host_half(blk), dmin = host_half(blk + 2);
    int j = kk >> 5;
    int sc, mn;
    if (j < 4) { sc = blk[4 + j] & 63; mn = blk[8 + j] & 63; }
    else {
        sc = (blk[8 + j] & 15) | ((blk[j] >> 6) << 4);
        mn = (blk[8 + j] >> 4) | ((blk[4 + j] >> 6) << 4);
    }
    int g = kk >> 6, l = kk & 31;
    int q = blk[16 + 32 * g + l];
    q = (j & 1) ? (q >> 4) : (q & 15);
    return d * (float)sc * (float)q - dmin * (float)mn;
}

static float decode_q5k(const unsigned char* hw, int row, int nb, int k) {
    int b = k >> 8, kk = k & 255;
    const unsigned char* blk = hw + (size_t)(row * nb + b) * 176;
    float d = host_half(blk), dmin = host_half(blk + 2);
    int j = kk >> 5;
    int sc, mn;
    if (j < 4) { sc = blk[4 + j] & 63; mn = blk[8 + j] & 63; }
    else {
        sc = (blk[8 + j] & 15) | ((blk[j] >> 6) << 4);
        mn = (blk[8 + j] >> 4) | ((blk[4 + j] >> 6) << 4);
    }
    int g = kk >> 6, nib = (kk >> 5) & 1, l = kk & 31;
    int ql = blk[48 + g * 32 + l];
    int lo = nib ? (ql >> 4) : (ql & 15);
    int qh = blk[16 + l];
    int bit = (qh >> (2 * g + nib)) & 1;
    int q = lo + (bit ? 16 : 0);
    return d * (float)sc * (float)q - dmin * (float)mn;
}

static float decode_q6k(const unsigned char* hw, int row, int nb, int k) {
    int b = k >> 8, kk = k & 255;
    const unsigned char* blk = hw + (size_t)(row * nb + b) * 210;
    float d = host_half(blk);
    int n = kk >> 7, seg = (kk >> 5) & 3, l = kk & 31;
    int ql = blk[2 + n * 64 + (seg & 1) * 32 + l];
    int lo = (seg >> 1) ? (ql >> 4) : (ql & 15);
    int qh = blk[130 + n * 32 + l];
    int hi = (qh >> (seg * 2)) & 3;
    int q = lo | (hi << 4);
    int si = n * 8 + seg * 2 + (l >> 4);
    int sc = (int)(signed char)blk[194 + si];
    return d * (float)sc * (float)(q - 32);
}

/* 量化格式枚举（测试内部用） */
enum { FMT_Q8P = 0, FMT_Q8_0, FMT_Q4_0, FMT_Q4K, FMT_Q5K, FMT_Q6K, FMT_COUNT };

/* 各格式的块布局（主机侧元数据；与内核解码逻辑保持同一约定） */
static const ace_quant_layout_t g_fmt_layouts[FMT_COUNT] = {
    /* block_elems, block_bytes, pack_elems, pack_bytes */
    {   4,   4, 4, 4}, /* Q8_PACKED：4 个 int8 打包进 1 个 uint，缩放数组单独存放 */
    {  32,  34, 1, 1}, /* Q8_0：fp16 d + 32 个 int8 */
    {  32,  18, 2, 1}, /* Q4_0：fp16 d + 16 字节 nibble（2 元素/字节） */
    { 256, 144, 2, 1}, /* Q4_K：d/dmin fp16 + 12B 缩放 + 128B nibble */
    { 256, 176, 2, 1}, /* Q5_K：d/dmin fp16 + 12B 缩放 + 32B qh + 128B ql */
    { 256, 210, 2, 1}, /* Q6_K：d fp16 + 128B ql + 64B qh + 16B 缩放 */
};

typedef struct {
    int fmt;
    const char* name;
    int opt;   /* 0=朴素内核，1=Qwen4 迁移的 4 行共享激活内核 */
    size_t row_bytes(int K) const {
        return ace_quant_byte_size(&g_fmt_layouts[fmt], (size_t)K);
    }
} fmt_info_t;

static void fill_weights(int fmt, unsigned char* hw, int N, int K) {
    if (fmt == FMT_Q8P) {
        int kw = (K + 3) / 4, scw = (K + 31) / 32;
        unsigned int* w = (unsigned int*)hw;
        float* sc = (float*)(hw + (size_t)N * kw * sizeof(unsigned int));
        for (int n = 0; n < N; n++) {
            for (int b = 0; b < scw; b++)
                sc[n * scw + b] = 0.25f + (float)((n + b * 3) % 4) * 0.0625f;
            for (int k = 0; k < K; k++) {
                int q = ((n * 7 + k * 3) % 17) - 8;
                w[n * kw + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
            }
        }
        return;
    }
    if (fmt == FMT_Q8_0) {
        int nb = (K + 31) / 32;
        for (int n = 0; n < N; n++)
            for (int b = 0; b < nb; b++) {
                unsigned char* blk = hw + (size_t)(n * nb + b) * 34;
                uint16_t d = ace_float_to_float16(0.0625f);
                blk[0] = (unsigned char)(d & 0xFF);
                blk[1] = (unsigned char)(d >> 8);
                for (int i = 0; i < 32; i++)
                    blk[2 + i] = (unsigned char)(((n * 7 + b * 3 + i * 5) % 31) - 15);
            }
        return;
    }
    if (fmt == FMT_Q4_0) {
        int nb = (K + 31) / 32;
        for (int n = 0; n < N; n++)
            for (int b = 0; b < nb; b++) {
                unsigned char* blk = hw + (size_t)(n * nb + b) * 18;
                uint16_t d = ace_float_to_float16(0.0625f);
                blk[0] = (unsigned char)(d & 0xFF);
                blk[1] = (unsigned char)(d >> 8);
                for (int i = 0; i < 16; i++)
                    blk[2 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
            }
        return;
    }
    int nb = (K + 255) / 256;
    for (int n = 0; n < N; n++)
        for (int b = 0; b < nb; b++) {
            if (fmt == FMT_Q4K) {
                unsigned char* blk = hw + (size_t)(n * nb + b) * 144;
                uint16_t d = ace_float_to_float16(0.0001220703125f);
                uint16_t dm = ace_float_to_float16(0.00006103515625f);
                blk[0] = (unsigned char)(d & 0xFF);
                blk[1] = (unsigned char)(d >> 8);
                blk[2] = (unsigned char)(dm & 0xFF);
                blk[3] = (unsigned char)(dm >> 8);
                for (int i = 0; i < 12; i++) blk[4 + i] = (unsigned char)((n * 37 + b * 13 + i * 7) & 0xFF);
                for (int i = 0; i < 128; i++) blk[16 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
            } else if (fmt == FMT_Q5K) {
                unsigned char* blk = hw + (size_t)(n * nb + b) * 176;
                uint16_t d = ace_float_to_float16(0.0001220703125f);
                uint16_t dm = ace_float_to_float16(0.00006103515625f);
                blk[0] = (unsigned char)(d & 0xFF);
                blk[1] = (unsigned char)(d >> 8);
                blk[2] = (unsigned char)(dm & 0xFF);
                blk[3] = (unsigned char)(dm >> 8);
                for (int i = 0; i < 12; i++) blk[4 + i] = (unsigned char)((n * 37 + b * 13 + i * 7) & 0xFF);
                for (int i = 0; i < 32; i++) blk[16 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
                for (int i = 0; i < 128; i++) blk[48 + i] = (unsigned char)((n * 17 + b * 3 + i * 11) & 0xFF);
            } else {
                unsigned char* blk = hw + (size_t)(n * nb + b) * 210;
                uint16_t d = ace_float_to_float16(0.0001220703125f);
                blk[0] = (unsigned char)(d & 0xFF);
                blk[1] = (unsigned char)(d >> 8);
                for (int i = 0; i < 128; i++) blk[2 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
                for (int i = 0; i < 64; i++) blk[130 + i] = (unsigned char)((n * 7 + b * 3 + i * 17) & 0xFF);
                for (int i = 0; i < 16; i++) {
                    int sc = ((n * 5 + b * 3 + i * 7) % 31) - 15;
                    blk[194 + i] = (unsigned char)(signed char)sc;
                }
            }
        }
}

/* 运行一次内核并校验/计时。verify=1 时校验小形状，否则计时 */
static int run_gemv(ace_device_t dev, const char* dev_name, const gemv_cfg_t* cfg,
                    const fmt_info_t* fi, int N, int K, int verify, int iters) {
    int kw = (K + 3) / 4, scw = (K + 31) / 32;
    size_t xbytes = (size_t)K * cfg->elem_size;
    size_t ybytes = (size_t)N * cfg->elem_size;
    size_t wbytes;
    size_t sbytes = 0;
    if (fi->fmt == FMT_Q8P) {
        wbytes = (size_t)N * kw * sizeof(unsigned int);
        sbytes = (size_t)N * scw * sizeof(float);
    } else {
        wbytes = (size_t)N * fi->row_bytes(K);
    }
    unsigned char* hx = (unsigned char*)calloc(1, xbytes ? xbytes : 1);
    unsigned char* hy = (unsigned char*)calloc(1, ybytes ? ybytes : 1);
    unsigned char* hw = (unsigned char*)calloc(1, wbytes + sbytes ? wbytes + sbytes : 1);
    if (!hx || !hy || !hw) { free(hx); free(hy); free(hw); return 1; }

    if (verify) {
        for (int k = 0; k < K; k++)
            host_write(hx, k, cfg, (float)(((k * 5) % 9) - 4) * 0.125f);
    } else {
        for (int k = 0; k < K; k++) host_write(hx, k, cfg, 0.25f);
    }
    fill_weights(fi->fmt, hw, N, K);

    ace_buffer_t bx = NULL, bw = NULL, bs = NULL, by = NULL;
    if (ace_buffer_alloc(dev, xbytes ? xbytes : 1, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, wbytes ? wbytes : 1, &bw) != ACE_OK ||
        ace_buffer_alloc(dev, ybytes ? ybytes : 1, &by) != ACE_OK) {
        free(hx); free(hy); free(hw); return 1;
    }
    if (sbytes && ace_buffer_alloc(dev, sbytes, &bs) != ACE_OK) {
        free(hx); free(hy); free(hw); return 1;
    }
    ace_buffer_write(bx, hx, xbytes);
    ace_buffer_write(bw, hw, wbytes);
    if (sbytes) ace_buffer_write(bs, hw + wbytes, sbytes);

    int aM = 1, aN = N, aK = K;
    ace_kernel_t kern = NULL;
    void* args[7];
    int sizes[7];
    int nargs;
    size_t gx = (size_t)N;
    if (fi->opt) {
        gx = (size_t)((N + 3) / 4);
        if (fi->fmt == FMT_Q8P) {
            kern = _ace_get_q4_gemv_q8p_4rows();
            args[0] = &aM; args[1] = &aN; args[2] = &aK;
            args[3] = bx; args[4] = bw; args[5] = bs; args[6] = by;
            sizes[0] = sizeof(int); sizes[1] = sizeof(int); sizes[2] = sizeof(int);
            sizes[3] = sizes[4] = sizes[5] = sizes[6] = 0;
            nargs = 7;
        } else {
            switch (fi->fmt) {
                case FMT_Q8_0: kern = _ace_get_q4_gemv_q8_0_4rows(); break;
                case FMT_Q4_0: kern = _ace_get_q4_gemv_q4_0_4rows(); break;
                case FMT_Q4K:  kern = _ace_get_q4_gemv_q4k_4rows();   break;
                case FMT_Q5K:  kern = _ace_get_q4_gemv_q5k_4rows();   break;
                default:       kern = _ace_get_q4_gemv_q6k_4rows();   break;
            }
            args[0] = &aM; args[1] = &aN; args[2] = &aK;
            args[3] = bx; args[4] = bw; args[5] = by;
            sizes[0] = sizeof(int); sizes[1] = sizeof(int); sizes[2] = sizeof(int);
            sizes[3] = sizes[4] = sizes[5] = 0;
            nargs = 6;
        }
    } else if (fi->fmt == FMT_Q8P) {
        kern = _ace_get_bench_gemv_q8();
        args[0] = &aN; args[1] = &aK; args[2] = bx; args[3] = bw; args[4] = bs; args[5] = by;
        sizes[0] = sizeof(int); sizes[1] = sizeof(int);
        sizes[2] = sizes[3] = sizes[4] = sizes[5] = 0;
        nargs = 6;
    } else {
        switch (fi->fmt) {
            case FMT_Q8_0: kern = _ace_get_bench_gemv_q8_0(); break;
            case FMT_Q4_0: kern = _ace_get_bench_gemv_q4_0(); break;
            case FMT_Q4K:  kern = _ace_get_bench_gemv_q4k();  break;
            case FMT_Q5K:  kern = _ace_get_bench_gemv_q5k();  break;
            default:       kern = _ace_get_bench_gemv_q6k();  break;
        }
        args[0] = &aN; args[1] = &aK; args[2] = bx; args[3] = bw; args[4] = by;
        sizes[0] = sizeof(int); sizes[1] = sizeof(int);
        sizes[2] = sizes[3] = sizes[4] = 0;
        nargs = 5;
    }

    ace_launch_config_t launch;
    launch.grid[0] = gx; launch.grid[1] = 1; launch.grid[2] = 1;
    launch.block[0] = 256; launch.block[1] = 1; launch.block[2] = 1;
    launch.shared_mem = 0;
    launch.dtype2 = ACE_DTYPE_AUTO;

    int bad = 0;
    if (ace_kernel_launch(dev, kern, cfg->dtype, &launch, args, sizes, nargs) != ACE_OK) {
        printf("  %-8s %-8s N=%d K=%d SETUP_FAIL\n", dev_name, fi->name, N, K);
        bad = 1;
    }
    if (!bad && verify) {
        if (ace_device_sync(dev) != ACE_OK || ace_buffer_read(by, hy, ybytes) != ACE_OK) bad = 1;
        if (!bad) {
            int nb = (fi->fmt == FMT_Q4K || fi->fmt == FMT_Q5K || fi->fmt == FMT_Q6K)
                         ? (K + 255) / 256
                         : (K + 31) / 32;
            for (int n = 0; n < N && !bad; n++) {
                double expected = 0.0;
                for (int k = 0; k < K; k++) {
                    float wv;
                    if (fi->fmt == FMT_Q8P)
                        wv = decode_q8packed((const unsigned int*)hw,
                                             (const float*)(hw + wbytes), n, kw, scw, k);
                    else if (fi->fmt == FMT_Q8_0) wv = decode_q8_0(hw, n, nb, k);
                    else if (fi->fmt == FMT_Q4_0) wv = decode_q4_0(hw, n, nb, k);
                    else if (fi->fmt == FMT_Q4K)  wv = decode_q4k(hw, n, nb, k);
                    else if (fi->fmt == FMT_Q5K)  wv = decode_q5k(hw, n, nb, k);
                    else                          wv = decode_q6k(hw, n, nb, k);
                    expected += (double)host_read(hx, k, cfg) * (double)wv;
                }
                float actual = host_read(hy, n, cfg);
                if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
                    printf("  FAIL %s %s N=%d K=%d row=%d got %g exp %g\n",
                           fi->name, cfg->name, N, K, n, actual, expected);
                    bad = 1;
                }
            }
        }
    }
    if (!bad && !verify) {
        double w0 = ace_bench_ms();
        do {
            for (int i = 0; i < iters; i++)
                ace_kernel_launch(dev, kern, cfg->dtype, &launch, args, sizes, nargs);
            ace_device_sync(dev);
        } while (ace_bench_ms() - w0 < 150.0);
        double t0 = ace_bench_ms();
        int done = 0;
        do {
            for (int i = 0; i < iters; i++)
                ace_kernel_launch(dev, kern, cfg->dtype, &launch, args, sizes, nargs);
            ace_device_sync(dev);
            done += iters;
        } while (ace_bench_ms() - t0 < 150.0);
        double elapsed = (ace_bench_ms() - t0) / (double)done;
        double bytes = (double)wbytes + (double)sbytes + (double)xbytes + (double)ybytes;
        double gbs = (bytes / 1e9) / (elapsed / 1000.0);
        double gflops = (2.0 * (double)N * (double)K / 1e9) / (elapsed / 1000.0);
        printf("  %-8s %-8s %-6s N=%-5d K=%-5d %8.2f GB/s  %8.2f GFLOPS  %7.3f ms\n",
               dev_name, cfg->name, fi->name, N, K, gbs, gflops, elapsed);
    }

    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
    if (bs) ace_buffer_free(bs);
    free(hx); free(hy); free(hw);
    return bad;
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int count = 0;
    ace_device_count(ACE_DEVICE_ALL, &count);
    const fmt_info_t fmts[] = {
        {FMT_Q8P,  "Q8_PACKED",     0},
        {FMT_Q8P,  "Q8_PACKED_opt", 1},
        {FMT_Q8_0, "Q8_0",          0},
        {FMT_Q8_0, "Q8_0_opt",      1},
        {FMT_Q4_0, "Q4_0",          0},
        {FMT_Q4_0, "Q4_0_opt",      1},
        {FMT_Q4K,  "Q4_K",          0},
        {FMT_Q4K,  "Q4_K_opt",      1},
        {FMT_Q5K,  "Q5_K",          0},
        {FMT_Q5K,  "Q5_K_opt",      1},
        {FMT_Q6K,  "Q6_K",          0},
        {FMT_Q6K,  "Q6_K_opt",      1},
    };
    const int nfmts = (int)(sizeof(fmts) / sizeof(fmts[0]));
    int failures = 0;
    for (int i = 0; i < count; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        ace_device_props_t props;
        ace_device_props(dev, &props);
        const char* dn = dev_type_name(props.type);
        if (filter) {
            if (strcmp(filter, dn) != 0) { ace_device_release(dev); continue; }
        } else if (props.type == ACE_DEVICE_CPU) {
            ace_device_release(dev); continue;
        }
        printf("\n[%s] %s\n", dn, props.name);
        for (size_t d = 0; d < sizeof(g_cfgs) / sizeof(g_cfgs[0]); d++) {
            for (int f = 0; f < nfmts; f++) {
                failures += run_gemv(dev, dn, &g_cfgs[d], &fmts[f], 37, 70, 1, 0);
                failures += run_gemv(dev, dn, &g_cfgs[d], &fmts[f], 1, 1, 1, 0);
                failures += run_gemv(dev, dn, &g_cfgs[d], &fmts[f], 9, 33, 1, 0);
                failures += run_gemv(dev, dn, &g_cfgs[d], &fmts[f], 16, 256, 1, 0);
            }
        }
        if (failures) {
            printf("  correctness FAILED (%d), skipping timing\n", failures);
            ace_device_release(dev);
            continue;
        }
        printf("  correctness OK\n");
        if (props.type == ACE_DEVICE_CPU) {
            printf("  CPU: verification only (skip timing)\n");
            ace_device_release(dev);
            continue;
        }
        for (size_t d = 0; d < sizeof(g_cfgs) / sizeof(g_cfgs[0]); d++) {
            for (int f = 0; f < nfmts; f++)
                run_gemv(dev, dn, &g_cfgs[d], &fmts[f], 4096, 4096, 0, 20);
        }
        ace_device_release(dev);
    }
    return failures ? 1 : 0;
}
