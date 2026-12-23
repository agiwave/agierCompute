/**
 * @file cpu_builtin_kernels.c
 * @brief CPU 后端内置内核实现
 *
 * CPU 作为参考后端，以与 GPU 完全一致的语义模拟实现全部内置内核。
 * 这里不做性能特化，只保证任意形状/任意 dtype 都正确；调用方不区分设备。
 * 实现完全由 CPU 后端持有，core 侧不包含任何内置内核的计算源码。
 */
#include "ace.h"
#include "../ace_backend_api.h"

#include <math.h>
#include <stdlib.h>

#ifdef ACE_CPU_USE_OPENMP
#include <omp.h>
#endif

static float cpu_gdn_load_elem(const void* base, size_t idx, ace_dtype_t dtype) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32: return ((const float*)base)[idx];
        case ACE_DTYPE_FLOAT64: return (float)((const double*)base)[idx];
        case ACE_DTYPE_INT32:   return (float)((const int32_t*)base)[idx];
        case ACE_DTYPE_INT64:   return (float)((const int64_t*)base)[idx];
        case ACE_DTYPE_FLOAT16: return float16_to_float(((const ace_float16_t*)base)[idx]);
        case ACE_DTYPE_BFLOAT16: return bfloat16_to_float(((const ace_bfloat16_t*)base)[idx]);
        case ACE_DTYPE_INT8:    return (float)((const int8_t*)base)[idx];
        case ACE_DTYPE_UINT8:
        case ACE_DTYPE_BOOL:    return (float)((const uint8_t*)base)[idx];
        case ACE_DTYPE_INT16:   return (float)((const int16_t*)base)[idx];
        default:                return 0.0f;
    }
}

static void cpu_gdn_store_elem(void* base, size_t idx, ace_dtype_t dtype, float v) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32: ((float*)base)[idx] = v; break;
        case ACE_DTYPE_FLOAT64: ((double*)base)[idx] = (double)v; break;
        case ACE_DTYPE_INT32:   ((int32_t*)base)[idx] = (int32_t)v; break;
        case ACE_DTYPE_INT64:   ((int64_t*)base)[idx] = (int64_t)v; break;
        case ACE_DTYPE_FLOAT16: ((ace_float16_t*)base)[idx] = float_to_float16(v); break;
        case ACE_DTYPE_BFLOAT16: ((ace_bfloat16_t*)base)[idx] = float_to_bfloat16(v); break;
        case ACE_DTYPE_INT8:    ((int8_t*)base)[idx] = (int8_t)v; break;
        case ACE_DTYPE_UINT8:
        case ACE_DTYPE_BOOL:    ((uint8_t*)base)[idx] = (uint8_t)v; break;
        case ACE_DTYPE_INT16:   ((int16_t*)base)[idx] = (int16_t)v; break;
        default: break;
    }
}

static void cpu_gdn_step_one(ace_dtype_t dtype, int S, int h_k, int h_v, int pair_mode,
                             const void* q, const void* k, const void* v,
                             const float* gate, const float* beta, float* state, void* o) {
    /* 每列独立：decay 先于 rank-1 更新，从更新后的 state 读出 o。 */
    for (int head = 0; head < h_v; head++) {
        int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k);
        float g = expf(gate[head]);
        float b = beta[head];
        for (int col = 0; col < S; col++) {
            float sk = 0.0f;
            for (int i = 0; i < S; i++) {
                float si = state[((size_t)i * h_v + head) * S + col];
                sk += (si * g) * cpu_gdn_load_elem(k, (size_t)qh * S + i, dtype);
            }
            float delta = (cpu_gdn_load_elem(v, (size_t)head * S + col, dtype) - sk) * b;
            float ov = 0.0f;
            for (int i = 0; i < S; i++) {
                float kk = cpu_gdn_load_elem(k, (size_t)qh * S + i, dtype);
                size_t off = ((size_t)i * h_v + head) * S + col;
                float si = state[off] * g + kk * delta;
                state[off] = si;
                ov += si * cpu_gdn_load_elem(q, (size_t)qh * S + i, dtype);
            }
            cpu_gdn_store_elem(o, (size_t)head * S + col, dtype,
                               ov * (1.0f / sqrtf((float)S)));
        }
    }
}

static ace_error_t cpu_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream) {
    (void)dev;
    (void)cfg;
    (void)stream;
    (void)sizes;
    if (!args || nargs != 11) return ACE_ERROR_INVALID;
    int S = *(const int*)args[0];
    int h_k = *(const int*)args[1];
    int h_v = *(const int*)args[2];
    int pair_mode = *(const int*)args[3];
    const void* q = args[4];
    const void* k = args[5];
    const void* v = args[6];
    const float* gate = (const float*)args[7];
    const float* beta = (const float*)args[8];
    float* state = (float*)args[9];
    void* o = args[10];
    if (S <= 0 || h_k <= 0 || h_v <= 0) return ACE_ERROR_INVALID;

    cpu_gdn_step_one(dtype, S, h_k, h_v, pair_mode, q, k, v, gate, beta, state, o);
    return ACE_OK;
}

/* 内置 GDN 多 token 扫描：逐 token 顺序推进，与单步调用完全等价。 */
static ace_error_t cpu_builtin_gdn_scan_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream) {
    (void)dev;
    (void)cfg;
    (void)stream;
    (void)sizes;
    if (!args || nargs != 13) return ACE_ERROR_INVALID;
    int S = *(const int*)args[0];
    int h_k = *(const int*)args[1];
    int h_v = *(const int*)args[2];
    int pair_mode = *(const int*)args[3];
    int T = *(const int*)args[4];
    int qkv_stride = *(const int*)args[5];
    if (S <= 0 || h_k <= 0 || h_v <= 0 || T <= 0) return ACE_ERROR_INVALID;

    const unsigned char* q = (const unsigned char*)args[6];
    const unsigned char* k = (const unsigned char*)args[7];
    const unsigned char* v = (const unsigned char*)args[8];
    const float* gate = (const float*)args[9];
    const float* beta = (const float*)args[10];
    float* state = (float*)args[11];
    unsigned char* o = (unsigned char*)args[12];
    size_t es = ace_dtype_size(dtype);
    if (es == 0) return ACE_ERROR_INVALID;
    size_t qs = (qkv_stride > 0) ? (size_t)qkv_stride : (size_t)h_k * S;
    size_t vs = (qkv_stride > 0) ? (size_t)qkv_stride : (size_t)h_v * S;

    for (int t = 0; t < T; t++) {
        cpu_gdn_step_one(dtype, S, h_k, h_v, pair_mode,
                         q + (size_t)t * qs * es, k + (size_t)t * qs * es,
                         v + (size_t)t * vs * es,
                         gate + (size_t)t * h_v, beta + (size_t)t * h_v,
                         state, o + (size_t)t * h_v * S * es);
    }
    return ACE_OK;
}

/* ============================================================================
 * 量化 GEMV（GGUF 原生量化家族 + Q8_PACKED）
 * 与 GPU 实现逐元素解码语义一致：
 *   Q4_K (144B/256) / Q5_K (176B/256) / Q6_K (210B/256)
 *   Q4_0 (18B/32)   / Q8_0 (34B/32)  / Q8_PACKED（打包 int8 + float 缩放）
 * ============================================================================ */

static int cpu_byte(const unsigned int* w, int off) {
    return (int)((w[off >> 2] >> ((off & 3) * 8)) & 255u);
}

static float cpu_half(const unsigned int* w, int off) {
    unsigned int h = (unsigned int)(cpu_byte(w, off) | (cpu_byte(w, off + 1) << 8));
    return float16_to_float((ace_float16_t)h);
}

static float cpu_w_q4k(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 255) >> 8;
    int b = k >> 8, kk = k & 255;
    int base = (row * nb + b) * 144;
    int j = kk >> 5;
    int sc, mn;
    if (j < 4) {
        sc = cpu_byte(wq, base + 4 + j) & 63;
        mn = cpu_byte(wq, base + 8 + j) & 63;
    } else {
        sc = (cpu_byte(wq, base + 8 + j) & 15) | ((cpu_byte(wq, base + j) >> 6) << 4);
        mn = (cpu_byte(wq, base + 8 + j) >> 4) | ((cpu_byte(wq, base + 4 + j) >> 6) << 4);
    }
    int g = kk >> 6, l = kk & 31;
    int q = cpu_byte(wq, base + 16 + 32 * g + l);
    q = (j & 1) ? (q >> 4) : (q & 15);
    return cpu_half(wq, base) * (float)sc * (float)q - cpu_half(wq, base + 2) * (float)mn;
}

static float cpu_w_q5k(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 255) >> 8;
    int b = k >> 8, kk = k & 255;
    int bb = (row * nb + b) * 176;
    int j = kk >> 5;
    int sc, mn;
    if (j < 4) {
        sc = cpu_byte(wq, bb + 4 + j) & 63;
        mn = cpu_byte(wq, bb + 8 + j) & 63;
    } else {
        sc = (cpu_byte(wq, bb + 8 + j) & 15) | ((cpu_byte(wq, bb + j) >> 6) << 4);
        mn = (cpu_byte(wq, bb + 8 + j) >> 4) | ((cpu_byte(wq, bb + 4 + j) >> 6) << 4);
    }
    int g = kk >> 6, nib = (kk >> 5) & 1, l = kk & 31;
    int ql = cpu_byte(wq, bb + 48 + g * 32 + l);
    int lo = nib ? (ql >> 4) : (ql & 15);
    int qh = cpu_byte(wq, bb + 16 + l);
    int bit = (qh >> (2 * g + nib)) & 1;
    int q = lo + (bit ? 16 : 0);
    return cpu_half(wq, bb) * (float)sc * (float)q - cpu_half(wq, bb + 2) * (float)mn;
}

static float cpu_w_q6k(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 255) >> 8;
    int b = k >> 8, kk = k & 255;
    int bb = (row * nb + b) * 210;
    int n = kk >> 7, seg = (kk >> 5) & 3, l = kk & 31;
    int ql = cpu_byte(wq, bb + n * 64 + (seg & 1) * 32 + l);
    int lo = (seg >> 1) ? (ql >> 4) : (ql & 15);
    int qh = cpu_byte(wq, bb + 128 + n * 32 + l);
    int hi = (qh >> (seg * 2)) & 3;
    int q = lo | (hi << 4);
    int si = n * 8 + seg * 2 + (l >> 4);
    int sb = cpu_byte(wq, bb + 192 + si);
    int sc = (sb >= 128) ? (sb - 256) : sb;
    return cpu_half(wq, bb + 208) * (float)sc * (float)(q - 32);
}

static float cpu_w_q4_0(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 31) >> 5;
    int b = k >> 5, kk = k & 31;
    int bb = (row * nb + b) * 18;
    int qb = cpu_byte(wq, bb + 2 + (kk & 15));
    int q = (kk < 16) ? (qb & 15) : (qb >> 4);
    return cpu_half(wq, bb) * (float)(q - 8);
}

static float cpu_w_q8_0(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 31) >> 5;
    int b = k >> 5, kk = k & 31;
    int bb = (row * nb + b) * 34;
    int qb = cpu_byte(wq, bb + 2 + kk);
    int q = (qb >= 128) ? (qb - 256) : qb;
    return cpu_half(wq, bb) * (float)q;
}

typedef float (*cpu_wfn_t)(const unsigned int*, int, int, int);

static cpu_wfn_t cpu_wfn_for(ace_dtype_t fmt) {
    switch (fmt) {
        case ACE_DTYPE_Q4_K: return cpu_w_q4k;
        case ACE_DTYPE_Q5_K: return cpu_w_q5k;
        case ACE_DTYPE_Q6_K: return cpu_w_q6k;
        case ACE_DTYPE_Q4_0: return cpu_w_q4_0;
        case ACE_DTYPE_Q8_0: return cpu_w_q8_0;
        default: return NULL;
    }
}

/* 单向量：x[K] -> y[N]（每个输出行独立）；fmt 选择权重布局，
 * Q8_PACKED 使用 sc[N][ceil(K/32)]，其余格式忽略 sc。 */
static ace_error_t cpu_builtin_gemv_launch(void* dev, ace_dtype_t dtype,
                                           const ace_launch_config_t* cfg,
                                           void** args, int* sizes, int nargs,
                                           void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream;
    if (!args || nargs != 7) return ACE_ERROR_INVALID;
    const void* x = args[0];
    const unsigned int* w = (const unsigned int*)args[1];
    const float* sc = (const float*)args[2];
    void* y = args[3];
    int N = *(const int*)args[4];
    int K = *(const int*)args[5];
    ace_dtype_t fmt = (ace_dtype_t)*(const int*)args[6];
    if (N <= 0 || K <= 0) return ACE_ERROR_INVALID;

    if (fmt == ACE_DTYPE_Q8_PACKED) {
        if (!sc) return ACE_ERROR_INVALID;
        int kw = (K + 3) >> 2;
        int scw = (K + 31) >> 5;
        /* 输出行 row 间无数据竞争，可并行。 */
#ifdef ACE_CPU_USE_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int row = 0; row < N; row++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                unsigned int word = w[row * kw + (k >> 2)];
                int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                if (q >= 128) q -= 256;
                float xv = cpu_gdn_load_elem(x, (size_t)k, dtype);
                sum += xv * (float)q * sc[row * scw + (k >> 5)];
            }
            cpu_gdn_store_elem(y, (size_t)row, dtype, sum);
        }
        return ACE_OK;
    }

    cpu_wfn_t wf = cpu_wfn_for(fmt);
    if (!wf) return ACE_ERROR_INVALID;
    /* 输出行 row 间无数据竞争，可并行。 */
#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < N; row++) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            float xv = cpu_gdn_load_elem(x, (size_t)k, dtype);
            sum += xv * wf(w, row, K, k);
        }
        cpu_gdn_store_elem(y, (size_t)row, dtype, sum);
    }
    return ACE_OK;
}

/* small-M：x[M][K] -> y[M][N]（每行输出共享同一份权重解码）。
 * Q8_PACKED 用 sc[M] 行缩放；其余格式忽略 sc，走逐元素解码。 */
static ace_error_t cpu_builtin_gemv_batch_launch(void* dev, ace_dtype_t dtype,
                                                 const ace_launch_config_t* cfg,
                                                 void** args, int* sizes, int nargs,
                                                 void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream;
    if (!args || nargs != 8) return ACE_ERROR_INVALID;
    const void* x = args[0];
    const unsigned int* w = (const unsigned int*)args[1];
    const float* sc = (const float*)args[2];
    void* y = args[3];
    int N = *(const int*)args[4];
    int K = *(const int*)args[5];
    int M = *(const int*)args[6];
    ace_dtype_t fmt = (ace_dtype_t)*(const int*)args[7];
    if (N <= 0 || K <= 0 || M <= 0) return ACE_ERROR_INVALID;

    if (fmt == ACE_DTYPE_Q8_PACKED) {
        if (!sc) return ACE_ERROR_INVALID;
        int kw = (K + 3) >> 2;
        int scw = (K + 31) >> 5;
#ifdef ACE_CPU_USE_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int row = 0; row < N; row++) {
            for (int m = 0; m < M; m++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    unsigned int word = w[row * kw + (k >> 2)];
                    int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                    if (q >= 128) q -= 256;
                    float xv = cpu_gdn_load_elem(x, (size_t)m * K + k, dtype);
                    sum += xv * (float)q * sc[row * scw + (k >> 5)];
                }
                cpu_gdn_store_elem(y, (size_t)m * N + row, dtype, sum);
            }
        }
        return ACE_OK;
    }

    cpu_wfn_t wf = cpu_wfn_for(fmt);
    if (!wf || N <= 0 || K <= 0 || M <= 0) return ACE_ERROR_INVALID;

    /* 输出行 row 间无数据竞争，可并行。 */
#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < N; row++) {
        for (int mb = 0; mb < M; mb += 8) {
            int mc = M - mb;
            if (mc > 8) mc = 8;
            float acc[8] = {0};
            for (int k = 0; k < K; k++) {
                float wv = wf(w, row, K, k);
                for (int m = 0; m < mc; m++)
                    acc[m] += cpu_gdn_load_elem(x, (size_t)(mb + m) * K + k, dtype) * wv;
            }
            for (int m = 0; m < mc; m++)
                cpu_gdn_store_elem(y, (size_t)(mb + m) * N + row, dtype, acc[m]);
        }
    }
    return ACE_OK;
}

/* GQA + int8 KV cache 注意力（与 GPU 内置内核语义一致）。
 * args: (M, N, H, Hkv, D, float scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, O) */
static ace_error_t cpu_builtin_attention_launch(void* dev, ace_dtype_t dtype,
                                                const ace_launch_config_t* cfg,
                                                void** args, int* sizes, int nargs,
                                                void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream;
    if (!args || nargs != 14) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int N = *(const int*)args[1];
    int H = *(const int*)args[2];
    int Hkv = *(const int*)args[3];
    int D = *(const int*)args[4];
    float scale = *(const float*)args[5];
    int causal = *(const int*)args[6];
    int winsz = *(const int*)args[7];
    const void* Q = args[8];
    const signed char* Kq = (const signed char*)args[9];
    const signed char* Vq = (const signed char*)args[10];
    const float* Ksc = (const float*)args[11];
    const float* Vsc = (const float*)args[12];
    void* O = args[13];
    if (M <= 0 || N <= 0 || H <= 0 || Hkv <= 0 || D <= 0 || D > 256) {
        return ACE_ERROR_INVALID;
    }
    if (Hkv > H || (H % Hkv) != 0) return ACE_ERROR_INVALID;
    int gq = H / Hkv;

    /* (m, h) 输出间无数据竞争；并行外层 m、内层 h 保持展开顺序。 */
#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int m = 0; m < M; m++) {
        int cur = N - M + m;
        int lo = 0;
        int hi = N;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) {
            int wl = cur - winsz + 1;
            if (wl > lo) lo = wl;
        }
        if (lo < 0) lo = 0;
        for (int h = 0; h < H; h++) {
            int hk = h / gq;
            size_t qbase = ((size_t)m * H + h) * D;
            /* v1.11.0：原来只有 128，D=256（Qwen4 head_dim）会写穿栈。 */
            float acc[256];
            for (int d = 0; d < D; d++) acc[d] = 0.0f;
            float mx = -3.402823466e+38f;
            float den = 0.0f;
            for (int n = lo; n < hi; n++) {
                size_t kvbase = ((size_t)n * Hkv + hk) * D;
                float ks = Ksc[(size_t)n * Hkv + hk];
                float vs = Vsc[(size_t)n * Hkv + hk];
                float score = 0.0f;
                for (int d = 0; d < D; d++) {
                    score += cpu_gdn_load_elem(Q, qbase + (size_t)d, dtype) *
                             (float)Kq[kvbase + d] * ks;
                }
                score *= scale;
                float nmx = (score > mx) ? score : mx;
                float alpha = expf(mx - nmx);
                float p = expf(score - nmx);
                den = den * alpha + p;
                for (int d = 0; d < D; d++) {
                    acc[d] = acc[d] * alpha + p * ((float)Vq[kvbase + d] * vs);
                }
                mx = nmx;
            }
            float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
            for (int d = 0; d < D; d++) {
                cpu_gdn_store_elem(O, qbase + (size_t)d, dtype, acc[d] * inv);
            }
        }
    }
    return ACE_OK;
}

/* 稀疏选择注意力（v1.30.0，Qwen4 QSA 的消费端）：与 CPU 的 builtin_attention
 * 同一套在线 softmax，只是 KV 位置来自每行的选择列表 cells（升序绝对位置），
 * ncells[m] < 0 表示这一行不稀疏、按因果窗口全量算。
 * args: (M, N, H, Hkv, D, float scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc,
 *        int* cells, int* ncells, int sel_stride, O) */
static ace_error_t cpu_builtin_attention_sel_launch(void* dev, ace_dtype_t dtype,
                                                    const ace_launch_config_t* cfg,
                                                    void** args, int* sizes, int nargs,
                                                    void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream;
    if (!args || nargs != 17) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int N = *(const int*)args[1];
    int H = *(const int*)args[2];
    int Hkv = *(const int*)args[3];
    int D = *(const int*)args[4];
    float scale = *(const float*)args[5];
    int causal = *(const int*)args[6];
    int winsz = *(const int*)args[7];
    const void* Q = args[8];
    const signed char* Kq = (const signed char*)args[9];
    const signed char* Vq = (const signed char*)args[10];
    const float* Ksc = (const float*)args[11];
    const float* Vsc = (const float*)args[12];
    const int* cells = (const int*)args[13];
    const int* ncells = (const int*)args[14];
    int sel_stride = *(const int*)args[15];
    void* O = args[16];
    if (M <= 0 || N <= 0 || H <= 0 || Hkv <= 0 || D <= 0 || D > 256) {
        return ACE_ERROR_INVALID;
    }
    if (Hkv > H || (H % Hkv) != 0 || sel_stride <= 0) return ACE_ERROR_INVALID;
    int gq = H / Hkv;

#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int m = 0; m < M; m++) {
        int cur = N - M + m;
        int lo = 0;
        int hi = N;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) {
            int wl = cur - winsz + 1;
            if (wl > lo) lo = wl;
        }
        if (lo < 0) lo = 0;
        int nc = ncells ? ncells[m] : -1;
        int nvis = (nc < 0) ? (hi - lo) : nc;
        const int* list = cells ? (cells + (size_t)m * (size_t)sel_stride) : 0;
        for (int h = 0; h < H; h++) {
            int hk = h / gq;
            size_t qbase = ((size_t)m * H + h) * D;
            float acc[256];
            for (int d = 0; d < D; d++) acc[d] = 0.0f;
            float mx = -3.402823466e+38f;
            float den = 0.0f;
            for (int i = 0; i < nvis; i++) {
                int n = (nc < 0) ? (lo + i) : list[i];
                size_t kvbase = ((size_t)n * Hkv + hk) * D;
                float ks = Ksc[(size_t)n * Hkv + hk];
                float vs = Vsc[(size_t)n * Hkv + hk];
                float score = 0.0f;
                for (int d = 0; d < D; d++) {
                    score += cpu_gdn_load_elem(Q, qbase + (size_t)d, dtype) *
                             (float)Kq[kvbase + d] * ks;
                }
                score *= scale;
                float nmx = (score > mx) ? score : mx;
                float alpha = expf(mx - nmx);
                float p = expf(score - nmx);
                den = den * alpha + p;
                for (int d = 0; d < D; d++) {
                    acc[d] = acc[d] * alpha + p * ((float)Vq[kvbase + d] * vs);
                }
                mx = nmx;
            }
            float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
            for (int d = 0; d < D; d++) {
                cpu_gdn_store_elem(O, qbase + (size_t)d, dtype, acc[d] * inv);
            }
        }
    }
    return ACE_OK;
}

/* MoE 路由 top-k softmax（与 GPU 内置内核语义一致）。
 * args: (int T, int E, int K, int normalize, float* logits, int* idx, float* weights) */
static ace_error_t cpu_builtin_topk_softmax_launch(void* dev, ace_dtype_t dtype,
                                                   const ace_launch_config_t* cfg,
                                                   void** args, int* sizes, int nargs,
                                                   void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream; (void)dtype;
    if (!args || nargs != 7) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int E = *(const int*)args[1];
    int K = *(const int*)args[2];
    int normalize = *(const int*)args[3];
    const float* logits = (const float*)args[4];
    int* idx = (int*)args[5];
    float* weights = (float*)args[6];
    if (T <= 0 || E <= 0 || K <= 0 || K > E) return ACE_ERROR_INVALID;
    if (!logits || !idx || !weights) return ACE_ERROR_INVALID;

    /* token t 间无数据竞争，可并行。 */
#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < T; t++) {
        const float* row = logits + (size_t)t * (size_t)E;
        int* irow = idx + (size_t)t * (size_t)K;
        float* wrow = weights + (size_t)t * (size_t)K;
        float mx = -3.402823466e+38f;
        for (int e = 0; e < E; e++) {
            float v = row[e];
            if (v > mx) mx = v;
        }
        float den = 0.0f;
        for (int e = 0; e < E; e++) den += expf(row[e] - mx);
        float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
        float prev_v = 3.402823466e+38f;
        int prev_e = -1;
        float wsum = 0.0f;
        for (int k = 0; k < K; k++) {
            float bv = -3.402823466e+38f;
            int be = 0;
            for (int e = 0; e < E; e++) {
                float v = row[e];
                int avail = (v < prev_v) || (v == prev_v && e > prev_e);
                if (!avail) continue;
                if (v > bv) { bv = v; be = e; }
            }
            irow[k] = be;
            float w = expf(bv - mx) * inv;
            wrow[k] = w;
            wsum += w;
            prev_v = bv;
            prev_e = be;
        }
        if (normalize != 0 && wsum > 0.0f) {
            float wi = 1.0f / wsum;
            for (int k = 0; k < K; k++) wrow[k] *= wi;
        }
    }
    return ACE_OK;
}

/* GEMV + top-K softmax 融合（v1.39.0）：CPU 端以等价的两步实现，
 * args: (x, w, sc, y, N, K, ktop, normalize, idx, wt)，w 为 Q8_PACKED。 */
static ace_error_t cpu_builtin_gemv_topk_launch(void* dev, ace_dtype_t dtype,
                                                const ace_launch_config_t* cfg,
                                                void** args, int* sizes, int nargs,
                                                void* stream) {
    if (!args || nargs != 10) return ACE_ERROR_INVALID;
    int fmt = (int)ACE_DTYPE_Q8_PACKED;
    void* g[7] = {args[0], args[1], args[2], args[3], args[4], args[5], &fmt};
    int gs[7] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int)};
    ace_error_t rc = cpu_builtin_gemv_launch(dev, dtype, cfg, g, gs, 7, stream);
    if (rc != ACE_OK) return rc;
    int T = 1;
    void* t[7] = {&T, args[4], args[6], args[7], args[3], args[8], args[9]};
    int ts[7] = {(int)sizeof(int), (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                 0, 0, 0};
    return cpu_builtin_topk_softmax_launch(dev, dtype, cfg, t, ts, 7, stream);
}

/* MoE 路由重排：idx[T*K] -> offsets[E+1] + slot_map[T*K]（组内按 (t,k) 顺序）。 */
static ace_error_t cpu_builtin_moe_route_launch(void* dev, ace_dtype_t dtype,
                                                const ace_launch_config_t* cfg,
                                                void** args, int* sizes, int nargs,
                                                void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream; (void)dtype;
    if (!args || nargs != 6) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int E = *(const int*)args[2];
    const int* idx = (const int*)args[3];
    int* offsets = (int*)args[4];
    int* slot_map = (int*)args[5];
    if (T <= 0 || K <= 0 || E <= 0 || !idx || !offsets || !slot_map) {
        return ACE_ERROR_INVALID;
    }
    int total = T * K;
    int cur = 0;
    for (int e = 0; e < E; e++) {
        offsets[e] = cur;
        for (int pos = 0; pos < total; pos++) {
            if (idx[pos] == e) slot_map[pos] = cur++;
        }
    }
    offsets[E] = cur;
    return ACE_OK;
}

/* 专家 tile 动态分配：按 offsets 为每个专家分配 ceil(n_e/TM) 个 tile。 */
static ace_error_t cpu_builtin_moe_tile_alloc_launch(void* dev, ace_dtype_t dtype,
                                                     const ace_launch_config_t* cfg,
                                                     void** args, int* sizes, int nargs,
                                                     void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream; (void)dtype;
    if (!args || nargs != 6) return ACE_ERROR_INVALID;
    int E = *(const int*)args[0];
    int TM = *(const int*)args[1];
    const int* offsets = (const int*)args[2];
    int* tile_expert = (int*)args[3];
    int* tile_row0 = (int*)args[4];
    int* num_tiles = (int*)args[5];
    if (E <= 0 || TM <= 0 || !offsets || !tile_expert || !tile_row0 || !num_tiles) {
        return ACE_ERROR_INVALID;
    }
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
    return ACE_OK;
}

/* MoE 激活/权重重排：按 slot_map 把 x[T,D] 与 weights[T,K] 收集到分组缓冲区。 */
static ace_error_t cpu_builtin_moe_gather_launch(void* dev, ace_dtype_t dtype,
                                                 const ace_launch_config_t* cfg,
                                                 void** args, int* sizes, int nargs,
                                                 void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream;
    if (!args || nargs != 8) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int D = *(const int*)args[2];
    const void* x = args[3];
    const int* slot_map = (const int*)args[4];
    const float* weights = (const float*)args[5];
    void* sorted_x = args[6];
    float* sorted_weights = (float*)args[7];
    if (T <= 0 || K <= 0 || D <= 0 || !x || !slot_map || !weights ||
        !sorted_x || !sorted_weights) {
        return ACE_ERROR_INVALID;
    }
    int total = T * K;
    /* slot_map 是由 route 生成的双射（每个 pos 写入唯一 slot），
     * pos 间无写竞争，可并行。 */
#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int pos = 0; pos < total; pos++) {
        int t = pos / K;
        int slot = slot_map[pos];
        sorted_weights[slot] = weights[pos];
        for (int d = 0; d < D; d++) {
            float v = cpu_gdn_load_elem(x, (size_t)t * (size_t)D + d, dtype);
            cpu_gdn_store_elem(sorted_x, (size_t)slot * (size_t)D + d, dtype, v);
        }
    }
    return ACE_OK;
}

/* MoE 专家输出加权聚合：out[t,d] = sum_k weights[t*K+k] * sorted_y[slot_map[t*K+k], d]。 */
static ace_error_t cpu_builtin_moe_combine_launch(void* dev, ace_dtype_t dtype,
                                                  const ace_launch_config_t* cfg,
                                                  void** args, int* sizes, int nargs,
                                                  void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream;
    if (!args || nargs != 7) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int D = *(const int*)args[2];
    const void* sorted_y = args[3];
    const int* slot_map = (const int*)args[4];
    const float* weights = (const float*)args[5];
    void* out = args[6];
    if (T <= 0 || K <= 0 || D <= 0 || !sorted_y || !slot_map || !weights || !out) {
        return ACE_ERROR_INVALID;
    }
    /* token t 间无数据竞争，可并行。 */
#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < T; t++) {
        for (int d = 0; d < D; d++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                int pos = t * K + k;
                int slot = slot_map[pos];
                float yv = cpu_gdn_load_elem(sorted_y,
                                             (size_t)slot * (size_t)D + d, dtype);
                acc += weights[pos] * yv;
            }
            cpu_gdn_store_elem(out, (size_t)t * (size_t)D + d, dtype, acc);
        }
    }
    return ACE_OK;
}

/* 通用 GEMM（builtin_gemm，Q8_PACKED 权重，缩放/反量化逐元素等价模拟）。
 * args: (int M, int N, int K, int fmt, int afmt,
 *        T* x, signed char* xq, float* xsc, unsigned int* w, float* sc, T* y)
 * afmt=T 使用 x；afmt=INT8 使用 xq + xsc（每 32 K 元素 float 缩放）。 */
static ace_error_t cpu_builtin_gemm_launch(void* dev, ace_dtype_t dtype,
                                           const ace_launch_config_t* cfg,
                                           void** args, int* sizes, int nargs,
                                           void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream;
    if (!args || nargs != 11) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int N = *(const int*)args[1];
    int K = *(const int*)args[2];
    int fmt = *(const int*)args[3];
    int afmt = *(const int*)args[4];
    const unsigned int* w = (const unsigned int*)args[8];
    const float* sc = (const float*)args[9];
    void* y = args[10];
    if (M <= 0 || N <= 0 || K <= 0) return ACE_ERROR_INVALID;
    if (fmt != (int)ACE_DTYPE_Q8_PACKED) return ACE_ERROR_INVALID;
    if (afmt != (int)ACE_ACT_FMT_T && afmt != (int)ACE_ACT_FMT_INT8)
        return ACE_ERROR_INVALID;
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) return ACE_ERROR_INVALID;
    if (!w || !sc || !y) return ACE_ERROR_INVALID;

    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    if (afmt == (int)ACE_ACT_FMT_INT8) {
        const signed char* xq = (const signed char*)args[6];
        const float* xsc = (const float*)args[7];
        if (!xq || !xsc) return ACE_ERROR_INVALID;
        /* 行 m 间无数据竞争，可并行。 */
#ifdef ACE_CPU_USE_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float acc = 0.0f;
                for (int kb = 0; kb < scw; kb++) {
                    int k0 = kb << 5;
                    int k1 = k0 + 32;
                    if (k1 > K) k1 = K;
                    int isum = 0;
                    for (int k = k0; k < k1; k++) {
                        unsigned int word = w[(size_t)n * kw + (k >> 2)];
                        int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                        if (q >= 128) q -= 256;
                        isum += (int)xq[(size_t)m * (size_t)K + k] * q;
                    }
                    acc += (float)isum * xsc[(size_t)m * scw + kb] * sc[(size_t)n * scw + kb];
                }
                cpu_gdn_store_elem(y, (size_t)m * (size_t)N + n, dtype, acc);
            }
        }
        return ACE_OK;
    }

    const void* x = args[5];
    if (!x) return ACE_ERROR_INVALID;
    /* 行 m 间无数据竞争，可并行。 */
#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                unsigned int word = w[(size_t)n * kw + (k >> 2)];
                int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                if (q >= 128) q -= 256;
                float xv = cpu_gdn_load_elem(x, (size_t)m * (size_t)K + k, dtype);
                acc += xv * (float)q * sc[(size_t)n * scw + (k >> 5)];
            }
            cpu_gdn_store_elem(y, (size_t)m * (size_t)N + n, dtype, acc);
        }
    }
    return ACE_OK;
}

/* MoE 分组/变长 GEMM（builtin_moe_gemm）。
 * args: (int E, int N, int K, int TM, int cap, int fmt, int afmt,
 *        int* tile_expert, int* tile_row0, int* offsets, int* num_tiles,
 *        T* sorted_x, signed char* sorted_xq, float* sorted_xsc,
 *        unsigned int* w, float* sc, T* sorted_y) */
static ace_error_t cpu_builtin_moe_gemm_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream;
    if (!args || nargs != 17) return ACE_ERROR_INVALID;
    int E = *(const int*)args[0];
    int N = *(const int*)args[1];
    int K = *(const int*)args[2];
    int TM = *(const int*)args[3];
    int cap = *(const int*)args[4];
    int fmt = *(const int*)args[5];
    int afmt = *(const int*)args[6];
    const int* tile_expert = (const int*)args[7];
    const int* tile_row0 = (const int*)args[8];
    const int* offsets = (const int*)args[9];
    const int* num_tiles = (const int*)args[10];
    const void* sorted_x = args[11];
    const signed char* sorted_xq = (const signed char*)args[12];
    const float* sorted_xsc = (const float*)args[13];
    const unsigned int* w = (const unsigned int*)args[14];
    const float* sc = (const float*)args[15];
    void* sorted_y = args[16];
    if (E <= 0 || N <= 0 || K <= 0 || TM <= 0 || cap <= 0) return ACE_ERROR_INVALID;
    /* 256 值一块的原始块格式是"形状类"，本后端的仿射解码面没实现它们：能力缺失
     * 返回 NOT_SUPPORTED（调用方可回退），不是调用方参数错
     * （docs/CAPABILITY_OWNERSHIP_DESIGN.md §2.3）。 */
    if (ace_dtype_pack_info((ace_dtype_t)fmt).elems == 256)
        return ACE_ERROR_NOT_SUPPORTED;
    if (fmt != (int)ACE_DTYPE_Q8_PACKED) return ACE_ERROR_INVALID;
    if (afmt != (int)ACE_ACT_FMT_T && afmt != (int)ACE_ACT_FMT_INT8)
        return ACE_ERROR_INVALID;
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) return ACE_ERROR_INVALID;
    if (!tile_expert || !tile_row0 || !offsets || !num_tiles ||
        !w || !sc || !sorted_y) return ACE_ERROR_INVALID;
    if (afmt == (int)ACE_ACT_FMT_INT8) {
        if (!sorted_xq || !sorted_xsc) return ACE_ERROR_INVALID;
    } else if (!sorted_x) {
        return ACE_ERROR_INVALID;
    }

    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    int nt = num_tiles[0];
    if (nt > cap) nt = cap;
    /* tile 间无数据竞争（各 tile 写不相交的行区间），可并行。
     * 串行循环变量 t 移入并行区域；无 OpenMP 时退化为普通 for。 */
#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < nt; t++) {
        int e = tile_expert[t];
        int row0 = tile_row0[t];
        int row_end = row0 + TM;
        int lim = offsets[e + 1];
        if (row_end > lim) row_end = lim;
        if (row0 < 0 || row_end <= row0) continue;
        for (int r = row0; r < row_end; r++) {
            for (int n = 0; n < N; n++) {
                size_t roww = (size_t)e * (size_t)N + (size_t)n;
                const unsigned int* wrow = w + roww * (size_t)kw;
                const float* srow = sc + roww * (size_t)scw;
                float acc = 0.0f;
                if (afmt == (int)ACE_ACT_FMT_INT8) {
                    for (int kb = 0; kb < scw; kb++) {
                        int k0 = kb << 5;
                        int k1 = k0 + 32;
                        if (k1 > K) k1 = K;
                        int isum = 0;
                        for (int k = k0; k < k1; k++) {
                            unsigned int word = wrow[k >> 2];
                            int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                            if (q >= 128) q -= 256;
                            isum += (int)sorted_xq[(size_t)r * (size_t)K + k] * q;
                        }
                        acc += (float)isum * sorted_xsc[(size_t)r * scw + kb] * srow[kb];
                    }
                } else {
                    /* v1.8.8：与其他后端一致，T 激活在每 32 元素缩放块内
                     * 做对称 int8 量化（amax/127，round-to-nearest，饱和
                     * [-127,127]），与解包权重 int8 做 int32 点积，块末乘
                     * (块缩放 x 权重缩放)。 */
                    for (int kb = 0; kb < scw; kb++) {
                        int k0 = kb << 5;
                        int k1 = k0 + 32;
                        if (k1 > K) k1 = K;
                        float amax = 0.0f;
                        for (int k = k0; k < k1; k++) {
                            float v = cpu_gdn_load_elem(sorted_x,
                                                        (size_t)r * (size_t)K + k, dtype);
                            float av = v < 0.0f ? -v : v;
                            if (av > amax) amax = av;
                        }
                        float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
                        float inv = 1.0f / scale;
                        int isum = 0;
                        for (int k = k0; k < k1; k++) {
                            unsigned int word = wrow[k >> 2];
                            int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                            if (q >= 128) q -= 256;
                            float xv = cpu_gdn_load_elem(sorted_x,
                                                         (size_t)r * (size_t)K + k, dtype);
                            float sv = xv * inv;
                            int qx = (int)(sv >= 0.0f ? (sv + 0.5f) : (sv - 0.5f));
                            if (qx > 127) qx = 127;
                            if (qx < -127) qx = -127;
                            isum += qx * q;
                        }
                        acc += (float)isum * scale * srow[kb];
                    }
                }
                cpu_gdn_store_elem(sorted_y, (size_t)r * (size_t)N + n, dtype, acc);
            }
        }
    }
    return ACE_OK;
}

/* QSA indexer 块打分（v1.32.0）：score[m][b] = Σ_h relu(dot(K[b], Q[m,h]))。
 * 参数 ABI：(int M, int nblk, int Hq, int D, float* Q, float* K,
 *           float* S, int sstride)。全部 FP32（indexer key 不做量化）。 */
static ace_error_t cpu_builtin_qsa_block_score_launch(void* dev, ace_dtype_t dtype,
                                                      const ace_launch_config_t* cfg,
                                                      void** args, int* sizes, int nargs,
                                                      void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream; (void)dtype;
    if (!args || nargs != 8) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int nblk = *(const int*)args[1];
    int Hq = *(const int*)args[2];
    int D = *(const int*)args[3];
    const float* Q = (const float*)args[4];
    const float* K = (const float*)args[5];
    float* S = (float*)args[6];
    int sstride = *(const int*)args[7];
    if (M <= 0 || nblk <= 0 || Hq <= 0 || D <= 0) return ACE_ERROR_INVALID;
    if (sstride < nblk || !Q || !K || !S) return ACE_ERROR_INVALID;

#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int m = 0; m < M; m++) {
        for (int b = 0; b < nblk; b++) {
            const float* kp = K + (size_t)b * (size_t)D;
            float tot = 0.0f;
            for (int h = 0; h < Hq; h++) {
                const float* qp = Q + ((size_t)m * (size_t)Hq + (size_t)h) * (size_t)D;
                float acc = 0.0f;
                for (int d = 0; d < D; d++) acc += qp[d] * kp[d];
                tot += (acc > 0.0f) ? acc : 0.0f;
            }
            S[(size_t)m * (size_t)sstride + (size_t)b] = tot;
        }
    }
    return ACE_OK;
}

typedef struct { float v; int b; } cpu_qsa_blk_t;

/* 块分数降序、同分下标升序（与 GPU 版本的无序比较器一致）。 */
static int cpu_qsa_blk_cmp(const void* pa, const void* pb) {
    const cpu_qsa_blk_t* x = (const cpu_qsa_blk_t*)pa;
    const cpu_qsa_blk_t* y = (const cpu_qsa_blk_t*)pb;
    if (x->v > y->v) return -1;
    if (x->v < y->v) return 1;
    if (x->b < y->b) return -1;
    if (x->b > y->b) return 1;
    return 0;
}

static int cpu_qsa_int_cmp(const void* pa, const void* pb) {
    const int x = *(const int*)pa;
    const int y = *(const int*)pb;
    return (x < y) ? -1 : (x > y);
}

/* QSA indexer 块选择（v1.32.0）。规则与 source 的 qsa_index + topk_512 一致：
 * 宽度 width = min(n_kv, top_k + block - 1)，取分数最大的 width 个 cell，
 * 同分按 cell 下标升序，输出升序绝对位置；尾部不足一个块的 cell 永远入选。
 * 这里按来源的逐 cell 语义实现（块排序 + 边界块取前 rem 个 + 尾部），是最直
 * 接的参考版本，GPU 版本与它逐字节一致。
 * 参数 ABI：(int M, int N, int block, int top_k, int nblk, int sstride,
 *           float* S, int* cells, int* ncells, int sel_stride)。
 * n_kv = N - M + 1 + row（与 builtin_attention_sel 的 cur+1 同口径）。 */
static ace_error_t cpu_builtin_qsa_block_topk_launch(void* dev, ace_dtype_t dtype,
                                                     const ace_launch_config_t* cfg,
                                                     void** args, int* sizes, int nargs,
                                                     void* stream) {
    (void)dev; (void)cfg; (void)sizes; (void)stream; (void)dtype;
    if (!args || nargs != 10) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int N = *(const int*)args[1];
    int block = *(const int*)args[2];
    int top_k = *(const int*)args[3];
    int nblk = *(const int*)args[4];
    int sstride = *(const int*)args[5];
    const float* S = (const float*)args[6];
    int* cells = (int*)args[7];
    int* ncells = (int*)args[8];
    int sel_stride = *(const int*)args[9];
    if (M <= 0 || N <= 0 || block <= 0 || top_k <= 0 || nblk <= 0) return ACE_ERROR_INVALID;
    if (sstride < nblk || sel_stride <= 0 || !S || !cells || !ncells) {
        return ACE_ERROR_INVALID;
    }

#ifdef ACE_CPU_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < M; row++) {
        int nkv = N - M + 1 + row;
        int* grow = cells + (size_t)row * (size_t)sel_stride;
        if (nkv <= 0) { if (ncells) ncells[row] = 0; continue; }
        int nbid = nkv / block;
        int tail = nkv - nbid * block;
        int width = nkv;
        int wmax = top_k + block - 1;
        if (width > wmax) width = wmax;
        if (width > sel_stride) width = sel_stride;
        int fromb = width - tail;
        if (fromb < 0) fromb = 0;
        int kb = fromb / block;
        int rem = fromb - kb * block;
        const float* srow = S + (size_t)row * (size_t)sstride;
        if (ncells) ncells[row] = width;
        if (kb >= nbid) {
            for (int i = 0; i < width; i++) grow[i] = i;
            continue;
        }
        cpu_qsa_blk_t* ord = (cpu_qsa_blk_t*)malloc((size_t)nbid * sizeof(cpu_qsa_blk_t));
        if (!ord) {
            for (int i = 0; i < width; i++) grow[i] = -1;
            continue;
        }
        for (int b = 0; b < nbid; b++) { ord[b].v = srow[b]; ord[b].b = b; }
        qsort(ord, (size_t)nbid, sizeof(cpu_qsa_blk_t), cpu_qsa_blk_cmp);
        int pos = 0;
        for (int i = 0; i < kb; i++) {
            int base = ord[i].b * block;
            for (int j = 0; j < block; j++) grow[pos++] = base + j;
        }
        if (rem > 0) {
            int base = ord[kb].b * block;
            for (int j = 0; j < rem; j++) grow[pos++] = base + j;
        }
        for (int i = 0; i < tail; i++) grow[pos++] = nbid * block + i;
        free(ord);
        qsort(grow, (size_t)width, sizeof(int), cpu_qsa_int_cmp);
    }
    return ACE_OK;
}

void cpu_register_builtin_kernels(void) {
    ace_builtin_register("CPU", "builtin_gdn_step", cpu_builtin_gdn_step_launch);
    ace_builtin_register("CPU", "builtin_gdn_scan", cpu_builtin_gdn_scan_launch);
    ace_builtin_register("CPU", "builtin_gemv", cpu_builtin_gemv_launch);
    ace_builtin_register("CPU", "builtin_gemv_batch", cpu_builtin_gemv_batch_launch);
    ace_builtin_register("CPU", "builtin_gemv_topk", cpu_builtin_gemv_topk_launch);
    ace_builtin_register("CPU", "builtin_attention", cpu_builtin_attention_launch);
    ace_builtin_register("CPU", "builtin_attention_sel", cpu_builtin_attention_sel_launch);
    ace_builtin_register("CPU", "builtin_qsa_block_score", cpu_builtin_qsa_block_score_launch);
    ace_builtin_register("CPU", "builtin_qsa_block_topk", cpu_builtin_qsa_block_topk_launch);
    ace_builtin_register("CPU", "builtin_topk_softmax", cpu_builtin_topk_softmax_launch);
    ace_builtin_register("CPU", "builtin_moe_route", cpu_builtin_moe_route_launch);
    ace_builtin_register("CPU", "builtin_moe_tile_alloc", cpu_builtin_moe_tile_alloc_launch);
    ace_builtin_register("CPU", "builtin_moe_gather", cpu_builtin_moe_gather_launch);
    ace_builtin_register("CPU", "builtin_moe_combine", cpu_builtin_moe_combine_launch);
    ace_builtin_register("CPU", "builtin_gemm", cpu_builtin_gemm_launch);
    ace_builtin_register("CPU", "builtin_moe_gemm", cpu_builtin_moe_gemm_launch);
}
