/**
 * @file test_llm_kernels.c
 * @brief Representative LLM kernels: RMSNorm, SwiGLU, softmax, linear row,
 *        decode attention (online softmax), QSA-like GQA+int8-KV attention
 *        with causal/sliding-window mask, and RoPE (interleaved/half-split)
 *
 * Compiled as C++. Runs FLOAT32 / FLOAT16 / BFLOAT16 on every device.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

/* ============================================================================
 * Kernels written with the same portable DSL
 * ============================================================================ */

ACE_KERNEL(llm_rmsnorm,
    void llm_rmsnorm(int rows, int dim, float eps, T* x, T* weight, T* out) {
        int row = GID;
        if (row < rows) {
            int base = row * dim;
            float sum = 0.0f;
            for (int j = 0; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                sum += v * v;
            }
            float inv = krsqrt(sum / (float)dim + eps);
            for (int j = 0; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                float w = k_to_float(weight[j]);
                out[base + j] = k_from_float(v * inv * w);
            }
        }
    }
)

ACE_KERNEL(llm_swiglu,
    void llm_swiglu(int n, T* gate, T* up, T* out) {
        int i = GID;
        if (i < n) {
            float g = k_to_float(gate[i]);
            float u = k_to_float(up[i]);
            float silu = g / (1.0f + kexp(-g));
            out[i] = k_from_float(silu * u);
        }
    }
)

ACE_KERNEL(llm_softmax,
    void llm_softmax(int rows, int dim, T* x, T* out) {
        int row = GID;
        if (row < rows) {
            int base = row * dim;
            float maxv = k_to_float(x[base]);
            for (int j = 1; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                maxv = kmax(maxv, v);
            }
            float sum = 0.0f;
            for (int j = 0; j < dim; j++) {
                sum += kexp(k_to_float(x[base + j]) - maxv);
            }
            float inv = 1.0f / sum;
            for (int j = 0; j < dim; j++) {
                out[base + j] = k_from_float(kexp(k_to_float(x[base + j]) - maxv) * inv);
            }
        }
    }
)

ACE_KERNEL(llm_matvec_row,
    void llm_matvec_row(int m, int k, T* x, T* w, T* out) {
        int row = GID;
        if (row < m) {
            int wbase = row * k;
            float sum = 0.0f;
            for (int j = 0; j < k; j++) {
                sum += k_to_float(x[j]) * k_to_float(w[wbase + j]);
            }
            out[row] = k_from_float(sum);
        }
    }
)

/* Decode attention: scaled dot-product attention with online (flash-style)
 * softmax. One work-item handles one (query row, head) and produces all D
 * output dims. Online softmax keeps running max/sum so no per-token score
 * array is needed -> numerically stable and portable. Layout [M,H,D] for
 * Q/O and [N,H,D] for K/V. MAX_D is a compile-time local array bound. */
ACE_KERNEL(llm_attention,
    void llm_attention(int M, int N, int H, int D, float scale,
                       T* Q, T* K, T* V, T* O) {
        int m = GID;
        if (m < M) {
            for (int h = 0; h < H; h++) {
                /* 固定上界 128：覆盖 Qwen 常用 head_dim(64/128)；
                 * 注意这是编译期常量，不能引用 ACE_KERNEL 外的宏。 */
                float acc[128];
                float mx = -1e30f;
                float denom = 0.0f;
                for (int d = 0; d < 128; d++) acc[d] = 0.0f;
                int qbase = (m * H + h) * D;
                for (int n = 0; n < N; n++) {
                    int kvbase = (n * H + h) * D;
                    float score = 0.0f;
                    for (int d = 0; d < D; d++) {
                        score += k_to_float(Q[qbase + d]) * k_to_float(K[kvbase + d]);
                    }
                    score = score * scale;
                    float nmx = kmax(score, mx);
                    float alpha = kexp(mx - nmx);
                    float p = kexp(score - nmx);
                    for (int d = 0; d < D; d++) {
                        acc[d] = acc[d] * alpha + p * k_to_float(V[kvbase + d]);
                    }
                    denom = denom * alpha + p;
                    mx = nmx;
                }
                float inv = 1.0f / denom;
                for (int d = 0; d < D; d++) {
                    O[qbase + d] = k_from_float(acc[d] * inv);
                }
            }
        }
    }
)

/* QSA-like decode/prefill attention: GQA (H query heads share Hkv KV heads),
 * int8 K/V cache with per-(token,head) float scale, and causal/sliding-window
 * masking. One work-item handles one (query, head) and streams all visible KV
 * tokens with online softmax. Weights Kq/Vq are signed char; dequant is
 * k = Kq * Ksc, v = Vq * Vsc. One ACE_KERNEL source, all backends. */
ACE_KERNEL(llm_attention_gqa_i8,
    void llm_attention_gqa_i8(int M, int N, int H, int Hkv, int D,
                              float scale, int causal, int winsz,
                              T* Q, signed char* Kq, signed char* Vq,
                              float* Ksc, float* Vsc, T* O) {
        int m = GID;
        if (m < M) {
            int gq = H / Hkv;
            for (int h = 0; h < H; h++) {
                int hk = h / gq;
                /* 固定上界 128：覆盖 Qwen 常用 head_dim(64/128)。 */
                float acc[128];
                float mx = -1e30f;
                float denom = 0.0f;
                for (int d = 0; d < 128; d++) acc[d] = 0.0f;
                int qbase = (m * H + h) * D;
                /* query m 在 KV 序列中的绝对位置（decode M=1 -> N-1；
                 * prefill M=N -> m）。 */
                int cur = N - M + m;
                int lo = 0;
                int hi = N;
                if (causal && hi > cur + 1) hi = cur + 1;
                if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
                for (int n = lo; n < hi; n++) {
                    int kvbase = (n * Hkv + hk) * D;
                    float ks = Ksc[n * Hkv + hk];
                    float vs = Vsc[n * Hkv + hk];
                    float score = 0.0f;
                    for (int d = 0; d < D; d++) {
                        float k = (float)Kq[kvbase + d] * ks;
                        score += k_to_float(Q[qbase + d]) * k;
                    }
                    score = score * scale;
                    float nmx = kmax(score, mx);
                    float alpha = kexp(mx - nmx);
                    float p = kexp(score - nmx);
                    for (int d = 0; d < D; d++) {
                        float v = (float)Vq[kvbase + d] * vs;
                        acc[d] = acc[d] * alpha + p * v;
                    }
                    denom = denom * alpha + p;
                    mx = nmx;
                }
                float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                for (int d = 0; d < D; d++) {
                    O[qbase + d] = k_from_float(acc[d] * inv);
                }
            }
        }
    }
)

/* RoPE: rotate-half / interleaved rotary position embedding. cos/sin tables
 * are precomputed on host [pos*D/2 + pair]; mode 0 = interleaved (Qwen/HF:
 * pairs (2i, 2i+1)), mode 1 = half-split (LLaMA: (i, i+D/2)). One work-item
 * per (row, pair) handles two dims; one ACE_KERNEL source, all backends. */
ACE_KERNEL(llm_rope,
    void llm_rope(int rows, int D, int mode, T* X, float* costab, float* sintab, T* Y) {
        int idx = GID;
        int halfd = D / 2;
        int total = rows * halfd;
        if (idx < total) {
            int row = idx / halfd;
            int i = idx - row * halfd;
            float c = costab[idx];
            float s = sintab[idx];
            int a = 0;
            int b = 0;
            if (mode == 0) { a = row * D + 2 * i; b = a + 1; }
            else { a = row * D + i; b = row * D + halfd + i; }
            float va = k_to_float(X[a]);
            float vb = k_to_float(X[b]);
            Y[a] = k_from_float(va * c - vb * s);
            Y[b] = k_from_float(va * s + vb * c);
        }
    }
)

/* ============================================================================
 * Host dtype helpers
 * ============================================================================ */

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tolerance;
} llm_cfg_t;

static llm_cfg_t g_cfgs[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1e-3f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 0.02f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 0.06f},
};

static float host_read(const unsigned char* raw, int idx, const llm_cfg_t* cfg) {
    const unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        float v;
        memcpy(&v, p, sizeof(v));
        return v;
    }
    uint16_t h;
    memcpy(&h, p, sizeof(h));
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? float16_to_float(h) : bfloat16_to_float(h);
}

static void host_write(unsigned char* raw, int idx, const llm_cfg_t* cfg, float v) {
    unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        memcpy(p, &v, sizeof(v));
        return;
    }
    uint16_t h = (cfg->dtype == ACE_DTYPE_FLOAT16) ? float_to_float16(v)
                                                    : float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

static int host_alloc_copy_to_buffer(ace_device_t dev, size_t bytes, const void* data,
                                     ace_buffer_t* out_buf) {
    ace_buffer_t b = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &b) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(b, data, bytes) == ACE_OK);
    *out_buf = b;
    return ACE_TEST_PASS;
}

static int run_rmsnorm(ace_device_t dev, const llm_cfg_t* cfg) {
    const int rows = 3, dim = 16;
    const int count = rows * dim;
    const size_t bytes = (size_t)count * cfg->elem_size;
    const size_t wbytes = (size_t)dim * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, bytes);
    unsigned char* hw = (unsigned char*)calloc(1, wbytes);
    unsigned char* hout = (unsigned char*)calloc(1, bytes);
    if (!hx || !hw || !hout) {
        free(hx); free(hw); free(hout);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < count; i++)
        host_write(hx, i, cfg, (float)((i * 7) % 17 - 8) * 0.125f);
    for (int j = 0; j < dim; j++)
        host_write(hw, j, cfg, (float)((j % 5) + 2) * 0.25f);

    ace_buffer_t bx = NULL, bw = NULL, bout = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, bytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, wbytes, hw, &bw) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bout) == ACE_OK);

    int arg_rows = rows, arg_dim = dim;
    float eps = 1e-5f;
    void* args[] = {&arg_rows, &arg_dim, &eps, bx, bw, bout};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(float), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_rmsnorm(), cfg->dtype,
                                     (size_t)rows, args, sizes, 6) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, hout, bytes) == ACE_OK);

    for (int r = 0; r < rows; r++) {
        int base = r * dim;
        float sum = 0.0f;
        for (int j = 0; j < dim; j++) {
            float v = host_read(hx, base + j, cfg);
            sum += v * v;
        }
        float inv = 1.0f / sqrtf(sum / (float)dim + eps);
        for (int j = 0; j < dim; j++) {
            float expected = host_read(hx, base + j, cfg) * inv * host_read(hw, j, cfg);
            float actual = host_read(hout, base + j, cfg);
            if (fabsf(actual - expected) > cfg->tolerance) {
                ace_test_failf(__FILE__, __LINE__, "%s RMSNorm at %d,%d: %g vs %g",
                               cfg->name, r, j, actual, expected);
                ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bout);
                free(hx); free(hw); free(hout);
                return ACE_TEST_FAIL;
            }
        }
    }
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bout);
    free(hx); free(hw); free(hout);
    return ACE_TEST_PASS;
}

static int run_swiglu(ace_device_t dev, const llm_cfg_t* cfg) {
    const int n = 32;
    const size_t bytes = (size_t)n * cfg->elem_size;
    unsigned char* hg = (unsigned char*)calloc(1, bytes);
    unsigned char* hu = (unsigned char*)calloc(1, bytes);
    unsigned char* hout = (unsigned char*)calloc(1, bytes);
    if (!hg || !hu || !hout) {
        free(hg); free(hu); free(hout);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < n; i++) {
        host_write(hg, i, cfg, (float)((i % 13) - 6) * 0.25f);
        host_write(hu, i, cfg, (float)((i * 3) % 11 - 5) * 0.25f);
    }
    ace_buffer_t bg = NULL, bu = NULL, bout = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, bytes, hg, &bg) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, bytes, hu, &bu) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bout) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bg, bu, bout};
    int sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_swiglu(), cfg->dtype,
                                     (size_t)n, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, hout, bytes) == ACE_OK);

    for (int i = 0; i < n; i++) {
        float g = host_read(hg, i, cfg);
        float u = host_read(hu, i, cfg);
        float expected = (g / (1.0f + expf(-g))) * u;
        float actual = host_read(hout, i, cfg);
        if (fabsf(actual - expected) > cfg->tolerance) {
            ace_test_failf(__FILE__, __LINE__, "%s SwiGLU at %d: %g vs %g",
                           cfg->name, i, actual, expected);
            ace_buffer_free(bg); ace_buffer_free(bu); ace_buffer_free(bout);
            free(hg); free(hu); free(hout);
            return ACE_TEST_FAIL;
        }
    }
    ace_buffer_free(bg); ace_buffer_free(bu); ace_buffer_free(bout);
    free(hg); free(hu); free(hout);
    return ACE_TEST_PASS;
}

static int run_softmax(ace_device_t dev, const llm_cfg_t* cfg) {
    const int rows = 3, dim = 16;
    const int count = rows * dim;
    const size_t bytes = (size_t)count * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, bytes);
    unsigned char* hout = (unsigned char*)calloc(1, bytes);
    if (!hx || !hout) {
        free(hx); free(hout);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < count; i++)
        host_write(hx, i, cfg, (float)(((i * 5) % 11) - 5) * 0.5f);

    ace_buffer_t bx = NULL, bout = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, bytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bout) == ACE_OK);

    int arg_rows = rows, arg_dim = dim;
    void* args[] = {&arg_rows, &arg_dim, bx, bout};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_softmax(), cfg->dtype,
                                     (size_t)rows, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, hout, bytes) == ACE_OK);

    for (int r = 0; r < rows; r++) {
        int base = r * dim;
        float maxv = host_read(hx, base, cfg);
        for (int j = 1; j < dim; j++) {
            float v = host_read(hx, base + j, cfg);
            if (v > maxv) maxv = v;
        }
        float sum = 0.0f;
        for (int j = 0; j < dim; j++) sum += expf(host_read(hx, base + j, cfg) - maxv);
        for (int j = 0; j < dim; j++) {
            float expected = expf(host_read(hx, base + j, cfg) - maxv) / sum;
            float actual = host_read(hout, base + j, cfg);
            if (fabsf(actual - expected) > cfg->tolerance) {
                ace_test_failf(__FILE__, __LINE__, "%s softmax at %d,%d: %g vs %g",
                               cfg->name, r, j, actual, expected);
                ace_buffer_free(bx); ace_buffer_free(bout);
                free(hx); free(hout);
                return ACE_TEST_FAIL;
            }
        }
    }
    ace_buffer_free(bx); ace_buffer_free(bout);
    free(hx); free(hout);
    return ACE_TEST_PASS;
}

static int run_matvec(ace_device_t dev, const llm_cfg_t* cfg) {
    const int m = 8, k = 16;
    const size_t xbytes = (size_t)k * cfg->elem_size;
    const size_t wbytes = (size_t)m * k * cfg->elem_size;
    const size_t obytes = (size_t)m * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* hw = (unsigned char*)calloc(1, wbytes);
    unsigned char* hout = (unsigned char*)calloc(1, obytes);
    if (!hx || !hw || !hout) {
        free(hx); free(hw); free(hout);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    for (int j = 0; j < k; j++) host_write(hx, j, cfg, (float)((j % 7) - 3) * 0.25f);
    for (int r = 0; r < m; r++) {
        for (int j = 0; j < k; j++) {
            host_write(hw, r * k + j, cfg, (float)(((r + j) % 9) - 4) * 0.125f);
        }
    }

    ace_buffer_t bx = NULL, bw = NULL, bout = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, xbytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, wbytes, hw, &bw) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, obytes, &bout) == ACE_OK);

    int arg_m = m, arg_k = k;
    void* args[] = {&arg_m, &arg_k, bx, bw, bout};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_matvec_row(), cfg->dtype,
                                     (size_t)m, args, sizes, 5) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, hout, obytes) == ACE_OK);

    for (int r = 0; r < m; r++) {
        float expected = 0.0f;
        for (int j = 0; j < k; j++) {
            expected += host_read(hx, j, cfg) * host_read(hw, r * k + j, cfg);
        }
        float actual = host_read(hout, r, cfg);
        if (fabsf(actual - expected) > cfg->tolerance * 2.0f) {
            ace_test_failf(__FILE__, __LINE__, "%s matvec row %d: %g vs %g",
                           cfg->name, r, actual, expected);
            ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bout);
            free(hx); free(hw); free(hout);
            return ACE_TEST_FAIL;
        }
    }
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bout);
    free(hx); free(hw); free(hout);
    return ACE_TEST_PASS;
}

static int run_attention(ace_device_t dev, const llm_cfg_t* cfg, int N) {
    /* 小规模 decode attention：M 个 query，N 个 KV，H 个头，D 维。
     * Q/O 布局 [M,H,D]，K/V 布局 [N,H,D]。N 由调用方给定，覆盖不同 KV 长度。 */
    const int M = 2, H = 2, D = 16;
    float scale = 1.0f / sqrtf((float)D);
    const size_t qo_elems = (size_t)M * H * D;
    const size_t kv_elems = (size_t)N * H * D;

    unsigned char* hq = (unsigned char*)malloc(qo_elems * cfg->elem_size);
    unsigned char* hk = (unsigned char*)malloc(kv_elems * cfg->elem_size);
    unsigned char* hv = (unsigned char*)malloc(kv_elems * cfg->elem_size);
    unsigned char* ho = (unsigned char*)malloc(qo_elems * cfg->elem_size);
    if (!hq || !hk || !hv || !ho) {
        free(hq); free(hk); free(hv); free(ho);
        return ACE_TEST_FAIL;
    }

    /* 确定性填充：用正弦/余弦产生适中量级的 score，避免 exp 溢出。 */
    for (size_t i = 0; i < qo_elems; i++) {
        host_write(hq, (int)i, cfg, 0.05f * sinf((float)i * 0.7f));
    }
    for (size_t i = 0; i < kv_elems; i++) {
        host_write(hk, (int)i, cfg, 0.05f * cosf((float)i * 0.5f));
        host_write(hv, (int)i, cfg, 0.1f * sinf((float)i * 0.3f + 1.0f));
    }
    for (size_t i = 0; i < qo_elems; i++) host_write(ho, (int)i, cfg, -999.0f);

    ace_buffer_t bq = NULL, bk = NULL, bv = NULL, bo = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qo_elems * cfg->elem_size, hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, kv_elems * cfg->elem_size, hk, &bk) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, kv_elems * cfg->elem_size, hv, &bv) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qo_elems * cfg->elem_size, ho, &bo) == ACE_TEST_PASS);

    int arg_M = M, arg_N = N, arg_H = H, arg_D = D;
    void* args[] = {&arg_M, &arg_N, &arg_H, &arg_D, &scale, bq, bk, bv, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0, 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_attention(), cfg->dtype,
                                     (size_t)M * H, args, sizes, 9) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, qo_elems * cfg->elem_size) == ACE_OK);

    /* host 参考：两遍 softmax（先求 max，再归一化累加）。 */
    for (int m = 0; m < M; m++) {
        for (int h = 0; h < H; h++) {
            float scores[64]; /* N <= 64 */
            float mx = -1e30f;
            for (int n = 0; n < N; n++) {
                float s = 0.0f;
                for (int d = 0; d < D; d++) {
                    int qi = (m * H + h) * D + d;
                    int ki = (n * H + h) * D + d;
                    s += host_read(hq, qi, cfg) * host_read(hk, ki, cfg);
                }
                s *= scale;
                scores[n] = s;
                if (s > mx) mx = s;
            }
            float denom = 0.0f;
            for (int n = 0; n < N; n++) denom += expf(scores[n] - mx);
            for (int d = 0; d < D; d++) {
                float num = 0.0f;
                for (int n = 0; n < N; n++) {
                    int vi = (n * H + h) * D + d;
                    num += expf(scores[n] - mx) * host_read(hv, vi, cfg);
                }
                float expect = num / denom;
                float actual = host_read(ho, (m * H + h) * D + d, cfg);
                if (fabsf(actual - expect) > cfg->tolerance * 3.0f) {
                    ace_test_failf(__FILE__, __LINE__,
                                   "%s attention [%d,%d,%d]: %g vs %g",
                                   cfg->name, m, h, d, actual, expect);
                    ace_buffer_free(bq); ace_buffer_free(bk);
                    ace_buffer_free(bv); ace_buffer_free(bo);
                    free(hq); free(hk); free(hv); free(ho);
                    return ACE_TEST_FAIL;
                }
            }
        }
    }

    ace_buffer_free(bq); ace_buffer_free(bk);
    ace_buffer_free(bv); ace_buffer_free(bo);
    free(hq); free(hk); free(hv); free(ho);
    return ACE_TEST_PASS;
}

static int run_attention_gqa_i8(ace_device_t dev, const llm_cfg_t* cfg,
                                int M, int N, int H, int Hkv, int D,
                                int causal, int winsz) {
    float scale = 1.0f / sqrtf((float)D);
    const size_t qo_elems = (size_t)M * H * D;
    const size_t kv_elems = (size_t)N * Hkv * D;
    const size_t sc_elems = (size_t)N * Hkv;

    unsigned char* hq = (unsigned char*)malloc(qo_elems * cfg->elem_size);
    unsigned char* ho = (unsigned char*)malloc(qo_elems * cfg->elem_size);
    signed char* hkq = (signed char*)malloc(kv_elems);
    signed char* hvq = (signed char*)malloc(kv_elems);
    float* hksc = (float*)malloc(sc_elems * sizeof(float));
    float* hvsc = (float*)malloc(sc_elems * sizeof(float));
    if (!hq || !ho || !hkq || !hvq || !hksc || !hvsc) {
        free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
        return ACE_TEST_FAIL;
    }

    /* Q 用适中量级；K/V 用 int8 + per-head float scale 表达，
     * 反量化值 k=Kq*Ksc、v=Vq*Vsc 落在 ~[-1,1]。 */
    for (size_t i = 0; i < qo_elems; i++)
        host_write(hq, (int)i, cfg, 0.5f * sinf((float)i * 0.37f));
    for (size_t i = 0; i < kv_elems; i++) {
        hkq[i] = (signed char)(80.0f * sinf((float)i * 0.29f + 0.5f));
        hvq[i] = (signed char)(90.0f * cosf((float)i * 0.23f));
    }
    for (size_t i = 0; i < sc_elems; i++) {
        hksc[i] = 0.012f + 0.004f * sinf((float)i * 0.11f);
        hvsc[i] = 0.010f + 0.003f * cosf((float)i * 0.13f);
    }
    for (size_t i = 0; i < qo_elems; i++) host_write(ho, (int)i, cfg, -999.0f);

    ace_buffer_t bq = NULL, bo = NULL, bkq = NULL, bvq = NULL, bksc = NULL, bvsc = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qo_elems * cfg->elem_size, hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qo_elems * cfg->elem_size, ho, &bo) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, kv_elems, hkq, &bkq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, kv_elems, hvq, &bvq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, sc_elems * sizeof(float), hksc, &bksc) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, sc_elems * sizeof(float), hvsc, &bvsc) == ACE_TEST_PASS);

    int aM = M, aN = N, aH = H, aHkv = Hkv, aD = D, aCausal = causal, aWin = winsz;
    void* args[] = {&aM, &aN, &aH, &aHkv, &aD, &scale, &aCausal, &aWin,
                    bq, bkq, bvq, bksc, bvsc, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(float), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_attention_gqa_i8(), cfg->dtype,
                                     (size_t)M * H, args, sizes, 14) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, qo_elems * cfg->elem_size) == ACE_OK);

    /* host 参考：同样的 GQA 映射 + int8 反量化 + mask + 两遍 softmax。 */
    int gq = H / Hkv;
    int failed = 0;
    for (int m = 0; m < M && !failed; m++) {
        int cur = N - M + m;
        int lo = 0, hi = N;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
        for (int h = 0; h < H && !failed; h++) {
            int hk = h / gq;
            float scores[64]; /* N <= 64 */
            float mx = -1e30f;
            for (int n = lo; n < hi; n++) {
                float s = 0.0f;
                for (int d = 0; d < D; d++) {
                    int qi = (m * H + h) * D + d;
                    int ki = (n * Hkv + hk) * D + d;
                    float k = (float)hkq[ki] * hksc[n * Hkv + hk];
                    s += host_read(hq, qi, cfg) * k;
                }
                scores[n] = s * scale;
                if (scores[n] > mx) mx = scores[n];
            }
            float denom = 0.0f;
            for (int n = lo; n < hi; n++) denom += expf(scores[n] - mx);
            for (int d = 0; d < D && !failed; d++) {
                float num = 0.0f;
                for (int n = lo; n < hi; n++) {
                    int vi = (n * Hkv + hk) * D + d;
                    float v = (float)hvq[vi] * hvsc[n * Hkv + hk];
                    num += expf(scores[n] - mx) * v;
                }
                float expect = (denom > 0.0f) ? (num / denom) : 0.0f;
                float actual = host_read(ho, (m * H + h) * D + d, cfg);
                if (fabsf(actual - expect) > cfg->tolerance * 4.0f) {
                    ace_test_failf(__FILE__, __LINE__,
                                   "%s gqa_i8 att [%d,%d,%d] c=%d w=%d: %g vs %g",
                                   cfg->name, m, h, d, causal, winsz, actual, expect);
                    failed = 1;
                }
            }
        }
    }

    ace_buffer_free(bq); ace_buffer_free(bo); ace_buffer_free(bkq);
    ace_buffer_free(bvq); ace_buffer_free(bksc); ace_buffer_free(bvsc);
    free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

static int run_rope(ace_device_t dev, const llm_cfg_t* cfg, int mode) {
    const int rows = 3, D = 16, half = D / 2;
    const int total = rows * half;
    const size_t elems = (size_t)rows * D;

    unsigned char* hx = (unsigned char*)malloc(elems * cfg->elem_size);
    unsigned char* hy = (unsigned char*)malloc(elems * cfg->elem_size);
    float* hcos = (float*)malloc(total * sizeof(float));
    float* hsin = (float*)malloc(total * sizeof(float));
    if (!hx || !hy || !hcos || !hsin) {
        free(hx); free(hy); free(hcos); free(hsin);
        return ACE_TEST_FAIL;
    }

    int seed = mode + 1;
    for (size_t i = 0; i < elems; i++)
        host_write(hx, (int)i, cfg, 0.8f * sinf((float)(i + seed) * 0.43f));
    for (int i = 0; i < total; i++) {
        float ang = 0.1f * (float)(i + seed * 37) + 0.02f * (float)(i % 5);
        hcos[i] = cosf(ang);
        hsin[i] = sinf(ang);
    }
    for (size_t i = 0; i < elems; i++) host_write(hy, (int)i, cfg, -999.0f);

    ace_buffer_t bx = NULL, by = NULL, bcos = NULL, bsin = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, elems * cfg->elem_size, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, elems * cfg->elem_size, hy, &by) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, total * sizeof(float), hcos, &bcos) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, total * sizeof(float), hsin, &bsin) == ACE_TEST_PASS);

    int arows = rows, aD = D, amode = mode;
    void* args[] = {&arows, &aD, &amode, bx, bcos, bsin, by};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_rope(), cfg->dtype,
                                     (size_t)total, args, sizes, 7) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, elems * cfg->elem_size) == ACE_OK);

    for (int row = 0; row < rows; row++) {
        for (int i = 0; i < half; i++) {
            int a, b;
            if (mode == 0) { a = row * D + 2 * i; b = a + 1; }
            else { a = row * D + i; b = row * D + half + i; }
            int t = row * half + i;
            float va = host_read(hx, a, cfg), vb = host_read(hx, b, cfg);
            float ea = va * hcos[t] - vb * hsin[t];
            float eb = va * hsin[t] + vb * hcos[t];
            float aa = host_read(hy, a, cfg), ab = host_read(hy, b, cfg);
            if (fabsf(aa - ea) > cfg->tolerance * 4.0f ||
                fabsf(ab - eb) > cfg->tolerance * 4.0f) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s rope(mode=%d) [%d,%d]: (%g,%g) vs (%g,%g)",
                               cfg->name, mode, row, i, aa, ab, ea, eb);
                ace_buffer_free(bx); ace_buffer_free(by);
                ace_buffer_free(bcos); ace_buffer_free(bsin);
                free(hx); free(hy); free(hcos); free(hsin);
                return ACE_TEST_FAIL;
            }
        }
    }

    ace_buffer_free(bx); ace_buffer_free(by);
    ace_buffer_free(bcos); ace_buffer_free(bsin);
    free(hx); free(hy); free(hcos); free(hsin);
    return ACE_TEST_PASS;
}

static int run_llm_kernels(ace_device_t dev, void* user_data) {
    const llm_cfg_t* cfg = (const llm_cfg_t*)user_data;
    int rc = run_rmsnorm(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_swiglu(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_softmax(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_matvec(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_attention(dev, cfg, 8);   /* 短 KV */
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_attention(dev, cfg, 17);  /* 非对齐 KV，验证在线 softmax 稳健性 */
    if (rc != ACE_TEST_PASS) return rc;

    /* QSA-like: H=4 query heads, Hkv=2 KV heads (GQA group=2), D=16,
     * int8 KV + per-head scale。decode(causal,M=1)、prefill(causal,M=N)、
     * sliding-window 三种 mask 场景。 */
    rc = run_attention_gqa_i8(dev, cfg, 1, 16, 4, 2, 16, 1, 0);   /* decode */
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_attention_gqa_i8(dev, cfg, 8, 8, 4, 2, 16, 1, 0);    /* prefill causal */
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_attention_gqa_i8(dev, cfg, 4, 12, 4, 2, 16, 0, 3); /* sliding window, 非 causal */
    if (rc != ACE_TEST_PASS) return rc;

    /* RoPE: Qwen interleaved (mode=0) 与 LLaMA half-split (mode=1)。 */
    rc = run_rope(dev, cfg, 0);
    if (rc != ACE_TEST_PASS) return rc;
    return run_rope(dev, cfg, 1);
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_llm_kernels;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("LLM Kernel Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
