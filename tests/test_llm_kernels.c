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

/* 分段 trace（ACE_TEST_TRACE=1）：整轮用例里子段很多，一旦超时/挂死，只看得到
 * 用例名（"FLOAT32"），定位不到是哪一段。打开后每段前打一行到 stderr，
 * 被 timeout 杀掉时最后一行就是卡点。默认不打印，输出格式不变。 */
#define SEG(name) do { \
    if (getenv("ACE_TEST_TRACE")) fprintf(stderr, "[seg] %s\n", name); \
} while (0)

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

/* GDN (gated delta net) single-token recurrence, transcribed from Strata's
 * gdn_step / gdn_rec (strata/kernels/gdn.hpp, src/prefill/kernels.cu).
 * This is the state-update core of Qwen4's linear-attention layers (36 of 48
 * layers; ~27% of prefill).  The recurrence, per value head h and column j:
 *
 *     dec   = exp(gate[h])                       (per value head, pre-exp input)
 *     st    = state * dec                        (decay BEFORE rank-1 update)
 *     sk[j] = sum_i st[i][j] * k[qh][i]
 *     d[j]  = (v[h][j] - sk[j]) * beta[h]
 *     state[i][j] = st[i][j] + k[qh][i] * d[j]    (rank-1 update, in place)
 *     o[j]  = sum_i state[i][j] * q[qh][i]        (readout from updated state)
 *
 * Pairing (`pair_mode`): 0 = Qwen4 grouped (qh = h/(h_v/h_k), HF
 * repeat_interleave order); 1 = GGUF/llama.cpp modulo (qh = h%h_k).
 * q/k are L2-normalised.  Columns j are independent: one work-item owns one
 * (head, column) and strides the S rows in registers, no barrier needed.
 * State layout is (i, h, j) with j fastest: state[(i*h_v+h)*S+j], so a warp
 * walking j reads contiguous memory.  H/V buffers are T-typed; state/gate/
 * beta are FP32.  One ACE_KERNEL source, all backends. */
ACE_KERNEL(llm_gdn_step,
    void llm_gdn_step(int S, int h_k, int h_v, int pair_mode,
                      T* q, T* k, T* v, float* gate, float* beta,
                      float* state, T* o) {
        int idx = GID;
        int cols = h_v * S;
        if (idx < cols) {
            int h = idx / S;
            int j = idx - h * S;
            int qh = 0;
            if (pair_mode == 0) { qh = h / (h_v / h_k); }
            else { qh = h % h_k; }
            /* 固定上界 128：覆盖 S=128（Qwen4 真实值）。 */
            float s[128];
            for (int i = 0; i < S; i++) {
                s[i] = state[((i * h_v) + h) * S + j];
            }
            float g = kexp(gate[h]);
            float b = beta[h];
            float sk = 0.0f;
            for (int i = 0; i < S; i++) {
                sk += (s[i] * g) * k_to_float(k[qh * S + i]);
            }
            float d = (k_to_float(v[h * S + j]) - sk) * b;
            float ov = 0.0f;
            for (int i = 0; i < S; i++) {
                float kk = k_to_float(k[qh * S + i]);
                float si = s[i] * g + kk * d;
                s[i] = si;
                ov += si * k_to_float(q[qh * S + i]);
                state[((i * h_v) + h) * S + j] = si;
            }
            o[h * S + j] = k_from_float(ov * krsqrt((float)S));
        }
    }
)

/* Gated delta-net 4-tap causal conv + L2 norm (Strata gdn_conv_step +
 * gdn_l2_norm).  conv_state (d_conv-1, C) holds the previous columns OLDEST
 * FIRST; x (C,) is the new column; kW (C, d_conv) is GGML-native (tap i of
 * channel c at kW[c*d_conv+i]).  inp = [conv_state | x]:
 *     out[c] = silu( sum_{i<d_conv} inp[i][c] * kW[c*d_conv+i] )
 * then conv_state shifts left and x becomes the last row.  L2 norm over the
 * last axis of each of the first qk_heads heads makes the recurrence's q/k
 * L2-normalised.  One work-item per channel for conv; one per row for norm. */
ACE_KERNEL(llm_gdn_conv,
    void llm_gdn_conv(int C, int d_conv, T* x, float* conv_state,
                      float* kW, T* out) {
        int c = GID;
        if (c < C) {
            float sum = 0.0f;
            for (int i = 0; i < d_conv - 1; i++) {
                sum += conv_state[i * C + c] * kW[c * d_conv + i];
            }
            sum += k_to_float(x[c]) * kW[c * d_conv + (d_conv - 1)];
            /* SiLU, matching the fused conv+SiLU path. */
            out[c] = k_from_float(sum / (1.0f + kexp(-sum)));
            for (int i = 0; i < d_conv - 2; i++) {
                conv_state[i * C + c] = conv_state[(i + 1) * C + c];
            }
            conv_state[(d_conv - 2) * C + c] = k_to_float(x[c]);
        }
    }
)

/* L2 norm over the last axis, per row (Strata build_gdn_l2_norm):
 *     x[r][c] /= sqrt( sum_c x[r][c]^2 + eps )
 * The +eps floors the SQUARED sum (no division by width). */
ACE_KERNEL(llm_gdn_l2_norm,
    void llm_gdn_l2_norm(int rows, int cols, float eps, T* x) {
        int r = GID;
        if (r < rows) {
            int base = r * cols;
            float sum = 0.0f;
            for (int c = 0; c < cols; c++) {
                float v = k_to_float(x[base + c]);
                sum += v * v;
            }
            float inv = krsqrt(sum + eps);
            for (int c = 0; c < cols; c++) {
                x[base + c] = k_from_float(k_to_float(x[base + c]) * inv);
            }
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

/* mode: 0 = 用户 ACE_KERNEL(llm_attention_gqa_i8)，
 *       1 = 内置内核 builtin_attention 的 inline 封装，
 *       2 = 内置内核 builtin_attention 的 ACE_INVOKE 写法。 */
static int run_attention_gqa_i8(ace_device_t dev, const llm_cfg_t* cfg,
                                int M, int N, int H, int Hkv, int D,
                                int causal, int winsz, int mode) {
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
    if (mode == 1) {
        ACE_TEST_CHECK(ace_builtin_attention(dev, cfg->dtype, M, N, H, Hkv, D,
                                             scale, causal, winsz,
                                             bq, bkq, bvq, bksc, bvsc, bo) == ACE_OK);
    } else if (mode == 2) {
        ACE_TEST_CHECK(ACE_INVOKE(dev, builtin_attention, cfg->dtype, (size_t)M * H,
                                  M, N, H, Hkv, D, scale, causal, winsz,
                                  bq, bkq, bvq, bksc, bvsc, bo) == ACE_OK);
    } else {
        ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_attention_gqa_i8(), cfg->dtype,
                                         (size_t)M * H, args, sizes, 14) == ACE_OK);
    }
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
            float scores[1024]; /* N <= 1024 */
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
                                   "%s gqa_i8%s att [%d,%d,%d] c=%d w=%d: %g vs %g",
                                   cfg->name,
                                   mode == 1 ? "_builtin" :
                                   (mode == 2 ? "_builtin_invoke" : ""),
                                   m, h, d, causal, winsz, actual, expect);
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

/* 内置内核 builtin_attention_sel（v1.30.0，Qwen4 QSA 的消费端）。
 * sel_mode: 0 = 奇偶行混用（奇数行给选择列表、偶数行 ncells=-1 走 dense 区间），
 *           1 = 全部走 dense 区间（ncells=-1，语义应与 builtin_attention 相同），
 *           2 = 全部走选择列表，且列表按降序给出（位置与顺序无关）。 */
static int run_attention_sel(ace_device_t dev, const llm_cfg_t* cfg,
                             int M, int N, int H, int Hkv, int D,
                             int causal, int winsz, int sel_mode) {
    float scale = 1.0f / sqrtf((float)D);
    const size_t qo_elems = (size_t)M * H * D;
    const size_t kv_elems = (size_t)N * Hkv * D;
    const size_t sc_elems = (size_t)N * Hkv;
    const int sel_stride = N;

    unsigned char* hq = (unsigned char*)malloc(qo_elems * cfg->elem_size);
    unsigned char* ho = (unsigned char*)malloc(qo_elems * cfg->elem_size);
    signed char* hkq = (signed char*)malloc(kv_elems);
    signed char* hvq = (signed char*)malloc(kv_elems);
    float* hksc = (float*)malloc(sc_elems * sizeof(float));
    float* hvsc = (float*)malloc(sc_elems * sizeof(float));
    int* hcells = (int*)malloc((size_t)M * (size_t)sel_stride * sizeof(int));
    int* hnc = (int*)malloc((size_t)M * sizeof(int));
    if (!hq || !ho || !hkq || !hvq || !hksc || !hvsc || !hcells || !hnc) {
        free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
        free(hcells); free(hnc);
        return ACE_TEST_FAIL;
    }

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

    /* 构造每行的选择列表：在可见区间 [lo, hi) 里每 3 个取 1 个，并保证最后
     * 一个位置（本地窗口）一定在列表里。 */
    memset(hcells, 0, (size_t)M * (size_t)sel_stride * sizeof(int));
    for (int m = 0; m < M; m++) {
        int cur = N - M + m;
        int lo = 0, hi = N;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
        if (lo < 0) lo = 0;
        int dense = (sel_mode == 1) || (sel_mode == 0 && (m % 2) == 0);
        if (dense) { hnc[m] = -1; continue; }
        int* row = hcells + (size_t)m * (size_t)sel_stride;
        int cnt = 0;
        for (int n = lo; n < hi; n++) {
            if (((n - lo) % 3) == 0 || n + 1 >= hi) row[cnt++] = n;
        }
        if (sel_mode == 2) {
            for (int i = 0; i < cnt / 2; i++) {
                int t = row[i];
                row[i] = row[cnt - 1 - i];
                row[cnt - 1 - i] = t;
            }
        }
        hnc[m] = cnt;
    }

    ace_buffer_t bq = NULL, bo = NULL, bkq = NULL, bvq = NULL, bksc = NULL, bvsc = NULL;
    ace_buffer_t bcells = NULL, bnc = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qo_elems * cfg->elem_size, hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qo_elems * cfg->elem_size, ho, &bo) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, kv_elems, hkq, &bkq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, kv_elems, hvq, &bvq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, sc_elems * sizeof(float), hksc, &bksc) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, sc_elems * sizeof(float), hvsc, &bvsc) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, (size_t)M * (size_t)sel_stride * sizeof(int),
                                             hcells, &bcells) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, (size_t)M * sizeof(int), hnc, &bnc) == ACE_TEST_PASS);

    ACE_TEST_CHECK(ace_builtin_attention_sel(dev, cfg->dtype, M, N, H, Hkv, D,
                                             scale, causal, winsz,
                                             bq, bkq, bvq, bksc, bvsc,
                                             bcells, bnc, sel_stride, bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, qo_elems * cfg->elem_size) == ACE_OK);

    /* host 参考：同一份位置集合上的两遍 softmax。 */
    int gq = H / Hkv;
    int failed = 0;
    float* scores = (float*)malloc((size_t)N * sizeof(float));
    for (int m = 0; m < M && !failed; m++) {
        int cur = N - M + m;
        int lo = 0, hi = N;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
        if (lo < 0) lo = 0;
        int nc = hnc[m];
        int nvis = (nc < 0) ? (hi - lo) : nc;
        const int* list = hcells + (size_t)m * (size_t)sel_stride;
        for (int h = 0; h < H && !failed; h++) {
            int hk = h / gq;
            float mx = -1e30f;
            for (int i = 0; i < nvis; i++) {
                int n = (nc < 0) ? (lo + i) : list[i];
                float s = 0.0f;
                for (int d = 0; d < D; d++) {
                    int qi = (m * H + h) * D + d;
                    int ki = (n * Hkv + hk) * D + d;
                    s += host_read(hq, qi, cfg) * (float)hkq[ki] * hksc[n * Hkv + hk];
                }
                scores[i] = s * scale;
                if (scores[i] > mx) mx = scores[i];
            }
            float denom = 0.0f;
            for (int i = 0; i < nvis; i++) denom += expf(scores[i] - mx);
            for (int d = 0; d < D && !failed; d++) {
                float num = 0.0f;
                for (int i = 0; i < nvis; i++) {
                    int n = (nc < 0) ? (lo + i) : list[i];
                    float v = (float)hvq[(n * Hkv + hk) * D + d] * hvsc[n * Hkv + hk];
                    num += expf(scores[i] - mx) * v;
                }
                float expect = (denom > 0.0f) ? (num / denom) : 0.0f;
                float actual = host_read(ho, (m * H + h) * D + d, cfg);
                if (fabsf(actual - expect) > cfg->tolerance * 4.0f) {
                    ace_test_failf(__FILE__, __LINE__,
                                   "%s attention_sel[%d] [%d,%d,%d] c=%d w=%d nc=%d: %g vs %g",
                                   cfg->name, sel_mode, m, h, d, causal, winsz, nc,
                                   actual, expect);
                    failed = 1;
                }
            }
        }
    }
    free(scores);

    ace_buffer_free(bq); ace_buffer_free(bo); ace_buffer_free(bkq);
    ace_buffer_free(bvq); ace_buffer_free(bksc); ace_buffer_free(bvsc);
    ace_buffer_free(bcells); ace_buffer_free(bnc);
    free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
    free(hcells); free(hnc);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* QSA indexer：块打分 + 块选择（v1.32.0）。
 *
 * 数据用 {-1, 0, 1} 的整数向量，512 项点积在 float 里是精确整数，CPU / HIP /
 * OpenCL / Vulkan 与 host 参考的分数逐位相同，因此选择结果可以严格比较，
 * 包括「同分按 cell 下标升序」这条规则。
 *
 * mode 0：Q 与 K 都是随机 {-1,0,1}（同分很多，压 tie 规则）；
 * mode 1：Q 只有第 0 维为 1、K[b][0] = b+1（分数全部不同，压「边界块是同分块
 *         用尽后分数最大的那个」这条路径）；
 * mode 2：Q 全 0（分数全相同，选择应恰为下标最小的 width 个 cell）。
 *
 * host 参考按 source 的逐 cell 语义实现：cell j 的分数 = 其块分数，尾部残余
 * cell 加 1e9，然后 lexsort((下标, -分数)) 取前 width 个，再按下标升序。 */
typedef struct { float s; int j; } qsa_cell_ref_t;

static int qsa_cell_ref_cmp(const void* pa, const void* pb) {
    const qsa_cell_ref_t* x = (const qsa_cell_ref_t*)pa;
    const qsa_cell_ref_t* y = (const qsa_cell_ref_t*)pb;
    if (x->s > y->s) return -1;
    if (x->s < y->s) return 1;
    return (x->j < y->j) ? -1 : (x->j > y->j);
}

static int qsa_int_cmp(const void* pa, const void* pb) {
    const int x = *(const int*)pa;
    const int y = *(const int*)pb;
    return (x < y) ? -1 : (x > y);
}

static unsigned qsa_rng(unsigned* st) {
    *st = (*st) * 1103515245u + 12345u;
    return (*st >> 16) & 0x7fffu;
}

static int run_qsa_index(ace_device_t dev, int M, int N, int block, int top_k,
                         int Hq, int D, int mode) {
    if (getenv("ACE_TEST_TRACE"))
        fprintf(stderr, "[qsa] M=%d N=%d block=%d top_k=%d Hq=%d D=%d mode=%d\n",
                M, N, block, top_k, Hq, D, mode);
    const int nblk = (N + block - 1) / block;
    const int sstride = nblk;
    const int sel_stride = top_k + block - 1;
    const size_t q_elems = (size_t)M * Hq * D;
    const size_t k_elems = (size_t)nblk * D;
    const size_t s_elems = (size_t)M * sstride;

    float* hq = (float*)malloc(q_elems * sizeof(float));
    float* hk = (float*)malloc(k_elems * sizeof(float));
    float* hs = (float*)malloc(s_elems * sizeof(float));
    int* hcells = (int*)malloc((size_t)M * sel_stride * sizeof(int));
    int* hnc = (int*)malloc((size_t)M * sizeof(int));
    if (!hq || !hk || !hs || !hcells || !hnc) {
        free(hq); free(hk); free(hs); free(hcells); free(hnc);
        return ACE_TEST_FAIL;
    }

    unsigned st = 20261223u + (unsigned)(M * 131 + N * 17 + mode);
    for (size_t i = 0; i < q_elems; i++) {
        if (mode == 2) { hq[i] = 0.0f; continue; }
        if (mode == 1) { hq[i] = (i % (size_t)(Hq * D) == 0) ? 1.0f : 0.0f; continue; }
        unsigned r = qsa_rng(&st) % 3u;
        hq[i] = (r == 0) ? -1.0f : ((r == 1) ? 0.0f : 1.0f);
    }
    for (size_t i = 0; i < k_elems; i++) {
        if (mode == 1) {
            int b = (int)(i / (size_t)D);
            hk[i] = (i % (size_t)D == 0) ? (float)(b + 1) : 0.0f;
            continue;
        }
        if (mode == 2) { hk[i] = 0.0f; continue; }
        unsigned r = qsa_rng(&st) % 3u;
        hk[i] = (r == 0) ? -1.0f : ((r == 1) ? 0.0f : 1.0f);
    }
    memset(hs, 0, s_elems * sizeof(float));
    memset(hcells, 0, (size_t)M * sel_stride * sizeof(int));
    for (int m = 0; m < M; m++) hnc[m] = -12345;

    ace_buffer_t bq = NULL, bk = NULL, bs = NULL, bcells = NULL, bnc = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, q_elems * sizeof(float), hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, k_elems * sizeof(float), hk, &bk) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, s_elems * sizeof(float), hs, &bs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, (size_t)M * sel_stride * sizeof(int),
                                             hcells, &bcells) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, (size_t)M * sizeof(int), hnc, &bnc) == ACE_TEST_PASS);

    SEG("qsa score");
    ACE_TEST_CHECK(ace_builtin_qsa_block_score(dev, M, nblk, Hq, D,
                                               bq, bk, bs, sstride) == ACE_OK);
    SEG("qsa topk");
    ACE_TEST_CHECK(ace_builtin_qsa_block_topk(dev, M, N, block, top_k, nblk,
                                              bs, sstride, bcells, bnc,
                                              sel_stride) == ACE_OK);
    SEG("qsa readback");
    ACE_TEST_CHECK(ace_buffer_read(bs, hs, s_elems * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bcells, hcells,
                                   (size_t)M * sel_stride * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bnc, hnc, (size_t)M * sizeof(int)) == ACE_OK);

    /* host 侧块分数（与内核同一表达式，整数数据下逐位相同） */
    int failed = 0;
    for (int m = 0; m < M && !failed; m++) {
        for (int b = 0; b < nblk && !failed; b++) {
            float tot = 0.0f;
            for (int h = 0; h < Hq; h++) {
                float acc = 0.0f;
                for (int d = 0; d < D; d++)
                    acc += hq[((size_t)m * Hq + h) * D + d] * hk[(size_t)b * D + d];
                tot += (acc > 0.0f) ? acc : 0.0f;
            }
            float got = hs[(size_t)m * sstride + b];
            if (got != tot) {
                ace_test_failf(__FILE__, __LINE__,
                               "qsa score [%d,%d] mode=%d: %g vs %g", m, b, mode, got, tot);
                failed = 1;
            }
        }
    }

    for (int m = 0; m < M && !failed; m++) {
        int nkv = N - M + 1 + m;
        int width = nkv;
        if (width > top_k + block - 1) width = top_k + block - 1;
        if (width > sel_stride) width = sel_stride;
        int nbid = nkv / block;
        int tail = nkv - nbid * block;
        const float* srow = hs + (size_t)m * sstride;
        qsa_cell_ref_t* ref = (qsa_cell_ref_t*)malloc((size_t)nkv * sizeof(qsa_cell_ref_t));
        int* expect = (int*)malloc((size_t)width * sizeof(int));
        if (!ref || !expect) { free(ref); free(expect); failed = 1; break; }
        for (int j = 0; j < nkv; j++) {
            int b = j / block;
            ref[j].j = j;
            ref[j].s = (j >= nbid * block) ? 1e9f : srow[b];
        }
        qsort(ref, (size_t)nkv, sizeof(qsa_cell_ref_t), qsa_cell_ref_cmp);
        for (int i = 0; i < width; i++) expect[i] = ref[i].j;
        qsort(expect, (size_t)width, sizeof(int), qsa_int_cmp);
        if (hnc[m] != width) {
            ace_test_failf(__FILE__, __LINE__,
                           "qsa ncells[%d] mode=%d M=%d N=%d block=%d top_k=%d: %d vs %d",
                           m, mode, M, N, block, top_k, hnc[m], width);
            failed = 1;
        }
        const int* row = hcells + (size_t)m * sel_stride;
        for (int i = 0; i < width && !failed; i++) {
            if (row[i] != expect[i]) {
                ace_test_failf(__FILE__, __LINE__,
                               "qsa cells[%d][%d] mode=%d M=%d N=%d block=%d top_k=%d: %d vs %d",
                               m, i, mode, M, N, block, top_k, row[i], expect[i]);
                failed = 1;
            }
        }
        free(ref);
        free(expect);
    }

    ace_buffer_free(bq); ace_buffer_free(bk); ace_buffer_free(bs);
    ace_buffer_free(bcells); ace_buffer_free(bnc);
    free(hq); free(hk); free(hs); free(hcells); free(hnc);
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

/* GDN step reference: one value head h, state (S,h_v,S) in (i,h,j) layout,
 * q/k (h_k,S) L2-normalised, v (h_v,S), gate/beta (h_v,).  Mirrors the kernel
 * arithmetic exactly (decay BEFORE rank-1 update, readout from updated state). */
static int run_gdn_step(ace_device_t dev, const llm_cfg_t* cfg, int pair_mode, int mode, int S_val) {
    const int S = S_val, h_k = 2, h_v = 4;
    const int qk_elems = h_k * S;
    const int v_elems = h_v * S;
    const int st_elems = S * h_v * S;
    const size_t qk_bytes = (size_t)qk_elems * cfg->elem_size;
    const size_t v_bytes = (size_t)v_elems * cfg->elem_size;
    const size_t st_bytes = (size_t)st_elems * sizeof(float);

    unsigned char* hq = (unsigned char*)malloc(qk_bytes);
    unsigned char* hk = (unsigned char*)malloc(qk_bytes);
    unsigned char* hv = (unsigned char*)malloc(v_bytes);
    unsigned char* ho = (unsigned char*)malloc(v_bytes);
    float* hg = (float*)malloc(h_v * sizeof(float));
    float* hb = (float*)malloc(h_v * sizeof(float));
    float* hst = (float*)malloc(st_bytes);
    float* hst_ref = (float*)malloc(st_bytes);
    if (!hq || !hk || !hv || !ho || !hg || !hb || !hst || !hst_ref) {
        free(hq); free(hk); free(hv); free(ho);
        free(hg); free(hb); free(hst); free(hst_ref);
        return ACE_TEST_FAIL;
    }

    /* Deterministic, L2-normalise q/k rows across S; gate negative (decay<1),
     * beta in (0,1).  Start state small and bounded. */
    for (int hh = 0; hh < h_k; hh++) {
        float nq = 0.0f, nk = 0.0f;
        for (int i = 0; i < S; i++) {
            float qv = 0.35f * sinf((float)(hh * S + i) * 0.41f);
            float kv = 0.35f * cosf((float)(hh * S + i) * 0.33f + 0.2f);
            host_write(hq, hh * S + i, cfg, qv);
            host_write(hk, hh * S + i, cfg, kv);
            nq += qv * qv; nk += kv * kv;
        }
        float iq = 1.0f / sqrtf(nq), ik = 1.0f / sqrtf(nk);
        for (int i = 0; i < S; i++) {
            host_write(hq, hh * S + i, cfg, host_read(hq, hh * S + i, cfg) * iq);
            host_write(hk, hh * S + i, cfg, host_read(hk, hh * S + i, cfg) * ik);
        }
    }
    for (int i = 0; i < v_elems; i++)
        host_write(hv, i, cfg, 0.5f * sinf((float)i * 0.27f + 0.7f));
    for (int h = 0; h < h_v; h++) {
        hg[h] = -0.2f - 0.05f * (float)h;   /* exp(gate) < 1 */
        hb[h] = 0.4f + 0.1f * (float)h;      /* in (0,1) */
    }
    for (int i = 0; i < st_elems; i++) {
        hst[i] = 0.02f * sinf((float)i * 0.13f);
        hst_ref[i] = hst[i];
    }

    ace_buffer_t bq = NULL, bk = NULL, bv = NULL, bo = NULL;
    ace_buffer_t bg = NULL, bb = NULL, bst = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qk_bytes, hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qk_bytes, hk, &bk) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, v_bytes, hv, &bv) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, v_bytes, ho, &bo) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, h_v * sizeof(float), hg, &bg) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, h_v * sizeof(float), hb, &bb) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, st_bytes, hst, &bst) == ACE_TEST_PASS);

    int aS = S, aHK = h_k, aHV = h_v, aPair = pair_mode;
    void* args[] = {&aS, &aHK, &aHV, &aPair, bq, bk, bv, bg, bb, bst, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
    if (mode == 2) {
        /* 内置内核：inline 友好封装，使用者无需组 args / 区分设备 */
        ACE_TEST_CHECK(ace_builtin_gdn_step(dev, cfg->dtype, S, h_k, h_v, pair_mode,
                                            bq, bk, bv, bg, bb, bst, bo) == ACE_OK);
    } else if (mode == 3) {
        /* 内置内核：直接用 ACE_INVOKE 调用，与普通内核写法完全一致 */
        ACE_TEST_CHECK(ACE_INVOKE(dev, builtin_gdn_step, cfg->dtype, (size_t)v_elems,
                                  S, h_k, h_v, pair_mode,
                                  bq, bk, bv, bg, bb, bst, bo) == ACE_OK);
    } else {
        ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_gdn_step(), cfg->dtype,
                                         (size_t)v_elems, args, sizes, 11) == ACE_OK);
    }
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, v_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bst, hst, st_bytes) == ACE_OK);

    /* Host reference: same op order, FP32 throughout. */
    float qf[2048], kf[2048], vf[2048];
    for (int i = 0; i < h_k * S; i++) qf[i] = host_read(hq, i, cfg);
    for (int i = 0; i < h_k * S; i++) kf[i] = host_read(hk, i, cfg);
    for (int i = 0; i < h_v * S; i++) vf[i] = host_read(hv, i, cfg);
    const char* mode_tag = (mode == 2) ? "_builtin" :
                           (mode == 3) ? "_builtin_invoke" : "";
    float rsqrtS = 1.0f / sqrtf((float)S);
    int failed = 0;
    for (int h = 0; h < h_v && !failed; h++) {
        int qh = (pair_mode == 0) ? (h / (h_v / h_k)) : (h % h_k);
        float g = expf(hg[h]);
        float b = hb[h];
        for (int j = 0; j < S && !failed; j++) {
            float sk = 0.0f;
            for (int i = 0; i < S; i++) {
                int si = (i * h_v + h) * S + j;
                sk += (hst_ref[si] * g) * kf[qh * S + i];
            }
            float d = (vf[h * S + j] - sk) * b;
            float ov = 0.0f;
            for (int i = 0; i < S; i++) {
                int si = (i * h_v + h) * S + j;
                float kk = kf[qh * S + i];
                float si_new = hst_ref[si] * g + kk * d;
                hst_ref[si] = si_new;
                ov += si_new * qf[qh * S + i];
            }
            float expect_o = ov * rsqrtS;
            float actual_o = host_read(ho, h * S + j, cfg);
            if (fabsf(actual_o - expect_o) > cfg->tolerance * 6.0f) {
                ace_test_failf(__FILE__, __LINE__, "%s gdn_step%s o[%d,%d]: %g vs %g",
                               cfg->name, mode_tag, h, j, actual_o, expect_o);
                failed = 1;
            }
            for (int i = 0; i < S && !failed; i++) {
                int si = (i * h_v + h) * S + j;
                if (fabsf(hst[si] - hst_ref[si]) > cfg->tolerance * 6.0f) {
                    ace_test_failf(__FILE__, __LINE__, "%s gdn_step%s state[%d,%d,%d]: %g vs %g",
                                   cfg->name, mode_tag, i, h, j, hst[si], hst_ref[si]);
                    failed = 1;
                }
            }
        }
    }

    ace_buffer_free(bq); ace_buffer_free(bk); ace_buffer_free(bv);
    ace_buffer_free(bo); ace_buffer_free(bg); ace_buffer_free(bb);
    ace_buffer_free(bst);
    free(hq); free(hk); free(hv); free(ho);
    free(hg); free(hb); free(hst); free(hst_ref);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* builtin_gdn_scan 的语义契约：一次调用推进 T 个 token，必须与按顺序调用
 * builtin_gdn_step T 次的结果一致（state 递推与 o 都相同）。以单步路径为基准
 * 比对，覆盖 FLOAT32/FLOAT16/BFLOAT16 与两处 S（128 走分块快路径，32 走通用）。 */
static int run_gdn_scan(ace_device_t dev, const llm_cfg_t* cfg, int S_val, int T) {
    const int S = S_val, h_k = 2, h_v = 4;
    const int qk_tok = h_k * S, v_tok = h_v * S;
    const size_t qk_bytes = (size_t)qk_tok * T * cfg->elem_size;
    const size_t v_bytes = (size_t)v_tok * T * cfg->elem_size;
    const size_t gb_bytes = (size_t)h_v * T * sizeof(float);
    const size_t st_bytes = (size_t)S * h_v * S * sizeof(float);

    unsigned char* hq = (unsigned char*)malloc(qk_bytes);
    unsigned char* hk = (unsigned char*)malloc(qk_bytes);
    unsigned char* hv = (unsigned char*)malloc(v_bytes);
    unsigned char* ho_scan = (unsigned char*)malloc(v_bytes);
    float* hg = (float*)malloc(gb_bytes);
    float* hb = (float*)malloc(gb_bytes);
    float* hst0 = (float*)malloc(st_bytes);
    float* hst_scan = (float*)malloc(st_bytes);
    if (!hq || !hk || !hv || !ho_scan || !hg || !hb || !hst0 || !hst_scan) {
        free(hq); free(hk); free(hv); free(ho_scan);
        free(hg); free(hb); free(hst0); free(hst_scan);
        return ACE_TEST_FAIL;
    }
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < qk_tok; i++) {
            host_write(hq, (size_t)t * qk_tok + i, cfg,
                       0.3f * sinf((float)(i + t * 7) * 0.37f));
            host_write(hk, (size_t)t * qk_tok + i, cfg,
                       0.3f * cosf((float)(i + t * 5) * 0.29f + 0.1f));
        }
        for (int i = 0; i < v_tok; i++)
            host_write(hv, (size_t)t * v_tok + i, cfg,
                       0.4f * sinf((float)(i + t * 3) * 0.23f + 0.6f));
        for (int h = 0; h < h_v; h++) {
            hg[t * h_v + h] = -0.15f - 0.05f * (float)(h + t % 3);
            hb[t * h_v + h] = 0.35f + 0.05f * (float)((h + t) % 4);
        }
    }
    for (int i = 0; i < S * h_v * S; i++) {
        hst0[i] = 0.02f * sinf((float)i * 0.11f);
        hst_scan[i] = hst0[i];
    }

    ace_buffer_t bq = NULL, bk = NULL, bv = NULL, bo = NULL;
    ace_buffer_t bg = NULL, bb = NULL, bst = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qk_bytes, hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, qk_bytes, hk, &bk) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, v_bytes, hv, &bv) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, v_bytes, ho_scan, &bo) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, gb_bytes, hg, &bg) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, gb_bytes, hb, &bb) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, st_bytes, hst0, &bst) == ACE_TEST_PASS);
    ace_buffer_t bst_scan = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, st_bytes, hst0, &bst_scan) == ACE_TEST_PASS);

    /* 被测：一次 scan 推进 T 个 token。 */
    ACE_TEST_CHECK(ace_builtin_gdn_scan(dev, cfg->dtype, S, h_k, h_v, 0, T,
                                        bq, bk, bv, bg, bb, bst_scan, bo, 0) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bst_scan, hst_scan, st_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho_scan, v_bytes) == ACE_OK);

    int failed = 0;
    float* hst_host = (float*)malloc(st_bytes);
    if (!hst_host) failed = 1;
    if (!failed) {
        for (int i = 0; i < S * h_v * S; i++) hst_host[i] = hst0[i];
        for (int t = 0; t < T && !failed; t++) {
            for (int h = 0; h < h_v && !failed; h++) {
                int qh = h / (h_v / h_k);
                float g = expf(hg[t * h_v + h]);
                float b = hb[t * h_v + h];
                for (int j = 0; j < S && !failed; j++) {
                    float sk = 0.0f;
                    for (int i = 0; i < S; i++)
                        sk += (hst_host[(i * h_v + h) * S + j] * g) *
                              host_read(hk, (size_t)t * qk_tok + qh * S + i, cfg);
                    float d = (host_read(hv, (size_t)t * v_tok + h * S + j, cfg) - sk) * b;
                    float ov = 0.0f;
                    for (int i = 0; i < S; i++) {
                        float kk = host_read(hk, (size_t)t * qk_tok + qh * S + i, cfg);
                        float si_new = hst_host[(i * h_v + h) * S + j] * g + kk * d;
                        hst_host[(i * h_v + h) * S + j] = si_new;
                        ov += si_new * host_read(hq, (size_t)t * qk_tok + qh * S + i, cfg);
                    }
                    float expect = ov * (1.0f / sqrtf((float)S));
                    float actual = host_read(ho_scan, t * v_tok + h * S + j, cfg);
                    if (fabsf(actual - expect) > cfg->tolerance * 6.0f) {
                        ace_test_failf(__FILE__, __LINE__,
                                       "%s gdn_scan o[t=%d,%d,%d]: %g vs %g",
                                       cfg->name, t, h, j, actual, expect);
                        failed = 1;
                    }
                }
            }
        }
        for (int i = 0; i < S * h_v * S && !failed; i++) {
            if (fabsf(hst_scan[i] - hst_host[i]) > cfg->tolerance * 6.0f) {
                ace_test_failf(__FILE__, __LINE__, "%s gdn_scan state[%d]: %g vs %g",
                               cfg->name, i, hst_scan[i], hst_host[i]);
                failed = 1;
            }
        }
    }
    free(hst_host);

    ace_buffer_free(bq); ace_buffer_free(bk); ace_buffer_free(bv);
    ace_buffer_free(bo); ace_buffer_free(bg); ace_buffer_free(bb);
    ace_buffer_free(bst); ace_buffer_free(bst_scan);
    free(hq); free(hk); free(hv); free(ho_scan);
    free(hg); free(hb); free(hst0); free(hst_scan);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* GDN conv + L2-norm reference.  Covers the 4-tap causal conv with SiLU and
 * in-place conv_state shift; L2 norm is exercised separately on a q/k row. */
static int run_gdn_conv(ace_device_t dev, const llm_cfg_t* cfg) {
    const int C = 32, d_conv = 4;
    const size_t c_bytes = (size_t)C * cfg->elem_size;
    const size_t cs_bytes = (size_t)(d_conv - 1) * C * sizeof(float);
    const size_t kw_bytes = (size_t)C * d_conv * sizeof(float);
    unsigned char* hx = (unsigned char*)malloc(c_bytes);
    unsigned char* ho = (unsigned char*)malloc(c_bytes);
    float* hcs = (float*)malloc(cs_bytes);
    float* hcs_ref = (float*)malloc(cs_bytes);
    float* hkw = (float*)malloc(kw_bytes);
    if (!hx || !ho || !hcs || !hcs_ref || !hkw) {
        free(hx); free(ho); free(hcs); free(hcs_ref); free(hkw);
        return ACE_TEST_FAIL;
    }
    for (int c = 0; c < C; c++) host_write(hx, c, cfg, 0.4f * sinf((float)c * 0.29f));
    for (int i = 0; i < (d_conv - 1) * C; i++) {
        hcs[i] = 0.1f * cosf((float)i * 0.17f);
        hcs_ref[i] = hcs[i];
    }
    for (int i = 0; i < C * d_conv; i++) hkw[i] = 0.25f * sinf((float)i * 0.23f);

    ace_buffer_t bx = NULL, bo = NULL, bcs = NULL, bkw = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, c_bytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, c_bytes, ho, &bo) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, cs_bytes, hcs, &bcs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, kw_bytes, hkw, &bkw) == ACE_TEST_PASS);

    int aC = C, aDC = d_conv;
    void* args[] = {&aC, &aDC, bx, bcs, bkw, bo};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_gdn_conv(), cfg->dtype,
                                     (size_t)C, args, sizes, 6) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, c_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bcs, hcs, cs_bytes) == ACE_OK);

    /* Host reference, computed from pristine conv_state before the shift. */
    int failed = 0;
    for (int c = 0; c < C && !failed; c++) {
        float sum = 0.0f;
        for (int i = 0; i < d_conv - 1; i++)
            sum += hcs_ref[i * C + c] * hkw[c * d_conv + i];
        sum += host_read(hx, c, cfg) * hkw[c * d_conv + (d_conv - 1)];
        float expect = sum / (1.0f + expf(-sum));
        float actual = host_read(ho, c, cfg);
        if (fabsf(actual - expect) > cfg->tolerance * 6.0f) {
            ace_test_failf(__FILE__, __LINE__, "%s gdn_conv c=%d: %g vs %g",
                           cfg->name, c, actual, expect);
            failed = 1;
        }
        /* Expected in-place shift: rows shift up, new x becomes last row. */
        for (int i = 0; i < d_conv - 2; i++)
            hcs_ref[i * C + c] = hcs_ref[(i + 1) * C + c];
        hcs_ref[(d_conv - 2) * C + c] = host_read(hx, c, cfg);
    }
    for (int i = 0; i < (d_conv - 1) * C && !failed; i++) {
        if (fabsf(hcs[i] - hcs_ref[i]) > cfg->tolerance * 6.0f) {
            ace_test_failf(__FILE__, __LINE__, "%s gdn_conv state[%d]: %g vs %g",
                           cfg->name, i, hcs[i], hcs_ref[i]);
            failed = 1;
        }
    }

    ace_buffer_free(bx); ace_buffer_free(bo); ace_buffer_free(bcs); ace_buffer_free(bkw);
    free(hx); free(ho); free(hcs); free(hcs_ref); free(hkw);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* GDN L2 norm over the last axis: x[r][c] /= sqrt(sum_c x^2 + eps). */
static int run_gdn_l2_norm(ace_device_t dev, const llm_cfg_t* cfg) {
    const int rows = 3, cols = 16;
    const size_t bytes = (size_t)rows * cols * cfg->elem_size;
    unsigned char* hx = (unsigned char*)malloc(bytes);
    unsigned char* hx_ref = (unsigned char*)malloc(bytes);
    if (!hx || !hx_ref) { free(hx); free(hx_ref); return ACE_TEST_FAIL; }
    for (int i = 0; i < rows * cols; i++) {
        float v = 0.7f * sinf((float)i * 0.31f + 0.4f);
        host_write(hx, i, cfg, v);
        host_write(hx_ref, i, cfg, v);
    }
    ace_buffer_t bx = NULL;
    ACE_TEST_CHECK(host_alloc_copy_to_buffer(dev, bytes, hx, &bx) == ACE_TEST_PASS);
    int arows = rows, acols = cols;
    float eps = 1e-5f;
    void* args[] = {&arows, &acols, &eps, bx};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(float), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_llm_gdn_l2_norm(), cfg->dtype,
                                     (size_t)rows, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bx, hx, bytes) == ACE_OK);

    int failed = 0;
    for (int r = 0; r < rows && !failed; r++) {
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) {
            float v = host_read(hx_ref, r * cols + c, cfg);
            sum += v * v;
        }
        float inv = 1.0f / sqrtf(sum + eps);
        for (int c = 0; c < cols && !failed; c++) {
            float expect = host_read(hx_ref, r * cols + c, cfg) * inv;
            float actual = host_read(hx, r * cols + c, cfg);
            if (fabsf(actual - expect) > cfg->tolerance * 6.0f) {
                ace_test_failf(__FILE__, __LINE__, "%s gdn_l2 [%d,%d]: %g vs %g",
                               cfg->name, r, c, actual, expect);
                failed = 1;
            }
        }
    }
    ace_buffer_free(bx);
    free(hx); free(hx_ref);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

static int run_llm_kernels(ace_device_t dev, void* user_data) {
    const llm_cfg_t* cfg = (const llm_cfg_t*)user_data;
    int rc = run_rmsnorm(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("swiglu"); rc = run_swiglu(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("softmax"); rc = run_softmax(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("matvec"); rc = run_matvec(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;

    /* GDN (gated delta net): Qwen4 线性注意力状态更新核心。
     * 放在 attention 之前：attention 的既有 Vulkan/shaderc 编译问题会让设备
     * 提前退出，GDN 的覆盖不应被无关失败掩盖。
     * step 覆盖两种 head 配对：0=Qwen4 grouped、1=GGUF modulo；
     * conv（4-tap causal + SiLU + in-place shift）与 L2 norm 为前后处理。 */
    SEG("gdn_step"); rc = run_gdn_step(dev, cfg, 0, 0, 16);   /* legacy, Qwen4 grouped pairing */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("gdn_step"); rc = run_gdn_step(dev, cfg, 1, 0, 16);   /* legacy, GGUF modulo pairing */
    if (rc != ACE_TEST_PASS) return rc;
    /* 重度路径统一走内置内核（所有后端都实现，CPU 为等价模拟，调用方不区分设备）。
     * S=128 覆盖 Qwen4 典型形状；S=160 覆盖 S>128 的通用路径。 */
    SEG("gdn_step"); rc = run_gdn_step(dev, cfg, 0, 2, 128);  /* builtin inline wrapper, Qwen4 grouped */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("gdn_step"); rc = run_gdn_step(dev, cfg, 1, 2, 128);  /* builtin inline wrapper, GGUF modulo */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("gdn_step"); rc = run_gdn_step(dev, cfg, 0, 3, 32);   /* builtin via ACE_INVOKE */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("gdn_step"); rc = run_gdn_step(dev, cfg, 1, 3, 160);  /* builtin S>128 generic path */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("gdn_scan"); rc = run_gdn_scan(dev, cfg, 128, 4);     /* 多 token 扫描：S==128 分块快路径 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("gdn_scan"); rc = run_gdn_scan(dev, cfg, 32, 3);      /* 多 token 扫描：通用 S 落地 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("gdn_conv"); rc = run_gdn_conv(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("gdn_l2_norm"); rc = run_gdn_l2_norm(dev, cfg);
    if (rc != ACE_TEST_PASS) return rc;
    /* 便于只跑 GDN 覆盖：ACE_LLM_GDN_ONLY=1 ./bin/test_llm_kernels */
    if (getenv("ACE_LLM_GDN_ONLY")) return ACE_TEST_PASS;

    SEG("attention"); rc = run_attention(dev, cfg, 8);   /* 短 KV */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention"); rc = run_attention(dev, cfg, 17);  /* 非对齐 KV，验证在线 softmax 稳健性 */
    if (rc != ACE_TEST_PASS) return rc;

    /* QSA-like: H=4 query heads, Hkv=2 KV heads (GQA group=2), D=16,
     * int8 KV + per-head scale。decode(causal,M=1)、prefill(causal,M=N)、
     * sliding-window 三种 mask 场景。 */
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 1, 16, 4, 2, 16, 1, 0, 0);   /* decode */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 8, 8, 4, 2, 16, 1, 0, 0);    /* prefill causal */
    /* M>=16 才会走 GEMM 式 prefill 路径（分数 GEMM + softmax + PV GEMM），
     * 覆盖 f32/f16/bf16 三种精度与 causal/window 掩码。 */
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 32, 40, 4, 2, 16, 1, 0, 0);
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 24, 40, 4, 2, 16, 0, 8, 0);
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 20, 36, 4, 4, 16, 1, 0, 0);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 4, 12, 4, 2, 16, 0, 3, 0); /* sliding window, 非 causal */
    if (rc != ACE_TEST_PASS) return rc;

    /* 内置内核 builtin_attention（所有后端都实现，CPU 为等价模拟）：
     * decode(M=1)、prefill(causal,M=N)、sliding-window(非 causal) 三种 mask，
     * 以及 Qwen 常用 head_dim=64 / 128（覆盖 D 维多分量路径）。 */
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 1, 16, 4, 2, 16, 1, 0, 1);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 8, 8, 4, 2, 16, 1, 0, 2);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 4, 12, 4, 2, 16, 0, 3, 1);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 1, 24, 4, 2, 64, 1, 0, 1);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 2, 20, 4, 1, 128, 1, 0, 2);
    if (rc != ACE_TEST_PASS) return rc;
    /* v1.11.0：M>=16 且 D<=128 时内置内核走融合式（flash）prefill 路径
     * （CUDA/HIP 均已装配，CUDA 用动态共享内存），这条路径需要单独覆盖：
     * flash 只写部分在线 softmax 状态，必须再经 combine 归约。 */
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 32, 40, 4, 2, 64, 1, 0, 1);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 24, 40, 4, 1, 128, 0, 0, 2);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 16, 39, 4, 2, 128, 1, 0, 1);
    if (rc != ACE_TEST_PASS) return rc;
    /* N=512 让 flash 的 KV 分片数 > 1（每片约 384 token），覆盖多分片归约。 */
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 32, 512, 4, 2, 128, 1, 0, 2);
    if (rc != ACE_TEST_PASS) return rc;
    /* 长序列 decode：CUDA/HIP 走 split-KV 多 block 归约路径（M*H<64 且 N>=256），
     * 其余后端为等价单 pass；结果应与 host 参考一致。 */
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 1, 512, 4, 2, 64, 1, 0, 1);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 1, 1024, 4, 2, 128, 1, 0, 2);
    if (rc != ACE_TEST_PASS) return rc;
    /* D=256（Qwen4 head_dim）：combine 一线程一维，D>128 时 block 必须给够
     * 线程，否则 128..D-1 维不会被写回（v1.11.0 修复）。 */
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 1, 512, 4, 2, 256, 1, 0, 1);
    if (rc != ACE_TEST_PASS) return rc;
    /* v1.16.0：prefill D=256（Qwen4 QSA head_dim）走 GEMM 式路径（稠密 GEMM 的
     * K 维就是 head_dim，任意 D 都成立）。两条用例覆盖内置入口的两种写法，
     * 不使用上面的 ACE_KERNEL 参考内核——它的 acc[] 上界是 128，D>128 会溢出。 */
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 24, 40, 4, 2, 256, 1, 0, 1);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 20, 36, 4, 4, 256, 0, 8, 2);
    if (rc != ACE_TEST_PASS) return rc;
    /* v1.42.0：M 方向分块的 GEMM 式 prefill（D>128 且 M>=64 走这条）。块上限
     * 512 行，520 行会分成 512 + 8 两块，每块只看自己那段的 KV 前缀
     * （Nv = N - M + m0 + mc）——覆盖「块边界、每块各自的 Nv、块内 causal」。
     * 60 行与 520 行都是真实 prefill 会遇到的 M。 */
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 64, 72, 4, 2, 256, 1, 0, 1);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 520, 560, 4, 2, 256, 1, 0, 1);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_gqa_i8"); rc = run_attention_gqa_i8(dev, cfg, 520, 560, 4, 2, 256, 0, 96, 2);
    if (rc != ACE_TEST_PASS) return rc;

    /* builtin_attention_sel（v1.30.0，Qwen4 QSA 的稀疏消费端）：
     * 奇数行选择列表、偶数行 dense 混用；纯 dense；纯列表且降序。 */
    SEG("attention_sel"); rc = run_attention_sel(dev, cfg, 1, 64, 4, 2, 32, 1, 0, 2);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_sel"); rc = run_attention_sel(dev, cfg, 1, 2060, 4, 2, 64, 1, 0, 2);   /* > 一个池化块 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_sel"); rc = run_attention_sel(dev, cfg, 4, 64, 8, 2, 128, 1, 0, 0);    /* 混用 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_sel"); rc = run_attention_sel(dev, cfg, 2, 40, 4, 2, 16, 0, 0, 1);     /* 全 dense、非 causal */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_sel"); rc = run_attention_sel(dev, cfg, 17, 300, 8, 2, 256, 1, 0, 0);  /* prefill 形状、D=256 */
    if (rc != ACE_TEST_PASS) return rc;
    /* gq=8：走「一个 wave 持 8 个 head」的多 head 复用版本（v1.31.0）。 */
    SEG("attention_sel"); rc = run_attention_sel(dev, cfg, 2, 64, 16, 2, 128, 1, 0, 0);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("attention_sel"); rc = run_attention_sel(dev, cfg, 17, 300, 16, 2, 256, 1, 0, 0);
    if (rc != ACE_TEST_PASS) return rc;

    /* builtin_qsa_block_score / builtin_qsa_block_topk（v1.32.0，Qwen4 QSA 的
     * 选择端）：随机 {-1,0,1}、分数全不同、分数全相同三种数据；短上下文
     * （恒等选择）、刚过预算、超过预算（边界块只取前 rem 个 cell）三种形状。 */
    SEG("qsa_index"); rc = run_qsa_index(dev, 1, 1, 4, 2048, 4, 128, 0);      /* 只有尾部 cell */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 1, 64, 4, 2048, 4, 128, 0);     /* 恒等选择 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 4, 2060, 4, 2048, 4, 128, 0);   /* 刚过预算、有尾块 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 3, 4100, 4, 2048, 4, 128, 0);   /* 超过预算：1025 块 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 2, 300, 4, 64, 4, 128, 0);      /* 小预算 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 2, 300, 4, 64, 2, 64, 1);       /* 分数全不同 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 2, 4100, 4, 2048, 4, 128, 1);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 2, 400, 4, 128, 4, 128, 2);     /* 分数全相同 */
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 1, 4100, 4, 2048, 1, 32, 2);
    if (rc != ACE_TEST_PASS) return rc;
    /* M>=32 且 Hq=4、D=128 走分块打分版（一个 workgroup 同时挂 32 条 query）。
     * 这两组只覆盖「选路」与「末尾组不满」，形状故意压小：软件 Vulkan 后端
     * 跑 QSA 很慢，整轮测试要留在 ctest 的 300 s 以内。 */
    SEG("qsa_index"); rc = run_qsa_index(dev, 64, 1100, 4, 2048, 4, 128, 0);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 33, 260, 4, 64, 4, 128, 2);   /* 末组只有 1 条 query */
    if (rc != ACE_TEST_PASS) return rc;
    /* decode 也走分块打分版（QG=1/BG=32，一组一个块在飞）：M=1 与 M=2 两条，
     * 覆盖「块数比组数多」「组数比块数多」两个方向。 */
    SEG("qsa_index"); rc = run_qsa_index(dev, 1, 1234, 4, 300, 4, 128, 0);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 2, 260, 4, 64, 4, 128, 0);
    if (rc != ACE_TEST_PASS) return rc;
    /* decode 长上下文：块数超过 16384 走「每行多 workgroup」的 6 段提交
     * （hist×4 → count → emit），两行 n_kv 差 1，覆盖边界块与尾块。 */
    SEG("qsa_index"); rc = run_qsa_index(dev, 2, 65540, 4, 2048, 4, 128, 0);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("qsa_index"); rc = run_qsa_index(dev, 2, 65540, 4, 2048, 4, 128, 2);
    if (rc != ACE_TEST_PASS) return rc;

    /* RoPE: Qwen interleaved (mode=0) 与 LLaMA half-split (mode=1)。 */
    SEG("rope"); rc = run_rope(dev, cfg, 0);
    if (rc != ACE_TEST_PASS) return rc;
    SEG("rope"); rc = run_rope(dev, cfg, 1);
    if (rc != ACE_TEST_PASS) return rc;

    return ACE_TEST_PASS;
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
