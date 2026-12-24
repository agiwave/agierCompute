/**
 * @file bench_qwen4.c
 * @brief Qwen4-35B-A3B 风格端到端推理基准（单解码层，纯 ACE_KERNEL 组合）
 *
 * 用普通 ACE_KERNEL内核组合出真实 Transformer 解码流程：
 *   RMSNorm -> Q/K/V Q8 投影 -> RoPE -> int8 KV 量化写入 -> GQA+int8-KV 注意力
 *   -> O 投影 -> 残差 -> RMSNorm -> gate/up Q8 投影 -> SwiGLU -> down Q8 投影 -> 残差
 *
 * 验证：CPU 参考（与设备使用同一量化权重）逐元素比对最终 hidden state；
 * 计时：prefill（逐 token 建立 KV cache）+ decode（单 token 自回归），
 *       输出 tokens/s、单 token 延迟与有效权重带宽。
 *
 * 用法：bench_qwen4 [CUDA|OPENCL|CPU|HIP|VULKAN]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"
#include "qwen4_kernels.h"

/* ---- 小型 Qwen4 风格配置（GQA group=2，int8 KV，Q8_PACKED 权重） ---- */
#define D_MODEL 64
#define N_HEADS 4
#define N_KV    2
#define HEAD_D  16
#define FFN_D   128
#define Q_DIM   (N_HEADS * HEAD_D)   /* 64 */
#define KV_DIM  (N_KV * HEAD_D)      /* 32 */
#define MAX_SEQ 32

/* 权重：Q8_PACKED [rows, cols]，每 4 int8 打包进 uint，每 32 列一个 float scale */
typedef struct {
    int rows, cols;
    unsigned int* wq;   /* rows * ceil(cols/4) */
    float* ws;          /* rows * ceil(cols/32) */
    float* ref;         /* rows * cols，反量化后的 float 参考 */
} q8_weight_t;

static unsigned int g_rng = 12345u;
static float rand_f32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(int)(g_rng >> 8) / 8388608.0f) - 1.0f; /* [-1,1) */
}

static void q8_init(q8_weight_t* w, int rows, int cols) {
    w->rows = rows; w->cols = cols;
    int kw = (cols + 3) / 4, scw = (cols + 31) / 32;
    w->wq = (unsigned int*)calloc((size_t)rows * kw, sizeof(unsigned int));
    w->ws = (float*)calloc((size_t)rows * scw, sizeof(float));
    w->ref = (float*)calloc((size_t)rows * cols, sizeof(float));
    for (int r = 0; r < rows; r++) {
        for (int g = 0; g < scw; g++) {
            int c0 = g * 32, c1 = c0 + 32;
            if (c1 > cols) c1 = cols;
            float mx = 0.0f;
            for (int c = c0; c < c1; c++) {
                float v = rand_f32() * 0.5f;
                w->ref[r * cols + c] = v;
                if (fabsf(v) > mx) mx = fabsf(v);
            }
            float scale = mx / 120.0f;
            if (scale < 1e-6f) scale = 1e-6f;
            w->ws[r * scw + g] = scale;
            for (int c = c0; c < c1; c++) {
                int q = (int)(w->ref[r * cols + c] / scale + (w->ref[r * cols + c] >= 0 ? 0.5f : -0.5f));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                w->wq[r * kw + (c >> 2)] |= (unsigned int)(q & 255) << ((c & 3) * 8);
                w->ref[r * cols + c] = (float)q * scale; /* 参考用反量化值 */
            }
        }
    }
}

static void q8_free(q8_weight_t* w) {
    free(w->wq); free(w->ws); free(w->ref);
}

static size_t q8_bytes(const q8_weight_t* w) {
    return (size_t)w->rows * ((w->cols + 3) / 4) * sizeof(unsigned int) +
           (size_t)w->rows * ((w->cols + 31) / 32) * sizeof(float);
}

/* 上传 Q8 权重，返回 buffer 句柄 */
static int q8_upload(ace_device_t dev, const q8_weight_t* w, ace_buffer_t* bwq, ace_buffer_t* bws) {
    size_t qbytes = (size_t)w->rows * ((w->cols + 3) / 4) * sizeof(unsigned int);
    size_t sbytes = (size_t)w->rows * ((w->cols + 31) / 32) * sizeof(float);
    if (ace_buffer_alloc(dev, qbytes, bwq) != ACE_OK) return 0;
    if (ace_buffer_write(*bwq, w->wq, qbytes) != ACE_OK) return 0;
    if (ace_buffer_alloc(dev, sbytes, bws) != ACE_OK) return 0;
    if (ace_buffer_write(*bws, w->ws, sbytes) != ACE_OK) return 0;
    return 1;
}

/* 归约类内核的 block 大小：CPU 后端每个 block 用 OpenMP team 模拟，
 * block=1 时 k_reduce_sum 走恒等路径、由 grid 维并行，避免小内核上的
 * 线程创建/屏障开销；GPU 后端用 64 线程获得 warp 级归约并行度。 */
static size_t g_bsize = 64;

/* 用 q4_gemv_q8 计算 Y[M,N] = X[M,K] * W[N,K] */
static int run_q8_gemv(ace_device_t dev, int M, int N, int K,
                       ace_buffer_t x, ace_buffer_t wq, ace_buffer_t ws, ace_buffer_t y) {
    int aM = M, aN = N, aK = K;
    void* args[] = {&aM, &aN, &aK, x, wq, ws, y};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    ace_launch_config_t cfg = q4_launch((size_t)N, (size_t)M, 1, g_bsize, 1, 1);
    return ace_kernel_launch(dev, _ace_get_q4_gemv_q8(), ACE_DTYPE_FLOAT32,
                             &cfg, args, sizes, 7);
}

static int run_rmsnorm(ace_device_t dev, int rows, int dim, ace_buffer_t x, ace_buffer_t w, ace_buffer_t y) {
    int arows = rows, adim = dim; float eps = 1e-5f;
    void* args[] = {&arows, &adim, &eps, x, w, y};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(float), 0, 0, 0};
    ace_launch_config_t cfg = q4_launch((size_t)rows, 1, 1, g_bsize, 1, 1);
    return ace_kernel_launch(dev, _ace_get_q4_rmsnorm(), ACE_DTYPE_FLOAT32, &cfg, args, sizes, 6);
}

static int run_rope(ace_device_t dev, int rows, int dim, ace_buffer_t x,
                    ace_buffer_t cos, ace_buffer_t sin, ace_buffer_t y) {
    int arows = rows, adim = dim, mode = 0;
    void* args[] = {&arows, &adim, &mode, x, cos, sin, y};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_q4_rope(), ACE_DTYPE_FLOAT32,
                             (size_t)(rows * dim / 2), args, sizes, 7);
}

static int run_add(ace_device_t dev, int n, ace_buffer_t a, ace_buffer_t b, ace_buffer_t y) {
    int an = n;
    void* args[] = {&an, a, b, y};
    int sizes[] = {sizeof(int), 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_q4_add(), ACE_DTYPE_FLOAT32, (size_t)n, args, sizes, 4);
}

static int run_swiglu(ace_device_t dev, int n, ace_buffer_t g, ace_buffer_t u, ace_buffer_t y) {
    int an = n;
    void* args[] = {&an, g, u, y};
    int sizes[] = {sizeof(int), 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_q4_swiglu(), ACE_DTYPE_FLOAT32, (size_t)n, args, sizes, 4);
}

/* 主机参考：反量化 Q8 权重，执行同一解码层前向 */
static void ref_linear(const float* x, int K, const q8_weight_t* w, float* y) {
    for (int n = 0; n < w->rows; n++) {
        float s = 0.0f;
        for (int k = 0; k < K; k++) s += x[k] * w->ref[n * K + k];
        y[n] = s;
    }
}

static void ref_rmsnorm(const float* x, int dim, const float* w, float* y) {
    float ss = 0.0f;
    for (int j = 0; j < dim; j++) ss += x[j] * x[j];
    float inv = 1.0f / sqrtf(ss / (float)dim + 1e-5f);
    for (int j = 0; j < dim; j++) y[j] = x[j] * inv * w[j];
}

static void ref_rope(float* v, int rows, int dim, const float* cos, const float* sin) {
    int halfd = dim / 2;
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < halfd; i++) {
            int a = r * dim + 2 * i, b = a + 1;
            float va = v[a], vb = v[b], c = cos[r * halfd + i], s = sin[r * halfd + i];
            v[a] = va * c - vb * s;
            v[b] = va * s + vb * c;
        }
    }
}

/* 返回 int8 量化整数（反量化由 ksc/vsc 乘回，与设备端 q4_attention_gqa_i8 语义一致） */
static float ref_quant(float v, float scale) {
    float q = v / scale;
    int iv = (int)(q + (q >= 0.0f ? 0.5f : -0.5f));
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return (float)iv;
}

int main(int argc, char** argv) {
    ace_device_type_t want = ACE_DEVICE_ALL;
    if (argc > 1) {
        if (!strcmp(argv[1], "CUDA")) want = ACE_DEVICE_CUDA;
        else if (!strcmp(argv[1], "OPENCL")) want = ACE_DEVICE_OPENCL;
        else if (!strcmp(argv[1], "CPU")) want = ACE_DEVICE_CPU;
        else if (!strcmp(argv[1], "HIP")) want = ACE_DEVICE_HIP;
        else if (!strcmp(argv[1], "VULKAN")) want = ACE_DEVICE_VULKAN;
    }

    int dev_count = 0;
    if (ace_device_count(want, &dev_count) != ACE_OK || dev_count <= 0) {
        printf("No matching device available.\n");
        return 1;
    }
    ace_device_t dev = NULL;
    if (ace_device_get(want, 0, &dev) != ACE_OK) return 1;
    ace_device_props_t props;
    ace_device_props(dev, &props);
    g_bsize = (props.type == ACE_DEVICE_CPU) ? 1 : 64;
    printf("=== Qwen4-style End-to-End Inference (%s) ===\n", props.name);

    q8_weight_t Wq, Wk, Wv, Wo, Wg, Wu, Wd;
    q8_init(&Wq, Q_DIM, D_MODEL);
    q8_init(&Wk, KV_DIM, D_MODEL);
    q8_init(&Wv, KV_DIM, D_MODEL);
    q8_init(&Wo, D_MODEL, Q_DIM);
    q8_init(&Wg, FFN_D, D_MODEL);
    q8_init(&Wu, FFN_D, D_MODEL);
    q8_init(&Wd, D_MODEL, FFN_D);

    float h_rms[D_MODEL], h_cos[N_HEADS * HEAD_D / 2], h_sin[N_HEADS * HEAD_D / 2];
    for (int i = 0; i < D_MODEL; i++) h_rms[i] = 0.5f + (float)(i % 5) * 0.1f;
    for (int i = 0; i < (int)(sizeof(h_cos) / sizeof(float)); i++) {
        float ang = (float)(i % 8) * 0.35f;
        h_cos[i] = cosf(ang); h_sin[i] = sinf(ang);
    }

    ace_buffer_t bwq, bws, bwk, bwks, bwv, bwvs, bwo, bwos, bwg, bwgs, bwu, bwus, bwd, bwds;
    if (!q8_upload(dev, &Wq, &bwq, &bws) || !q8_upload(dev, &Wk, &bwk, &bwks) ||
        !q8_upload(dev, &Wv, &bwv, &bwvs) || !q8_upload(dev, &Wo, &bwo, &bwos) ||
        !q8_upload(dev, &Wg, &bwg, &bwgs) || !q8_upload(dev, &Wu, &bwu, &bwus) ||
        !q8_upload(dev, &Wd, &bwd, &bwds)) {
        printf("weight upload failed\n");
        return 1;
    }

    ace_buffer_t brrms, bcos, bsin;
    ace_buffer_alloc(dev, D_MODEL * sizeof(float), &brrms);
    ace_buffer_alloc(dev, sizeof(h_cos), &bcos);
    ace_buffer_alloc(dev, sizeof(h_sin), &bsin);
    ace_buffer_write(brrms, h_rms, D_MODEL * sizeof(float));
    ace_buffer_write(bcos, h_cos, sizeof(h_cos));
    ace_buffer_write(bsin, h_sin, sizeof(h_sin));

    /* 激活与 KV cache 缓冲区 */
    ace_buffer_t bx, bxn, bq, bk, bv, bqr, bkr, bkvq, bvvq, bksc, bvsc, battn, bo, bx2, bg, bu, bffn, bdown;
    ace_buffer_alloc(dev, D_MODEL * sizeof(float), &bx);
    ace_buffer_alloc(dev, D_MODEL * sizeof(float), &bxn);
    ace_buffer_alloc(dev, Q_DIM * sizeof(float), &bq);
    ace_buffer_alloc(dev, KV_DIM * sizeof(float), &bk);
    ace_buffer_alloc(dev, KV_DIM * sizeof(float), &bv);
    ace_buffer_alloc(dev, Q_DIM * sizeof(float), &bqr);
    ace_buffer_alloc(dev, KV_DIM * sizeof(float), &bkr);
    ace_buffer_alloc(dev, MAX_SEQ * KV_DIM * sizeof(signed char), &bkvq);
    ace_buffer_alloc(dev, MAX_SEQ * KV_DIM * sizeof(signed char), &bvvq);
    ace_buffer_alloc(dev, MAX_SEQ * N_KV * sizeof(float), &bksc);
    ace_buffer_alloc(dev, MAX_SEQ * N_KV * sizeof(float), &bvsc);
    ace_buffer_alloc(dev, Q_DIM * sizeof(float), &battn);
    ace_buffer_alloc(dev, D_MODEL * sizeof(float), &bo);
    ace_buffer_alloc(dev, D_MODEL * sizeof(float), &bx2);
    ace_buffer_alloc(dev, FFN_D * sizeof(float), &bg);
    ace_buffer_alloc(dev, FFN_D * sizeof(float), &bu);
    ace_buffer_alloc(dev, FFN_D * sizeof(float), &bffn);
    ace_buffer_alloc(dev, D_MODEL * sizeof(float), &bdown);

    /* 输入 token 表示（确定性） */
    float h_x[MAX_SEQ][D_MODEL];
    for (int t = 0; t < MAX_SEQ; t++)
        for (int i = 0; i < D_MODEL; i++)
            h_x[t][i] = rand_f32() * 0.8f;

    const float kv_scale = 0.02f;
    const float attn_scale = 1.0f / sqrtf((float)HEAD_D);
    int ok = 1;
    double t0 = ace_bench_ms();

    /* 逐 token 前向（prefill + decode 同路径，建立因果 KV cache） */
    for (int pos = 0; pos < MAX_SEQ; pos++) {
        if (ace_buffer_write(bx, h_x[pos], D_MODEL * sizeof(float)) != ACE_OK) { ok = 0; break; }
        /* 1. RMSNorm */
        if (run_rmsnorm(dev, 1, D_MODEL, bx, brrms, bxn) != ACE_OK) { ok = 0; break; }
        /* 2. Q/K/V Q8 投影 */
        if (run_q8_gemv(dev, 1, Q_DIM, D_MODEL, bxn, bwq, bws, bq) != ACE_OK) { ok = 0; break; }
        if (run_q8_gemv(dev, 1, KV_DIM, D_MODEL, bxn, bwk, bwks, bk) != ACE_OK) { ok = 0; break; }
        if (run_q8_gemv(dev, 1, KV_DIM, D_MODEL, bxn, bwv, bwvs, bv) != ACE_OK) { ok = 0; break; }
        /* 3. RoPE（每 head 独立） */
        if (run_rope(dev, N_HEADS, HEAD_D, bq, bcos, bsin, bqr) != ACE_OK) { ok = 0; break; }
        if (run_rope(dev, N_KV, HEAD_D, bk, bcos, bsin, bkr) != ACE_OK) { ok = 0; break; }
        /* 4. int8 KV 量化写入 cache 的第 pos 行（设备端偏移写入，零主机往返） */
        {
            int apos = pos, akv = KV_DIM, anch = N_KV;
            float asc = kv_scale;
            void* args[] = {&apos, &akv, &anch, &asc, bkr, bv, bkvq, bvvq, bksc, bvsc};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(float),
                           0, 0, 0, 0, 0, 0};
            if (ace_kernel_invoke(dev, _ace_get_q4_kv_append(), ACE_DTYPE_FLOAT32,
                                  (size_t)KV_DIM, args, sizes, 10) != ACE_OK) { ok = 0; break; }
        }
        /* 5. GQA + int8-KV 因果注意力（M=1, N=pos+1） */
        {
            int aM = 1, aN = pos + 1, aH = N_HEADS, aHkv = N_KV, aD = HEAD_D;
            int causal = 1, winsz = 0;
            float as = attn_scale;
            void* args[] = {&aM, &aN, &aH, &aHkv, &aD, &as, &causal, &winsz,
                            bqr, bkvq, bvvq, bksc, bvsc, battn};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           sizeof(float), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
            if (ace_kernel_invoke(dev, _ace_get_q4_attention_gqa_i8(), ACE_DTYPE_FLOAT32,
                                  1, args, sizes, 14) != ACE_OK) { ok = 0; break; }
        }
        /* 6. O 投影 + 残差 */
        if (run_q8_gemv(dev, 1, D_MODEL, Q_DIM, battn, bwo, bwos, bo) != ACE_OK) { ok = 0; break; }
        if (run_add(dev, D_MODEL, bx, bo, bx2) != ACE_OK) { ok = 0; break; }
        /* 7. RMSNorm -> gate/up -> SwiGLU -> down -> 残差 */
        if (run_rmsnorm(dev, 1, D_MODEL, bx2, brrms, bxn) != ACE_OK) { ok = 0; break; }
        if (run_q8_gemv(dev, 1, FFN_D, D_MODEL, bxn, bwg, bwgs, bg) != ACE_OK) { ok = 0; break; }
        if (run_q8_gemv(dev, 1, FFN_D, D_MODEL, bxn, bwu, bwus, bu) != ACE_OK) { ok = 0; break; }
        if (run_swiglu(dev, FFN_D, bg, bu, bffn) != ACE_OK) { ok = 0; break; }
        if (run_q8_gemv(dev, 1, D_MODEL, FFN_D, bffn, bwd, bwds, bdown) != ACE_OK) { ok = 0; break; }
        if (run_add(dev, D_MODEL, bx2, bdown, bx) != ACE_OK) { ok = 0; break; }

        /* 主机参考验证该 token 的最终 hidden state（每 token 都必须执行以构建参考 KV cache） */
        {
            float xn[D_MODEL], q[Q_DIM], k[KV_DIM], v[KV_DIM];
            float attn_ref[Q_DIM], o[D_MODEL], xn2[D_MODEL], g[FFN_D], u[FFN_D], ffn[FFN_D], down[D_MODEL];
            ref_rmsnorm(h_x[pos], D_MODEL, h_rms, xn);
            ref_linear(xn, D_MODEL, &Wq, q);
            ref_linear(xn, D_MODEL, &Wk, k);
            ref_linear(xn, D_MODEL, &Wv, v);
            ref_rope(q, N_HEADS, HEAD_D, h_cos, h_sin);
            ref_rope(k, N_KV, HEAD_D, h_cos, h_sin);
            static float kcache[MAX_SEQ][KV_DIM], vcache[MAX_SEQ][KV_DIM];
            static float ksc[MAX_SEQ][N_KV], vsc[MAX_SEQ][N_KV];
            for (int h = 0; h < N_KV; h++) { ksc[pos][h] = kv_scale; vsc[pos][h] = kv_scale; }
            for (int d = 0; d < KV_DIM; d++) {
                kcache[pos][d] = ref_quant(k[d], kv_scale);
                vcache[pos][d] = ref_quant(v[d], kv_scale);
            }
            for (int h = 0; h < N_HEADS; h++) {
                int hk = h / (N_HEADS / N_KV);
                float acc[HEAD_D], mx = -1e30f, denom = 0.0f;
                for (int d = 0; d < HEAD_D; d++) acc[d] = 0.0f;
                for (int n = 0; n <= pos; n++) {
                    float sc = 0.0f;
                    for (int d = 0; d < HEAD_D; d++)
                        sc += q[h * HEAD_D + d] * kcache[n][hk * HEAD_D + d] * ksc[n][hk];
                    sc *= attn_scale;
                    float nmx = fmaxf(sc, mx), alpha = expf(mx - nmx), p = expf(sc - nmx);
                    for (int d = 0; d < HEAD_D; d++)
                        acc[d] = acc[d] * alpha + p * vcache[n][hk * HEAD_D + d] * vsc[n][hk];
                    denom = denom * alpha + p;
                    mx = nmx;
                }
                for (int d = 0; d < HEAD_D; d++) attn_ref[h * HEAD_D + d] = acc[d] / denom;
            }
            ref_linear(attn_ref, Q_DIM, &Wo, o);
            for (int i = 0; i < D_MODEL; i++) xn2[i] = h_x[pos][i] + o[i];
            ref_rmsnorm(xn2, D_MODEL, h_rms, xn);
            ref_linear(xn, D_MODEL, &Wg, g);
            ref_linear(xn, D_MODEL, &Wu, u);
            for (int i = 0; i < FFN_D; i++) ffn[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
            ref_linear(ffn, FFN_D, &Wd, down);
            for (int i = 0; i < D_MODEL; i++) h_x[pos][i] = xn2[i] + down[i];
            /* 读回设备 hidden 比对 */
            float dev_x[D_MODEL];
            ace_buffer_read(bx, dev_x, sizeof(dev_x));
            float maxerr = 0.0f;
            for (int i = 0; i < D_MODEL; i++) {
                float diff = fabsf(dev_x[i] - h_x[pos][i]);
                if (diff > maxerr) maxerr = diff;
            }
            if (maxerr > 5e-2f) {
                printf("  MISMATCH at pos=%d: maxerr=%g\n", pos, maxerr);
                ok = 0;
                break;
            }
        }
    }
    double elapsed = ace_bench_ms() - t0;

    size_t wbytes = q8_bytes(&Wq) + q8_bytes(&Wk) + q8_bytes(&Wv) + q8_bytes(&Wo) +
                    q8_bytes(&Wg) + q8_bytes(&Wu) + q8_bytes(&Wd);
    printf("  correctness : %s\n", ok ? "OK" : "FAILED");
    printf("  tokens      : %d (causal KV cache %d)\n", MAX_SEQ, MAX_SEQ);
    printf("  total time  : %.2f ms\n", elapsed);
    printf("  throughput  : %.1f tok/s (%.3f ms/tok)\n",
           1000.0 * MAX_SEQ / elapsed, elapsed / MAX_SEQ);
    printf("  weight size : %.1f KB, effective weight bandwidth: %.1f GB/s\n",
           wbytes / 1024.0, (double)wbytes * MAX_SEQ / (elapsed * 1e6));

    /* 释放 */
    q8_free(&Wq); q8_free(&Wk); q8_free(&Wv); q8_free(&Wo);
    q8_free(&Wg); q8_free(&Wu); q8_free(&Wd);
    ace_device_release(dev);
    ace_cleanup();
    return ok ? 0 : 1;
}
