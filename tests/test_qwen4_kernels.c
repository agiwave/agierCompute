/**
 * @file test_qwen4_kernels.c
 * @brief Qwen4 风格可移植内核套件正确性测试（CPU/CUDA/OpenCL/HIP/Vulkan）
 *
 * 验证新机制：多函数源码（helper + 入口）、混合精度转换、k_fma、
 * k_warp_reduce_sum、k_reduce_sum shuffle 快速路径、混合类型参数。
 * 每个用例均与主机参考实现逐元素比对。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"
#include "qwen4_kernels.h"

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tol;
} q4_cfg_t;

static q4_cfg_t g_cfgs[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 2e-3f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 3e-2f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 1e-1f},
};

static float host_read(const unsigned char* raw, int idx, const q4_cfg_t* cfg) {
    const unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        float v; memcpy(&v, p, sizeof(v)); return v;
    }
    uint16_t h; memcpy(&h, p, sizeof(h));
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? ace_float16_to_float(h) : ace_bfloat16_to_float(h);
}

static void host_write(unsigned char* raw, int idx, const q4_cfg_t* cfg, float v) {
    unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) { memcpy(p, &v, sizeof(v)); return; }
    uint16_t h = (cfg->dtype == ACE_DTYPE_FLOAT16) ? ace_float_to_float16(v) : ace_float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

static int upload(ace_device_t dev, size_t bytes, const void* data, ace_buffer_t* out) {
    ace_buffer_t b = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &b) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(b, data, bytes) == ACE_OK);
    *out = b;
    return ACE_TEST_PASS;
}

static int run_rmsnorm(ace_device_t dev, const q4_cfg_t* cfg) {
    const int rows = 3, dim = 32;
    const size_t bytes = (size_t)rows * dim * cfg->elem_size;
    const size_t wbytes = (size_t)dim * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, bytes);
    unsigned char* hw = (unsigned char*)calloc(1, wbytes);
    unsigned char* ho = (unsigned char*)calloc(1, bytes);
    ACE_TEST_CHECK(hx && hw && ho);
    for (int i = 0; i < rows * dim; i++) host_write(hx, i, cfg, (float)((i * 5) % 13 - 6) * 0.2f);
    for (int j = 0; j < dim; j++) host_write(hw, j, cfg, 0.5f + (float)(j % 4) * 0.25f);
    ace_buffer_t bx, bw, bo;
    ACE_TEST_CHECK(upload(dev, bytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, wbytes, hw, &bw) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bo) == ACE_OK);
    int arg_rows = rows, arg_dim = dim; float eps = 1e-5f;
    void* args[] = {&arg_rows, &arg_dim, &eps, bx, bw, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(float), 0, 0, 0};
    ace_launch_config_t lcfg = q4_launch((size_t)rows, 1, 1, 256, 1, 1);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_q4_rmsnorm(), cfg->dtype,
                                     &lcfg, args, sizes, 6) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, bytes) == ACE_OK);
    for (int r = 0; r < rows; r++) {
        float ss = 0.0f;
        for (int j = 0; j < dim; j++) { float v = host_read(hx, r * dim + j, cfg); ss += v * v; }
        float inv = 1.0f / sqrtf(ss / (float)dim + eps);
        for (int j = 0; j < dim; j++) {
            float exp = host_read(hx, r * dim + j, cfg) * inv * host_read(hw, j, cfg);
            float act = host_read(ho, r * dim + j, cfg);
            ACE_TEST_CHECK_MSG(fabsf(act - exp) <= cfg->tol,
                               "%s rmsnorm[%d,%d]: %g vs %g", cfg->name, r, j, act, exp);
        }
    }
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bo);
    free(hx); free(hw); free(ho);
    return ACE_TEST_PASS;
}

static int run_rope(ace_device_t dev, const q4_cfg_t* cfg) {
    const int rows = 3, D = 16, halfd = D / 2;
    const size_t bytes = (size_t)rows * D * cfg->elem_size;
    unsigned char *hx = (unsigned char*)calloc(1, bytes), *ho = (unsigned char*)calloc(1, bytes);
    float* hc = (float*)calloc((size_t)rows * halfd, sizeof(float));
    float* hs = (float*)calloc((size_t)rows * halfd, sizeof(float));
    ACE_TEST_CHECK(hx && ho && hc && hs);
    for (int i = 0; i < rows * D; i++) host_write(hx, i, cfg, (float)((i * 3) % 11 - 5) * 0.3f);
    for (int i = 0; i < rows * halfd; i++) {
        float ang = (float)(i % 7) * 0.4f;
        hc[i] = cosf(ang); hs[i] = sinf(ang);
    }
    ace_buffer_t bx, bo, bc, bs;
    ACE_TEST_CHECK(upload(dev, bytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)rows * halfd * sizeof(float), hc, &bc) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)rows * halfd * sizeof(float), hs, &bs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bo) == ACE_OK);
    int arg_rows = rows, arg_D = D, arg_mode = 0;
    void* args[] = {&arg_rows, &arg_D, &arg_mode, bx, bc, bs, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_q4_rope(), cfg->dtype,
                                     (size_t)(rows * halfd), args, sizes, 7) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, bytes) == ACE_OK);
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < halfd; i++) {
            int a = r * D + 2 * i, b = a + 1;
            float va = host_read(hx, a, cfg), vb = host_read(hx, b, cfg);
            float c = hc[r * halfd + i], s = hs[r * halfd + i];
            float ea = va * c - vb * s, eb = va * s + vb * c;
            ACE_TEST_CHECK_MSG(fabsf(host_read(ho, a, cfg) - ea) <= cfg->tol,
                               "%s rope[%d,%d]: %g vs %g", cfg->name, r, a, host_read(ho, a, cfg), ea);
            ACE_TEST_CHECK_MSG(fabsf(host_read(ho, b, cfg) - eb) <= cfg->tol,
                               "%s rope[%d,%d]: %g vs %g", cfg->name, r, b, host_read(ho, b, cfg), eb);
        }
    }
    ace_buffer_free(bx); ace_buffer_free(bo); ace_buffer_free(bc); ace_buffer_free(bs);
    free(hx); free(ho); free(hc); free(hs);
    return ACE_TEST_PASS;
}

static int run_swiglu(ace_device_t dev, const q4_cfg_t* cfg) {
    const int n = 32;
    const size_t bytes = (size_t)n * cfg->elem_size;
    unsigned char *hg = (unsigned char*)calloc(1, bytes), *hu = (unsigned char*)calloc(1, bytes);
    unsigned char* ho = (unsigned char*)calloc(1, bytes);
    ACE_TEST_CHECK(hg && hu && ho);
    for (int i = 0; i < n; i++) {
        host_write(hg, i, cfg, (float)(i % 9 - 4) * 0.3f);
        host_write(hu, i, cfg, (float)(i % 7 - 3) * 0.4f);
    }
    ace_buffer_t bg, bu, bo;
    ACE_TEST_CHECK(upload(dev, bytes, hg, &bg) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, bytes, hu, &bu) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bo) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bg, bu, bo};
    int sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_q4_swiglu(), cfg->dtype,
                                     (size_t)n, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, bytes) == ACE_OK);
    for (int i = 0; i < n; i++) {
        float g = host_read(hg, i, cfg), u = host_read(hu, i, cfg);
        float exp = (g / (1.0f + expf(-g))) * u;
        ACE_TEST_CHECK_MSG(fabsf(host_read(ho, i, cfg) - exp) <= cfg->tol,
                           "%s swiglu[%d]: %g vs %g", cfg->name, i, host_read(ho, i, cfg), exp);
    }
    ace_buffer_free(bg); ace_buffer_free(bu); ace_buffer_free(bo);
    free(hg); free(hu); free(ho);
    return ACE_TEST_PASS;
}

static int run_gemv_q8(ace_device_t dev, const q4_cfg_t* cfg) {
    const int M = 2, N = 4, K = 64;
    const size_t xbytes = (size_t)M * K * cfg->elem_size;
    const size_t ybytes = (size_t)M * N * cfg->elem_size;
    const int kw = (K + 3) / 4, scw = (K + 31) / 32;
    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* ho = (unsigned char*)calloc(1, ybytes);
    unsigned int* hwq = (unsigned int*)calloc((size_t)N * kw, sizeof(unsigned int));
    float* hws = (float*)calloc((size_t)N * scw, sizeof(float));
    ACE_TEST_CHECK(hx && ho && hwq && hws);
    for (int i = 0; i < M * K; i++) host_write(hx, i, cfg, (float)((i * 7) % 15 - 7) * 0.1f);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            int q = ((n * 13 + k * 5) % 21) - 10;
            if (q < -127) q = -127;
            int byte = q & 255;
            hwq[n * kw + (k >> 2)] |= (unsigned int)byte << ((k & 3) * 8);
        }
        for (int g = 0; g < scw; g++) hws[n * scw + g] = 0.05f + (float)((n + g) % 5) * 0.02f;
    }
    ace_buffer_t bx, bw, bs, bo;
    ACE_TEST_CHECK(upload(dev, xbytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)N * kw * sizeof(unsigned int), hwq, &bw) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)N * scw * sizeof(float), hws, &bs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &bo) == ACE_OK);
    int arg_M = M, arg_N = N, arg_K = K;
    void* args[] = {&arg_M, &arg_N, &arg_K, bx, bw, bs, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    ace_launch_config_t lcfg = q4_launch((size_t)N, (size_t)M, 1, 256, 1, 1);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_q4_gemv_q8(), cfg->dtype,
                                     &lcfg, args, sizes, 7) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, ybytes) == ACE_OK);
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float exp = 0.0f;
            for (int k = 0; k < K; k++) {
                int q = (int)((hwq[n * kw + (k >> 2)] >> ((k & 3) * 8)) & 255u);
                if (q >= 128) q -= 256;
                exp += host_read(hx, m * K + k, cfg) * (float)q * hws[n * scw + (k >> 5)];
            }
            float act = host_read(ho, m * N + n, cfg);
            ACE_TEST_CHECK_MSG(fabsf(act - exp) <= cfg->tol * (1.0f + fabsf(exp)),
                               "%s gemv_q8[%d,%d]: %g vs %g", cfg->name, m, n, act, exp);
        }
    }
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bs); ace_buffer_free(bo);
    free(hx); free(ho); free(hwq); free(hws);
    return ACE_TEST_PASS;
}

static int run_attention_gqa_i8(ace_device_t dev, const q4_cfg_t* cfg, int causal, int winsz) {
    const int M = 2, N = 5, H = 4, Hkv = 2, D = 16;
    const size_t qbytes = (size_t)M * H * D * cfg->elem_size;
    const size_t kvbytes = (size_t)N * Hkv * D;
    const size_t scbytes = (size_t)N * Hkv * sizeof(float);
    unsigned char* hq = (unsigned char*)calloc(1, qbytes);
    unsigned char* ho = (unsigned char*)calloc(1, qbytes);
    signed char* hkq = (signed char*)calloc(1, kvbytes);
    signed char* hvq = (signed char*)calloc(1, kvbytes);
    float* hksc = (float*)calloc((size_t)N * Hkv, sizeof(float));
    float* hvsc = (float*)calloc((size_t)N * Hkv, sizeof(float));
    ACE_TEST_CHECK(hq && ho && hkq && hvq && hksc && hvsc);
    for (int i = 0; i < M * H * D; i++) host_write(hq, i, cfg, (float)((i * 3) % 9 - 4) * 0.2f);
    for (int i = 0; i < (int)(N * Hkv * D); i++) {
        hkq[i] = (signed char)(((i * 7) % 17) - 8);
        hvq[i] = (signed char)(((i * 5) % 13) - 6);
    }
    for (int i = 0; i < (int)(N * Hkv); i++) { hksc[i] = 0.1f; hvsc[i] = 0.2f; }
    ace_buffer_t bq, bkq, bvq, bks, bvs, bo;
    ACE_TEST_CHECK(upload(dev, qbytes, hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, kvbytes, hkq, &bkq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, kvbytes, hvq, &bvq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, scbytes, hksc, &bks) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, scbytes, hvsc, &bvs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, qbytes, &bo) == ACE_OK);
    int arg_M = M, arg_N = N, arg_H = H, arg_Hkv = Hkv, arg_D = D;
    float scale = 1.0f / sqrtf((float)D);
    int arg_causal = causal, arg_winsz = winsz;
    void* args[] = {&arg_M, &arg_N, &arg_H, &arg_Hkv, &arg_D, &scale,
                    &arg_causal, &arg_winsz, bq, bkq, bvq, bks, bvs, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(float), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_q4_attention_gqa_i8(), cfg->dtype,
                                     (size_t)M, args, sizes, 14) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, qbytes) == ACE_OK);
    int gq = H / Hkv;
    for (int m = 0; m < M; m++) {
        int cur = N - M + m;
        int lo = 0, hi = N;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
        for (int h = 0; h < H; h++) {
            int hk = h / gq;
            float acc[128], mx = -1e30f, denom = 0.0f;
            for (int d = 0; d < D; d++) acc[d] = 0.0f;
            for (int n = lo; n < hi; n++) {
                int kvbase = (n * Hkv + hk) * D;
                float score = 0.0f;
                for (int d = 0; d < D; d++)
                    score += host_read(hq, (m * H + h) * D + d, cfg) * hkq[kvbase + d] * hksc[n * Hkv + hk];
                score *= scale;
                float nmx = fmaxf(score, mx), alpha = expf(mx - nmx), p = expf(score - nmx);
                for (int d = 0; d < D; d++)
                    acc[d] = acc[d] * alpha + p * hvq[kvbase + d] * hvsc[n * Hkv + hk];
                denom = denom * alpha + p;
                mx = nmx;
            }
            float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
            for (int d = 0; d < D; d++) {
                float exp = acc[d] * inv;
                float act = host_read(ho, (m * H + h) * D + d, cfg);
                ACE_TEST_CHECK_MSG(fabsf(act - exp) <= cfg->tol * 2.0f,
                                   "%s attn[%d,%d,%d]: %g vs %g", cfg->name, m, h, d, act, exp);
            }
        }
    }
    ace_buffer_free(bq); ace_buffer_free(bkq); ace_buffer_free(bvq);
    ace_buffer_free(bks); ace_buffer_free(bvs); ace_buffer_free(bo);
    free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
    return ACE_TEST_PASS;
}

/* Qwen4 调优迁移验证：分块 flash attention + split-KV 合并 */
static int run_attention_flash_split(ace_device_t dev, const q4_cfg_t* cfg,
                                     int M, int N, int D,
                                     int causal, int winsz, int nsplit) {
    const int H = 4, Hkv = 2;
    const size_t qbytes = (size_t)M * H * D * cfg->elem_size;
    const size_t kvbytes = (size_t)N * Hkv * D;
    const size_t scbytes = (size_t)N * Hkv * sizeof(float);
    unsigned char* hq = (unsigned char*)calloc(1, qbytes);
    unsigned char* ho = (unsigned char*)calloc(1, qbytes);
    signed char* hkq = (signed char*)calloc(1, kvbytes);
    signed char* hvq = (signed char*)calloc(1, kvbytes);
    float* hksc = (float*)calloc((size_t)N * Hkv, sizeof(float));
    float* hvsc = (float*)calloc((size_t)N * Hkv, sizeof(float));
    ACE_TEST_CHECK(hq && ho && hkq && hvq && hksc && hvsc);
    for (int i = 0; i < M * H * D; i++) host_write(hq, i, cfg, (float)((i * 3) % 9 - 4) * 0.2f);
    for (int i = 0; i < (int)(N * Hkv * D); i++) {
        hkq[i] = (signed char)(((i * 7) % 17) - 8);
        hvq[i] = (signed char)(((i * 5) % 13) - 6);
    }
    for (int i = 0; i < (int)(N * Hkv); i++) { hksc[i] = 0.1f; hvsc[i] = 0.2f; }
    ace_buffer_t bq, bkq, bvq, bks, bvs, bo, bsc;
    ACE_TEST_CHECK(upload(dev, qbytes, hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, kvbytes, hkq, &bkq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, kvbytes, hvq, &bvq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, scbytes, hksc, &bks) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, scbytes, hvsc, &bvs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, qbytes, &bo) == ACE_OK);
    size_t scstride = (size_t)nsplit * M * H * (D + 2) * sizeof(float);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, scstride, &bsc) == ACE_OK);

    int arg_M = M, arg_N = N, arg_H = H, arg_Hkv = Hkv, arg_D = D;
    float scale = 1.0f / sqrtf((float)D);
    int arg_causal = causal, arg_winsz = winsz, arg_nsplit = nsplit;
    void* args[] = {&arg_M, &arg_N, &arg_H, &arg_Hkv, &arg_D, &scale,
                    &arg_causal, &arg_winsz, &arg_nsplit,
                    bq, bkq, bvq, bks, bvs, bsc};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(float), sizeof(int), sizeof(int), sizeof(int),
                   0, 0, 0, 0, 0, 0};
    ace_launch_config_t lcfg;
    ace_kernel_t kern;
    if (M <= 4) {
        lcfg = q4_launch((size_t)H, (size_t)((M + 3) / 4), (size_t)nsplit, 512, 1, 1);
        kern = _ace_get_q4_attention_flash_split();
    } else {
        lcfg = q4_attention_tile_launch(M, H, Hkv, nsplit);
        kern = _ace_get_q4_attention_flash_tile();
    }
    ACE_TEST_CHECK(ace_kernel_launch(dev, kern, cfg->dtype,
                                     &lcfg, args, sizes, 15) == ACE_OK);

    int arg_cM = M, arg_cH = H, arg_cD = D, arg_cns = nsplit;
    void* cargs[] = {&arg_cM, &arg_cH, &arg_cD, &arg_cns, bsc, bo};
    int csizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_q4_attention_combine(), cfg->dtype,
                                     (size_t)(M * H), cargs, csizes, 6) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, qbytes) == ACE_OK);

    int gq = H / Hkv;
    for (int m = 0; m < M; m++) {
        int cur = N - M + m;
        int lo = 0, hi = N;
        if (causal && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
        for (int h = 0; h < H; h++) {
            int hk = h / gq;
            float acc[128], mx = -1e30f, denom = 0.0f;
            for (int d = 0; d < D; d++) acc[d] = 0.0f;
            for (int n = lo; n < hi; n++) {
                int kvbase = (n * Hkv + hk) * D;
                float score = 0.0f;
                for (int d = 0; d < D; d++)
                    score += host_read(hq, (m * H + h) * D + d, cfg) * hkq[kvbase + d] * hksc[n * Hkv + hk];
                score *= scale;
                float nmx = fmaxf(score, mx), alpha = expf(mx - nmx), p = expf(score - nmx);
                for (int d = 0; d < D; d++)
                    acc[d] = acc[d] * alpha + p * hvq[kvbase + d] * hvsc[n * Hkv + hk];
                denom = denom * alpha + p;
                mx = nmx;
            }
            float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
            for (int d = 0; d < D; d++) {
                float exp = acc[d] * inv;
                float act = host_read(ho, (m * H + h) * D + d, cfg);
                ACE_TEST_CHECK_MSG(fabsf(act - exp) <= cfg->tol * 2.0f,
                                   "%s attn_flash[M=%d,N=%d,D=%d][%d,%d,%d]: %g vs %g",
                                   cfg->name, M, N, D, m, h, d, act, exp);
            }
        }
    }
    ace_buffer_free(bq); ace_buffer_free(bkq); ace_buffer_free(bvq);
    ace_buffer_free(bks); ace_buffer_free(bvs); ace_buffer_free(bo);
    ace_buffer_free(bsc);
    free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
    return ACE_TEST_PASS;
}

static int run_mixed_cast(ace_device_t dev, const q4_cfg_t* cfg) {
    const int n = 32;
    const size_t tbytes = (size_t)n * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, tbytes);
    unsigned char* ho = (unsigned char*)calloc(1, tbytes);
    unsigned short* hh = (unsigned short*)calloc(n, sizeof(unsigned short));
    ACE_TEST_CHECK(hx && ho && hh);
    for (int i = 0; i < n; i++)
        host_write(hx, i, cfg, (float)((i * 3) % 11 - 5) * 0.375f); /* FP16 可精确表示 */
    ace_buffer_t bx, bh, bo;
    ACE_TEST_CHECK(upload(dev, tbytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, n * sizeof(unsigned short), hh, &bh) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, tbytes, &bo) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bx, bh, bo};
    int sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_q4_mixed_cast(), cfg->dtype,
                                     (size_t)n, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, tbytes) == ACE_OK);
    unsigned short* h16 = (unsigned short*)calloc(n, sizeof(unsigned short));
    ACE_TEST_CHECK(h16);
    ACE_TEST_CHECK(ace_buffer_read(bh, h16, n * sizeof(unsigned short)) == ACE_OK);
    for (int i = 0; i < n; i++) {
        float v = host_read(hx, i, cfg);
        float exp16 = ace_float16_to_float(ace_float_to_float16(v));
        ACE_TEST_CHECK_MSG(fabsf(ace_float16_to_float(h16[i]) - exp16) <= 1e-5f,
                           "%s mixed_cast h16[%d]: %g vs %g", cfg->name, i,
                           ace_float16_to_float(h16[i]), exp16);
        ACE_TEST_CHECK_MSG(fabsf(host_read(ho, i, cfg) - exp16) <= cfg->tol,
                           "%s mixed_cast[%d]: %g vs %g", cfg->name, i,
                           host_read(ho, i, cfg), exp16);
    }
    ace_buffer_free(bx); ace_buffer_free(bh); ace_buffer_free(bo);
    free(hx); free(ho); free(hh); free(h16);
    return ACE_TEST_PASS;
}

static int run_warp_reduce(ace_device_t dev, const q4_cfg_t* cfg) {
    const int rows = 3, BSIZE = 256;
    const size_t xbytes = (size_t)rows * BSIZE * cfg->elem_size;
    const size_t ybytes = (size_t)rows * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* ho = (unsigned char*)calloc(1, ybytes);
    ACE_TEST_CHECK(hx && ho);
    for (int i = 0; i < rows * BSIZE; i++)
        host_write(hx, i, cfg, (float)((i % 7) - 3) * 0.25f);
    ace_buffer_t bx, bo;
    ACE_TEST_CHECK(upload(dev, xbytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &bo) == ACE_OK);
    int arg_rows = rows;
    void* args[] = {&arg_rows, bx, bo};
    int sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t lcfg = q4_launch((size_t)rows, 1, 1, 256, 1, 1);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_q4_warp_reduce(), cfg->dtype,
                                     &lcfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, ybytes) == ACE_OK);
    for (int r = 0; r < rows; r++) {
        float exp = 0.0f;
        for (int j = 0; j < BSIZE; j++) exp += host_read(hx, r * BSIZE + j, cfg);
        float act = host_read(ho, r, cfg);
        ACE_TEST_CHECK_MSG(fabsf(act - exp) <= cfg->tol * 20.0f,
                           "%s warp_reduce[%d]: %g vs %g", cfg->name, r, act, exp);
    }
    ace_buffer_free(bx); ace_buffer_free(bo);
    free(hx); free(ho);
    return ACE_TEST_PASS;
}

static int run_kv_append(ace_device_t dev, const q4_cfg_t* cfg) {
    const int pos = 2, kv_dim = 32, n_kv = 4, max_seq = 5;
    const float scale = 0.05f;
    const size_t xbytes = (size_t)kv_dim * cfg->elem_size;
    unsigned char* hk = (unsigned char*)calloc(1, xbytes);
    unsigned char* hv = (unsigned char*)calloc(1, xbytes);
    signed char* hkq = (signed char*)calloc((size_t)max_seq * kv_dim, 1);
    signed char* hvq = (signed char*)calloc((size_t)max_seq * kv_dim, 1);
    float* hksc = (float*)calloc((size_t)max_seq * n_kv, sizeof(float));
    float* hvsc = (float*)calloc((size_t)max_seq * n_kv, sizeof(float));
    ACE_TEST_CHECK(hk && hv && hkq && hvq && hksc && hvsc);
    for (int i = 0; i < kv_dim; i++) {
        host_write(hk, i, cfg, (float)((i * 3) % 13 - 6) * 0.4f);
        host_write(hv, i, cfg, (float)((i * 5) % 11 - 5) * 0.3f);
    }
    ace_buffer_t bk, bv, bkq, bvq, bksc, bvsc;
    ACE_TEST_CHECK(upload(dev, xbytes, hk, &bk) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, xbytes, hv, &bv) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)max_seq * kv_dim, &bkq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)max_seq * kv_dim, &bvq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)max_seq * n_kv * sizeof(float), &bksc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)max_seq * n_kv * sizeof(float), &bvsc) == ACE_OK);
    /* 设备分配不保证清零：先上传全零，才能断言未写入的行保持零 */
    ACE_TEST_CHECK(ace_buffer_write(bkq, hkq, (size_t)max_seq * kv_dim) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bvq, hvq, (size_t)max_seq * kv_dim) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bksc, hksc, (size_t)max_seq * n_kv * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bvsc, hvsc, (size_t)max_seq * n_kv * sizeof(float)) == ACE_OK);
    int apos = pos, akv = kv_dim, anch = n_kv;
    void* args[] = {&apos, &akv, &anch, (void*)&scale, bk, bv, bkq, bvq, bksc, bvsc};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0, 0, 0, 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_q4_kv_append(), cfg->dtype,
                                     (size_t)kv_dim, args, sizes, 10) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bkq, hkq, (size_t)max_seq * kv_dim) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bvq, hvq, (size_t)max_seq * kv_dim) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bksc, hksc, (size_t)max_seq * n_kv * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bvsc, hvsc, (size_t)max_seq * n_kv * sizeof(float)) == ACE_OK);
    for (int i = 0; i < kv_dim; i++) {
        float ek = host_read(hk, i, cfg) / scale;
        int qk = (int)(ek + (ek >= 0 ? 0.5f : -0.5f));
        if (qk > 127) qk = 127; if (qk < -127) qk = -127;
        float ev = host_read(hv, i, cfg) / scale;
        int qv = (int)(ev + (ev >= 0 ? 0.5f : -0.5f));
        if (qv > 127) qv = 127; if (qv < -127) qv = -127;
        ACE_TEST_CHECK_MSG(hkq[pos * kv_dim + i] == (signed char)qk,
                           "%s kv_append k[%d]: %d vs %d", cfg->name, i,
                           hkq[pos * kv_dim + i], qk);
        ACE_TEST_CHECK_MSG(hvq[pos * kv_dim + i] == (signed char)qv,
                           "%s kv_append v[%d]: %d vs %d", cfg->name, i,
                           hvq[pos * kv_dim + i], qv);
        /* 其余行保持零 */
        ACE_TEST_CHECK_MSG(hkq[(pos - 1) * kv_dim + i] == 0,
                           "%s kv_append untouched k[%d]", cfg->name, i);
    }
    for (int h = 0; h < n_kv; h++) {
        ACE_TEST_CHECK_MSG(fabsf(hksc[pos * n_kv + h] - scale) <= 1e-6f,
                           "%s kv_append ksc[%d]: %g", cfg->name, h, hksc[pos * n_kv + h]);
        ACE_TEST_CHECK_MSG(fabsf(hvsc[pos * n_kv + h] - scale) <= 1e-6f,
                           "%s kv_append vsc[%d]: %g", cfg->name, h, hvsc[pos * n_kv + h]);
    }
    ace_buffer_free(bk); ace_buffer_free(bv);
    ace_buffer_free(bkq); ace_buffer_free(bvq);
    ace_buffer_free(bksc); ace_buffer_free(bvsc);
    free(hk); free(hv); free(hkq); free(hvq); free(hksc); free(hvsc);
    return ACE_TEST_PASS;
}

/* 向量化 Q8 GEMV 内核面向 FP32 激活（与真实 Q8 GEMV 一致；128-bit 访存按 4 字节分量） */
static int run_vec_gemv_q8(ace_device_t dev, const q4_cfg_t* cfg) {
    const int M = 2, N = 4, K = 64;
    const size_t xbytes = (size_t)M * K * sizeof(float);
    const size_t ybytes = (size_t)M * N * sizeof(float);
    const int kw = (K + 3) / 4, scw = (K + 31) / 32;
    float* hx = (float*)calloc(1, xbytes);
    float* ho = (float*)calloc(1, ybytes);
    unsigned int* hwq = (unsigned int*)calloc((size_t)N * kw, sizeof(unsigned int));
    float* hws = (float*)calloc((size_t)N * scw, sizeof(float));
    ACE_TEST_CHECK(hx && ho && hwq && hws);
    for (int i = 0; i < M * K; i++) hx[i] = (float)((i * 7) % 15 - 7) * 0.1f;
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            int q = ((n * 13 + k * 5) % 21) - 10;
            hwq[n * kw + (k >> 2)] |= (unsigned int)(q & 255) << ((k & 3) * 8);
        }
        for (int g = 0; g < scw; g++) hws[n * scw + g] = 0.05f + (float)((n + g) % 5) * 0.02f;
    }
    ace_buffer_t bx, bw, bs, bo;
    ACE_TEST_CHECK(upload(dev, xbytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)N * kw * sizeof(unsigned int), hwq, &bw) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)N * scw * sizeof(float), hws, &bs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &bo) == ACE_OK);
    int arg_M = M, arg_N = N, arg_K = K;
    void* args[] = {&arg_M, &arg_N, &arg_K, bx, bw, bs, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    ace_launch_config_t lcfg = q4_launch((size_t)N, (size_t)M, 1, 64, 1, 1);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_q4_gemv_q8_vec(), ACE_DTYPE_FLOAT32,
                                     &lcfg, args, sizes, 7) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, ybytes) == ACE_OK);
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float exp = 0.0f;
            for (int k = 0; k < K; k++) {
                int q = (int)((hwq[n * kw + (k >> 2)] >> ((k & 3) * 8)) & 255u);
                if (q >= 128) q -= 256;
                exp += hx[m * K + k] * (float)q * hws[n * scw + (k >> 5)];
            }
            ACE_TEST_CHECK_MSG(fabsf(ho[m * N + n] - exp) <= 2e-3f * (1.0f + fabsf(exp)),
                               "%s gemv_q8_vec[%d,%d]: %g vs %g", cfg->name, m, n,
                               ho[m * N + n], exp);
        }
    }
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bs); ace_buffer_free(bo);
    free(hx); free(ho); free(hwq); free(hws);
    return ACE_TEST_PASS;
}

static int run_vec_dot_i8(ace_device_t dev, const q4_cfg_t* cfg) {
    const int nvec = 8;
    unsigned int* ha = (unsigned int*)calloc((size_t)nvec * 4, sizeof(unsigned int));
    unsigned int* hb = (unsigned int*)calloc((size_t)nvec * 4, sizeof(unsigned int));
    int* ho = (int*)calloc(nvec, sizeof(int));
    ACE_TEST_CHECK(ha && hb && ho);
    for (int i = 0; i < nvec * 4; i++) {
        unsigned int a = 0, b = 0;
        for (int j = 0; j < 4; j++) {
            int qa = ((i * 7 + j * 3) % 19) - 9;
            int qb = ((i * 5 + j * 11) % 17) - 8;
            a |= (unsigned int)(qa & 255) << (j * 8);
            b |= (unsigned int)(qb & 255) << (j * 8);
        }
        ha[i] = a; hb[i] = b;
    }
    ace_buffer_t ba, bb, bo;
    ACE_TEST_CHECK(upload(dev, (size_t)nvec * 4 * sizeof(unsigned int), ha, &ba) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)nvec * 4 * sizeof(unsigned int), hb, &bb) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, nvec * sizeof(int), &bo) == ACE_OK);
    int arg_n = nvec;
    void* args[] = {&arg_n, ba, bb, bo};
    int sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_q4_vec_dot_i8(), cfg->dtype,
                                     (size_t)nvec, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, nvec * sizeof(int)) == ACE_OK);
    for (int i = 0; i < nvec; i++) {
        int exp = 0;
        for (int j = 0; j < 16; j++) {
            unsigned int wa = ha[i * 4 + (j >> 2)], wb = hb[i * 4 + (j >> 2)];
            int qa = (int)((wa >> ((j & 3) * 8)) & 255u); if (qa >= 128) qa -= 256;
            int qb = (int)((wb >> ((j & 3) * 8)) & 255u); if (qb >= 128) qb -= 256;
            exp += qa * qb;
        }
        ACE_TEST_CHECK_MSG(ho[i] == exp, "%s vec_dot_i8[%d]: %d vs %d", cfg->name, i, ho[i], exp);
    }
    ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bo);
    free(ha); free(hb); free(ho);
    return ACE_TEST_PASS;
}

static int run_vec_half2_unpack(ace_device_t dev, const q4_cfg_t* cfg, int mode) {
    const int nvec = 4;
    unsigned int* hh = (unsigned int*)calloc((size_t)nvec * 4, sizeof(unsigned int));
    float* ho = (float*)calloc((size_t)nvec * 8, sizeof(float));
    ACE_TEST_CHECK(hh && ho);
    for (int i = 0; i < nvec * 4; i++) {
        unsigned int lo, hi;
        float a = (float)((i * 3) % 11 - 5) * 0.375f;
        float b = (float)((i * 5) % 9 - 4) * 0.25f;
        if (mode == 0) { lo = ace_float_to_float16(a); hi = ace_float_to_float16(b); }
        else { lo = ace_float_to_bfloat16(a); hi = ace_float_to_bfloat16(b); }
        hh[i] = lo | (hi << 16);
    }
    ace_buffer_t bh, bo;
    ACE_TEST_CHECK(upload(dev, (size_t)nvec * 4 * sizeof(unsigned int), hh, &bh) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)nvec * 8 * sizeof(float), &bo) == ACE_OK);
    int arg_n = nvec, arg_mode = mode;
    void* args[] = {&arg_n, &arg_mode, bh, bo};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_q4_vec_half2_unpack(), cfg->dtype,
                                     (size_t)nvec, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, (size_t)nvec * 8 * sizeof(float)) == ACE_OK);
    for (int i = 0; i < nvec * 4; i++) {
        unsigned int lo = hh[i] & 0xFFFFu, hi = (hh[i] >> 16) & 0xFFFFu;
        float ea = (mode == 0) ? ace_float16_to_float((uint16_t)lo) : ace_bfloat16_to_float((uint16_t)lo);
        float eb = (mode == 0) ? ace_float16_to_float((uint16_t)hi) : ace_bfloat16_to_float((uint16_t)hi);
        ACE_TEST_CHECK_MSG(fabsf(ho[i * 2] - ea) <= 1e-5f && fabsf(ho[i * 2 + 1] - eb) <= 1e-5f,
                           "%s vec_half2[%d,mode=%d]: %g,%g vs %g,%g", cfg->name, i, mode,
                           ho[i * 2], ho[i * 2 + 1], ea, eb);
    }
    ace_buffer_free(bh); ace_buffer_free(bo);
    free(hh); free(ho);
    return ACE_TEST_PASS;
}

/* Qwen4 调优迁移验证：4 行共享激活的 Q8_PACKED GEMV（16 元素块向量读权重） */
static int run_gemv_q8_4rows(ace_device_t dev, const q4_cfg_t* cfg) {
    const int M = 2, N = 6, K = 64;
    const int kw = K / 4, scw = K / 32, vecw = K / 16;
    const size_t xbytes = (size_t)M * K * cfg->elem_size;
    const size_t ybytes = (size_t)M * N * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* ho = (unsigned char*)calloc(1, ybytes);
    unsigned int* hwq = (unsigned int*)calloc((size_t)N * kw, sizeof(unsigned int));
    float* hws = (float*)calloc((size_t)N * scw, sizeof(float));
    ACE_TEST_CHECK(hx && ho && hwq && hws);
    for (int i = 0; i < M * K; i++) host_write(hx, i, cfg, (float)((i * 7) % 15 - 7) * 0.1f);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            int q = ((n * 13 + k * 5) % 21) - 10;
            hwq[n * kw + (k >> 2)] |= (unsigned int)(q & 255) << ((k & 3) * 8);
        }
        for (int g = 0; g < scw; g++) hws[n * scw + g] = 0.05f + (float)((n + g) % 5) * 0.02f;
    }
    ace_buffer_t bx, bw, bs, bo;
    ACE_TEST_CHECK(upload(dev, xbytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)N * kw * sizeof(unsigned int), hwq, &bw) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)N * scw * sizeof(float), hws, &bs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &bo) == ACE_OK);
    int arg_M = M, arg_N = N, arg_K = K;
    void* args[] = {&arg_M, &arg_N, &arg_K, bx, bw, bs, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    int gx = (N + 3) / 4;
    ace_launch_config_t lcfg = q4_launch((size_t)gx, (size_t)M, 1, 256, 1, 1);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_q4_gemv_q8_4rows(), cfg->dtype,
                                     &lcfg, args, sizes, 7) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, ybytes) == ACE_OK);
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float exp = 0.0f;
            for (int k = 0; k < K; k++) {
                int q = (int)((hwq[n * kw + (k >> 2)] >> ((k & 3) * 8)) & 255u);
                if (q >= 128) q -= 256;
                exp += host_read(hx, m * K + k, cfg) * (float)q * hws[n * scw + (k >> 5)];
            }
            float act = host_read(ho, m * N + n, cfg);
            ACE_TEST_CHECK_MSG(fabsf(act - exp) <= cfg->tol * (1.0f + fabsf(exp)),
                               "%s gemv_q8_4rows[%d,%d]: %g vs %g", cfg->name, m, n, act, exp);
        }
    }
    (void)vecw;
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bs); ace_buffer_free(bo);
    free(hx); free(ho); free(hwq); free(hws);
    return ACE_TEST_PASS;
}

/* Qwen4 调优迁移验证：MoE gate/up 融合 int8 dp4a GEMM + SwiGLU */
static int run_moe_gate_up_i8(ace_device_t dev, const q4_cfg_t* cfg) {
    const int M = 3, N = 4, K = 64, E = 2;
    const int kw = K / 4;
    const int xwords = M * kw, wwords = E * N * kw;
    unsigned int* hxq = (unsigned int*)calloc(xwords, sizeof(unsigned int));
    unsigned int* hwg = (unsigned int*)calloc(wwords, sizeof(unsigned int));
    unsigned int* hwu = (unsigned int*)calloc(wwords, sizeof(unsigned int));
    float* hxs = (float*)calloc(M, sizeof(float));
    float* hwgs = (float*)calloc(E * N, sizeof(float));
    float* hwus = (float*)calloc(E * N, sizeof(float));
    int* hroute = (int*)calloc(M, sizeof(int));
    unsigned char* ho = (unsigned char*)calloc((size_t)M * N, cfg->elem_size);
    ACE_TEST_CHECK(hxq && hwg && hwu && hxs && hwgs && hwus && hroute && ho);
    for (int m = 0; m < M; m++) {
        hxs[m] = 0.05f + 0.01f * (float)m;
        hroute[m] = m % E;
        for (int k = 0; k < K; k++) {
            int q = ((m * 7 + k * 3) % 9) - 4;
            hxq[m * kw + (k >> 2)] |= (unsigned int)(q & 255) << ((k & 3) * 8);
        }
    }
    for (int e = 0; e < E; e++) for (int n = 0; n < N; n++) {
        hwgs[e * N + n] = 0.04f + 0.01f * (float)((e + n) % 3);
        hwus[e * N + n] = 0.03f + 0.01f * (float)((e * 2 + n) % 3);
        for (int k = 0; k < K; k++) {
            int qg = ((e * 11 + n * 5 + k) % 7) - 3;
            int qu = ((e * 13 + n * 3 + k * 2) % 7) - 3;
            hwg[(e * N + n) * kw + (k >> 2)] |= (unsigned int)(qg & 255) << ((k & 3) * 8);
            hwu[(e * N + n) * kw + (k >> 2)] |= (unsigned int)(qu & 255) << ((k & 3) * 8);
        }
    }
    ace_buffer_t bxq, bxs, bwg, bwgs, bwu, bwus, br, bo;
    ACE_TEST_CHECK(upload(dev, (size_t)xwords * 4, hxq, &bxq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)M * 4, hxs, &bxs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)wwords * 4, hwg, &bwg) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)E * N * 4, hwgs, &bwgs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)wwords * 4, hwu, &bwu) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)E * N * 4, hwus, &bwus) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, (size_t)M * sizeof(int), hroute, &br) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * N * cfg->elem_size, &bo) == ACE_OK);
    int arg_M = M, arg_N = N, arg_K = K;
    void* args[] = {&arg_M, &arg_N, &arg_K, bxq, bxs, bwg, bwgs, bwu, bwus, br, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0, 0};
    ace_launch_config_t lcfg = q4_launch((size_t)N, (size_t)M, 1, 128, 1, 1);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_q4_moe_gate_up_i8(), cfg->dtype,
                                     &lcfg, args, sizes, 11) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, (size_t)M * N * cfg->elem_size) == ACE_OK);
    for (int m = 0; m < M; m++) {
        int e = hroute[m];
        for (int n = 0; n < N; n++) {
            int gsum = 0, usum = 0;
            for (int k = 0; k < K; k++) {
                int xq = (int)((hxq[m * kw + (k >> 2)] >> ((k & 3) * 8)) & 255u); if (xq >= 128) xq -= 256;
                int gq = (int)((hwg[(e * N + n) * kw + (k >> 2)] >> ((k & 3) * 8)) & 255u); if (gq >= 128) gq -= 256;
                int uq = (int)((hwu[(e * N + n) * kw + (k >> 2)] >> ((k & 3) * 8)) & 255u); if (uq >= 128) uq -= 256;
                gsum += xq * gq; usum += xq * uq;
            }
            float g = (float)gsum * hxs[m] * hwgs[e * N + n];
            float u = (float)usum * hxs[m] * hwus[e * N + n];
            float exp = (g / (1.0f + expf(-g))) * u;
            float act = host_read(ho, m * N + n, cfg);
            ACE_TEST_CHECK_MSG(fabsf(act - exp) <= cfg->tol * (1.0f + fabsf(exp)),
                               "%s moe_gate_up[%d,%d]: %g vs %g", cfg->name, m, n, act, exp);
        }
    }
    ace_buffer_free(bxq); ace_buffer_free(bxs); ace_buffer_free(bwg);
    ace_buffer_free(bwgs); ace_buffer_free(bwu); ace_buffer_free(bwus);
    ace_buffer_free(br); ace_buffer_free(bo);
    free(hxq); free(hwg); free(hwu); free(hxs); free(hwgs); free(hwus);
    free(hroute); free(ho);
    return ACE_TEST_PASS;
}

/* ---- Qwen4 调优迁移验证：6 种量化 GEMV 的 4 行共享激活内核 ---- */
enum { Q4F_Q8P = 0, Q4F_Q8_0, Q4F_Q4_0, Q4F_Q4K, Q4F_Q5K, Q4F_Q6K, Q4F_COUNT };

static float q4_host_half(const unsigned char* p) {
    uint16_t h; memcpy(&h, p, sizeof(h));
    return ace_float16_to_float((ace_float16_t)h);
}

static float q4_decode_weight(int fmt, const unsigned char* hw, int wbytes,
                              int row, int K, int nb, int k) {
    if (fmt == Q4F_Q8P) {
        int kw = (K + 3) / 4, scw = (K + 31) / 32;
        const unsigned int* wq = (const unsigned int*)hw;
        const float* sc = (const float*)(hw + wbytes);
        unsigned int word = wq[row * kw + (k >> 2)];
        int q = (int)((word >> ((k & 3) * 8)) & 255u);
        if (q >= 128) q -= 256;
        return (float)q * sc[row * scw + (k >> 5)];
    }
    if (fmt == Q4F_Q8_0) {
        const unsigned char* blk = hw + (size_t)(row * nb + (k >> 5)) * 34;
        int q = (int)blk[2 + (k & 31)];
        if (q >= 128) q -= 256;
        return q4_host_half(blk) * (float)q;
    }
    if (fmt == Q4F_Q4_0) {
        const unsigned char* blk = hw + (size_t)(row * nb + (k >> 5)) * 18;
        int kk = k & 31;
        int qb = blk[2 + (kk & 15)];
        int q = (kk < 16) ? (qb & 15) : (qb >> 4);
        return q4_host_half(blk) * (float)(q - 8);
    }
    const unsigned char* blk;
    if (fmt == Q4F_Q4K || fmt == Q4F_Q5K) {
        blk = hw + (size_t)(row * nb + (k >> 8)) * (fmt == Q4F_Q4K ? 144 : 176);
        int kk = k & 255;
        float d = q4_host_half(blk), dmin = q4_host_half(blk + 2);
        int j = kk >> 5;
        int sc, mn;
        if (j < 4) { sc = blk[4 + j] & 63; mn = blk[8 + j] & 63; }
        else {
            sc = (blk[8 + j] & 15) | ((blk[j] >> 6) << 4);
            mn = (blk[8 + j] >> 4) | ((blk[4 + j] >> 6) << 4);
        }
        int g = kk >> 6, nib = (kk >> 5) & 1, l = kk & 31;
        if (fmt == Q4F_Q4K) {
            int q = blk[16 + 32 * g + l];
            q = (j & 1) ? (q >> 4) : (q & 15);
            return d * (float)sc * (float)q - dmin * (float)mn;
        }
        int ql = blk[48 + g * 32 + l];
        int lo = nib ? (ql >> 4) : (ql & 15);
        int qh = blk[16 + l];
        int bit = (qh >> (2 * g + nib)) & 1;
        return d * (float)sc * (float)(lo + (bit ? 16 : 0)) - dmin * (float)mn;
    }
    blk = hw + (size_t)(row * nb + (k >> 8)) * 210;
    int kk = k & 255;
    float d = q4_host_half(blk);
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

static void q4_fill_weights(int fmt, unsigned char* hw, int N, int K) {
    if (fmt == Q4F_Q8P) {
        int kw = (K + 3) / 4, scw = (K + 31) / 32;
        unsigned int* w = (unsigned int*)hw;
        float* sc = (float*)(hw + (size_t)N * kw * sizeof(unsigned int));
        for (int n = 0; n < N; n++) {
            for (int g = 0; g < scw; g++)
                sc[n * scw + g] = 0.25f + (float)((n + g * 3) % 4) * 0.0625f;
            for (int k = 0; k < K; k++) {
                int q = ((n * 7 + k * 3) % 17) - 8;
                w[n * kw + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
            }
        }
        return;
    }
    if (fmt == Q4F_Q8_0) {
        int nb = (K + 31) / 32;
        for (int n = 0; n < N; n++) {
            for (int b = 0; b < nb; b++) {
                unsigned char* blk = hw + (size_t)(n * nb + b) * 34;
                uint16_t d = ace_float_to_float16(0.0625f);
                blk[0] = (unsigned char)(d & 0xFF);
                blk[1] = (unsigned char)(d >> 8);
                for (int i = 0; i < 32; i++)
                    blk[2 + i] = (unsigned char)(((n * 7 + b * 3 + i * 5) % 31) - 15);
            }
        }
        return;
    }
    if (fmt == Q4F_Q4_0) {
        int nb = (K + 31) / 32;
        for (int n = 0; n < N; n++) {
            for (int b = 0; b < nb; b++) {
                unsigned char* blk = hw + (size_t)(n * nb + b) * 18;
                uint16_t d = ace_float_to_float16(0.0625f);
                blk[0] = (unsigned char)(d & 0xFF);
                blk[1] = (unsigned char)(d >> 8);
                for (int i = 0; i < 16; i++)
                    blk[2 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
            }
        }
        return;
    }
    int nb = (K + 255) / 256;
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            if (fmt == Q4F_Q4K || fmt == Q4F_Q5K) {
                int bs = (fmt == Q4F_Q4K) ? 144 : 176;
                unsigned char* blk = hw + (size_t)(n * nb + b) * bs;
                uint16_t d = ace_float_to_float16(0.0001220703125f);
                uint16_t dm = ace_float_to_float16(0.00006103515625f);
                blk[0] = (unsigned char)(d & 0xFF);
                blk[1] = (unsigned char)(d >> 8);
                blk[2] = (unsigned char)(dm & 0xFF);
                blk[3] = (unsigned char)(dm >> 8);
                for (int i = 0; i < 12; i++)
                    blk[4 + i] = (unsigned char)((n * 37 + b * 13 + i * 7) & 0xFF);
                if (fmt == Q4F_Q4K) {
                    for (int i = 0; i < 128; i++)
                        blk[16 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
                } else {
                    for (int i = 0; i < 32; i++)
                        blk[16 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
                    for (int i = 0; i < 128; i++)
                        blk[48 + i] = (unsigned char)((n * 17 + b * 3 + i * 11) & 0xFF);
                }
            } else {
                unsigned char* blk = hw + (size_t)(n * nb + b) * 210;
                uint16_t d = ace_float_to_float16(0.0001220703125f);
                blk[0] = (unsigned char)(d & 0xFF);
                blk[1] = (unsigned char)(d >> 8);
                for (int i = 0; i < 128; i++)
                    blk[2 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
                for (int i = 0; i < 64; i++)
                    blk[130 + i] = (unsigned char)((n * 7 + b * 3 + i * 17) & 0xFF);
                for (int i = 0; i < 16; i++) {
                    int sc = ((n * 5 + b * 3 + i * 7) % 31) - 15;
                    blk[194 + i] = (unsigned char)(signed char)sc;
                }
            }
        }
    }
}

static int run_gemv_quant_4rows(ace_device_t dev, const q4_cfg_t* cfg) {
    static const ace_quant_layout_t layouts[Q4F_COUNT] = {
        {   4,   4, 4, 4},
        {  32,  34, 1, 1},
        {  32,  18, 2, 1},
        { 256, 144, 2, 1},
        { 256, 176, 2, 1},
        { 256, 210, 2, 1},
    };
    const int M = 2, N = 5, K = 300;
    const int kw = (K + 3) / 4, scw = (K + 31) / 32;
    const size_t xbytes = (size_t)M * K * cfg->elem_size;
    const size_t ybytes = (size_t)M * N * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* ho = (unsigned char*)calloc(1, ybytes);
    ACE_TEST_CHECK(hx && ho);
    for (int i = 0; i < M * K; i++)
        host_write(hx, i, cfg, (float)(((i * 5) % 9) - 4) * 0.125f);

    for (int fmt = 0; fmt < Q4F_COUNT; fmt++) {
        size_t wbytes = (size_t)N * ace_quant_byte_size(&layouts[fmt], (size_t)K);
        size_t sbytes = (fmt == Q4F_Q8P) ? (size_t)N * scw * sizeof(float) : 0;
        unsigned char* hw = (unsigned char*)calloc(1, wbytes + sbytes);
        ACE_TEST_CHECK(hw != NULL);
        q4_fill_weights(fmt, hw, N, K);

        ace_buffer_t bx, bw, bs = NULL, bo;
        ACE_TEST_CHECK(upload(dev, xbytes, hx, &bx) == ACE_TEST_PASS);
        ACE_TEST_CHECK(upload(dev, wbytes, hw, &bw) == ACE_TEST_PASS);
        if (sbytes) ACE_TEST_CHECK(upload(dev, sbytes, hw + wbytes, &bs) == ACE_TEST_PASS);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &bo) == ACE_OK);

        int arg_M = M, arg_N = N, arg_K = K;
        void* args[7];
        int sizes[7];
        int nargs;
        ace_kernel_t kern;
        if (fmt == Q4F_Q8P) {
            kern = _ace_get_q4_gemv_q8p_4rows();
            args[0] = &arg_M; args[1] = &arg_N; args[2] = &arg_K;
            args[3] = bx; args[4] = bw; args[5] = bs; args[6] = bo;
            sizes[0] = sizeof(int); sizes[1] = sizeof(int); sizes[2] = sizeof(int);
            sizes[3] = sizes[4] = sizes[5] = sizes[6] = 0;
            nargs = 7;
        } else {
            /* 5 种 GGUF 格式共用一个入口内核，fmt 选择格式解码 helper */
            int arg_fmt = fmt - 1;
            kern = _ace_get_q4_gemv_gguf_4rows();
            args[0] = &arg_M; args[1] = &arg_N; args[2] = &arg_K; args[3] = &arg_fmt;
            args[4] = bx; args[5] = bw; args[6] = bo;
            sizes[0] = sizeof(int); sizes[1] = sizeof(int);
            sizes[2] = sizeof(int); sizes[3] = sizeof(int);
            sizes[4] = sizes[5] = sizes[6] = 0;
            nargs = 7;
        }
        int gx = (N + 3) / 4;
        ace_launch_config_t lcfg = q4_launch((size_t)gx, (size_t)M, 1, 256, 1, 1);
        ACE_TEST_CHECK(ace_kernel_launch(dev, kern, cfg->dtype, &lcfg, args, sizes, nargs) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bo, ho, ybytes) == ACE_OK);

        int nb = (int)ace_quant_block_count(&layouts[fmt], (size_t)K);
        (void)kw;
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float exp = 0.0f;
                for (int k = 0; k < K; k++) {
                    float wv = q4_decode_weight(fmt, hw, (int)wbytes, n, K, nb, k);
                    exp += host_read(hx, m * K + k, cfg) * wv;
                }
                float act = host_read(ho, m * N + n, cfg);
                ACE_TEST_CHECK_MSG(fabsf(act - exp) <= cfg->tol * (1.0f + fabsf(exp)),
                                   "%s gemv_quant_4rows[fmt=%d,%d,%d]: %g vs %g",
                                   cfg->name, fmt, m, n, act, exp);
            }
        }
        ace_buffer_free(bx); ace_buffer_free(bw);
        if (bs) ace_buffer_free(bs);
        ace_buffer_free(bo);
        free(hw);
    }
    free(hx); free(ho);
    return ACE_TEST_PASS;
}

/* Qwen4 调优迁移验证：GDN step（row-group 合并访存，S<=128 寄存器缓存 / S>128 两遍） */
static int run_gdn_case(ace_device_t dev, const q4_cfg_t* cfg,
                        int S, int h_k, int h_v, int pair_mode) {
    const int qklen = h_k * S, vlen = h_v * S, stlen = S * h_v * S;
    const size_t qkbytes = (size_t)qklen * cfg->elem_size;
    const size_t vbytes = (size_t)vlen * cfg->elem_size;
    const size_t gbbytes = (size_t)h_v * sizeof(float);
    const size_t stbytes = (size_t)stlen * sizeof(float);
    unsigned char* hq = (unsigned char*)calloc(1, qkbytes);
    unsigned char* hk = (unsigned char*)calloc(1, qkbytes);
    unsigned char* hv = (unsigned char*)calloc(1, vbytes);
    unsigned char* ho = (unsigned char*)calloc(1, vbytes);
    float* hg = (float*)calloc((size_t)h_v, sizeof(float));
    float* hb = (float*)calloc((size_t)h_v, sizeof(float));
    float* hs = (float*)calloc((size_t)stlen, sizeof(float));
    float* hs_ref = (float*)calloc((size_t)stlen, sizeof(float));
    float* ho_ref = (float*)calloc((size_t)vlen, sizeof(float));
    ACE_TEST_CHECK(hq && hk && hv && ho && hg && hb && hs && hs_ref && ho_ref);
    for (int i = 0; i < qklen; i++) {
        host_write(hq, i, cfg, (float)((i * 5) % 13 - 6) * 0.05f);
        host_write(hk, i, cfg, (float)((i * 3) % 11 - 5) * 0.05f);
    }
    for (int i = 0; i < vlen; i++)
        host_write(hv, i, cfg, (float)((i * 7) % 9 - 4) * 0.08f);
    for (int h = 0; h < h_v; h++) {
        hg[h] = -0.2f + 0.05f * (float)(h % 3);
        hb[h] = 0.5f;
    }
    for (int i = 0; i < stlen; i++)
        hs[i] = 0.01f * (float)(((i * 3) % 17) - 8) * 0.125f;
    memcpy(hs_ref, hs, stbytes);
    for (int head = 0; head < h_v; head++) {
        int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k);
        float g = expf(hg[head]);
        float b = hb[head];
        for (int col = 0; col < S; col++) {
            float sk = 0.0f;
            for (int i = 0; i < S; i++)
                sk += (hs_ref[((i * h_v) + head) * S + col] * g) * host_read(hk, qh * S + i, cfg);
            float d = (host_read(hv, head * S + col, cfg) - sk) * b;
            float ov = 0.0f;
            for (int i = 0; i < S; i++) {
                int off = ((i * h_v) + head) * S + col;
                float kk = host_read(hk, qh * S + i, cfg);
                float si = hs_ref[off] * g + kk * d;
                hs_ref[off] = si;
                ov += si * host_read(hq, qh * S + i, cfg);
            }
            ho_ref[head * S + col] = ov * (1.0f / sqrtf((float)S));
        }
    }
    ace_buffer_t bq, bk, bv, bg, bb, bs, bo;
    ACE_TEST_CHECK(upload(dev, qkbytes, hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, qkbytes, hk, &bk) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, vbytes, hv, &bv) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, gbbytes, hg, &bg) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, gbbytes, hb, &bb) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, stbytes, hs, &bs) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, vbytes, &bo) == ACE_OK);

    int arg_S = S, arg_hk = h_k, arg_hv = h_v, arg_pm = pair_mode;
    void* args[] = {&arg_S, &arg_hk, &arg_hv, &arg_pm,
                    bq, bk, bv, bg, bb, bs, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   0, 0, 0, 0, 0, 0, 0};
    ace_launch_config_t lcfg = q4_launch((size_t)h_v, (size_t)((S + 31) / 32), 1, 32, 8, 1);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_q4_gdn_step(), cfg->dtype,
                                     &lcfg, args, sizes, 11) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, vbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bs, hs, stbytes) == ACE_OK);
    for (int i = 0; i < vlen; i++) {
        float act = host_read(ho, i, cfg);
        ACE_TEST_CHECK_MSG(fabsf(act - ho_ref[i]) <= cfg->tol * (1.0f + fabsf(ho_ref[i])),
                           "%s gdn_out[S=%d,hv=%d]", cfg->name, S, h_v);
    }
    for (int i = 0; i < stlen; i++) {
        ACE_TEST_CHECK_MSG(fabsf(hs[i] - hs_ref[i]) <= 2e-3f * (1.0f + fabsf(hs_ref[i])),
                           "%s gdn_state[S=%d,i=%d]: %g vs %g",
                           cfg->name, S, i, hs[i], hs_ref[i]);
    }
    ace_buffer_free(bq); ace_buffer_free(bk); ace_buffer_free(bv);
    ace_buffer_free(bg); ace_buffer_free(bb); ace_buffer_free(bs);
    ace_buffer_free(bo);
    free(hq); free(hk); free(hv); free(ho);
    free(hg); free(hb); free(hs); free(hs_ref); free(ho_ref);
    return ACE_TEST_PASS;
}

static int run_gdn_step(ace_device_t dev, const q4_cfg_t* cfg) {
    int rc;
    if ((rc = run_gdn_case(dev, cfg, 64, 2, 4, 0)) != ACE_TEST_PASS) return rc;
    if ((rc = run_gdn_case(dev, cfg, 64, 2, 4, 1)) != ACE_TEST_PASS) return rc;
    return run_gdn_case(dev, cfg, 136, 2, 4, 0);
}

static int run_qwen4_all(ace_device_t dev, void* user_data) {
    const q4_cfg_t* cfg = (const q4_cfg_t*)user_data;
    int rc;
    if ((rc = run_rmsnorm(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_rope(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_swiglu(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_gemv_q8(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_attention_gqa_i8(dev, cfg, 1, 0)) != ACE_TEST_PASS) return rc;
    if ((rc = run_attention_gqa_i8(dev, cfg, 0, 3)) != ACE_TEST_PASS) return rc;
    if ((rc = run_attention_flash_split(dev, cfg, 2, 5, 16, 1, 0, 3)) != ACE_TEST_PASS) return rc;
    if ((rc = run_attention_flash_split(dev, cfg, 2, 5, 16, 0, 3, 2)) != ACE_TEST_PASS) return rc;
    if ((rc = run_attention_flash_split(dev, cfg, 2, 140, 64, 0, 0, 3)) != ACE_TEST_PASS) return rc;
    if ((rc = run_attention_flash_split(dev, cfg, 5, 33, 16, 1, 7, 2)) != ACE_TEST_PASS) return rc;
    if ((rc = run_mixed_cast(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_warp_reduce(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_kv_append(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_vec_gemv_q8(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_vec_dot_i8(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_vec_half2_unpack(dev, cfg, 0)) != ACE_TEST_PASS) return rc;
    if ((rc = run_vec_half2_unpack(dev, cfg, 1)) != ACE_TEST_PASS) return rc;
    if ((rc = run_gemv_q8_4rows(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_gemv_quant_4rows(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_gdn_step(dev, cfg)) != ACE_TEST_PASS) return rc;
    return run_moe_gate_up_i8(dev, cfg);
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_qwen4_all;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("Qwen4 Kernel Suite", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
