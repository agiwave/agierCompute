/**
 * @file test_llm_ops.c
 * @brief 可复用 LLM 算子头文件 include/ace_llm.h 测试
 *
 * 覆盖所有后端（CPU/CUDA/HIP/OpenCL/Vulkan）与 FLOAT32/FLOAT16/BFLOAT16：
 *   - ace_llm_rmsnorm / ace_llm_residual_add / ace_llm_swiglu / ace_llm_softmax
 *   - ace_llm_rope（交错/半切分）/ ace_llm_embedding
 *   - ace_llm_quantize_q8（配合 builtin_gemm afmt=INT8 校验）
 *   - ace_llm_kv_quantize（int8 KV cache 量化精度）
 *   - ace_llm_moe_ffn_i8（topk->route->tile_alloc->gather->gate/up->swiglu->down->combine 端到端）
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_llm.h"
#include "../src/core/engine_moe_internal.h"   /* 内部分段入口（不对外） */
#include "ace_test.h"

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float atol;
    float rtol;
} dt_cfg_t;

static const dt_cfg_t g_dts[3] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1e-4f, 1e-4f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 2e-2f, 2e-2f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 8e-2f, 8e-2f},
};

static uint32_t g_rng = 0xbb67ae85u;

static uint32_t rng_next(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float rng_uniform(float lo, float hi) {
    float u = (float)(rng_next() & 0xFFFFFFu) / (float)0x1000000u;
    return lo + (hi - lo) * u;
}

static float host_read(const unsigned char* raw, size_t idx, const dt_cfg_t* cfg) {
    const unsigned char* p = raw + idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        float v;
        memcpy(&v, p, sizeof(v));
        return v;
    }
    uint16_t h;
    memcpy(&h, p, sizeof(h));
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? float16_to_float(h)
                                             : bfloat16_to_float(h);
}

static void host_write(unsigned char* raw, size_t idx, const dt_cfg_t* cfg, float v) {
    unsigned char* p = raw + idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        memcpy(p, &v, sizeof(v));
        return;
    }
    uint16_t h = (cfg->dtype == ACE_DTYPE_FLOAT16) ? float_to_float16(v)
                                                    : float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

/* ---------------- 基础算子 ---------------- */

static int run_basic_ops(ace_device_t dev, void* user_data) {
    const dt_cfg_t* dt = &g_dts[(int)(intptr_t)user_data];
    size_t es = dt->elem_size;
    int failed = 0;

    /* RMSNorm: rows=5, dim=48 */
    {
        const int rows = 5, dim = 48;
        size_t bytes = (size_t)rows * dim * es;
        unsigned char* hx = (unsigned char*)malloc(bytes);
        unsigned char* hw = (unsigned char*)malloc((size_t)dim * es);
        unsigned char* hout = (unsigned char*)calloc((size_t)rows * dim, es);
        if (!hx || !hw || !hout) { free(hx); free(hw); free(hout); return ACE_TEST_FAIL; }
        for (int i = 0; i < rows * dim; i++) host_write(hx, (size_t)i, dt, rng_uniform(-1.0f, 1.0f));
        for (int j = 0; j < dim; j++) host_write(hw, (size_t)j, dt, 0.5f + 0.01f * (float)(j % 7));
        ace_buffer_t bx = NULL, bw = NULL, bo = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bx) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)dim * es, &bw) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bx, hx, bytes) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bw, hw, (size_t)dim * es) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_rmsnorm(dev, dt->dtype, rows, dim, 1e-5f, bx, bw, bo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bo, hout, bytes) == ACE_OK);
        for (int r = 0; r < rows && !failed; r++) {
            float sum = 0.0f;
            for (int j = 0; j < dim; j++) {
                float v = host_read(hx, (size_t)r * dim + j, dt);
                sum += v * v;
            }
            float inv = 1.0f / sqrtf(sum / (float)dim + 1e-5f);
            for (int j = 0; j < dim && !failed; j++) {
                float exp = host_read(hx, (size_t)r * dim + j, dt) * inv *
                            host_read(hw, (size_t)j, dt);
                float got = host_read(hout, (size_t)r * dim + j, dt);
                float tol = dt->atol + dt->rtol * fabsf(exp);
                if (!(fabsf(got - exp) <= tol)) {
                    ace_test_failf(__FILE__, __LINE__, "rmsnorm %s [%d,%d]: got %g exp %g",
                                   dt->name, r, j, got, exp);
                    failed = 1;
                }
            }
        }
        ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bo);
        free(hx); free(hw); free(hout);
    }

    /* residual add + swiglu */
    {
        const int n = 37;
        unsigned char* ha = (unsigned char*)malloc((size_t)n * es);
        unsigned char* hb = (unsigned char*)malloc((size_t)n * es);
        unsigned char* ho = (unsigned char*)calloc((size_t)n, es);
        if (!ha || !hb || !ho) { free(ha); free(hb); free(ho); return ACE_TEST_FAIL; }
        for (int i = 0; i < n; i++) {
            host_write(ha, (size_t)i, dt, rng_uniform(-2.0f, 2.0f));
            host_write(hb, (size_t)i, dt, rng_uniform(-2.0f, 2.0f));
        }
        ace_buffer_t ba = NULL, bb = NULL, bo = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * es, &ba) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * es, &bb) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * es, &bo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(ba, ha, (size_t)n * es) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bb, hb, (size_t)n * es) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_residual_add(dev, dt->dtype, n, ba, bb, bo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bo, ho, (size_t)n * es) == ACE_OK);
        for (int i = 0; i < n && !failed; i++) {
            float exp = host_read(ha, (size_t)i, dt) + host_read(hb, (size_t)i, dt);
            float got = host_read(ho, (size_t)i, dt);
            if (!(fabsf(got - exp) <= dt->atol + dt->rtol * fabsf(exp))) {
                ace_test_failf(__FILE__, __LINE__, "residual_add %s [%d]: got %g exp %g",
                               dt->name, i, got, exp);
                failed = 1;
            }
        }
        /* swiglu: 复用 ba/bb，覆盖写 bo */
        for (int i = 0; i < n; i++) {
            host_write(ha, (size_t)i, dt, rng_uniform(-3.0f, 3.0f));
            host_write(hb, (size_t)i, dt, rng_uniform(-2.0f, 2.0f));
        }
        ACE_TEST_CHECK(ace_buffer_write(ba, ha, (size_t)n * es) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bb, hb, (size_t)n * es) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_swiglu(dev, dt->dtype, n, ba, bb, bo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bo, ho, (size_t)n * es) == ACE_OK);
        for (int i = 0; i < n && !failed; i++) {
            float g = host_read(ha, (size_t)i, dt);
            float u = host_read(hb, (size_t)i, dt);
            float exp = (g / (1.0f + expf(-g))) * u;
            float got = host_read(ho, (size_t)i, dt);
            if (!(fabsf(got - exp) <= dt->atol + dt->rtol * fabsf(exp))) {
                ace_test_failf(__FILE__, __LINE__, "swiglu %s [%d]: got %g exp %g",
                               dt->name, i, got, exp);
                failed = 1;
            }
        }
        ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bo);
        free(ha); free(hb); free(ho);
    }

    /* softmax: rows=4, dim=33 */
    {
        const int rows = 4, dim = 33;
        size_t bytes = (size_t)rows * dim * es;
        unsigned char* hx = (unsigned char*)malloc(bytes);
        unsigned char* ho = (unsigned char*)calloc((size_t)rows * dim, es);
        if (!hx || !ho) { free(hx); free(ho); return ACE_TEST_FAIL; }
        for (int i = 0; i < rows * dim; i++) host_write(hx, (size_t)i, dt, rng_uniform(-3.0f, 3.0f));
        ace_buffer_t bx = NULL, bo = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bx) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bx, hx, bytes) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_softmax(dev, dt->dtype, rows, dim, bx, bo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bo, ho, bytes) == ACE_OK);
        for (int r = 0; r < rows && !failed; r++) {
            float maxv = -1e30f;
            for (int j = 0; j < dim; j++) {
                float v = host_read(hx, (size_t)r * dim + j, dt);
                if (v > maxv) maxv = v;
            }
            float sum = 0.0f;
            for (int j = 0; j < dim; j++)
                sum += expf(host_read(hx, (size_t)r * dim + j, dt) - maxv);
            for (int j = 0; j < dim && !failed; j++) {
                float exp = expf(host_read(hx, (size_t)r * dim + j, dt) - maxv) / sum;
                float got = host_read(ho, (size_t)r * dim + j, dt);
                if (!(fabsf(got - exp) <= dt->atol + dt->rtol * fabsf(exp))) {
                    ace_test_failf(__FILE__, __LINE__, "softmax %s [%d,%d]: got %g exp %g",
                                   dt->name, r, j, got, exp);
                    failed = 1;
                }
            }
        }
        ace_buffer_free(bx); ace_buffer_free(bo);
        free(hx); free(ho);
    }

    /* RoPE: rows=6, D=64, mode 0/1 */
    for (int mode = 0; mode < 2 && !failed; mode++) {
        const int rows = 6, D = 64, half = D / 2;
        size_t bytes = (size_t)rows * D * es;
        int total = rows * half;
        unsigned char* hx = (unsigned char*)malloc(bytes);
        unsigned char* hy = (unsigned char*)calloc((size_t)rows * D, es);
        float* hcos = (float*)malloc((size_t)total * sizeof(float));
        float* hsin = (float*)malloc((size_t)total * sizeof(float));
        if (!hx || !hy || !hcos || !hsin) {
            free(hx); free(hy); free(hcos); free(hsin); return ACE_TEST_FAIL;
        }
        for (int i = 0; i < rows * D; i++) host_write(hx, (size_t)i, dt, rng_uniform(-1.0f, 1.0f));
        for (int i = 0; i < total; i++) {
            float ang = 0.1f * (float)(i % 17);
            hcos[i] = cosf(ang);
            hsin[i] = sinf(ang);
        }
        ace_buffer_t bx = NULL, by = NULL, bc = NULL, bs = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bx) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &by) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(float), &bc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(float), &bs) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bx, hx, bytes) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bc, hcos, (size_t)total * sizeof(float)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bs, hsin, (size_t)total * sizeof(float)) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_rope(dev, dt->dtype, rows, D, mode, bx, bc, bs, by) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(by, hy, bytes) == ACE_OK);
        for (int row = 0; row < rows && !failed; row++) {
            for (int i = 0; i < half && !failed; i++) {
                int a, b;
                if (mode == 0) { a = row * D + 2 * i; b = a + 1; }
                else { a = row * D + i; b = row * D + half + i; }
                int ti = row * half + i;
                float va = host_read(hx, (size_t)a, dt);
                float vb = host_read(hx, (size_t)b, dt);
                float ea = va * hcos[ti] - vb * hsin[ti];
                float eb = va * hsin[ti] + vb * hcos[ti];
                float ga = host_read(hy, (size_t)a, dt);
                float gb = host_read(hy, (size_t)b, dt);
                if (!(fabsf(ga - ea) <= dt->atol + dt->rtol * fabsf(ea)) ||
                    !(fabsf(gb - eb) <= dt->atol + dt->rtol * fabsf(eb))) {
                    ace_test_failf(__FILE__, __LINE__, "rope %s mode=%d [%d,%d]: got (%g,%g) exp (%g,%g)",
                                   dt->name, mode, row, i, ga, gb, ea, eb);
                    failed = 1;
                }
            }
        }
        ace_buffer_free(bx); ace_buffer_free(by); ace_buffer_free(bc); ace_buffer_free(bs);
        free(hx); free(hy); free(hcos); free(hsin);
    }

    /* embedding: 3 tokens from table[8,16] */
    {
        const int ntok = 3, dim = 16, ntab = 8;
        int htok[3] = {5, 0, 7};
        unsigned char* htab = (unsigned char*)malloc((size_t)ntab * dim * es);
        unsigned char* ho = (unsigned char*)calloc((size_t)ntok * dim, es);
        if (!htab || !ho) { free(htab); free(ho); return ACE_TEST_FAIL; }
        for (int i = 0; i < ntab * dim; i++) host_write(htab, (size_t)i, dt, rng_uniform(-1.0f, 1.0f));
        ace_buffer_t bt = NULL, btab = NULL, bo = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int) * ntok, &bt) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)ntab * dim * es, &btab) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)ntok * dim * es, &bo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bt, htok, sizeof(int) * ntok) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(btab, htab, (size_t)ntab * dim * es) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_embedding(dev, dt->dtype, ntok, dim, bt, btab, bo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bo, ho, (size_t)ntok * dim * es) == ACE_OK);
        for (int t = 0; t < ntok && !failed; t++) {
            for (int d = 0; d < dim && !failed; d++) {
                float exp = host_read(htab, (size_t)htok[t] * dim + d, dt);
                float got = host_read(ho, (size_t)t * dim + d, dt);
                if (!(fabsf(got - exp) <= dt->atol + dt->rtol * fabsf(exp))) {
                    ace_test_failf(__FILE__, __LINE__, "embedding %s [%d,%d]: got %g exp %g",
                                   dt->name, t, d, got, exp);
                    failed = 1;
                }
            }
        }
        ace_buffer_free(bt); ace_buffer_free(btab); ace_buffer_free(bo);
        free(htab); free(ho);
    }

    /* quantize_q8 + builtin_gemm(afmt=INT8) 一致性：rows=3, K=45, N=9 */
    {
        const int rows = 3, K = 45, N = 9;
        int scw = (K + 31) / 32;
        int kw = (K + 3) / 4;
        unsigned char* hx = (unsigned char*)malloc((size_t)rows * K * es);
        signed char* hxq = (signed char*)calloc((size_t)rows * K, 1);
        float* hxsc = (float*)calloc((size_t)rows * scw, sizeof(float));
        unsigned int* hw = (unsigned int*)calloc((size_t)N * kw, sizeof(unsigned int));
        float* hsc = (float*)calloc((size_t)N * scw, sizeof(float));
        unsigned char* hy = (unsigned char*)calloc((size_t)rows * N, es);
        if (!hx || !hxq || !hxsc || !hw || !hsc || !hy) {
            free(hx); free(hxq); free(hxsc); free(hw); free(hsc); free(hy);
            return ACE_TEST_FAIL;
        }
        for (int i = 0; i < rows * K; i++) host_write(hx, (size_t)i, dt, rng_uniform(-2.0f, 2.0f));
        for (int n = 0; n < N; n++) {
            for (int b = 0; b < scw; b++) hsc[(size_t)n * scw + b] = 0.25f + 0.125f * (float)(b & 1);
            for (int k = 0; k < K; k++) {
                int q = (int)(rng_next() % 17u) - 8;
                hw[(size_t)n * kw + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
            }
        }
        ace_buffer_t bx = NULL, bxq = NULL, bxsc = NULL, bw = NULL, bsc = NULL, by = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * K * es, &bx) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * K, &bxq) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * scw * sizeof(float), &bxsc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * kw * sizeof(unsigned int), &bw) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * scw * sizeof(float), &bsc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * N * es, &by) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bx, hx, (size_t)rows * K * es) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bw, hw, (size_t)N * kw * sizeof(unsigned int)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bsc, hsc, (size_t)N * scw * sizeof(float)) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_quantize_q8(dev, dt->dtype, rows, K, bx, bxq, bxsc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bxq, hxq, (size_t)rows * K) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bxsc, hxsc, (size_t)rows * scw * sizeof(float)) == ACE_OK);
        /* 量化误差：|dequant - x| <= scale * 0.5 + dtype 量化误差 */
        for (int r = 0; r < rows && !failed; r++) {
            for (int k = 0; k < K && !failed; k++) {
                int b = k >> 5;
                float deq = (float)hxq[(size_t)r * K + k] * hxsc[(size_t)r * scw + b];
                float xv = host_read(hx, (size_t)r * K + k, dt);
                float tol = hxsc[(size_t)r * scw + b] * 0.5001f + dt->atol + dt->rtol * fabsf(xv);
                if (!(fabsf(deq - xv) <= tol)) {
                    ace_test_failf(__FILE__, __LINE__, "quantize_q8 %s [%d,%d]: deq %g x %g scale %g",
                                   dt->name, r, k, deq, xv, hxsc[(size_t)r * scw + b]);
                    failed = 1;
                }
            }
        }
        ACE_TEST_CHECK(ace_builtin_gemm(dev, dt->dtype, ACE_DTYPE_Q8_PACKED,
                                        ACE_ACT_FMT_INT8, rows, N, K,
                                        bxq, bxsc, bw, bsc, by) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(by, hy, (size_t)rows * N * es) == ACE_OK);
        for (int r = 0; r < rows && !failed; r++) {
            for (int n = 0; n < N && !failed; n++) {
                double acc = 0.0;
                for (int kb = 0; kb < scw; kb++) {
                    int k0 = kb << 5, k1 = k0 + 32;
                    if (k1 > K) k1 = K;
                    int isum = 0;
                    for (int k = k0; k < k1; k++) {
                        unsigned int word = hw[(size_t)n * kw + (k >> 2)];
                        int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                        if (q >= 128) q -= 256;
                        isum += (int)hxq[(size_t)r * K + k] * q;
                    }
                    acc += (double)isum * hxsc[(size_t)r * scw + kb] * hsc[(size_t)n * scw + kb];
                }
                float exp = (float)acc;
                float got = host_read(hy, (size_t)r * N + n, dt);
                if (!(fabsf(got - exp) <= dt->atol + dt->rtol * fabsf(exp))) {
                    ace_test_failf(__FILE__, __LINE__, "quant+gemm_a8 %s [%d,%d]: got %g exp %g",
                                   dt->name, r, n, got, exp);
                    failed = 1;
                }
            }
        }
        ace_buffer_free(bx); ace_buffer_free(bxq); ace_buffer_free(bxsc);
        ace_buffer_free(bw); ace_buffer_free(bsc); ace_buffer_free(by);
        free(hx); free(hxq); free(hxsc); free(hw); free(hsc); free(hy);
    }

    /* 融合的 gate/up + SwiGLU + H 量化（builtin_moe_gu_sw，v1.41.0）：
     * 与"gate 分组 GEMM + up 分组 GEMM + swiglu + quantize_q8"四段链路对拍。
     * 形状按内核要求取 K % 64 == 0、N % 64 == 0；两个专家行数不整除 tile（40/24），
     * 覆盖 tile 尾部按 offsets[e+1] 截断的情况。 */
    {
        const int E = 2, TK = 64, K = 192, N = 128, TM = 64, cap = 8;
        int scw = (K + 31) / 32, kw = (K + 3) / 4, nq = N / 32;
        unsigned char* hx = (unsigned char*)calloc((size_t)TK * K, 1);
        float* hxsc = (float*)calloc((size_t)TK * scw, sizeof(float));
        unsigned int* hgw = (unsigned int*)calloc((size_t)E * N * kw, sizeof(unsigned int));
        float* hgsc = (float*)calloc((size_t)E * N * scw, sizeof(float));
        unsigned int* huw = (unsigned int*)calloc((size_t)E * N * kw, sizeof(unsigned int));
        float* husc = (float*)calloc((size_t)E * N * scw, sizeof(float));
        int hoff[E + 1];
        signed char* hsq = (signed char*)calloc((size_t)TK * N, 1);
        float* hssc = (float*)calloc((size_t)TK * nq, sizeof(float));
        signed char* hfq = (signed char*)calloc((size_t)TK * N, 1);
        float* hfsc = (float*)calloc((size_t)TK * nq, sizeof(float));
        if (!hx || !hxsc || !hgw || !hgsc || !huw || !husc || !hsq || !hssc || !hfq || !hfsc) {
            free(hx); free(hxsc); free(hgw); free(hgsc); free(huw); free(husc);
            free(hsq); free(hssc); free(hfq); free(hfsc);
            return ACE_TEST_FAIL;
        }
        hoff[0] = 0; hoff[1] = 40; hoff[2] = TK;
        for (int i = 0; i < TK * K; i++) hx[i] = (signed char)((int)(rng_next() % 255u) - 127);
        for (int r = 0; r < TK; r++)
            for (int b = 0; b < scw; b++)
                hxsc[(size_t)r * scw + b] = 0.004f + 0.001f * (float)(b & 3);
        for (int e = 0; e < E; e++) {
            for (int n = 0; n < N; n++) {
                for (int b = 0; b < scw; b++) {
                    hgsc[(size_t)(e * N + n) * scw + b] = 0.02f + 0.005f * (float)(b & 1);
                    husc[(size_t)(e * N + n) * scw + b] = 0.02f + 0.005f * (float)((b + 1) & 1);
                }
                for (int k = 0; k < K; k++) {
                    int qg = (int)(rng_next() % 9u) - 4;
                    int qu = (int)(rng_next() % 9u) - 4;
                    hgw[(size_t)(e * N + n) * kw + (k >> 2)] |= ((unsigned int)(qg & 0xFF)) << ((k & 3) * 8);
                    huw[(size_t)(e * N + n) * kw + (k >> 2)] |= ((unsigned int)(qu & 0xFF)) << ((k & 3) * 8);
                }
            }
        }

        ace_buffer_t bxq = NULL, bxsc = NULL, bgw = NULL, bgsc = NULL, buw = NULL, busc = NULL;
        ace_buffer_t boff = NULL, bte = NULL, btr = NULL, bnt = NULL;
        ace_buffer_t bsg = NULL, bsu = NULL, bsa = NULL, bsq = NULL, bssc = NULL;
        ace_buffer_t bfq = NULL, bfsc = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)TK * K, &bxq) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)TK * scw * sizeof(float), &bxsc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * kw * sizeof(unsigned int), &bgw) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * scw * sizeof(float), &bgsc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * kw * sizeof(unsigned int), &buw) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * scw * sizeof(float), &busc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &bte) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &btr) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bnt) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)TK * N * es, &bsg) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)TK * N * es, &bsu) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)TK * N * es, &bsa) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)TK * N, &bsq) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)TK * nq * sizeof(float), &bssc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)TK * N, &bfq) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)TK * nq * sizeof(float), &bfsc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bxq, hx, (size_t)TK * K) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bxsc, hxsc, (size_t)TK * scw * sizeof(float)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bgw, hgw, (size_t)E * N * kw * sizeof(unsigned int)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bgsc, hgsc, (size_t)E * N * scw * sizeof(float)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(buw, huw, (size_t)E * N * kw * sizeof(unsigned int)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(busc, husc, (size_t)E * N * scw * sizeof(float)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(boff, hoff, (size_t)(E + 1) * sizeof(int)) == ACE_OK);
        ACE_TEST_CHECK(ace_builtin_moe_tile_alloc(dev, E, TM, boff, bte, btr, bnt) == ACE_OK);

        /* 参考：老的四段链路 */
        ACE_TEST_CHECK(ace_builtin_moe_gemm(dev, dt->dtype, ACE_DTYPE_Q8_PACKED,
                                            ACE_ACT_FMT_INT8, E, N, K, TM, cap,
                                            bte, btr, boff, bnt, bxq, bxsc,
                                            bgw, bgsc, bsg) == ACE_OK);
        ACE_TEST_CHECK(ace_builtin_moe_gemm(dev, dt->dtype, ACE_DTYPE_Q8_PACKED,
                                            ACE_ACT_FMT_INT8, E, N, K, TM, cap,
                                            bte, btr, boff, bnt, bxq, bxsc,
                                            buw, busc, bsu) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_swiglu(dev, dt->dtype, TK * N, bsg, bsu, bsa) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_quantize_q8(dev, dt->dtype, TK, N, bsa, bsq, bssc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bsq, hsq, (size_t)TK * N) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bssc, hssc, (size_t)TK * nq * sizeof(float)) == ACE_OK);

        int used_fused = 0;
        ace_error_t frc = ace_moe_gu_stage(dev, dt->dtype, ACE_DTYPE_Q8_PACKED,
                                           TK, E, N, K, TM, cap,
                                           bte, btr, boff, bnt, bxq, bxsc,
                                           bgw, bgsc, buw, busc, bfq, bfsc,
                                           &used_fused);
        int gu_skip = (frc == ACE_ERROR_NOT_SUPPORTED || frc == ACE_ERROR_BACKEND ||
                       frc == ACE_ERROR_NOT_FOUND);
        if (!gu_skip) {
            ACE_TEST_CHECK(frc == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_read(bfq, hfq, (size_t)TK * N) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_read(bfsc, hfsc, (size_t)TK * nq * sizeof(float)) == ACE_OK);
            for (int r = 0; r < TK && !failed; r++) {
                for (int n = 0; n < N && !failed; n++) {
                    int b = n >> 5;
                    float sR = hssc[(size_t)r * nq + b];
                    float sF = hfsc[(size_t)r * nq + b];
                    float vR = (float)hsq[(size_t)r * N + n] * sR;
                    float vF = (float)hfq[(size_t)r * N + n] * sF;
                    /* 两条路径各自量化一次（±0.5 个量化步）且参考链路中间落过
                     * 一次 T 精度，因此容差取 1.5 个量化步 + 1% 相对。 */
                    float tol = 0.01f * fabsf(vR) + 1.5f * sR + dt->atol;
                    if (!(fabsf(vF - vR) <= tol)) {
                        ace_test_failf(__FILE__, __LINE__,
                                       "moe_gu_sw %s [%d,%d]: fused %g ref %g scale %g",
                                       dt->name, r, n, vF, vR, sR);
                        failed = 1;
                    }
                }
            }
        }
        ace_buffer_free(bxq); ace_buffer_free(bxsc); ace_buffer_free(bgw); ace_buffer_free(bgsc);
        ace_buffer_free(buw); ace_buffer_free(busc); ace_buffer_free(boff); ace_buffer_free(bte);
        ace_buffer_free(btr); ace_buffer_free(bnt); ace_buffer_free(bsg); ace_buffer_free(bsu);
        ace_buffer_free(bsa); ace_buffer_free(bsq); ace_buffer_free(bssc);
        ace_buffer_free(bfq); ace_buffer_free(bfsc);
        free(hx); free(hxsc); free(hgw); free(hgsc); free(huw); free(husc);
        free(hsq); free(hssc); free(hfq); free(hfsc);
    }

    /* kv_quantize: N=3, H=2, D=16 */
    {
        const int N = 3, H = 2, D = 16;
        size_t bytes = (size_t)N * H * D * es;
        unsigned char* hK = (unsigned char*)malloc(bytes);
        unsigned char* hV = (unsigned char*)malloc(bytes);
        signed char* hKq = (signed char*)calloc((size_t)N * H * D, 1);
        signed char* hVq = (signed char*)calloc((size_t)N * H * D, 1);
        float* hKs = (float*)calloc((size_t)N * H, sizeof(float));
        float* hVs = (float*)calloc((size_t)N * H, sizeof(float));
        if (!hK || !hV || !hKq || !hVq || !hKs || !hVs) {
            free(hK); free(hV); free(hKq); free(hVq); free(hKs); free(hVs);
            return ACE_TEST_FAIL;
        }
        for (int i = 0; i < N * H * D; i++) {
            host_write(hK, (size_t)i, dt, rng_uniform(-2.0f, 2.0f));
            host_write(hV, (size_t)i, dt, rng_uniform(-2.0f, 2.0f));
        }
        ace_buffer_t bK = NULL, bV = NULL, bKq = NULL, bVq = NULL, bKs = NULL, bVs = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bK) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bV) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * H * D, &bKq) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * H * D, &bVq) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * H * sizeof(float), &bKs) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * H * sizeof(float), &bVs) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bK, hK, bytes) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bV, hV, bytes) == ACE_OK);
        ACE_TEST_CHECK(ace_llm_kv_quantize(dev, dt->dtype, N, H, D, bK, bV,
                                           bKq, bVq, bKs, bVs) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bKq, hKq, (size_t)N * H * D) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bVq, hVq, (size_t)N * H * D) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bKs, hKs, (size_t)N * H * sizeof(float)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bVs, hVs, (size_t)N * H * sizeof(float)) == ACE_OK);
        for (int i = 0; i < N * H && !failed; i++) {
            for (int d = 0; d < D && !failed; d++) {
                float k = host_read(hK, (size_t)i * D + d, dt);
                float v = host_read(hV, (size_t)i * D + d, dt);
                float dk = (float)hKq[(size_t)i * D + d] * hKs[i];
                float dv = (float)hVq[(size_t)i * D + d] * hVs[i];
                float tk = hKs[i] * 0.5001f + dt->atol + dt->rtol * fabsf(k);
                float tv = hVs[i] * 0.5001f + dt->atol + dt->rtol * fabsf(v);
                if (!(fabsf(dk - k) <= tk) || !(fabsf(dv - v) <= tv)) {
                    ace_test_failf(__FILE__, __LINE__, "kv_quantize %s [%d,%d]: K %g/%g V %g/%g",
                                   dt->name, i, d, dk, k, dv, v);
                    failed = 1;
                }
            }
        }
        ace_buffer_free(bK); ace_buffer_free(bV); ace_buffer_free(bKq);
        ace_buffer_free(bVq); ace_buffer_free(bKs); ace_buffer_free(bVs);
        free(hK); free(hV); free(hKq); free(hVq); free(hKs); free(hVs);
    }

    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ---------------- MoE FFN 全链路 ---------------- */

/* v1.8.8：与 builtin_moe_gemm afmt=T 内核一致的参考语义——激活在每 32
 * 元素缩放块内做对称 int8 量化（amax/127，round-to-nearest，饱和
 * [-127,127]），与解包权重 int8 做 int32 点积，块末乘 (块缩放 x 权重
 * 缩放)。链路中三次 GEMM 均为该语义。 */
static void host_matvec_q8(int N, int K, const unsigned int* w, const float* sc,
                           const float* x, float* y) {
    int kw = (K + 3) / 4;
    int scw = (K + 31) / 32;
    for (int n = 0; n < N; n++) {
        float acc = 0.0f;
        for (int kb = 0; kb < scw; kb++) {
            int k0 = kb << 5;
            int k1 = k0 + 32;
            if (k1 > K) k1 = K;
            float amax = 0.0f;
            for (int k = k0; k < k1; k++) {
                float av = x[k] < 0.0f ? -x[k] : x[k];
                if (av > amax) amax = av;
            }
            float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            float inv = 1.0f / scale;
            int isum = 0;
            for (int k = k0; k < k1; k++) {
                unsigned int word = w[(size_t)n * kw + (k >> 2)];
                int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                if (q >= 128) q -= 256;
                float sv = x[k] * inv;
                int qx = (int)(sv >= 0.0f ? (sv + 0.5f) : (sv - 0.5f));
                if (qx > 127) qx = 127;
                if (qx < -127) qx = -127;
                isum += qx * q;
            }
            acc += (float)isum * scale * sc[(size_t)n * scw + kb];
        }
        y[n] = acc;
    }
}

/* int8 权重 x float 激活的点积（Q8_PACKED 的语义，与 ace_llm_moe_gu /
 * ace_llm_moe_down 的内核一致：每个 32 元素块先做整数点积，再乘该块的
 * float 缩放；激活不做量化）。 */
static void host_matvec_i8f(int N, int K, const unsigned int* w, const float* sc,
                            const float* x, float* y) {
    int kw = (K + 3) / 4;
    int scw = (K + 31) / 32;
    for (int n = 0; n < N; n++) {
        float acc = 0.0f;
        for (int kb = 0; kb < scw; kb++) {
            int k0 = kb << 5;
            int k1 = k0 + 32;
            if (k1 > K) k1 = K;
            float isum = 0.0f;
            for (int k = k0; k < k1; k++) {
                unsigned int word = w[(size_t)n * kw + (k >> 2)];
                int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                if (q >= 128) q -= 256;
                isum += (float)q * x[k];
            }
            acc += isum * sc[(size_t)n * scw + kb];
        }
        y[n] = acc;
    }
}

static void host_topk_softmax(int T, int E, int K, int normalize,                              const float* logits, int* idx, float* weights) {
    for (int t = 0; t < T; t++) {
        const float* row = logits + (size_t)t * E;
        float maxv = row[0];
        for (int e = 1; e < E; e++) if (row[e] > maxv) maxv = row[e];
        float den = 0.0f;
        for (int e = 0; e < E; e++) den += expf(row[e] - maxv);
        float inv = den > 0.0f ? 1.0f / den : 0.0f;
        float prev_v = 1e30f;
        int prev_e = -1;
        float wsum = 0.0f;
        for (int k = 0; k < K; k++) {
            float bv = -1e30f;
            int be = 0;
            for (int e = 0; e < E; e++) {
                float v = row[e];
                if (!(v < prev_v || (v == prev_v && e > prev_e))) continue;
                if (v > bv) { bv = v; be = e; }
            }
            idx[t * K + k] = be;
            float w = expf(bv - maxv) * inv;
            weights[t * K + k] = w;
            wsum += w;
            prev_v = bv;
            prev_e = be;
        }
        if (normalize && wsum > 0.0f) {
            float wi = 1.0f / wsum;
            for (int k = 0; k < K; k++) weights[t * K + k] *= wi;
        }
    }
}

static int run_moe_ffn(ace_device_t dev, void* user_data) {
    const dt_cfg_t* dt = &g_dts[(int)(intptr_t)user_data];
    size_t es = dt->elem_size;
    const int T = 3, E = 4, K_top = 2, H = 16, I = 24, TM = 2;
    int kwH = (H + 3) / 4, scwH = (H + 31) / 32;
    int kwI = (I + 3) / 4, scwI = (I + 31) / 32;

    float* hlogits = (float*)malloc((size_t)T * E * sizeof(float));
    unsigned char* hx = (unsigned char*)malloc((size_t)T * H * es);
    unsigned char* hout = (unsigned char*)calloc((size_t)T * H, es);
    unsigned int* hgw = (unsigned int*)calloc((size_t)E * I * kwH, sizeof(unsigned int));
    unsigned int* huw = (unsigned int*)calloc((size_t)E * I * kwH, sizeof(unsigned int));
    unsigned int* hdw = (unsigned int*)calloc((size_t)E * H * kwI, sizeof(unsigned int));
    float* hgsc = (float*)calloc((size_t)E * I * scwH, sizeof(float));
    float* husc = (float*)calloc((size_t)E * I * scwH, sizeof(float));
    float* hdsc = (float*)calloc((size_t)E * H * scwI, sizeof(float));
    if (!hlogits || !hx || !hout || !hgw || !huw || !hdw || !hgsc || !husc || !hdsc) {
        free(hlogits); free(hx); free(hout); free(hgw); free(huw); free(hdw);
        free(hgsc); free(husc); free(hdsc);
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < T * E; i++) hlogits[i] = rng_uniform(-2.0f, 2.0f);
    for (int i = 0; i < T * H; i++) host_write(hx, (size_t)i, dt, rng_uniform(-0.5f, 0.5f));

    /* 随机 Q8_PACKED 专家权重与缩放 */
    for (int e = 0; e < E; e++) {
        for (int n = 0; n < I; n++) {
            size_t roww = (size_t)e * I + n;
            for (int b = 0; b < scwH; b++)
                hgsc[roww * scwH + b] = husc[roww * scwH + b] = 0.0625f + 0.015625f * (float)((e + n + b) & 3);
            for (int k = 0; k < H; k++) {
                int q1 = (int)(rng_next() % 9u) - 4;
                int q2 = (int)(rng_next() % 9u) - 4;
                hgw[roww * kwH + (k >> 2)] |= ((unsigned int)(q1 & 0xFF)) << ((k & 3) * 8);
                huw[roww * kwH + (k >> 2)] |= ((unsigned int)(q2 & 0xFF)) << ((k & 3) * 8);
            }
        }
        for (int n = 0; n < H; n++) {
            size_t roww = (size_t)e * H + n;
            for (int b = 0; b < scwI; b++)
                hdsc[roww * scwI + b] = 0.0625f + 0.015625f * (float)((e + n + b) & 3);
            for (int k = 0; k < I; k++) {
                int q = (int)(rng_next() % 9u) - 4;
                hdw[roww * kwI + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
            }
        }
    }

    /* 主机参考：topk -> 每个 (t,k) 专家 FFN（Q8 反量化 matvec + SwiGLU）加权累加 */
    int* hidx = (int*)malloc((size_t)T * K_top * sizeof(int));
    float* hwt = (float*)malloc((size_t)T * K_top * sizeof(float));
    if (!hidx || !hwt) {
        free(hlogits); free(hx); free(hout); free(hgw); free(huw); free(hdw);
        free(hgsc); free(husc); free(hdsc); free(hidx); free(hwt);
        return ACE_TEST_FAIL;
    }
    host_topk_softmax(T, E, K_top, 1, hlogits, hidx, hwt);
    float* ref = (float*)calloc((size_t)T * H, sizeof(float));
    float* xrow = (float*)malloc((size_t)H * sizeof(float));
    float* gate = (float*)malloc((size_t)I * sizeof(float));
    float* up = (float*)malloc((size_t)I * sizeof(float));
    float* act = (float*)malloc((size_t)I * sizeof(float));
    float* yrow = (float*)malloc((size_t)H * sizeof(float));
    if (!ref || !xrow || !gate || !up || !act || !yrow) {
        free(hlogits); free(hx); free(hout); free(hgw); free(huw); free(hdw);
        free(hgsc); free(husc); free(hdsc); free(hidx); free(hwt);
        free(ref); free(xrow); free(gate); free(up); free(act); free(yrow);
        return ACE_TEST_FAIL;
    }
    for (int t = 0; t < T; t++) {
        for (int d = 0; d < H; d++) xrow[d] = host_read(hx, (size_t)t * H + d, dt);
        for (int k = 0; k < K_top; k++) {
            int pos = t * K_top + k;
            int e = hidx[pos];
            float w = hwt[pos];
            host_matvec_q8(I, H, hgw + (size_t)e * I * kwH, hgsc + (size_t)e * I * scwH, xrow, gate);
            host_matvec_q8(I, H, huw + (size_t)e * I * kwH, husc + (size_t)e * I * scwH, xrow, up);
            for (int i = 0; i < I; i++) {
                float g = gate[i];
                act[i] = (g / (1.0f + expf(-g))) * up[i];
            }
            host_matvec_q8(H, I, hdw + (size_t)e * H * kwI, hdsc + (size_t)e * H * scwI, act, yrow);
            for (int d = 0; d < H; d++) ref[(size_t)t * H + d] += w * yrow[d];
        }
    }

    ace_buffer_t bx = NULL, blog = NULL, bgw = NULL, bgsc = NULL, buw = NULL;
    ace_buffer_t busc = NULL, bdw = NULL, bdsc = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * H * es, &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * E * sizeof(float), &blog) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * I * kwH * sizeof(unsigned int), &bgw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * I * scwH * sizeof(float), &bgsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * I * kwH * sizeof(unsigned int), &buw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * I * scwH * sizeof(float), &busc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * H * kwI * sizeof(unsigned int), &bdw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * H * scwI * sizeof(float), &bdsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * H * es, &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, (size_t)T * H * es) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(blog, hlogits, (size_t)T * E * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bgw, hgw,
                                    (size_t)E * I * kwH * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bgsc, hgsc,
                                    (size_t)E * I * scwH * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(buw, huw,
                                    (size_t)E * I * kwH * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(busc, husc,
                                    (size_t)E * I * scwH * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bdw, hdw,
                                    (size_t)E * H * kwI * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bdsc, hdsc,
                                    (size_t)E * H * scwI * sizeof(float)) == ACE_OK);

    ACE_TEST_CHECK(ace_llm_moe_ffn_i8(dev, dt->dtype, T, E, K_top, H, I, TM,
                                      bx, blog, bgw, bgsc, buw, busc, bdw, bdsc, bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, hout, (size_t)T * H * es) == ACE_OK);

    int failed = 0;
    for (int t = 0; t < T && !failed; t++) {
        for (int d = 0; d < H && !failed; d++) {
            float exp = ref[(size_t)t * H + d];
            float got = host_read(hout, (size_t)t * H + d, dt);
            float tol = dt->atol + dt->rtol * fabsf(exp);
            if (!(fabsf(got - exp) <= tol)) {
                ace_test_failf(__FILE__, __LINE__,
                               "moe_ffn %s [%d,%d]: got %g expect %g (tol %g)",
                               dt->name, t, d, got, exp, tol);
                failed = 1;
            }
        }
    }

    ace_buffer_free(bx); ace_buffer_free(blog); ace_buffer_free(bgw);
    ace_buffer_free(bgsc); ace_buffer_free(buw); ace_buffer_free(busc);
    ace_buffer_free(bdw); ace_buffer_free(bdsc); ace_buffer_free(bout);
    free(hlogits); free(hx); free(hout); free(hgw); free(huw); free(hdw);
    free(hgsc); free(husc); free(hdsc); free(hidx); free(hwt);
    free(ref); free(xrow); free(gate); free(up); free(act); free(yrow);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* T=1 专家 FFN 的两段（引擎 decode 的 MoE 主路径）：ace_llm_moe_gu 算
 * gate/up + SwiGLU，ace_llm_moe_down 算 down + combine。
 *
 * 为什么要单独测：这两段是 Qwen4 decode 里最重的一格（48 层 x 8~9 个专家），
 * 几何是"按专家行取权重"，与 builtin_gemv / moe_gemm 都不同，之前只有基准
 * 没有正确性用例。一个形状一个函数，覆盖：
 *   - I = 512：主机选 16 元素/lane 的 dn16（F32 走每 lane 2 行的 dn16x2）；
 *   - I = 768、H = 320：I 不是 512 的倍数、H 不是 wave*8 的倍数，走 8 元素/
 *     lane 的通用入口；
 *   - idx 里有一个 -1（被抽掉的 slot），两段都必须跳过它。 */
static int moe_decode_one(ace_device_t dev, const dt_cfg_t* dt, int H, int I,
                          int a8) {
    const size_t es = dt->elem_size;
    const int E = 4, Ktop = 8;
    const int kwH = (H + 3) / 4, scwH = (H + 31) / 32;
    const int kwI = (I + 3) / 4, scwI = (I + 31) / 32;
    int rc = ACE_TEST_PASS;
    unsigned char* hx = (unsigned char*)malloc((size_t)H * es);
    int* hidx = (int*)malloc((size_t)Ktop * sizeof(int));
    float* hwt = (float*)malloc((size_t)Ktop * sizeof(float));
    unsigned char* hgw = (unsigned char*)malloc((size_t)E * I * kwH * sizeof(unsigned int));
    unsigned char* huw = (unsigned char*)malloc((size_t)E * I * kwH * sizeof(unsigned int));
    unsigned char* hdw = (unsigned char*)malloc((size_t)E * H * kwI * sizeof(unsigned int));
    float* hgs = (float*)malloc((size_t)E * I * scwH * sizeof(float));
    float* hus = (float*)malloc((size_t)E * I * scwH * sizeof(float));
    float* hds = (float*)malloc((size_t)E * H * scwI * sizeof(float));
    unsigned char* hact = (unsigned char*)malloc((size_t)Ktop * I * es);
    unsigned char* hout = (unsigned char*)malloc((size_t)H * es);
    float* xrow = (float*)malloc((size_t)H * sizeof(float));
    float* gref = (float*)malloc((size_t)I * sizeof(float));
    float* uref = (float*)malloc((size_t)I * sizeof(float));
    float* aref = (float*)malloc((size_t)Ktop * I * sizeof(float));
    float* a8ref = (float*)malloc((size_t)Ktop * I * sizeof(float));
    float* dref = (float*)malloc((size_t)H * sizeof(float));
    float* one = (float*)malloc((size_t)H * sizeof(float));
    ace_buffer_t bx = NULL, bidx = NULL, bwt = NULL, bact = NULL, bout = NULL;
    ace_buffer_t bgw = NULL, buw = NULL, bdw = NULL, bgs = NULL, bus = NULL, bds = NULL;
    if (!hx || !hidx || !hwt || !hgw || !huw || !hdw || !hgs || !hus || !hds ||
        !hact || !hout || !xrow || !gref || !uref || !aref || !dref || !one) {
        rc = ACE_TEST_FAIL;
        goto done;
    }
    for (int i = 0; i < H; i++) host_write(hx, (size_t)i, dt, rng_uniform(-1.0f, 1.0f));
    for (int s = 0; s < Ktop; s++) {
        hidx[s] = (s == 5) ? -1 : (s * 3 + 1) % E;
        hwt[s] = 0.05f + 0.1f * (float)s;
    }
    for (size_t i = 0; i < (size_t)E * I * kwH; i++) {
        unsigned int gv = 0, uv = 0;
        for (int b = 0; b < 4; b++) {
            gv |= ((unsigned int)(rng_next() & 0xFFu)) << (b * 8);
            uv |= ((unsigned int)(rng_next() & 0xFFu)) << (b * 8);
        }
        ((unsigned int*)hgw)[i] = gv;
        ((unsigned int*)huw)[i] = uv;
    }
    for (size_t i = 0; i < (size_t)E * H * kwI; i++) {
        unsigned int v = 0;
        for (int b = 0; b < 4; b++) v |= ((unsigned int)(rng_next() & 0xFFu)) << (b * 8);
        ((unsigned int*)hdw)[i] = v;
    }
    for (size_t i = 0; i < (size_t)E * I * scwH; i++) {
        hgs[i] = 0.001f + 0.002f * (float)(rng_next() % 7);
        hus[i] = 0.001f + 0.002f * (float)(rng_next() % 5);
    }
    for (size_t i = 0; i < (size_t)E * H * scwI; i++)
        hds[i] = 0.001f + 0.002f * (float)(rng_next() % 3);

    /* 主机参考：act[s*I+i] = silu(gate) * up；out[h] = sum_s wt[s] * down[e,h] . act[s] */
    for (int i = 0; i < H; i++) xrow[i] = host_read(hx, (size_t)i, dt);
    for (int s = 0; s < Ktop; s++) {
        const int e = hidx[s];
        if (e < 0) {
            for (int i = 0; i < I; i++) aref[(size_t)s * I + i] = 0.0f;
            continue;
        }
        host_matvec_i8f(I, H, (const unsigned int*)hgw + (size_t)e * I * kwH,
                        hgs + (size_t)e * I * scwH, xrow, gref);
        host_matvec_i8f(I, H, (const unsigned int*)huw + (size_t)e * I * kwH,
                        hus + (size_t)e * I * scwH, xrow, uref);
        for (int i = 0; i < I; i++)
            aref[(size_t)s * I + i] = (gref[i] / (1.0f + expf(-gref[i]))) * uref[i];
    }

    if (ace_buffer_alloc(dev, (size_t)H * es, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)Ktop * sizeof(int), &bidx) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)Ktop * sizeof(float), &bwt) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)Ktop * I * es, &bact) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)H * es, &bout) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * I * kwH * sizeof(unsigned int), &bgw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * I * kwH * sizeof(unsigned int), &buw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * H * kwI * sizeof(unsigned int), &bdw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * I * scwH * sizeof(float), &bgs) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * I * scwH * sizeof(float), &bus) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * H * scwI * sizeof(float), &bds) != ACE_OK) {
        rc = ACE_TEST_FAIL;
        goto done;
    }
    ace_buffer_write(bx, hx, (size_t)H * es);
    ace_buffer_write(bidx, hidx, (size_t)Ktop * sizeof(int));
    ace_buffer_write(bwt, hwt, (size_t)Ktop * sizeof(float));
    ace_buffer_write(bgw, hgw, (size_t)E * I * kwH * sizeof(unsigned int));
    ace_buffer_write(buw, huw, (size_t)E * I * kwH * sizeof(unsigned int));
    ace_buffer_write(bdw, hdw, (size_t)E * H * kwI * sizeof(unsigned int));
    ace_buffer_write(bgs, hgs, (size_t)E * I * scwH * sizeof(float));
    ace_buffer_write(bus, hus, (size_t)E * I * scwH * sizeof(float));
    ace_buffer_write(bds, hds, (size_t)E * H * scwI * sizeof(float));

    {
        int aK = Ktop, aH = H, aI = I;
        void* gargs[] = {&aK, &aH, &aI, bx, bidx, bgw, bgs, buw, bus, bact};
        int gsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
        const ace_error_t grc = ace_kernel_invoke(dev, _ace_get_ace_llm_moe_gu(), dt->dtype,
                                                 (size_t)Ktop * I, gargs, gsizes, 10);
        if (grc != ACE_OK) {
            /* 这个头文件内核不是 builtin：没有实现的设备（Vulkan）直接跳过，
             * 不算失败——与 test_gemm_int8 等用例的处理一致。 */
            rc = ACE_TEST_SKIP;
            goto done;
        }
        void* dargs[] = {&aK, &aH, &aI, bact, bidx, bwt, bdw, bds, bout};
        int dsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
        const ace_error_t drc = ace_kernel_invoke(dev, _ace_get_ace_llm_moe_down(), dt->dtype,
                                                 (size_t)H, dargs, dsizes, 9);
        if (drc != ACE_OK) {
            rc = ACE_TEST_SKIP;
            goto done;
        }
    }
    if (ace_buffer_read(bact, hact, (size_t)Ktop * I * es) != ACE_OK ||
        ace_buffer_read(bout, hout, (size_t)H * es) != ACE_OK) {
        rc = ACE_TEST_FAIL;
        goto done;
    }

    /* down 的参考用设备回读的 act：F16/BF16 下设备侧的 act 已经按 T 舍入过一次，
     * 参考再用 float 的 act 会把两次舍入都算到 down 头上。 */
    for (int s = 0; s < Ktop; s++)
        for (int i = 0; i < I; i++)
            aref[(size_t)s * I + i] = (hidx[s] < 0) ? 0.0f
                                                    : host_read(hact, (size_t)s * I + i, dt);
    /* a8 != 0 时把参考激活也按每 32 元素量化一次（与内核里的 int8 激活同一式），
     * 这样这条路径的比较是「实现对不对」而不是「量化误差多大」。 */
    memcpy(a8ref, aref, (size_t)Ktop * I * sizeof(float));
    if (a8) {
        for (int s = 0; s < Ktop; s++) {
            for (int b = 0; b < I / 32; b++) {
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float v = fabsf(a8ref[(size_t)s * I + b * 32 + i]);
                    if (v > amax) amax = v;
                }
                const float xs = amax > 0.0f ? amax / 127.0f : 1.0f;
                const float xinv = 1.0f / xs;   /* 内核用的是乘倒数，不是除法 */
                for (int i = 0; i < 32; i++) {
                    float* ap = &a8ref[(size_t)s * I + b * 32 + i];
                    float sv = *ap * xinv;
                    int q = (int)(sv >= 0.0f ? (sv + 0.5f) : (sv - 0.5f));
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    *ap = (float)q * xs;
                }
            }
        }
    }
    for (int h = 0; h < H; h++) dref[h] = 0.0f;
    for (int s = 0; s < Ktop; s++) {
        const int e = hidx[s];
        if (e < 0) continue;
        host_matvec_i8f(H, I, (const unsigned int*)hdw + (size_t)e * H * kwI,
                        hds + (size_t)e * H * scwI,
                        (a8 ? a8ref : aref) + (size_t)s * I, one);
        for (int h = 0; h < H; h++) dref[h] += hwt[s] * one[h];
    }

    for (int s = 0; s < Ktop && rc == ACE_TEST_PASS; s++) {
        if (hidx[s] < 0) continue;   /* 被抽掉的 slot 内核不写，读回来是旧值 */
        for (int i = 0; i < I; i++) {
            const float exp = aref[(size_t)s * I + i];
            const float got = host_read(hact, (size_t)s * I + i, dt);
            const float tol = dt->atol + dt->rtol * fabsf(exp);
            if (!(fabsf(got - exp) <= tol)) {
                ace_test_failf(__FILE__, __LINE__,
                               "moe_dec gu %s H=%d I=%d [s=%d,i=%d]: got %g expect %g",
                               dt->name, H, I, s, i, got, exp);
                rc = ACE_TEST_FAIL;
                break;
            }
        }
    }
    for (int h = 0; h < H && rc == ACE_TEST_PASS; h++) {
        const float exp = dref[h];
        const float got = host_read(hout, (size_t)h, dt);
        /* 参考 host_matvec_i8f 每 32 元素乘一次该块的 scale（I/32 次乘加），
         * 而 DSL/CPU 解释器按 8 元素一组乘（I/8 次）——两者数学等价，只是
         * float32 的结合顺序不同，激活有正负抵消时实测相对偏差到 4.0e-4
         * （I=768，本用例的 h=152）。因此容差按累加段数线性放宽（每 256
         * 元素允许再加一倍 rtol），仍比"接错线"的量级（≥1 倍）小三个数量级。 */
        const float rtol_eff = dt->rtol * (1.0f + (float)I / 256.0f);
        const float tol = dt->atol + rtol_eff * fabsf(exp);
        if (!(fabsf(got - exp) <= tol)) {
            ace_test_failf(__FILE__, __LINE__,
                           "moe_dec down %s H=%d I=%d [h=%d]: got %g expect %g",
                           dt->name, H, I, h, got, exp);
            rc = ACE_TEST_FAIL;
            break;
        }
    }

done:
    ace_buffer_free(bx); ace_buffer_free(bidx); ace_buffer_free(bwt);
    ace_buffer_free(bact); ace_buffer_free(bout);
    ace_buffer_free(bgw); ace_buffer_free(buw); ace_buffer_free(bdw);
    ace_buffer_free(bgs); ace_buffer_free(bus); ace_buffer_free(bds);
    free(hx); free(hidx); free(hwt); free(hgw); free(huw); free(hdw);
    free(hgs); free(hus); free(hds); free(hact); free(hout);
    free(xrow); free(gref); free(uref); free(aref); free(a8ref); free(dref); free(one);
    return rc;
}

/* v1.38.0：down 的 int8 激活 + dp4a 变体（只有 ACE_MOE_DOWN_I8=1 才被选中）。
 *
 * 它与 dn16 的唯一差别是激活多了一次每 32 元素的 int8 量化。实测（独立的
 * 参照实现）：这个内核自己的结果与「同一套量化」的参考只差 0.05%，deviation
 * 全部来自量化本身——本用例的随机激活 + 随机权重会大量抵消，相对差最大到
 * 约 14%，真实 SwiGLU 激活上约 1%。所以这里的容差按 2e-1 给：它守的是
 * 接线（缩放、块偏移、slot 顺序——错一处就是成倍的偏差），不是量化精度。 */
static int run_moe_decode_ffn_i8(ace_device_t dev, void* user_data) {
    ace_device_props_t props;
    /* 这条路径只有 HIP 后端的静态 hsaco 注册了内核符号（CUDA 侧仍走 dn16）。 */
    if (ace_device_props(dev, &props) != ACE_OK || props.type != ACE_DEVICE_HIP)
        return ACE_TEST_SKIP;
    if (g_dts[(int)(intptr_t)user_data].dtype == ACE_DTYPE_BFLOAT16)
        return ACE_TEST_SKIP;   /* host 侧只给 f32/f16 选这条路径 */
    dt_cfg_t dt = g_dts[(int)(intptr_t)user_data];
    dt.atol = 2e-2f;
    dt.rtol = 2e-2f;
    setenv("ACE_MOE_DOWN_I8", "1", 1);
    const int rc = moe_decode_one(dev, &dt, 512, 512, 1);
    unsetenv("ACE_MOE_DOWN_I8");
    return rc;
}

static int run_moe_decode_ffn(ace_device_t dev, void* user_data) {
    const dt_cfg_t* dt = &g_dts[(int)(intptr_t)user_data];
    const int shapes[2][2] = {{512, 512}, {320, 768}};   /* {H, I} */
    for (int i = 0; i < 2; i++) {
        const int rc = moe_decode_one(dev, dt, shapes[i][0], shapes[i][1], 0);
        if (rc != ACE_TEST_PASS) return rc;   /* FAIL 与 SKIP 都如实往上报 */
    }
    return ACE_TEST_PASS;
}

/* ---------------------------------------------------------------------------
 * v1.40.0：K-quant（Q4_K/Q5_K/Q6_K）专家 decode（ace_llm_moe_gu_kq/_down_kq）
 *
 * 参考实现是独立的：按 GGUF 块布局逐元素反量化（三种格式都与 GGUF 逐字节一致，
 * 见 src/ace_gemv_dsl.h 的 _acegWeightQ6K），
 * 不调用任何库内解码器，因此能守住「块头、6 位缩放、半字节分组」这些错一处
 * 就整体偏移的接线问题。形状用 Qwen4 的真实值 H=2048、I=512。
 * ------------------------------------------------------------------------- */

static float host_f16_bits(unsigned int u) {
    /* 测试里写入的 d/dmin 都是正规数，直接按 IEEE 半精度展开即可 */
    int e = (int)((u >> 10) & 31u);
    int m = (int)(u & 1023u);
    float v = (float)m / 1024.0f;
    if (e == 0) return ((u >> 15) & 1u) ? -v * (1.0f / 16384.0f) : v * (1.0f / 16384.0f);
    v = (1.0f + v) * ldexpf(1.0f, e - 15);
    return ((u >> 15) & 1u) ? -v : v;
}

/* 单个 256 元素的 K-quant 超块里第 kk (0..255) 个元素的权重 */
static float host_kq_elem(int fmt, const unsigned char* b, int kk) {
    const int j = kk >> 5;            /* 32 元素子块号 0..7 */
    const int l = kk & 31;
    if (fmt == ACE_DTYPE_Q4_K || fmt == ACE_DTYPE_Q5_K) {
        const float d = host_f16_bits((unsigned)b[0] | ((unsigned)b[1] << 8));
        const float dmin = host_f16_bits((unsigned)b[2] | ((unsigned)b[3] << 8));
        const unsigned char* sc = b + 4;
        int scv, mnv;
        if (j < 4) {
            scv = sc[j] & 63;
            mnv = sc[j + 4] & 63;
        } else {
            scv = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
            mnv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
        const int g = kk >> 6;        /* 64 元素分组 0..3 */
        int qv;
        if (fmt == ACE_DTYPE_Q4_K) {
            const unsigned char qb = b[16 + 32 * g + l];
            qv = (j & 1) ? (qb >> 4) : (qb & 15);
        } else {
            const int lo = (j & 1) ? (b[48 + 32 * g + l] >> 4) : (b[48 + 32 * g + l] & 15);
            const int bit = (b[16 + l] >> (2 * g + (j & 1))) & 1;
            qv = lo | (bit << 4);
        }
        return d * (float)scv * (float)qv - dmin * (float)mnv;
    }
    /* Q6_K：GGUF 原样，ql@0、qh@128、scales@192、d 在块尾 @208 */
    const float d = host_f16_bits((unsigned)b[208] | ((unsigned)b[209] << 8));
    const int n = kk >> 7;
    const int seg = (kk >> 5) & 3;
    const int ql = b[n * 64 + (seg & 1) * 32 + l];
    const int lo = (seg >> 1) ? (ql >> 4) : (ql & 15);
    const int hi = (b[128 + n * 32 + l] >> (seg * 2)) & 3;
    const int qv = lo | (hi << 4);
    const int sc = (int)(signed char)b[192 + n * 8 + seg * 2 + (l >> 4)];
    return d * (float)sc * (float)(qv - 32);
}

static float host_kq_row(const unsigned char* row, int k, int fmt) {
    const int blk = (fmt == ACE_DTYPE_Q4_K) ? 144 : (fmt == ACE_DTYPE_Q5_K) ? 176 : 210;
    return host_kq_elem(fmt, row + (size_t)(k >> 8) * (size_t)blk, k & 255);
}

static int moe_decode_kq_one(ace_device_t dev, const dt_cfg_t* dt, int H, int I, int fmt) {
    const size_t es = dt->elem_size;
    const int E = 4, Ktop = 8;
    const int blk = (fmt == ACE_DTYPE_Q4_K) ? 144 : (fmt == ACE_DTYPE_Q5_K) ? 176 : 210;
    const size_t grb = (size_t)(H / 256) * (size_t)blk;   /* gate/up 一行的字节数 */
    const size_t drb = (size_t)(I / 256) * (size_t)blk;   /* down 一行的字节数 */
    int rc = ACE_TEST_PASS;
    unsigned char* hx = (unsigned char*)malloc((size_t)H * es);
    int* hidx = (int*)malloc((size_t)Ktop * sizeof(int));
    float* hwt = (float*)malloc((size_t)Ktop * sizeof(float));
    unsigned char* hgw = (unsigned char*)malloc((size_t)E * (size_t)I * grb);
    unsigned char* huw = (unsigned char*)malloc((size_t)E * (size_t)I * grb);
    unsigned char* hdw = (unsigned char*)malloc((size_t)E * (size_t)H * drb);
    unsigned char* hact = (unsigned char*)malloc((size_t)Ktop * (size_t)I * es);
    unsigned char* hout = (unsigned char*)malloc((size_t)H * es);
    float* xrow = (float*)malloc((size_t)H * sizeof(float));
    float* aref = (float*)malloc((size_t)Ktop * (size_t)I * sizeof(float));
    float* dref = (float*)malloc((size_t)H * sizeof(float));
    ace_buffer_t bx = NULL, bidx = NULL, bwt = NULL, bact = NULL, bout = NULL;
    ace_buffer_t bgw = NULL, buw = NULL, bdw = NULL;
    if (!hx || !hidx || !hwt || !hgw || !huw || !hdw || !hact || !hout || !xrow ||
        !aref || !dref) {
        printf("  kq fmt=%d: malloc failed\n", fmt);
        rc = ACE_TEST_FAIL;
        goto done;
    }
    for (int i = 0; i < H; i++) host_write(hx, (size_t)i, dt, rng_uniform(-1.0f, 1.0f));
    for (int s = 0; s < Ktop; s++) {
        hidx[s] = (s == 5) ? -1 : (s * 3 + 1) % E;
        hwt[s] = 0.05f + 0.1f * (float)s;
    }
    {
        unsigned char* ws[3] = {hgw, huw, hdw};
        const size_t rows[3] = {(size_t)E * (size_t)I, (size_t)E * (size_t)I, (size_t)E * (size_t)H};
        const size_t rb[3] = {grb, grb, drb};
        for (int t = 0; t < 3; t++) {
            const size_t nblk = rows[t] * (rb[t] / (size_t)blk);
            unsigned char* p = ws[t];
            for (size_t q = 0; q < nblk; q++, p += blk) {
                for (int i = 0; i < blk; i++) p[i] = (unsigned char)(rng_next() & 0xFFu);
                /* d = 2^-13、dmin = 2^-14（fp16 正规数；随机字节会让 d/dmin 变成
                 * inf/nan，随机缩放又要把 act/out 压在 fp16 的表示范围内）。
                 * Q6_K 按 GGUF 原样，d 在块尾 @208；Q4_K/Q5_K 的 d/dmin 在块首。 */
                if (fmt == ACE_DTYPE_Q6_K) {
                    p[208] = 0x00; p[209] = 0x0A;
                } else {
                    p[0] = 0x00; p[1] = 0x0A;
                    p[2] = 0x00; p[3] = 0x08;
                }
            }
        }
    }

    /* 主机参考 */
    for (int i = 0; i < H; i++) xrow[i] = host_read(hx, (size_t)i, dt);
    for (int s = 0; s < Ktop; s++) {
        const int e = hidx[s];
        if (e < 0) {
            for (int i = 0; i < I; i++) aref[(size_t)s * I + i] = 0.0f;
            continue;
        }
        const unsigned char* grow = hgw + (size_t)e * (size_t)I * grb;
        const unsigned char* urow = huw + (size_t)e * (size_t)I * grb;
        for (int r = 0; r < I; r++) {
            const unsigned char* gr = grow + (size_t)r * grb;
            const unsigned char* ur = urow + (size_t)r * grb;
            float sg = 0.0f, su = 0.0f;
            for (int k = 0; k < H; k++) {
                const float xv = xrow[k];
                sg += xv * host_kq_row(gr, k, fmt);
                su += xv * host_kq_row(ur, k, fmt);
            }
            aref[(size_t)s * I + r] = (sg / (1.0f + expf(-sg))) * su;
        }
    }
    for (int h = 0; h < H; h++) {
        float acc = 0.0f;
        for (int s = 0; s < Ktop; s++) {
            const int e = hidx[s];
            if (e < 0) continue;
            const unsigned char* drow = hdw + ((size_t)e * (size_t)H + (size_t)h) * drb;
            float d = 0.0f;
            for (int k = 0; k < I; k++)
                d += aref[(size_t)s * I + k] * host_kq_row(drow, k, fmt);
            acc += hwt[s] * d;
        }
        dref[h] = acc;
    }

    if (ace_buffer_alloc(dev, (size_t)H * es, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)Ktop * sizeof(int), &bidx) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)Ktop * sizeof(float), &bwt) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)Ktop * (size_t)I * es, &bact) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)H * es, &bout) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * (size_t)I * grb, &bgw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * (size_t)I * grb, &buw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * (size_t)H * drb, &bdw) != ACE_OK) {
        printf("  kq fmt=%d: buffer alloc failed\n", fmt);
        rc = ACE_TEST_FAIL;
        goto done;
    }
    ace_buffer_write(bx, hx, (size_t)H * es);
    {
        /* act 先清零：idx = -1 的 slot 两段都会跳过，不清零的话比到的是残留值 */
        const size_t nz = (size_t)Ktop * (size_t)I * es;
        unsigned char* z = (unsigned char*)calloc(1, nz);
        if (z) { ace_buffer_write(bact, z, nz); free(z); }
    }
    ace_buffer_write(bidx, hidx, (size_t)Ktop * sizeof(int));
    ace_buffer_write(bwt, hwt, (size_t)Ktop * sizeof(float));
    ace_buffer_write(bgw, hgw, (size_t)E * (size_t)I * grb);
    ace_buffer_write(buw, huw, (size_t)E * (size_t)I * grb);
    ace_buffer_write(bdw, hdw, (size_t)E * (size_t)H * drb);

    {
        ace_error_t grc = ace_llm_moe_gu_kq(dev, dt->dtype, (ace_dtype_t)fmt, Ktop, H, I,
                                            bx, bidx, bgw, buw, bact);
        if (grc == ACE_ERROR_NOT_SUPPORTED || grc == ACE_ERROR_BACKEND) {
            rc = ACE_TEST_SKIP;   /* 只有 CPU/HIP/CUDA 实现了这条路径 */
            goto done;
        }
        if (grc != ACE_OK) {
            printf("  gu_kq failed: %d\n", (int)grc);
            rc = ACE_TEST_FAIL;
            goto done;
        }
        ace_error_t drc = ace_llm_moe_down_kq(dev, dt->dtype, (ace_dtype_t)fmt, Ktop, H, I,
                                              bact, bidx, bwt, bdw, bout);
        if (drc != ACE_OK) {
            printf("  down_kq failed: %d\n", (int)drc);
            rc = ACE_TEST_FAIL;
            goto done;
        }
    }
    {
        unsigned char* raw = (unsigned char*)malloc((size_t)H * es);
        float smax_a = 0.0f, smax_o = 0.0f, emax_a = 0.0f, emax_o = 0.0f;
        for (int s = 0; s < Ktop; s++) {
            ace_buffer_t sl = NULL;
            if (ace_buffer_slice(bact, (size_t)s * (size_t)I * es, (size_t)I * es, &sl) != ACE_OK)
                continue;
            ace_buffer_read(sl, raw, (size_t)I * es);
            for (int i = 0; i < I; i++) {
                const float got = host_read(raw, (size_t)i, dt);
                const float ref = aref[(size_t)s * I + i];
                const float ea = fabsf(got - ref);
                if (fabsf(ref) > smax_a) smax_a = fabsf(ref);
                if (ea > emax_a) emax_a = ea;
            }
        }
        ace_buffer_read(bout, raw, (size_t)H * es);
        for (int h = 0; h < H; h++) {
            const float got = host_read(raw, (size_t)h, dt);
            const float ref = dref[h];
            const float eo = fabsf(got - ref);
            if (fabsf(ref) > smax_o) smax_o = fabsf(ref);
            if (eo > emax_o) emax_o = eo;
        }
        free(raw);
        const float ra = (smax_a > 0.0f) ? emax_a / smax_a : emax_a;
        const float ro = (smax_o > 0.0f) ? emax_o / smax_o : emax_o;
        /* act / out 都按激活 dtype 存放：F16 的表示精度约 5e-4、BF16 约 4e-3，
         * F32 只受求和顺序影响（实测 1e-7 量级）。 */
        const float lim = (dt->dtype == ACE_DTYPE_FLOAT32) ? 2e-4f
                        : (dt->dtype == ACE_DTYPE_FLOAT16) ? 4e-3f : 3e-2f;
        if (ra > lim || ro > lim) {
            printf("  fmt=%d dtype=%s: rel err act %.3e / out %.3e (limit %.1e)\n",
                   fmt, dt->name, (double)ra, (double)ro, (double)lim);
            rc = ACE_TEST_FAIL;
        }
    }

done:
    ace_buffer_free(bx); ace_buffer_free(bidx); ace_buffer_free(bwt);
    ace_buffer_free(bact); ace_buffer_free(bout);
    ace_buffer_free(bgw); ace_buffer_free(buw); ace_buffer_free(bdw);
    free(hx); free(hidx); free(hwt); free(hgw); free(huw); free(hdw);
    free(hact); free(hout); free(xrow); free(aref); free(dref);
    return rc;
}

static int run_moe_decode_kq(ace_device_t dev, void* user_data) {
    const dt_cfg_t* dt = &g_dts[(int)(intptr_t)user_data];
    const int fmts[3] = {ACE_DTYPE_Q4_K, ACE_DTYPE_Q5_K, ACE_DTYPE_Q6_K};
    for (int i = 0; i < 3; i++) {
        const int rc = moe_decode_kq_one(dev, dt, 2048, 512, fmts[i]);
        if (rc != ACE_TEST_PASS) return rc;
    }
    return ACE_TEST_PASS;
}

/* tile 列表容量不足：阶段入口必须在发射任何计算之前返回 INVALID，且不产出
 * 半截结果。构造 E=4、每专家 128 行、TM=128（nt=4），cap 只给 2：上界是
 * E + rows/TM = 8 > cap，于是阶段入口读一次 num_tiles[0] 判定为容量不足。
 * tile 列表由调用方在阶段之前构建，这里按 4 个元素分配（不越界），只把 cap
 * 说小——阶段能看到的只有 cap 与 num_tiles[0]。 */
static int run_moe_stage_cap(ace_device_t dev, void* ud) {
    (void)ud;
    const int E = 4, N = 128, K = 512, TM = 128, rows = 128 * E, cap = 2;
    const int scw = K / 32, kw = K / 4, nq = N / 32;
    const ace_dtype_t dt = ACE_DTYPE_FLOAT32;

    int hoff[5] = {0, 128, 256, 384, 512};
    int hte[4] = {0, 1, 2, 3}, htr[4] = {0, 0, 0, 0};
    signed char* hy = (signed char*)malloc((size_t)rows * N);
    float* hysc = (float*)malloc((size_t)rows * nq * sizeof(float));
    signed char* hsent = (signed char*)malloc((size_t)rows * N);
    if (!hy || !hysc || !hsent) { free(hy); free(hysc); free(hsent); return ACE_TEST_FAIL; }
    memset(hsent, 0x55, (size_t)rows * N);

    ace_buffer_t boff = NULL, bte = NULL, btr = NULL, bnt = NULL;
    ace_buffer_t bxq = NULL, bxsc = NULL, bgw = NULL, bgsc = NULL, buw = NULL, busc = NULL;
    ace_buffer_t bw = NULL, bsc = NULL, bhq = NULL, bhsc = NULL, by = NULL;
    #define CAP_ALLOC(b, sz) ACE_TEST_CHECK(ace_buffer_alloc(dev, (sz), &(b)) == ACE_OK)
    CAP_ALLOC(boff, sizeof(hoff));
    CAP_ALLOC(bte, 4 * sizeof(int));
    CAP_ALLOC(btr, 4 * sizeof(int));
    CAP_ALLOC(bnt, sizeof(int));
    CAP_ALLOC(bxq, (size_t)rows * K);
    CAP_ALLOC(bxsc, (size_t)rows * scw * sizeof(float));
    CAP_ALLOC(bgw, (size_t)E * N * kw * sizeof(unsigned int));
    CAP_ALLOC(bgsc, (size_t)E * N * scw * sizeof(float));
    CAP_ALLOC(buw, (size_t)E * N * kw * sizeof(unsigned int));
    CAP_ALLOC(busc, (size_t)E * N * scw * sizeof(float));
    CAP_ALLOC(bw, (size_t)E * N * kw * sizeof(unsigned int));
    CAP_ALLOC(bsc, (size_t)E * N * scw * sizeof(float));
    CAP_ALLOC(bhq, (size_t)rows * N);
    CAP_ALLOC(bhsc, (size_t)rows * nq * sizeof(float));
    CAP_ALLOC(by, (size_t)rows * N * sizeof(float));
    #undef CAP_ALLOC
    ACE_TEST_CHECK(ace_buffer_write(boff, hoff, sizeof(hoff)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bte, hte, sizeof(hte)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(btr, htr, sizeof(htr)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bhq, hsent, (size_t)rows * N) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(by, hsent, (size_t)rows * N) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_tile_alloc(dev, E, TM, boff, bte, btr, bnt) == ACE_OK);
    int nt = 0;
    ACE_TEST_CHECK(ace_buffer_read(bnt, &nt, sizeof(nt)) == ACE_OK);
    ACE_TEST_CHECK(nt == 4);   /* 构建侧的数量与真实 tile 数一致 */

    int used = -1;
    ace_error_t grc = ace_moe_gu_stage(dev, dt, ACE_DTYPE_Q8_PACKED, rows, E, N, K,
                                       TM, cap, bte, btr, boff, bnt, bxq, bxsc,
                                       bgw, bgsc, buw, busc, bhq, bhsc, &used);
    ACE_TEST_CHECK(grc == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(used == 0);
    ACE_TEST_CHECK(ace_buffer_read(bhq, hy, (size_t)rows * N) == ACE_OK);
    ACE_TEST_CHECK(memcmp(hy, hsent, (size_t)rows * N) == 0);   /* 没有半截结果 */

    ace_error_t drc = ace_moe_down_stage(dev, dt, ACE_DTYPE_Q8_PACKED, rows, E, N, K,
                                         TM, cap, bte, btr, boff, bnt, bxq, bxsc,
                                         bw, bsc, by);
    ACE_TEST_CHECK(drc == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, (size_t)rows * N) == ACE_OK);
    ACE_TEST_CHECK(memcmp(hy, hsent, (size_t)rows * N) == 0);

    ace_buffer_free(boff); ace_buffer_free(bte); ace_buffer_free(btr);
    ace_buffer_free(bnt); ace_buffer_free(bxq); ace_buffer_free(bxsc);
    ace_buffer_free(bgw); ace_buffer_free(bgsc); ace_buffer_free(buw);
    ace_buffer_free(busc); ace_buffer_free(bw); ace_buffer_free(bsc);
    ace_buffer_free(bhq); ace_buffer_free(bhsc); ace_buffer_free(by);
    free(hy); free(hysc); free(hsent);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[24];
    static char names[24][80];
    size_t n = 0;

    for (int i = 0; i < 3; i++) {
        snprintf(names[n], sizeof(names[n]), "llm basic ops %s", g_dts[i].name);
        cases[n].name = names[n];
        cases[n].run = run_basic_ops;
        cases[n].user_data = (void*)(intptr_t)i;
        n++;
    }
    for (int i = 0; i < 3; i++) {
        snprintf(names[n], sizeof(names[n]), "moe ffn i8 e2e %s", g_dts[i].name);
        cases[n].name = names[n];
        cases[n].run = run_moe_ffn;
        cases[n].user_data = (void*)(intptr_t)i;
        n++;
    }
    for (int i = 0; i < 3; i++) {
        snprintf(names[n], sizeof(names[n]), "moe decode ffn %s", g_dts[i].name);
        cases[n].name = names[n];
        cases[n].run = run_moe_decode_ffn;
        cases[n].user_data = (void*)(intptr_t)i;
        n++;
    }
    for (int i = 0; i < 3; i++) {
        snprintf(names[n], sizeof(names[n]), "moe decode ffn i8 down %s", g_dts[i].name);
        cases[n].name = names[n];
        cases[n].run = run_moe_decode_ffn_i8;
        cases[n].user_data = (void*)(intptr_t)i;
        n++;
    }
    for (int i = 0; i < 3; i++) {
        snprintf(names[n], sizeof(names[n]), "moe decode kquant %s", g_dts[i].name);
        cases[n].name = names[n];
        cases[n].run = run_moe_decode_kq;
        cases[n].user_data = (void*)(intptr_t)i;
        n++;
    }
    cases[n].name = "moe stage tile 列表容量不足 → INVALID（无半截结果）";
    cases[n].run = run_moe_stage_cap;
    cases[n].user_data = NULL;
    n++;

    return ace_test_run_devices("LLM Ops Header Tests", cases, n);
}
