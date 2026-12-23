/**
 * @file test_moe_ops.c
 * @brief MoE 设备计算链路与 INT8 GEMM 内置内核测试
 *
 * 覆盖所有后端（CPU/CUDA/HIP/OpenCL/Vulkan，CPU 为等价模拟）：
 *   - builtin_moe_route      idx -> offsets[E+1] + slot_map[T*K]（确定性顺序）
 *   - builtin_moe_tile_alloc 专家 tile 动态分配（tile_expert/tile_row0/num_tiles）
 *   - builtin_moe_gather     x/weights -> sorted_x/sorted_weights
 *   - builtin_moe_combine    sorted_y -> out 加权聚合
 *   - builtin_gemm           Q8_PACKED 权重 GEMM（T 激活 / INT8 量化激活）
 *   - 端到端：topk_softmax -> route -> gather -> combine（专家恒等）
 *   - builtin_moe_gemm       分组/变长 GEMM（T 激活 / INT8 量化激活）
 *   - 异步流：route/gather/combine/gemm 在 stream 上提交并校验
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
#include "../src/core/engine_moe_internal.h"   /* gate/up 融合段入口（不对外） */
#include "ace_test.h"

/* 激活量化参考允许的误差级数（int8 激活，见 moe_gemm 用例的判据说明） */
#define ACE_Q8_LSB_ALLOW 4

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float atol;
    float rtol;
} dt_cfg_t;

static const dt_cfg_t g_dts[3] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1e-4f, 1e-4f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 1e-2f, 1e-2f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 5e-2f, 5e-2f},
};

static uint32_t g_rng = 0x6a09e667u;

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

static void host_route(int T, int K, int E, const int* idx, int* offsets, int* slot_map) {
    int total = T * K;
    int cur = 0;
    for (int e = 0; e < E; e++) {
        offsets[e] = cur;
        for (int pos = 0; pos < total; pos++) {
            if (idx[pos] == e) slot_map[pos] = cur++;
        }
    }
    offsets[E] = cur;
}

static int host_tile_alloc(int E, int TM, const int* offsets,
                           int* tile_expert, int* tile_row0) {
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
    return t;
}

/* ---------------- route + tile_alloc ---------------- */

typedef struct {
    int T, K, E, TM;
} route_case_t;

static route_case_t g_route_cases[] = {
    {1, 1, 4, 1},
    {4, 2, 8, 2},
    {8, 4, 16, 4},
    {3, 3, 33, 3},
    {5, 2, 1, 8},
    {2, 2, 6, 64},
    /* 与 moe_gemm 的 E=64/T=48 decode 形状同路由参数（多 tile、每专家 1~2 行） */
    {48, 2, 64, 8},
};

static int run_route_case(ace_device_t dev, void* user_data) {
    const route_case_t* c = (const route_case_t*)user_data;
    int T = c->T, K = c->K, E = c->E, TM = c->TM;
    int total = T * K;
    int cap = E + total / TM + 4;

    int* hidx = (int*)malloc((size_t)total * sizeof(int));
    int* hoff_ref = (int*)malloc((size_t)(E + 1) * sizeof(int));
    int* hslot_ref = (int*)malloc((size_t)total * sizeof(int));
    int* hte_ref = (int*)malloc((size_t)cap * sizeof(int));
    int* htr_ref = (int*)malloc((size_t)cap * sizeof(int));
    int* hoff = (int*)calloc((size_t)(E + 1), sizeof(int));
    int* hslot = (int*)calloc((size_t)total, sizeof(int));
    int* hte = (int*)calloc((size_t)cap, sizeof(int));
    int* htr = (int*)calloc((size_t)cap, sizeof(int));
    int* hnt = (int*)calloc(1, sizeof(int));
    if (!hidx || !hoff_ref || !hslot_ref || !hte_ref || !htr_ref ||
        !hoff || !hslot || !hte || !htr || !hnt) {
        free(hidx); free(hoff_ref); free(hslot_ref); free(hte_ref); free(htr_ref);
        free(hoff); free(hslot); free(hte); free(htr); free(hnt);
        return ACE_TEST_FAIL;
    }

    for (int i = 0; i < total; i++) hidx[i] = (int)(rng_next() % (uint32_t)E);
    /* 保证至少有一个专家被选中（E > total 时也可能全空，仍合法）。 */
    host_route(T, K, E, hidx, hoff_ref, hslot_ref);
    int nt_ref = host_tile_alloc(E, TM, hoff_ref, hte_ref, htr_ref);

    ace_buffer_t bidx = NULL, boff = NULL, bslot = NULL;
    ace_buffer_t bte = NULL, btr = NULL, bnt = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bidx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &bte) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &btr) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bnt) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bidx, hidx, (size_t)total * sizeof(int)) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_moe_route(dev, T, K, E, bidx, boff, bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(boff, hoff, (size_t)(E + 1) * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bslot, hslot, (size_t)total * sizeof(int)) == ACE_OK);

    int failed = 0;
    for (int e = 0; e <= E && !failed; e++) {
        if (hoff[e] != hoff_ref[e]) {
            ace_test_failf(__FILE__, __LINE__,
                           "route offsets mismatch (T=%d K=%d E=%d) [%d]: got %d expect %d",
                           T, K, E, e, hoff[e], hoff_ref[e]);
            failed = 1;
        }
    }
    for (int i = 0; i < total && !failed; i++) {
        if (hslot[i] != hslot_ref[i]) {
            ace_test_failf(__FILE__, __LINE__,
                           "route slot_map mismatch (T=%d K=%d E=%d) [%d]: got %d expect %d",
                           T, K, E, i, hslot[i], hslot_ref[i]);
            failed = 1;
        }
    }

    if (!failed) {
        ACE_TEST_CHECK(ace_builtin_moe_tile_alloc(dev, E, TM, boff, bte, btr, bnt) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bnt, hnt, sizeof(int)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bte, hte, (size_t)cap * sizeof(int)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(btr, htr, (size_t)cap * sizeof(int)) == ACE_OK);
        if (hnt[0] != nt_ref) {
            ace_test_failf(__FILE__, __LINE__,
                           "tile_alloc num_tiles mismatch (E=%d TM=%d): got %d expect %d",
                           E, TM, hnt[0], nt_ref);
            failed = 1;
        }
        for (int i = 0; i < nt_ref && !failed; i++) {
            if (hte[i] != hte_ref[i] || htr[i] != htr_ref[i]) {
                ace_test_failf(__FILE__, __LINE__,
                               "tile_alloc mismatch (E=%d TM=%d) [%d]: "
                               "got (e=%d,row=%d) expect (e=%d,row=%d)",
                               E, TM, i, hte[i], htr[i], hte_ref[i], htr_ref[i]);
                failed = 1;
            }
        }
    }

    ace_buffer_free(bidx); ace_buffer_free(boff); ace_buffer_free(bslot);
    ace_buffer_free(bte); ace_buffer_free(btr); ace_buffer_free(bnt);
    free(hidx); free(hoff_ref); free(hslot_ref); free(hte_ref); free(htr_ref);
    free(hoff); free(hslot); free(hte); free(htr); free(hnt);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ---------------- gather + combine ---------------- */

typedef struct {
    int dt;
    int T, K, E, D;
} gc_case_t;

static gc_case_t g_gc_cases[] = {
    {0, 1, 1, 4, 16},
    {0, 4, 2, 8, 32},
    {0, 3, 4, 16, 128},
    {0, 2, 3, 7, 7},
    {1, 4, 2, 8, 32},
    {2, 4, 2, 8, 32},
    {1, 2, 3, 7, 7},
    {2, 2, 3, 7, 7},
};

static int run_gather_combine_case(ace_device_t dev, void* user_data) {
    const gc_case_t* c = (const gc_case_t*)user_data;
    const dt_cfg_t* dt = &g_dts[c->dt];
    int T = c->T, K = c->K, E = c->E, D = c->D;
    int total = T * K;

    int* hidx = (int*)malloc((size_t)total * sizeof(int));
    float* hw = (float*)malloc((size_t)total * sizeof(float));
    int* hoff_ref = (int*)malloc((size_t)(E + 1) * sizeof(int));
    int* hslot_ref = (int*)malloc((size_t)total * sizeof(int));
    int* hslot = (int*)calloc((size_t)total, sizeof(int));
    unsigned char* hx = (unsigned char*)calloc((size_t)T * D, dt->elem_size);
    unsigned char* hsy = (unsigned char*)calloc((size_t)total * D, dt->elem_size);
    unsigned char* hsx = (unsigned char*)calloc((size_t)total * D, dt->elem_size);
    unsigned char* hout = (unsigned char*)calloc((size_t)T * D, dt->elem_size);
    float* hsw = (float*)calloc((size_t)total, sizeof(float));
    if (!hidx || !hw || !hoff_ref || !hslot_ref || !hslot || !hx || !hsy ||
        !hsx || !hout || !hsw) {
        free(hidx); free(hw); free(hoff_ref); free(hslot_ref); free(hslot);
        free(hx); free(hsy); free(hsx); free(hout); free(hsw);
        return ACE_TEST_FAIL;
    }

    for (int i = 0; i < total; i++) {
        hidx[i] = (int)(rng_next() % (uint32_t)E);
        hw[i] = rng_uniform(-1.0f, 1.0f);
    }
    for (int i = 0; i < T * D; i++) host_write(hx, (size_t)i, dt, rng_uniform(-1.0f, 1.0f));
    for (int i = 0; i < total * D; i++) host_write(hsy, (size_t)i, dt, rng_uniform(-1.0f, 1.0f));
    host_route(T, K, E, hidx, hoff_ref, hslot_ref);

    ace_buffer_t bidx = NULL, boff = NULL, bslot = NULL;
    ace_buffer_t bx = NULL, bw = NULL, bsx = NULL, bsw = NULL;
    ace_buffer_t bsy = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bidx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * D * dt->elem_size, &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(float), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * D * dt->elem_size, &bsx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(float), &bsw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * D * dt->elem_size, &bsy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * D * dt->elem_size, &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bidx, hidx, (size_t)total * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, (size_t)T * D * dt->elem_size) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, (size_t)total * sizeof(float)) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_moe_route(dev, T, K, E, bidx, boff, bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_gather(dev, dt->dtype, T, K, D,
                                          bx, bslot, bw, bsx, bsw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bslot, hslot, (size_t)total * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bsx, hsx, (size_t)total * D * dt->elem_size) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bsw, hsw, (size_t)total * sizeof(float)) == ACE_OK);

    int failed = 0;
    for (int pos = 0; pos < total && !failed; pos++) {
        if (hslot[pos] != hslot_ref[pos]) {
            ace_test_failf(__FILE__, __LINE__,
                           "gather slot_map mismatch (T=%d K=%d E=%d D=%d) [%d]",
                           T, K, E, D, pos);
            failed = 1;
            break;
        }
        int t = pos / K;
        int slot = hslot_ref[pos];
        if (fabsf(hsw[slot] - hw[pos]) > 1e-6f) {
            ace_test_failf(__FILE__, __LINE__,
                           "gather weight mismatch [pos=%d slot=%d]: got %g expect %g",
                           pos, slot, hsw[slot], hw[pos]);
            failed = 1;
            break;
        }
        for (int d = 0; d < D; d++) {
            float got = host_read(hsx, (size_t)slot * D + d, dt);
            float exp = host_read(hx, (size_t)t * D + d, dt);
            if (fabsf(got - exp) > dt->atol) {
                ace_test_failf(__FILE__, __LINE__,
                               "gather x mismatch (%s T=%d K=%d E=%d D=%d) "
                               "pos=%d slot=%d d=%d: got %g expect %g",
                               dt->name, T, K, E, D, pos, slot, d, got, exp);
                failed = 1;
                break;
            }
        }
    }

    if (!failed) {
        ACE_TEST_CHECK(ace_buffer_write(bsy, hsy,
                                        (size_t)total * D * dt->elem_size) == ACE_OK);
        ACE_TEST_CHECK(ace_builtin_moe_combine(dev, dt->dtype, T, K, D,
                                               bsy, bslot, bw, bout) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bout, hout, (size_t)T * D * dt->elem_size) == ACE_OK);
        for (int t = 0; t < T && !failed; t++) {
            for (int d = 0; d < D && !failed; d++) {
                float exp = 0.0f;
                for (int k = 0; k < K; k++) {
                    int pos = t * K + k;
                    int slot = hslot_ref[pos];
                    exp += hw[pos] * host_read(hsy, (size_t)slot * D + d, dt);
                }
                float got = host_read(hout, (size_t)t * D + d, dt);
                float tol = dt->atol + dt->rtol * fabsf(exp);
                if (!(fabsf(got - exp) <= tol)) {
                    ace_test_failf(__FILE__, __LINE__,
                                   "combine mismatch (%s T=%d K=%d E=%d D=%d) "
                                   "t=%d d=%d: got %g expect %g",
                                   dt->name, T, K, E, D, t, d, got, exp);
                    failed = 1;
                }
            }
        }
    }

    ace_buffer_free(bidx); ace_buffer_free(boff); ace_buffer_free(bslot);
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bsx);
    ace_buffer_free(bsw); ace_buffer_free(bsy); ace_buffer_free(bout);
    free(hidx); free(hw); free(hoff_ref); free(hslot_ref); free(hslot);
    free(hx); free(hsy); free(hsx); free(hout); free(hsw);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ---------------- INT8 GEMM ---------------- */

typedef struct {
    int dt;
    int M, N, K;
} gemm_case_t;

static gemm_case_t g_gemm_cases[] = {
    {0, 1, 8, 32},
    {0, 1, 7, 33},
    {0, 4, 16, 64},
    {0, 5, 33, 65},
    {0, 8, 128, 96},
    {0, 2, 129, 40},
    {1, 1, 7, 33},
    {1, 4, 16, 64},
    {2, 1, 7, 33},
    {2, 4, 16, 64},
};

static int run_gemm_i8_case(ace_device_t dev, void* user_data) {
    const gemm_case_t* c = (const gemm_case_t*)user_data;
    const dt_cfg_t* dt = &g_dts[c->dt];
    int M = c->M, N = c->N, K = c->K;
    int kw = (K + 3) / 4;
    int scw = (K + 31) / 32;

    unsigned char* hx = (unsigned char*)calloc((size_t)M * K, dt->elem_size);
    unsigned int* hw = (unsigned int*)calloc((size_t)N * kw, sizeof(unsigned int));
    float* hsc = (float*)calloc((size_t)N * scw, sizeof(float));
    unsigned char* hy = (unsigned char*)calloc((size_t)M * N, dt->elem_size);
    float* href = (float*)calloc((size_t)M * N, sizeof(float));
    if (!hx || !hw || !hsc || !hy || !href) {
        free(hx); free(hw); free(hsc); free(hy); free(href);
        return ACE_TEST_FAIL;
    }

    for (int i = 0; i < M * K; i++) host_write(hx, (size_t)i, dt, rng_uniform(-0.5f, 0.5f));
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < scw; b++)
            hsc[(size_t)n * scw + b] = 0.25f + (float)((n + b * 3) % 4) * 0.0625f;
        for (int k = 0; k < K; k++) {
            int q = (int)(rng_next() % 17u) - 8;
            unsigned int* word = &hw[(size_t)n * kw + (k >> 2)];
            *word |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
        }
    }
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                unsigned int word = hw[(size_t)n * kw + (k >> 2)];
                int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                if (q >= 128) q -= 256;
                float xv = host_read(hx, (size_t)m * K + k, dt);
                acc += (double)xv * (double)q * (double)hsc[(size_t)n * scw + (k >> 5)];
            }
            href[(size_t)m * N + n] = (float)acc;
        }
    }

    ace_buffer_t bx = NULL, bw = NULL, bsc = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * K * dt->elem_size, &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * kw * sizeof(unsigned int), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * scw * sizeof(float), &bsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * N * dt->elem_size, &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, (size_t)M * K * dt->elem_size) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw,
                                    (size_t)N * kw * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsc, hsc, (size_t)N * scw * sizeof(float)) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_gemm(dev, dt->dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_T,
                                    M, N, K, bx, NULL, bw, bsc, by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, (size_t)M * N * dt->elem_size) == ACE_OK);

    int failed = 0;
    for (int m = 0; m < M && !failed; m++) {
        for (int n = 0; n < N && !failed; n++) {
            float got = host_read(hy, (size_t)m * N + n, dt);
            float exp = href[(size_t)m * N + n];
            float tol = dt->atol + dt->rtol * fabsf(exp);
            if (!(fabsf(got - exp) <= tol)) {
                ace_test_failf(__FILE__, __LINE__,
                               "gemm_i8 mismatch (%s M=%d N=%d K=%d) [%d,%d]: "
                               "got %g expect %g (tol %g)",
                               dt->name, M, N, K, m, n, got, exp, tol);
                failed = 1;
            }
        }
    }

    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bsc); ace_buffer_free(by);
    free(hx); free(hw); free(hsc); free(hy); free(href);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ---------------- MoE 分组/变长 GEMM（builtin_moe_gemm, afmt=T） ---------------- */

typedef struct {
    int dt;          /* g_dts 下标 */
    int T, K, E;     /* token 数、每 token 专家数、专家数 */
    int N, KD, TM;   /* 输出维、隐藏维、tile 行数 */
} mgemm_case_t;

static const mgemm_case_t g_mgemm_cases[] = {
    {0, 4, 2, 4, 16, 32, 2},
    {0, 5, 3, 8, 7, 45, 4},
    {1, 3, 1, 1, 129, 64, 8},
    {2, 8, 4, 16, 33, 96, 3},
    /* v1.11.0 decode 快路径（decode 判定成立 + K % 32 == 0）：
     * 列内 lane 数按 scw 取 16/32/64 三档，再加一档每专家 1~2 行。 */
    {0, 8, 2, 64, 16, 64, 8},      /* scw = 2  -> LPC 16 */
    {1, 8, 2, 64, 8, 1024, 8},     /* scw = 32 -> LPC 32 */
    {2, 8, 2, 64, 8, 2048, 8},     /* scw = 64 -> LPC 64 */
    {0, 48, 2, 64, 8, 256, 8},     /* rows=96，每专家 1~2 行 */
    {0, 2, 2, 6, 24, 17, 1},
    /* v1.46.0 packed 的 128 行 tile（builtin_moe_gemm_t128_ext）：K % 64、N % 128、
     * TM > 8 才走这条，与 8 行几何的参考逐元素对上才算数。 */
    {1, 32, 4, 4, 256, 512, 128},
    {0, 96, 8, 8, 384, 768, 64},
};

static int run_moe_gemm_case(ace_device_t dev, void* user_data) {
    const mgemm_case_t* c = (const mgemm_case_t*)user_data;
    const dt_cfg_t* dt = &g_dts[c->dt];
    int T = c->T, K = c->K, E = c->E, N = c->N, KD = c->KD, TM = c->TM;
    int total = T * K;
    int cap = E + total / TM + 4;
    int kw = (KD + 3) / 4;
    int scw = (KD + 31) / 32;
    size_t es = dt->elem_size;

    int* hidx = (int*)malloc((size_t)total * sizeof(int));
    int* hoff = (int*)calloc((size_t)(E + 1), sizeof(int));
    int* hslot = (int*)calloc((size_t)total, sizeof(int));
    int* hte = (int*)calloc((size_t)cap, sizeof(int));
    int* htr = (int*)calloc((size_t)cap, sizeof(int));
    unsigned char* hx = (unsigned char*)calloc((size_t)T * KD, es);
    unsigned char* hsx = (unsigned char*)calloc((size_t)total * KD, es);
    unsigned char* hsy = (unsigned char*)calloc((size_t)total * N, es);
    unsigned char* hy = (unsigned char*)calloc((size_t)total * N, es);
    unsigned int* hw = (unsigned int*)calloc((size_t)E * N * kw, sizeof(unsigned int));
    float* hsc = (float*)calloc((size_t)E * N * scw, sizeof(float));
    float* href = (float*)calloc((size_t)total * N, sizeof(float));
    float* hmargin = (float*)calloc((size_t)total * N, sizeof(float));
    if (!hidx || !hoff || !hslot || !hte || !htr || !hx || !hsx || !hsy ||
        !hy || !hw || !hsc || !href || !hmargin) {
        free(hidx); free(hoff); free(hslot); free(hte); free(htr);
        free(hx); free(hsx); free(hsy); free(hy); free(hw); free(hsc); free(href);
        free(hmargin);
        return ACE_TEST_FAIL;
    }

    for (int i = 0; i < total; i++) hidx[i] = (int)(rng_next() % (uint32_t)E);
    host_route(T, K, E, hidx, hoff, hslot);
    int nt = host_tile_alloc(E, TM, hoff, hte, htr);

    for (int i = 0; i < T * KD; i++) host_write(hx, (size_t)i, dt, rng_uniform(-0.5f, 0.5f));
    for (int pos = 0; pos < total; pos++) {
        int t = pos / K;
        int slot = hslot[pos];
        for (int d = 0; d < KD; d++) {
            unsigned char* dst = hsx + ((size_t)slot * KD + d) * es;
            unsigned char* src = hx + ((size_t)t * KD + d) * es;
            memcpy(dst, src, es);
        }
    }
    for (int e = 0; e < E; e++) {
        for (int n = 0; n < N; n++) {
            size_t roww = (size_t)e * N + n;
            for (int b = 0; b < scw; b++)
                hsc[roww * scw + b] = 0.25f + (float)((e + n + b) % 4) * 0.0625f;
            for (int k = 0; k < KD; k++) {
                int q = (int)(rng_next() % 17u) - 8;
                hw[roww * kw + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
            }
        }
    }

    /* 主机参考：按 tile 覆盖每个分组槽位。
     * v1.8.8 起内核 afmt=T 路径对激活做 per-(row, 32 元素块) 对称 int8
     * 量化（amax/127，round-to-nearest，饱和 [-127,127]）后用 dp4a/sdot4
     * 做 int32 点积，因此参考实现采用相同的量化语义（见 ace_q8_ref）。 */
    for (int t = 0; t < nt; t++) {
        int e = hte[t];
        int row0 = htr[t];
        int row_end = row0 + TM;
        if (row_end > hoff[e + 1]) row_end = hoff[e + 1];
        for (int r = row0; r < row_end; r++) {
            for (int n = 0; n < N; n++) {
                size_t roww = (size_t)e * N + n;
                float acc = 0.0f;
                float maxterm = 0.0f;
                for (int kb = 0; kb < scw; kb++) {
                    int k0 = kb << 5;
                    int k1 = k0 + 32;
                    if (k1 > KD) k1 = KD;
                    float amax = 0.0f;
                    for (int k = k0; k < k1; k++) {
                        float v = host_read(hsx, (size_t)r * KD + k, dt);
                        float av = v < 0.0f ? -v : v;
                        if (av > amax) amax = av;
                    }
                    float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
                    float inv = 1.0f / scale;
                    int isum = 0;
                    for (int k = k0; k < k1; k++) {
                        unsigned int word = hw[roww * kw + (k >> 2)];
                        int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                        if (q >= 128) q -= 256;
                        float xv = host_read(hsx, (size_t)r * KD + k, dt) * inv;
                        int qx = (int)(xv >= 0.0f ? (xv + 0.5f) : (xv - 0.5f));
                        if (qx > 127) qx = 127;
                        if (qx < -127) qx = -127;
                        isum += qx * q;
                        /* 单个激活元素差 1 个量化级时对该和的贡献上界 */
                        float term = fabsf((float)(qx * q)) * scale * hsc[roww * scw + kb];
                        if (term > maxterm) maxterm = term;
                    }
                    acc += (float)isum * scale * hsc[roww * scw + kb];
                }
                href[(size_t)r * N + n] = acc;
                /* 参考容忍"最多 ALLOW 个激活元素各差 1 级"：内核与主机对
                 * amax/127 的倒数或舍入协作时，恰好落在 .5 边界上的元素会
                 * 翻一级（Vulkan/Intel/RADV 与主机差的就是这种，逐列差值约
                 * 0.4%，正好是一个 term 的量级）。真错（tile/权重选错）的偏差
                 * 远大于此，仍会被抓住。 */
                hmargin[(size_t)r * N + n] = (float)ACE_Q8_LSB_ALLOW * maxterm;
            }
        }
    }

    ace_buffer_t bidx = NULL, boff = NULL, bslot = NULL, bte = NULL, btr = NULL;
    ace_buffer_t bnt = NULL, bsx = NULL, bw = NULL, bsc = NULL, bsy = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bidx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &bte) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &btr) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bnt) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * KD * es, &bsx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * kw * sizeof(unsigned int), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * scw * sizeof(float), &bsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * N * es, &bsy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bidx, hidx, (size_t)total * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsx, hsx, (size_t)total * KD * es) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw,
                                    (size_t)E * N * kw * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsc, hsc,
                                    (size_t)E * N * scw * sizeof(float)) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_moe_route(dev, T, K, E, bidx, boff, bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_tile_alloc(dev, E, TM, boff, bte, btr, bnt) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_gemm(dev, dt->dtype, ACE_DTYPE_Q8_PACKED,
                                        ACE_ACT_FMT_T, E, N, KD, TM, cap,
                                        bte, btr, boff, bnt, bsx, NULL, bw, bsc, bsy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bsy, hy, (size_t)total * N * es) == ACE_OK);

    int failed = 0, nbad = 0;
    float worst = 0.0f;
    int wr = -1, wn = -1;
    for (int r = 0; r < total; r++) {
        for (int n = 0; n < N; n++) {
            float got = host_read(hy, (size_t)r * N + n, dt);
            float exp = href[(size_t)r * N + n];
            float tol = dt->atol + dt->rtol * fabsf(exp)
                        + hmargin[(size_t)r * N + n];
            int ok = fabsf(got - exp) <= tol;
            if (!ok) {
                nbad++;
                float rel = fabsf(got - exp) / (fabsf(exp) + 1e-30f);
                if (rel > worst) { worst = rel; wr = r; wn = n; }
                if (nbad <= 8)
                    printf("       bad [%d,%d]: got %g expect %g (tol %g)\n", r, n,
                           (double)got, (double)exp, (double)tol);
                if (!failed) {
                    ace_test_failf(__FILE__, __LINE__,
                                   "moe_gemm_i8 mismatch (%s E=%d N=%d K=%d TM=%d) [%d,%d]: "
                                   "got %g expect %g (tol %g)",
                                   dt->name, E, N, KD, TM, r, n, got, exp, tol);
                    failed = 1;
                }
            }
        }
    }
    /* 超差项数 + 最大相对误差：区分"个别格子错"（几何/tile 划错）与
     * "整体小幅偏差"（量化语义或精度不同）。 */
    if (nbad)
        printf("       moe_gemm_i8 %s E=%d N=%d K=%d TM=%d: %d/%d 项超差，"
               "最大相对误差 %.3g%% @[%d,%d]\n",
               dt->name, E, N, KD, TM, nbad, total * N, (double)worst * 100.0, wr, wn);
    if (nbad && getenv("ACE_TEST_DUMP")) {
        for (int r = 0; r < total; r++) {
            int badn = 0;
            for (int n = 0; n < N; n++) {
                float got = host_read(hy, (size_t)r * N + n, dt);
                float exp = href[(size_t)r * N + n];
                if (fabsf(got - exp) > dt->atol + dt->rtol * fabsf(exp)) badn++;
            }
            if (!badn) continue;
            int te = -1, tr = -1;
            for (int t = 0; t < nt; t++) {
                int re = htr[t] + TM;
                if (re > hoff[hte[t] + 1]) re = hoff[hte[t] + 1];
                if (r >= htr[t] && r < re) { te = hte[t]; tr = htr[t]; }
            }
            printf("       row %d bad in %d/%d cols, expert %d row0 %d (nt=%d)\n",
                   r, badn, N, te, tr, nt);
        }
    }

    ace_buffer_free(bidx); ace_buffer_free(boff); ace_buffer_free(bslot);
    ace_buffer_free(bte); ace_buffer_free(btr); ace_buffer_free(bnt);
    ace_buffer_free(bsx); ace_buffer_free(bw); ace_buffer_free(bsc); ace_buffer_free(bsy);
    free(hidx); free(hoff); free(hslot); free(hte); free(htr);
    free(hx); free(hsx); free(hsy); free(hy); free(hw); free(hsc); free(href);
    free(hmargin);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ---------------- MoE 分组/变长量化激活 GEMM（builtin_moe_gemm, afmt=INT8） ---------------- */

static int run_moe_gemm_a8_case(ace_device_t dev, void* user_data) {
    const mgemm_case_t* c = (const mgemm_case_t*)user_data;
    const dt_cfg_t* dt = &g_dts[c->dt];
    int T = c->T, K = c->K, E = c->E, N = c->N, KD = c->KD, TM = c->TM;
    int total = T * K;
    int cap = E + total / TM + 4;
    int kw = (KD + 3) / 4;
    int scw = (KD + 31) / 32;
    size_t es = dt->elem_size;

    int* hidx = (int*)malloc((size_t)total * sizeof(int));
    int* hoff = (int*)calloc((size_t)(E + 1), sizeof(int));
    int* hslot = (int*)calloc((size_t)total, sizeof(int));
    int* hte = (int*)calloc((size_t)cap, sizeof(int));
    int* htr = (int*)calloc((size_t)cap, sizeof(int));
    signed char* hsxq = (signed char*)calloc((size_t)total * KD, 1);
    float* hsxsc = (float*)calloc((size_t)total * scw, sizeof(float));
    unsigned char* hsy = (unsigned char*)calloc((size_t)total * N, es);
    unsigned char* hy = (unsigned char*)calloc((size_t)total * N, es);
    unsigned int* hw = (unsigned int*)calloc((size_t)E * N * kw, sizeof(unsigned int));
    float* hsc = (float*)calloc((size_t)E * N * scw, sizeof(float));
    float* href = (float*)calloc((size_t)total * N, sizeof(float));
    if (!hidx || !hoff || !hslot || !hte || !htr || !hsxq || !hsxsc || !hsy ||
        !hy || !hw || !hsc || !href) {
        free(hidx); free(hoff); free(hslot); free(hte); free(htr);
        free(hsxq); free(hsxsc); free(hsy); free(hy); free(hw); free(hsc); free(href);
        return ACE_TEST_FAIL;
    }

    for (int i = 0; i < total; i++) hidx[i] = (int)(rng_next() % (uint32_t)E);
    host_route(T, K, E, hidx, hoff, hslot);
    int nt = host_tile_alloc(E, TM, hoff, hte, htr);

    for (int r = 0; r < total; r++) {
        for (int k = 0; k < KD; k++)
            hsxq[(size_t)r * KD + k] = (signed char)((int)(rng_next() % 17u) - 8);
        for (int b = 0; b < scw; b++)
            hsxsc[(size_t)r * scw + b] = 0.25f + (float)((r + b) & 3) * 0.0625f;
    }
    for (int e = 0; e < E; e++) {
        for (int n = 0; n < N; n++) {
            size_t roww = (size_t)e * N + n;
            for (int b = 0; b < scw; b++)
                hsc[roww * scw + b] = 0.25f + (float)((e + n + b) % 4) * 0.0625f;
            for (int k = 0; k < KD; k++) {
                int q = (int)(rng_next() % 17u) - 8;
                hw[roww * kw + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
            }
        }
    }

    for (int t = 0; t < nt; t++) {
        int e = hte[t];
        int row0 = htr[t];
        int row_end = row0 + TM;
        if (row_end > hoff[e + 1]) row_end = hoff[e + 1];
        for (int r = row0; r < row_end; r++) {
            for (int n = 0; n < N; n++) {
                size_t roww = (size_t)e * N + n;
                double acc = 0.0;
                for (int kb = 0; kb < scw; kb++) {
                    int k0 = kb << 5, k1 = k0 + 32;
                    if (k1 > KD) k1 = KD;
                    int isum = 0;
                    for (int k = k0; k < k1; k++) {
                        unsigned int word = hw[roww * kw + (k >> 2)];
                        int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                        if (q >= 128) q -= 256;
                        isum += (int)hsxq[(size_t)r * KD + k] * q;
                    }
                    acc += (double)isum * (double)hsxsc[(size_t)r * scw + kb] *
                           (double)hsc[roww * scw + kb];
                }
                href[(size_t)r * N + n] = (float)acc;
            }
        }
    }

    ace_buffer_t bidx = NULL, boff = NULL, bslot = NULL, bte = NULL, btr = NULL;
    ace_buffer_t bnt = NULL, bsxq = NULL, bsxsc = NULL, bw = NULL, bsc = NULL, bsy = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bidx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &bte) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &btr) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bnt) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * KD, &bsxq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * scw * sizeof(float), &bsxsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * kw * sizeof(unsigned int), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * scw * sizeof(float), &bsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * N * es, &bsy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bidx, hidx, (size_t)total * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsxq, hsxq, (size_t)total * KD) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsxsc, hsxsc,
                                    (size_t)total * scw * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw,
                                    (size_t)E * N * kw * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsc, hsc,
                                    (size_t)E * N * scw * sizeof(float)) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_moe_route(dev, T, K, E, bidx, boff, bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_tile_alloc(dev, E, TM, boff, bte, btr, bnt) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_gemm(dev, dt->dtype, ACE_DTYPE_Q8_PACKED,
                                        ACE_ACT_FMT_INT8, E, N, KD, TM, cap,
                                        bte, btr, boff, bnt, bsxq, bsxsc,
                                        bw, bsc, bsy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bsy, hy, (size_t)total * N * es) == ACE_OK);

    int failed = 0;
    for (int r = 0; r < total && !failed; r++) {
        for (int n = 0; n < N && !failed; n++) {
            float got = host_read(hy, (size_t)r * N + n, dt);
            float exp = href[(size_t)r * N + n];
            float tol = dt->atol + dt->rtol * fabsf(exp);
            if (!(fabsf(got - exp) <= tol)) {
                ace_test_failf(__FILE__, __LINE__,
                               "moe_gemm_a8 mismatch (%s E=%d N=%d K=%d TM=%d) [%d,%d]: "
                               "got %g expect %g (tol %g)",
                               dt->name, E, N, KD, TM, r, n, got, exp, tol);
                failed = 1;
            }
        }
    }

    ace_buffer_free(bidx); ace_buffer_free(boff); ace_buffer_free(bslot);
    ace_buffer_free(bte); ace_buffer_free(btr); ace_buffer_free(bnt);
    ace_buffer_free(bsxq); ace_buffer_free(bsxsc); ace_buffer_free(bw);
    ace_buffer_free(bsc); ace_buffer_free(bsy);
    free(hidx); free(hoff); free(hslot); free(hte); free(htr);
    free(hsxq); free(hsxsc); free(hsy); free(hy); free(hw); free(hsc); free(href);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ---------------- 量化激活 GEMM（builtin_gemm, afmt=INT8） ---------------- */

typedef struct {
    int dt;
    int M, N, K;
} a8_case_t;

static const a8_case_t g_a8_cases[] = {
    {0, 1, 16, 32},
    {0, 4, 7, 45},
    {1, 3, 129, 64},
    {2, 5, 33, 96},
    {0, 8, 64, 17},
};

static int run_gemm_i8_a8_case(ace_device_t dev, void* user_data) {
    const a8_case_t* c = (const a8_case_t*)user_data;
    const dt_cfg_t* dt = &g_dts[c->dt];
    int M = c->M, N = c->N, K = c->K;
    int kw = (K + 3) / 4;
    int scw = (K + 31) / 32;
    size_t es = dt->elem_size;

    signed char* hxq = (signed char*)malloc((size_t)M * K);
    float* hxsc = (float*)malloc((size_t)M * scw * sizeof(float));
    unsigned int* hw = (unsigned int*)calloc((size_t)N * kw, sizeof(unsigned int));
    float* hsc = (float*)malloc((size_t)N * scw * sizeof(float));
    unsigned char* hy = (unsigned char*)calloc((size_t)M * N, es);
    float* href = (float*)calloc((size_t)M * N, sizeof(float));
    if (!hxq || !hxsc || !hw || !hsc || !hy || !href) {
        free(hxq); free(hxsc); free(hw); free(hsc); free(hy); free(href);
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < M * K; i++) hxq[i] = (signed char)((int)(rng_next() % 17u) - 8);
    for (int i = 0; i < M * scw; i++) hxsc[i] = 0.01f + rng_uniform(0.0f, 0.25f);
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < scw; b++)
            hsc[(size_t)n * scw + b] = 0.25f + (float)((n + b) % 4) * 0.0625f;
        for (int k = 0; k < K; k++) {
            int q = (int)(rng_next() % 17u) - 8;
            hw[(size_t)n * kw + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
        }
    }
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int kb = 0; kb < scw; kb++) {
                int k0 = kb << 5;
                int k1 = k0 + 32;
                if (k1 > K) k1 = K;
                int isum = 0;
                for (int k = k0; k < k1; k++) {
                    unsigned int word = hw[(size_t)n * kw + (k >> 2)];
                    int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                    if (q >= 128) q -= 256;
                    isum += (int)hxq[(size_t)m * K + k] * q;
                }
                acc += (double)isum * (double)hxsc[(size_t)m * scw + kb] *
                       (double)hsc[(size_t)n * scw + kb];
            }
            href[(size_t)m * N + n] = (float)acc;
        }
    }

    ace_buffer_t bxq = NULL, bxsc = NULL, bw = NULL, bsc = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * K, &bxq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * scw * sizeof(float), &bxsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * kw * sizeof(unsigned int), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * scw * sizeof(float), &bsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * N * es, &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxq, hxq, (size_t)M * K) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxsc, hxsc, (size_t)M * scw * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw,
                                    (size_t)N * kw * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsc, hsc, (size_t)N * scw * sizeof(float)) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_gemm(dev, dt->dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_INT8,
                                    M, N, K, bxq, bxsc, bw, bsc, by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, (size_t)M * N * es) == ACE_OK);

    int failed = 0;
    for (int m = 0; m < M && !failed; m++) {
        for (int n = 0; n < N && !failed; n++) {
            float got = host_read(hy, (size_t)m * N + n, dt);
            float exp = href[(size_t)m * N + n];
            float tol = dt->atol + dt->rtol * fabsf(exp);
            if (!(fabsf(got - exp) <= tol)) {
                ace_test_failf(__FILE__, __LINE__,
                               "gemm_i8_a8 mismatch (%s M=%d N=%d K=%d) [%d,%d]: "
                               "got %g expect %g (tol %g)",
                               dt->name, M, N, K, m, n, got, exp, tol);
                failed = 1;
            }
        }
    }

    ace_buffer_free(bxq); ace_buffer_free(bxsc); ace_buffer_free(bw);
    ace_buffer_free(bsc); ace_buffer_free(by);
    free(hxq); free(hxsc); free(hw); free(hsc); free(hy); free(href);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ---------------- 端到端：topk -> route -> gather -> combine ---------------- */

static int run_moe_e2e(ace_device_t dev, void* user_data) {
    (void)user_data;
    const int T = 4, K = 2, E = 8, D = 32;
    int total = T * K;

    float* hlog = (float*)malloc((size_t)T * E * sizeof(float));
    float* hx = (float*)malloc((size_t)T * D * sizeof(float));
    int* hidx = (int*)calloc((size_t)total, sizeof(int));
    float* hw = (float*)calloc((size_t)total, sizeof(float));
    int* hoff = (int*)calloc((size_t)(E + 1), sizeof(int));
    int* hslot = (int*)calloc((size_t)total, sizeof(int));
    float* hout = (float*)calloc((size_t)T * D, sizeof(float));
    if (!hlog || !hx || !hidx || !hw || !hoff || !hslot || !hout) {
        free(hlog); free(hx); free(hidx); free(hw); free(hoff); free(hslot); free(hout);
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < T * E; i++) hlog[i] = rng_uniform(-3.0f, 3.0f);
    for (int i = 0; i < T * D; i++) hx[i] = rng_uniform(-1.0f, 1.0f);

    ace_buffer_t blog = NULL, bidx = NULL, bw = NULL, boff = NULL, bslot = NULL;
    ace_buffer_t bx = NULL, bsx = NULL, bsw = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * E * sizeof(float), &blog) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bidx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(float), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * D * sizeof(float), &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * D * sizeof(float), &bsx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(float), &bsw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * D * sizeof(float), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(blog, hlog, (size_t)T * E * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, (size_t)T * D * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_topk_softmax(dev, T, E, K, 1, blog, bidx, bw) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_route(dev, T, K, E, bidx, boff, bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_gather(dev, ACE_DTYPE_FLOAT32, T, K, D,
                                          bx, bslot, bw, bsx, bsw) == ACE_OK);
    /* 专家恒等变换：sorted_y = sorted_x（gather 输出直接作为 combine 输入）。 */
    ACE_TEST_CHECK(ace_builtin_moe_combine(dev, ACE_DTYPE_FLOAT32, T, K, D,
                                           bsx, bslot, bw, bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, hout, (size_t)T * D * sizeof(float)) == ACE_OK);

    int failed = 0;
    /* 权重归一化后 sum_k w = 1，专家恒等时 combine 输出应等于 x。 */
    for (int i = 0; i < T * D && !failed; i++) {
        float tol = 1e-3f + 1e-3f * fabsf(hx[i]);
        if (!(fabsf(hout[i] - hx[i]) <= tol)) {
            ace_test_failf(__FILE__, __LINE__,
                           "moe e2e mismatch [%d]: got %g expect %g", i, hout[i], hx[i]);
            failed = 1;
        }
    }

    ace_buffer_free(blog); ace_buffer_free(bidx); ace_buffer_free(bw);
    ace_buffer_free(boff); ace_buffer_free(bslot); ace_buffer_free(bx);
    ace_buffer_free(bsx); ace_buffer_free(bsw); ace_buffer_free(bout);
    free(hlog); free(hx); free(hidx); free(hw); free(hoff); free(hslot); free(hout);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ---------------- 异步流：route/gather/combine/gemm_i8 ---------------- */

static int run_async_moe_ops(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_stream_t stream = NULL;
    ace_error_t rc = ace_stream_create(dev, &stream);
    if (rc == ACE_ERROR_NOT_SUPPORTED) return ACE_TEST_PASS;
    ACE_TEST_CHECK_MSG(rc == ACE_OK && stream != NULL, "ace_stream_create rc=%d", (int)rc);

    const int T = 4, K = 2, E = 8, D = 16;
    const int M = 2, N = 8, K2 = 32;
    int total = T * K;
    int kw = (K2 + 3) / 4;
    int scw = (K2 + 31) / 32;

    int* hidx = (int*)malloc((size_t)total * sizeof(int));
    float* hw = (float*)malloc((size_t)total * sizeof(float));
    float* hx = (float*)malloc((size_t)T * D * sizeof(float));
    float* hsy = (float*)malloc((size_t)total * D * sizeof(float));
    float* hout = (float*)calloc((size_t)T * D, sizeof(float));
    float* hgx = (float*)malloc((size_t)M * K2 * sizeof(float));
    unsigned int* hgw = (unsigned int*)calloc((size_t)N * kw, sizeof(unsigned int));
    float* hgsc = (float*)malloc((size_t)N * scw * sizeof(float));
    float* hgy = (float*)calloc((size_t)M * N, sizeof(float));
    if (!hidx || !hw || !hx || !hsy || !hout || !hgx || !hgw || !hgsc || !hgy) {
        free(hidx); free(hw); free(hx); free(hsy); free(hout);
        free(hgx); free(hgw); free(hgsc); free(hgy);
        ace_stream_destroy(stream);
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < total; i++) {
        hidx[i] = (int)(rng_next() % (uint32_t)E);
        hw[i] = rng_uniform(-1.0f, 1.0f);
    }
    for (int i = 0; i < T * D; i++) hx[i] = rng_uniform(-1.0f, 1.0f);
    for (int i = 0; i < total * D; i++) hsy[i] = rng_uniform(-1.0f, 1.0f);
    for (int i = 0; i < M * K2; i++) hgx[i] = rng_uniform(-0.5f, 0.5f);
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < scw; b++) hgsc[n * scw + b] = 0.25f + 0.0625f * (float)(b & 3);
        for (int k = 0; k < K2; k++) {
            int q = (int)(rng_next() % 17u) - 8;
            hgw[n * kw + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
        }
    }
    int hoff_ref[9];
    int hslot_ref[8];
    host_route(T, K, E, hidx, hoff_ref, hslot_ref);

    ace_buffer_t bidx = NULL, boff = NULL, bslot = NULL, bx = NULL, bw = NULL;
    ace_buffer_t bsx = NULL, bsw = NULL, bsy = NULL, bout = NULL;
    ace_buffer_t bgx = NULL, bgw = NULL, bgsc = NULL, bgy = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bidx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * D * sizeof(float), &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(float), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * D * sizeof(float), &bsx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(float), &bsw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * D * sizeof(float), &bsy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)T * D * sizeof(float), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * K2 * sizeof(float), &bgx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * kw * sizeof(unsigned int), &bgw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)N * scw * sizeof(float), &bgsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * N * sizeof(float), &bgy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bidx, hidx, (size_t)total * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, (size_t)T * D * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, (size_t)total * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsy, hsy, (size_t)total * D * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bgx, hgx, (size_t)M * K2 * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bgw, hgw,
                                    (size_t)N * kw * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bgsc, hgsc, (size_t)N * scw * sizeof(float)) == ACE_OK);

    /* 同一 stream 上依次提交：route -> gather -> combine，以及 gemm_i8。 */
    ACE_TEST_CHECK(ace_builtin_moe_route_async(dev, T, K, E, bidx, boff, bslot,
                                               stream) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_gather_async(dev, ACE_DTYPE_FLOAT32, T, K, D,
                                                bx, bslot, bw, bsx, bsw, stream) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_combine_async(dev, ACE_DTYPE_FLOAT32, T, K, D,
                                                 bsy, bslot, bw, bout, stream) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_gemm_async(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_PACKED,
                                          ACE_ACT_FMT_T, M, N, K2,
                                          bgx, NULL, bgw, bgsc, bgy, stream) == ACE_OK);
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);

    ACE_TEST_CHECK(ace_buffer_read(bout, hout, (size_t)T * D * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bgy, hgy, (size_t)M * N * sizeof(float)) == ACE_OK);

    int failed = 0;
    for (int t = 0; t < T && !failed; t++) {
        for (int d = 0; d < D && !failed; d++) {
            float exp = 0.0f;
            for (int k = 0; k < K; k++) {
                int pos = t * K + k;
                exp += hw[pos] * hsy[hslot_ref[pos] * D + d];
            }
            float got = hout[t * D + d];
            if (!(fabsf(got - exp) <= 1e-4f + 1e-4f * fabsf(exp))) {
                ace_test_failf(__FILE__, __LINE__,
                               "async combine mismatch t=%d d=%d: got %g expect %g",
                               t, d, got, exp);
                failed = 1;
            }
        }
    }
    for (int m = 0; m < M && !failed; m++) {
        for (int n = 0; n < N && !failed; n++) {
            double exp = 0.0;
            for (int k = 0; k < K2; k++) {
                unsigned int word = hgw[n * kw + (k >> 2)];
                int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                if (q >= 128) q -= 256;
                exp += (double)hgx[m * K2 + k] * (double)q * (double)hgsc[n * scw + (k >> 5)];
            }
            float got = hgy[m * N + n];
            float tol = 1e-4f + 1e-4f * fabsf((float)exp);
            if (!(fabsf(got - (float)exp) <= tol)) {
                ace_test_failf(__FILE__, __LINE__,
                               "async gemm_i8 mismatch [%d,%d]: got %g expect %g",
                               m, n, got, (float)exp);
                failed = 1;
            }
        }
    }

    ace_buffer_free(bidx); ace_buffer_free(boff); ace_buffer_free(bslot);
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bsx);
    ace_buffer_free(bsw); ace_buffer_free(bsy); ace_buffer_free(bout);
    ace_buffer_free(bgx); ace_buffer_free(bgw); ace_buffer_free(bgsc);
    ace_buffer_free(bgy);
    free(hidx); free(hw); free(hx); free(hsy); free(hout);
    free(hgx); free(hgw); free(hgsc); free(hgy);
    ace_stream_destroy(stream);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ---------------- 异步流：moe_gemm / gemm(a8) ---------------- */

static int run_async_moe_gemm(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_stream_t stream = NULL;
    ace_error_t rc = ace_stream_create(dev, &stream);
    if (rc == ACE_ERROR_NOT_SUPPORTED) return ACE_TEST_PASS;
    ACE_TEST_CHECK_MSG(rc == ACE_OK && stream != NULL, "ace_stream_create rc=%d", (int)rc);

    const int T = 3, K = 2, E = 4, N = 8, KD = 32, TM = 2;
    const int M = 2, N2 = 8, K2 = 32;
    int total = T * K;
    int cap = E + total / TM + 4;
    int kw = KD / 4, scw = 1;
    int kw2 = K2 / 4, scw2 = 1;

    int* hidx = (int*)malloc((size_t)total * sizeof(int));
    int* hoff = (int*)calloc((size_t)(E + 1), sizeof(int));
    int* hslot = (int*)calloc((size_t)total, sizeof(int));
    int* hte = (int*)calloc((size_t)cap, sizeof(int));
    int* htr = (int*)calloc((size_t)cap, sizeof(int));
    float* hsx = (float*)malloc((size_t)total * KD * sizeof(float));
    float* hsy = (float*)calloc((size_t)total * N, sizeof(float));
    float* hy = (float*)calloc((size_t)total * N, sizeof(float));
    unsigned int* hw = (unsigned int*)calloc((size_t)E * N * kw, sizeof(unsigned int));
    float* hsc = (float*)calloc((size_t)E * N * scw, sizeof(float));
    float* href = (float*)calloc((size_t)total * N, sizeof(float));
    signed char* hxq = (signed char*)malloc((size_t)M * K2);
    float* hxsc = (float*)malloc((size_t)M * scw2 * sizeof(float));
    float* hgy = (float*)calloc((size_t)M * N2, sizeof(float));
    float* hgy_ref = (float*)calloc((size_t)M * N2, sizeof(float));
    if (!hidx || !hoff || !hslot || !hte || !htr || !hsx || !hsy || !hy ||
        !hw || !hsc || !href || !hxq || !hxsc || !hgy || !hgy_ref) {
        free(hidx); free(hoff); free(hslot); free(hte); free(htr);
        free(hsx); free(hsy); free(hy); free(hw); free(hsc); free(href);
        free(hxq); free(hxsc); free(hgy); free(hgy_ref);
        ace_stream_destroy(stream);
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < total; i++) hidx[i] = (int)(rng_next() % (uint32_t)E);
    host_route(T, K, E, hidx, hoff, hslot);
    int nt = host_tile_alloc(E, TM, hoff, hte, htr);
    for (int i = 0; i < total * KD; i++) hsx[i] = rng_uniform(-0.5f, 0.5f);
    for (int e = 0; e < E; e++) {
        for (int n = 0; n < N; n++) {
            size_t roww = (size_t)e * N + n;
            hsc[roww * scw] = 0.25f + 0.0625f * (float)((e + n) & 3);
            for (int k = 0; k < KD; k++) {
                int q = (int)(rng_next() % 17u) - 8;
                hw[roww * kw + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
            }
        }
    }
    for (int t = 0; t < nt; t++) {
        int e = hte[t], row0 = htr[t];
        int row_end = row0 + TM;
        if (row_end > hoff[e + 1]) row_end = hoff[e + 1];
        for (int r = row0; r < row_end; r++) {
            for (int n = 0; n < N; n++) {
                size_t roww = (size_t)e * N + n;
                /* v1.8.8：与内核一致的 per-(row, 32 块) 对称 int8 量化参考 */
                float acc = 0.0f;
                for (int kb = 0; kb < scw; kb++) {
                    int k0 = kb << 5;
                    int k1 = k0 + 32;
                    if (k1 > KD) k1 = KD;
                    float amax = 0.0f;
                    for (int k = k0; k < k1; k++) {
                        float v = hsx[(size_t)r * KD + k];
                        float av = v < 0.0f ? -v : v;
                        if (av > amax) amax = av;
                    }
                    float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
                    float inv = 1.0f / scale;
                    int isum = 0;
                    for (int k = k0; k < k1; k++) {
                        unsigned int word = hw[roww * kw + (k >> 2)];
                        int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                        if (q >= 128) q -= 256;
                        float xv = hsx[(size_t)r * KD + k] * inv;
                        int qx = (int)(xv >= 0.0f ? (xv + 0.5f) : (xv - 0.5f));
                        if (qx > 127) qx = 127;
                        if (qx < -127) qx = -127;
                        isum += qx * q;
                    }
                    acc += (float)isum * scale * hsc[roww * scw + kb];
                }
                href[(size_t)r * N + n] = acc;
            }
        }
    }
    for (int i = 0; i < M * K2; i++) hxq[i] = (signed char)((int)(rng_next() % 17u) - 8);
    for (int i = 0; i < M * scw2; i++) hxsc[i] = 0.05f + rng_uniform(0.0f, 0.2f);
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N2; n++) {
            size_t roww = (size_t)n;   /* 复用专家 0 的权重矩阵布局 [N, kw] */
            double acc = 0.0;
            for (int kb = 0; kb < scw2; kb++) {
                int k0 = kb << 5, k1 = k0 + 32;
                if (k1 > K2) k1 = K2;
                int isum = 0;
                for (int k = k0; k < k1; k++) {
                    unsigned int word = hw[roww * kw + (k >> 2)];
                    int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
                    if (q >= 128) q -= 256;
                    isum += (int)hxq[(size_t)m * K2 + k] * q;
                }
                acc += (double)isum * hxsc[(size_t)m * scw2 + kb] * hsc[roww * scw + kb];
            }
            hgy_ref[(size_t)m * N2 + n] = (float)acc;
        }
    }

    ace_buffer_t bidx = NULL, boff = NULL, bslot = NULL, bte = NULL, btr = NULL;
    ace_buffer_t bnt = NULL, bsx = NULL, bw = NULL, bsc = NULL, bsy = NULL;
    ace_buffer_t bxq = NULL, bxsc = NULL, bgy = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bidx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * sizeof(int), &bslot) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &bte) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &btr) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bnt) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * KD * sizeof(float), &bsx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * kw * sizeof(unsigned int), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)E * N * scw * sizeof(float), &bsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)total * N * sizeof(float), &bsy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * K2, &bxq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * scw2 * sizeof(float), &bxsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * N2 * sizeof(float), &bgy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bidx, hidx, (size_t)total * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsx, hsx, (size_t)total * KD * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw,
                                    (size_t)E * N * kw * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsc, hsc,
                                    (size_t)E * N * scw * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxq, hxq, (size_t)M * K2) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxsc, hxsc, (size_t)M * scw2 * sizeof(float)) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_moe_route_async(dev, T, K, E, bidx, boff, bslot,
                                               stream) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_tile_alloc_async(dev, E, TM, boff, bte, btr, bnt,
                                                    stream) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_gemm_async(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_PACKED,
                                              ACE_ACT_FMT_T, E, N, KD, TM, cap,
                                              bte, btr, boff, bnt, bsx, NULL, bw, bsc, bsy,
                                              stream) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_gemm_async(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_PACKED,
                                          ACE_ACT_FMT_INT8, M, N2, K2,
                                          bxq, bxsc, bw, bsc, bgy, stream) == ACE_OK);
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bsy, hy, (size_t)total * N * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bgy, hgy, (size_t)M * N2 * sizeof(float)) == ACE_OK);

    int failed = 0;
    for (int i = 0; i < total * N && !failed; i++) {
        float tol = 1e-4f + 1e-4f * fabsf(href[i]);
        if (!(fabsf(hy[i] - href[i]) <= tol)) {
            ace_test_failf(__FILE__, __LINE__,
                           "async moe_gemm_i8 mismatch [%d]: got %g expect %g",
                           i, hy[i], href[i]);
            failed = 1;
        }
    }
    for (int i = 0; i < M * N2 && !failed; i++) {
        float tol = 1e-4f + 1e-4f * fabsf(hgy_ref[i]);
        if (!(fabsf(hgy[i] - hgy_ref[i]) <= tol)) {
            ace_test_failf(__FILE__, __LINE__,
                           "async gemm_i8_a8 mismatch [%d]: got %g expect %g",
                           i, hgy[i], hgy_ref[i]);
            failed = 1;
        }
    }

    ace_buffer_free(bidx); ace_buffer_free(boff); ace_buffer_free(bslot);
    ace_buffer_free(bte); ace_buffer_free(btr); ace_buffer_free(bnt);
    ace_buffer_free(bsx); ace_buffer_free(bw); ace_buffer_free(bsc);
    ace_buffer_free(bsy); ace_buffer_free(bxq); ace_buffer_free(bxsc);
    ace_buffer_free(bgy);
    free(hidx); free(hoff); free(hslot); free(hte); free(htr);
    free(hsx); free(hsy); free(hy); free(hw); free(hsc); free(href);
    free(hxq); free(hxsc); free(hgy); free(hgy_ref);
    ace_stream_destroy(stream);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* ============================================================================
 * 原始块表项（Q4_K 144 B / Q5_K 176 B，都是 256 值一块）的 CPU 参考对拍
 * （docs/WEIGHT_LAYOUT_SPEC.md §2.1、KERNEL_BENCH §8.2）
 *
 * 权重按 GGUF 的块布局造（d/dmin 为有限 fp16、6 位 sc/mn、4/5 位码），
 * 参考值 = 把块反量化成 float 之后、用同一份 int8 激活（码 × 每 32 值缩放）做的
 * 点积。内核里每一步都是整数（dp4a 的 Σqa、mul24 的 ×sc），只有每 32 值一次的
 * float fma，所以容差取"反量化误差 + float 累加"，不是零。
 * 同一份反量化矩阵再按 32 值对称量化成 Q8_PACKED 跑一遍：原始块与它的结果必须
 * **不逐位相等**（块的量化格点不同），两个都在参考值附近。
 * ============================================================================ */
typedef struct {
    const char* name;    /* "Q4_K" / "Q5_K"，只用于失败信息 */
    ace_dtype_t fmt;
    int blk;             /* 块字节数（144 / 176） */
    int E, N, K, TM, cap;
    const int* counts;   /* 每个专家的行数 */
} kq_case_t;

static const int g_kq_counts[4] = {100, 60, 60, 40};
static const kq_case_t g_kq_cases[4] = {
    {"Q4_K", ACE_DTYPE_Q4_K, 144, 4, 128, 512, 128, 8, g_kq_counts},
    {"Q5_K", ACE_DTYPE_Q5_K, 176, 4, 128, 512, 128, 8, g_kq_counts},
    {"IQ4_XS", ACE_DTYPE_IQ4_XS, 136, 4, 128, 512, 128, 8, g_kq_counts},
    {"Q6_K", ACE_DTYPE_Q6_K, 210, 4, 128, 512, 128, 8, g_kq_counts},
};

static float h_half_to_float(unsigned short h) {   /* fp16 -> fp32（含次正规） */
    const int sign = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v;
    if (e == 0) v = (float)m * (1.0f / 16777216.0f);
    else if (e == 31) v = (m ? NAN : INFINITY);
    else v = (float)(m + 1024) * powf(2.0f, (float)(e - 25));
    return sign ? -v : v;
}

/* 造一个原始块：d/dmin 固定（0.005 / 0.004 附近），6 位 sc/mn 与码由 LCG 填。
 * Q5_K 的 qh（16..47）填满 8 个高位面，qs 在 48..175；Q4_K 的 qs 在 16..143；
 * IQ4_XS 是 d(2) + scales_h(2) + scales_l(4) + 8 个 16 字节的码。 */
static void h_make_kq_block(ace_dtype_t fmt, unsigned char* p, unsigned int* r) {
    if (fmt == ACE_DTYPE_IQ4_XS) {
        p[0] = 0x1f; p[1] = 0x1d;                            /* d ≈ 0.005 */
        for (int i = 0; i < 6; i++) {                        /* scales_h、scales_l */
            *r = *r * 1664525u + 1013904223u;
            p[2 + i] = (unsigned char)((*r >> 16) & 0xFFu);
        }
        for (int i = 0; i < 128; i++) {                      /* 4 位码本下标 */
            *r = *r * 1664525u + 1013904223u;
            p[8 + i] = (unsigned char)((*r >> 16) & 0xFFu);
        }
        return;
    }
    if (fmt == ACE_DTYPE_Q6_K) {
        for (int i = 0; i < 128; i++) {                      /* ql */
            *r = *r * 1664525u + 1013904223u;
            p[i] = (unsigned char)((*r >> 16) & 0xFFu);
        }
        for (int i = 0; i < 64; i++) {                       /* qh：每元素 2 位 */
            *r = *r * 1664525u + 1013904223u;
            p[128 + i] = (unsigned char)((*r >> 16) & 0xFFu);
        }
        for (int i = 0; i < 16; i++) {                       /* int8 缩放，-15..15 */
            *r = *r * 1664525u + 1013904223u;
            p[192 + i] = (unsigned char)(signed char)((int)((*r >> 16) % 31u) - 15);
        }
        p[208] = 0x1f; p[209] = 0x1d;                        /* d ≈ 0.005（块尾） */
        return;
    }
    p[0] = 0x1f; p[1] = 0x1d; p[2] = 0x83; p[3] = 0x1c;
    for (int i = 0; i < 12; i++) {
        *r = *r * 1664525u + 1013904223u;
        p[4 + i] = (unsigned char)((i < 8) ? ((*r >> 16) & 63u)
                                           : (((*r >> 16) & 15u) | (((*r >> 20) & 15u) << 4)));
    }
    if (fmt == ACE_DTYPE_Q5_K) {
        for (int i = 0; i < 32; i++) {
            *r = *r * 1664525u + 1013904223u;
            p[16 + i] = (unsigned char)((*r >> 16) & 0xFFu);
        }
        for (int i = 0; i < 128; i++) {
            *r = *r * 1664525u + 1013904223u;
            p[48 + i] = (unsigned char)(((*r >> 16) & 15u) | (((*r >> 20) & 15u) << 4));
        }
    } else {
        for (int i = 0; i < 128; i++) {
            *r = *r * 1664525u + 1013904223u;
            p[16 + i] = (unsigned char)(((*r >> 16) & 15u) | (((*r >> 20) & 15u) << 4));
        }
    }
}

/* 一个原始块（256 值）反量化到 out[256]。Q5_K：qs 在 48..175，另加 qh 的一位
 * 高位——子块 ib 的位号 p1 = 2*(ib>>1) + (ib&1)，字节号就是元素在子块内的下标；
 * d/dmin 与 6 位 sc/mn 的打包与 Q4_K 完全相同。
 * IQ4_XS：码是 16 项非线性码本 kvalues_iq4nl 的下标（不是线性格点），缩放是 6 位
 * 无符号整数（scales_l 的 4 位 + scales_h 的 2 位），没有 min 项；子块 ib 的 16 个
 * 字节在 8 + 16*ib，字节 j 的低 4 位是元素 j、高 4 位是元素 j + 16。 */
static const int h_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1, 13, 25, 38, 53, 69, 89, 113};

static void h_kq_dequant(ace_dtype_t fmt, const unsigned char* blk, float* out) {
    if (fmt == ACE_DTYPE_Q6_K) {
        /* ql@0、qh@128、int8 缩放 ×16 @192、d 在块尾 @208；子块 ib 的 n = ib>>2、
         * seg = ib&3，缩放每 16 值一个（两个在 192 + n*8 + seg*2） */
        const float d = h_half_to_float((unsigned short)(blk[208] | (blk[209] << 8)));
        for (int ib = 0; ib < 8; ib++) {
            const int n = ib >> 2, seg = ib & 3;
            const int si = 192 + n * 8 + seg * 2;
            for (int l = 0; l < 32; l++) {
                const int qlb = blk[n * 64 + (seg & 1) * 32 + l];
                const int lo = (seg >= 2) ? (qlb >> 4) : (qlb & 15);
                const int hi = (blk[128 + n * 32 + l] >> (seg * 2)) & 3;
                const int q = lo | (hi << 4);
                const int sc = (int)(signed char)blk[si + (l >> 4)];
                out[ib * 32 + l] = d * (float)sc * (float)(q - 32);
            }
        }
        return;
    }
    if (fmt == ACE_DTYPE_IQ4_XS) {
        const float d = h_half_to_float((unsigned short)(blk[0] | (blk[1] << 8)));
        const unsigned int sh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
        const unsigned int sl = (unsigned int)blk[4] | ((unsigned int)blk[5] << 8) |
                                ((unsigned int)blk[6] << 16) | ((unsigned int)blk[7] << 24);
        for (int ib = 0; ib < 8; ib++) {
            const int sc = (int)((sl >> (4 * (ib & 1) + 8 * (ib >> 1))) & 15u) |
                           ((int)((sh >> (2 * ib)) & 3u) << 4);
            for (int j = 0; j < 16; j++) {
                const unsigned char byte = blk[8 + 16 * ib + j];
                out[ib * 32 + j] = d * (float)sc * (float)h_iq4nl[byte & 15];
                out[ib * 32 + j + 16] = d * (float)sc * (float)h_iq4nl[byte >> 4];
            }
        }
        return;
    }
    const float d = h_half_to_float((unsigned short)(blk[0] | (blk[1] << 8)));
    const float dmin = h_half_to_float((unsigned short)(blk[2] | (blk[3] << 8)));
    const int q5 = (fmt == ACE_DTYPE_Q5_K);
    const int qs = q5 ? 48 : 16;
    for (int ib = 0; ib < 8; ib++) {
        int sc, m;
        if (ib < 4) {
            sc = blk[4 + ib] & 63;
            m = blk[4 + ib + 4] & 63;
        } else {
            sc = (blk[4 + ib + 4] & 15) | ((blk[4 + ib - 4] >> 6) << 4);
            m = (blk[4 + ib + 4] >> 4) | ((blk[4 + ib] >> 6) << 4);
        }
        const int p1 = 2 * (ib >> 1) + (ib & 1);
        for (int j = 0; j < 32; j++) {
            const unsigned char byte = blk[qs + 32 * (ib >> 1) + j];
            int q = (byte >> ((ib & 1) ? 4 : 0)) & 15;
            if (q5) q |= ((blk[16 + j] >> p1) & 1) << 4;
            out[ib * 32 + j] = d * (float)sc * (float)q - dmin * (float)m;
        }
    }
}

/* 本文件目前有 CPU 参考的块格式。护栏用例按这张表判定"后端接受了就必须对得上"：
 * 新增一种格式并让后端接受它，就必须在这里加参考，否则用例失败。 */
static int h_kq_has_ref(ace_dtype_t fmt) {
    return fmt == ACE_DTYPE_Q4_K || fmt == ACE_DTYPE_Q5_K ||
           fmt == ACE_DTYPE_IQ4_XS || fmt == ACE_DTYPE_Q6_K;
}

static void h_fill_kq_weights(ace_dtype_t fmt, int blk, unsigned char* w, size_t nblk) {
    unsigned int r = 0x9e3779b9u;
    for (size_t b = 0; b < nblk; b++) h_make_kq_block(fmt, w + b * (size_t)blk, &r);
}

static int run_moe_gemm_kq(ace_device_t dev, void* ud) {
    const kq_case_t* c = (const kq_case_t*)ud;
    const int E = c->E, N = c->N, K = c->K, TM = c->TM;
    const int blk = c->blk;
    int rows = 0;
    int hoff[8];
    for (int e = 0; e < E; e++) { hoff[e] = rows; rows += c->counts[e]; }
    hoff[E] = rows;
    const int nb = K / 256;
    const int scw = K / 32;
    const size_t wrows = (size_t)E * (size_t)N;
    const size_t wbytes = wrows * (size_t)nb * (size_t)blk;
    const size_t wq = wrows * (size_t)(K / 4) * sizeof(unsigned int);
    const size_t ws = wrows * (size_t)scw * sizeof(float);

    unsigned char* hw4 = (unsigned char*)malloc(wbytes);
    unsigned int* hw8 = (unsigned int*)malloc(wq);
    float* hw8s = (float*)malloc(ws);
    float* wdec = (float*)malloc((size_t)K * sizeof(float));   /* 一行的反量化值 */
    signed char* hxq = (signed char*)malloc((size_t)rows * K);
    float* hxsc = (float*)malloc((size_t)rows * scw * sizeof(float));
    float* href = (float*)malloc((size_t)rows * N * sizeof(float));
    float* hgy = (float*)malloc((size_t)rows * N * sizeof(float));
    float* hgyq8 = (float*)malloc((size_t)rows * N * sizeof(float));
    int* hte = (int*)malloc((size_t)c->cap * sizeof(int));
    int* htr = (int*)malloc((size_t)c->cap * sizeof(int));
    if (!hw4 || !hw8 || !hw8s || !wdec || !hxq || !hxsc || !href || !hgy ||
        !hgyq8 || !hte || !htr) {
        return ACE_TEST_FAIL;
    }

    /* 权重：原始块（与 bench_qwen4_prefill 的 make_q4k 同一约定） */
    unsigned int r = 0x9e3779b9u;
    for (size_t b = 0; b < wbytes / (size_t)blk; b++)
        h_make_kq_block(c->fmt, hw4 + b * (size_t)blk, &r);
    /* 同一份块的 float 矩阵，再按 32 值对称量化成 Q8_PACKED（对照路径的权重） */
    for (size_t row = 0; row < wrows; row++) {
        for (int kb = 0; kb < nb; kb++) {
            h_kq_dequant(c->fmt, hw4 + (row * (size_t)nb + kb) * (size_t)blk, wdec + kb * 256);
        }
        for (int kb = 0; kb < scw; kb++) {
            float amax = 0.0f;
            for (int k = 0; k < 32; k++) {
                const float v = fabsf(wdec[kb * 32 + k]);
                if (v > amax) amax = v;
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = 1.0f / sc;
            hw8s[row * (size_t)scw + kb] = sc;
            for (int k = 0; k < 32; k++) {
                float qv = wdec[kb * 32 + k] * inv;
                int qi = (int)(qv >= 0.0f ? (qv + 0.5f) : (qv - 0.5f));
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                const size_t pos = (size_t)kb * 32 + k;
                const size_t word = row * (size_t)(K / 4) + (pos >> 2);
                unsigned int wv = hw8[word] & ~(0xFFu << ((pos & 3) * 8));
                hw8[word] = wv | ((unsigned int)(unsigned char)(signed char)qi << ((pos & 3) * 8));
            }
        }
    }
    /* 激活与参考值 */
    for (size_t i = 0; i < (size_t)rows * K; i++)
        hxq[i] = (signed char)((int)(rng_next() % 17u) - 8);
    for (size_t i = 0; i < (size_t)rows * scw; i++) hxsc[i] = rng_uniform(0.05f, 0.25f);
    for (int rr = 0; rr < rows; rr++) {
        int e = 0;
        while (e < E - 1 && rr >= hoff[e + 1]) e++;
        for (int n = 0; n < N; n++) {
            const size_t row = (size_t)e * (size_t)N + n;
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                const int kb = k >> 8, kk = k & 255;
                if (kk == 0)
                    h_kq_dequant(c->fmt, hw4 + (row * (size_t)nb + (size_t)kb) * (size_t)blk, wdec);
                acc += (double)wdec[kk] *
                       ((double)hxq[(size_t)rr * K + k] * (double)hxsc[(size_t)rr * scw + (k >> 5)]);
            }
            href[(size_t)rr * N + n] = (float)acc;
        }
    }
    /* tile 列表：每个专家按 128 行切 */
    int nt = 0;
    for (int e = 0; e < E; e++)
        for (int r0 = hoff[e]; r0 < hoff[e + 1]; r0 += TM) {
            hte[nt] = e;
            htr[nt] = r0;
            nt++;
        }
    ACE_TEST_CHECK(nt <= c->cap);

    ace_buffer_t boff = NULL, bte = NULL, btr = NULL, bnt = NULL;
    ace_buffer_t bxq = NULL, bxsc = NULL, bw4 = NULL, bw8 = NULL, bw8s = NULL;
    ace_buffer_t by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)nt * sizeof(int), &bte) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)nt * sizeof(int), &btr) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bnt) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * K, &bxq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * scw * sizeof(float), &bxsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wbytes, &bw4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wq, &bw8) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ws, &bw8s) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * N * sizeof(float), &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(boff, hoff, (size_t)(E + 1) * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bte, hte, (size_t)nt * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(btr, htr, (size_t)nt * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bnt, &nt, sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxq, hxq, (size_t)rows * K) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxsc, hxsc, (size_t)rows * scw * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw4, hw4, wbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw8, hw8, wq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw8s, hw8s, ws) == ACE_OK);

    ace_error_t rc = ace_builtin_moe_gemm(dev, ACE_DTYPE_FLOAT32, c->fmt,
                                          ACE_ACT_FMT_INT8, E, N, K, TM, c->cap,
                                          bte, btr, boff, bnt, bxq, bxsc,
                                          bw4, NULL, by);
    if (rc == ACE_ERROR_NOT_SUPPORTED || rc == ACE_ERROR_BACKEND ||
        rc == ACE_ERROR_NOT_FOUND || rc == ACE_ERROR_INVALID) {
        /* 后端没有这个原始块表项：CPU/CUDA/OpenCL/Vulkan 的内置分组 GEMM 目前只认
         * Q8_PACKED（返回 INVALID），HIP 的 prefill 专家段认 Q4_K/Q5_K 原始块。
         * 这里按"该后端未提供该表项"跳过，HIP 上走到下面的逐元素对拍。 */
        ace_buffer_free(boff); ace_buffer_free(bte); ace_buffer_free(btr);
        ace_buffer_free(bnt); ace_buffer_free(bxq); ace_buffer_free(bxsc);
        ace_buffer_free(bw4); ace_buffer_free(bw8); ace_buffer_free(bw8s);
        ace_buffer_free(by);
        free(hw4); free(hw8); free(hw8s); free(wdec); free(hxq); free(hxsc);
        free(href); free(hgy); free(hgyq8); free(hte); free(htr);
        return ACE_TEST_SKIP;
    }
    ACE_TEST_CHECK(rc == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hgy, (size_t)rows * N * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_moe_gemm(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_PACKED,
                                        ACE_ACT_FMT_INT8, E, N, K, TM, c->cap,
                                        bte, btr, boff, bnt, bxq, bxsc,
                                        bw8, bw8s, by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hgyq8, (size_t)rows * N * sizeof(float)) == ACE_OK);

    int failed = 0, ndiff = 0;
    for (size_t i = 0; i < (size_t)rows * N && !failed; i++) {
        const float tol = 2e-2f + 2e-3f * fabsf(href[i]);
        if (!(fabsf(hgy[i] - href[i]) <= tol)) {
            ace_test_failf(__FILE__, __LINE__,
                           "moe_gemm %s mismatch [%zu]: got %g expect %g",
                           c->name, i, hgy[i], href[i]);
            failed = 1;
        }
        if (hgy[i] != hgyq8[i]) ndiff++;
    }
    if (!failed && ndiff == 0) {
        ace_test_failf(__FILE__, __LINE__,
                       "%s 与 Q8_PACKED 的结果逐位相等，说明 %s 表项没真的生效",
                       c->name, c->name);
        failed = 1;
    }

    ace_buffer_free(boff); ace_buffer_free(bte); ace_buffer_free(btr);
    ace_buffer_free(bnt); ace_buffer_free(bxq); ace_buffer_free(bxsc);
    ace_buffer_free(bw4); ace_buffer_free(bw8); ace_buffer_free(bw8s);
    ace_buffer_free(by);
    free(hw4); free(hw8); free(hw8s); free(wdec); free(hxq); free(hxsc);
    free(href); free(hgy); free(hgyq8); free(hte); free(htr);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* Q5_K 与 Q4_K 的"镜像"等价（v1.47.0）：把 Q4_K 块原样搬到 Q5_K 的对应位置
 * （0..15 的 d/dmin/6 位缩放照抄，qs 从 16..143 挪到 48..175），qh 全零。此时
 * 两种格式解码出的码、sc、d、dmin 完全相同，下游算术也相同，所以 down 与
 * gate/up 两条路的输出必须**逐位相等**。
 *
 * 这一条不需要 CPU 参考，专门给 gate/up 那条路一个零容差护栏：它没有逐元素
 * 参考（融合内核的输出是 SwiGLU 之后再量化一次），但"Q4_K 跑得对"可以整段
 * 迁移到 Q5_K 上——同一份 tiling、只换 stage 解码原语。 */
static int run_moe_kq_mirror(ace_device_t dev, void* ud) {
    (void)ud;
    const int E = 4, N = 128, K = 512, TM = 128, cap = 8;
    const int rows = 260;
    const int nb = K / 256, scw = K / 32, nq = N / 32;
    const int counts[4] = {100, 60, 60, 40};
    int hoff[E + 1];
    int nt = 0;
    hoff[0] = 0;
    for (int e = 0; e < E; e++) hoff[e + 1] = hoff[e] + counts[e];
    const size_t nblk = (size_t)E * (size_t)N * (size_t)nb;   /* 一个张量的块数 */

    unsigned char* hg4 = (unsigned char*)malloc(nblk * 144);
    unsigned char* hg5 = (unsigned char*)malloc(nblk * 176);
    unsigned char* hu4 = (unsigned char*)malloc(nblk * 144);
    unsigned char* hu5 = (unsigned char*)malloc(nblk * 176);
    signed char* hxq = (signed char*)malloc((size_t)rows * K);
    float* hxsc = (float*)malloc((size_t)rows * scw * sizeof(float));
    float* hy[2] = {NULL, NULL};
    signed char* hq[2] = {NULL, NULL};
    float* hsc[2] = {NULL, NULL};
    for (int i = 0; i < 2; i++) {
        hy[i] = (float*)malloc((size_t)rows * N * sizeof(float));
        hq[i] = (signed char*)malloc((size_t)rows * N);
        hsc[i] = (float*)malloc((size_t)rows * nq * sizeof(float));
    }
    int* hte = (int*)malloc((size_t)cap * sizeof(int));
    int* htr = (int*)malloc((size_t)cap * sizeof(int));
    if (!hg4 || !hg5 || !hu4 || !hu5 || !hxq || !hxsc || !hte || !htr ||
        !hy[0] || !hy[1] || !hq[0] || !hq[1] || !hsc[0] || !hsc[1]) {
        return ACE_TEST_FAIL;
    }

    /* 权重：Q4_K 块与它的 Q5_K 镜像（gate 与 up 用不同种子，防两半读串） */
    h_fill_kq_weights(ACE_DTYPE_Q4_K, 144, hg4, nblk);
    h_fill_kq_weights(ACE_DTYPE_Q4_K, 144, hu4, nblk);
    for (size_t b = 0; b < nblk; b++) {
        memcpy(hg5 + b * 176, hg4 + b * 144, 16);
        memcpy(hg5 + b * 176 + 48, hg4 + b * 144 + 16, 128);
        memset(hg5 + b * 176 + 16, 0, 32);          /* qh 全零 → 第 5 位为 0 */
        memcpy(hu5 + b * 176, hu4 + b * 144, 16);
        memcpy(hu5 + b * 176 + 48, hu4 + b * 144 + 16, 128);
        memset(hu5 + b * 176 + 16, 0, 32);
    }
    unsigned int r = 0x51ed270bu;
    for (size_t i = 0; i < (size_t)rows * K; i++) {
        r = r * 1664525u + 1013904223u;
        hxq[i] = (signed char)((int)((r >> 20) % 17u) - 8);
    }
    for (size_t i = 0; i < (size_t)rows * scw; i++) hxsc[i] = 0.05f + 0.002f * (float)(i & 7u);
    for (int e = 0; e < E; e++)
        for (int r0 = hoff[e]; r0 < hoff[e + 1]; r0 += TM) {
            hte[nt] = e;
            htr[nt] = r0;
            nt++;
        }
    ACE_TEST_CHECK(nt <= cap);

    ace_buffer_t boff = NULL, bte = NULL, btr = NULL, bnt = NULL;
    ace_buffer_t bxq = NULL, bxsc = NULL, bg4 = NULL, bg5 = NULL, bu4 = NULL, bu5 = NULL;
    ace_buffer_t by = NULL, bhq = NULL, bhsc = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hoff), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)nt * sizeof(int), &bte) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)nt * sizeof(int), &btr) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bnt) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * K, &bxq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * scw * sizeof(float), &bxsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, nblk * 144, &bg4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, nblk * 176, &bg5) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, nblk * 144, &bu4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, nblk * 176, &bu5) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * N * sizeof(float), &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * N, &bhq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * nq * sizeof(float), &bhsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(boff, hoff, sizeof(hoff)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bte, hte, (size_t)nt * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(btr, htr, (size_t)nt * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bnt, &nt, sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxq, hxq, (size_t)rows * K) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxsc, hxsc, (size_t)rows * scw * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bg4, hg4, nblk * 144) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bg5, hg5, nblk * 176) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bu4, hu4, nblk * 144) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bu5, hu5, nblk * 176) == ACE_OK);

    int failed = 0, rc_ret = ACE_TEST_PASS;
    const ace_dtype_t fmts[2] = {ACE_DTYPE_Q4_K, ACE_DTYPE_Q5_K};
    ace_buffer_t bw[2] = {bg4, bg5};

    /* ---- down 段 ---- */
    for (int f = 0; f < 2 && rc_ret == ACE_TEST_PASS; f++) {
        ace_error_t rc = ace_builtin_moe_gemm(dev, ACE_DTYPE_FLOAT32, fmts[f],
                                              ACE_ACT_FMT_INT8, E, N, K, TM, cap,
                                              bte, btr, boff, bnt, bxq, bxsc,
                                              bw[f], NULL, by);
        if (rc == ACE_ERROR_NOT_SUPPORTED || rc == ACE_ERROR_BACKEND ||
            rc == ACE_ERROR_NOT_FOUND || rc == ACE_ERROR_INVALID) {
            rc_ret = ACE_TEST_SKIP;   /* 这个后端没有原始块表项 */
            break;
        }
        if (rc != ACE_OK) {
            ace_test_failf(__FILE__, __LINE__, "down %d 返回码 %d", f, (int)rc);
            rc_ret = ACE_TEST_FAIL;
            break;
        }
        ACE_TEST_CHECK(ace_buffer_read(by, hy[f], (size_t)rows * N * sizeof(float)) == ACE_OK);
    }
    if (rc_ret == ACE_TEST_PASS &&
        memcmp(hy[0], hy[1], (size_t)rows * N * sizeof(float)) != 0) {
        ace_test_failf(__FILE__, __LINE__,
                       "down：Q5_K（qh 全零）与 Q4_K 不逐位相等，说明 5 位码的装配错了");
        failed = 1;
    }

    /* ---- gate/up 融合段 ---- */
    for (int f = 0; f < 2 && rc_ret == ACE_TEST_PASS; f++) {
        int used = 0;
        ace_error_t rc = ace_moe_gu_stage(dev, ACE_DTYPE_FLOAT32, fmts[f], rows, E, N, K,
                                          TM, cap, bte, btr, boff, bnt, bxq, bxsc,
                                          (f == 0 ? bg4 : bg5), NULL,
                                          (f == 0 ? bu4 : bu5), NULL,
                                          bhq, bhsc, &used);
        if (rc != ACE_OK) {
            rc_ret = ACE_TEST_SKIP;   /* 这个后端没有 gate/up 融合表项 */
            break;
        }
        ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bhq, hq[f], (size_t)rows * N) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(bhsc, hsc[f], (size_t)rows * nq * sizeof(float)) == ACE_OK);
    }
    if (rc_ret == ACE_TEST_PASS &&
        (memcmp(hq[0], hq[1], (size_t)rows * N) != 0 ||
         memcmp(hsc[0], hsc[1], (size_t)rows * nq * sizeof(float)) != 0)) {
        ace_test_failf(__FILE__, __LINE__,
                       "gate/up：Q5_K（qh 全零）与 Q4_K 不逐位相等，说明 5 位码的装配错了");
        failed = 1;
    }

    ace_buffer_free(boff); ace_buffer_free(bte); ace_buffer_free(btr);
    ace_buffer_free(bnt); ace_buffer_free(bxq); ace_buffer_free(bxsc);
    ace_buffer_free(bg4); ace_buffer_free(bg5); ace_buffer_free(bu4);
    ace_buffer_free(bu5); ace_buffer_free(by); ace_buffer_free(bhq);
    ace_buffer_free(bhsc);
    free(hg4); free(hg5); free(hu4); free(hu5); free(hxq); free(hxsc);
    for (int i = 0; i < 2; i++) { free(hy[i]); free(hq[i]); free(hsc[i]); }
    free(hte); free(htr);
    if (rc_ret != ACE_TEST_PASS) return rc_ret;
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

/* 块格式族（每 256 值一块）的返回码语义（v1.46.0）。
 * 表里（ace_dtype_pack_info）有这一行、后端没有实现它 → 能力缺失，必须返回
 * NOT_SUPPORTED，调用方才能回退；返回 INVALID 会把"没实现"说成"调用方参数写错"，
 * 调用方按约定不会回退（docs/CAPABILITY_OWNERSHIP_DESIGN.md §2.3）。
 * 形状取最小的一组（E=1、N=128、K=512、TM=128、cap=2、nt=1）。
 *
 * v1.46.0 起这条就是"块格式由执行证明"的护栏：格式清单从 dtype 表里
 * （ace_dtype_pack_info(...).elems == 256）枚举出来，不写死名单；后端接受了的
 * 格式必须有 CPU 参考并逐元素对上，没有参考就失败——表由执行证明，不由声明维护。
 * 非 HIP 后端缺这一项能力时 SKIP 而不是 FAIL。 */
static int run_moe_gemm_blockfmt_rc(ace_device_t dev, void* ud) {
    (void)ud;
    const int E = 1, N = 128, K = 512, TM = 128, cap = 2, rows = 128;
    const int nb = K / 256, scw = K / 32;
    const int max_blk = 210;   /* 256 值/块里最大的一种（Q6_K） */

    int hoff[2] = {0, rows};
    int hte[1] = {0}, htr[1] = {0}, hnt = 1;
    const size_t wmax = (size_t)E * (size_t)N * (size_t)nb * (size_t)max_blk;
    unsigned char* hw = (unsigned char*)calloc(1, wmax);
    signed char* hxq = (signed char*)malloc((size_t)rows * K);
    float* hxsc = (float*)malloc((size_t)rows * scw * sizeof(float));
    float* hdec = (float*)malloc((size_t)K * sizeof(float));
    float* href = (float*)malloc((size_t)rows * N * sizeof(float));
    float* hgot = (float*)malloc((size_t)rows * N * sizeof(float));
    if (!hw || !hxq || !hxsc || !hdec || !href || !hgot) {
        free(hw); free(hxq); free(hxsc); free(hdec); free(href); free(hgot);
        return ACE_TEST_FAIL;
    }
    for (size_t i = 0; i < (size_t)rows * K; i++)
        hxq[i] = (signed char)((int)((i * 2654435761u) % 17u) - 8);
    for (size_t i = 0; i < (size_t)rows * scw; i++)
        hxsc[i] = 0.05f + 0.002f * (float)(i & 15u);

    ace_buffer_t boff = NULL, bte = NULL, btr = NULL, bnt = NULL;
    ace_buffer_t bxq = NULL, bxsc = NULL, bw = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hoff), &boff) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hte), &bte) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(htr), &btr) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hnt), &bnt) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * K, &bxq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * scw * sizeof(float), &bxsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wmax, &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)rows * N * sizeof(float), &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(boff, hoff, sizeof(hoff)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bte, hte, sizeof(hte)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(btr, htr, sizeof(htr)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bnt, &hnt, sizeof(hnt)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxq, hxq, (size_t)rows * K) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxsc, hxsc, (size_t)rows * scw * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, wmax) == ACE_OK);   /* 全零：没有参考的格式不看数据 */

    ace_device_props_t props;
    const int is_hip = (ace_device_props(dev, &props) == ACE_OK && props.type == ACE_DEVICE_HIP);

    int rc_ret = ACE_TEST_PASS, nfmt = 0, accepted = 0, rejected = 0;
    for (int v = 0; v <= 64 && rc_ret == ACE_TEST_PASS; v++) {
        const ace_dtype_t fmt = (ace_dtype_t)v;
        if (ace_dtype_pack_info(fmt).elems != 256) continue;   /* 只看"每块 256 值"这一形状类 */
        nfmt++;
        const int blk = (int)ace_dtype_pack_info(fmt).bytes;
        const int has_ref = h_kq_has_ref(fmt);
        if (has_ref && blk > max_blk) {
            ace_test_failf(__FILE__, __LINE__, "%s 的块字节数 %d 超过本用例的上限 %d",
                           ace_dtype_name(fmt), blk, max_blk);
            rc_ret = ACE_TEST_FAIL;
            break;
        }
        if (has_ref) {
            /* 这个格式有 CPU 参考：按它的块字节数造权重与参考值 */
            h_fill_kq_weights(fmt, blk, hw, (size_t)E * (size_t)N * (size_t)nb);
            for (int r = 0; r < rows; r++) {
                for (int n = 0; n < N; n++) {
                    const size_t wrow = (size_t)n;   /* E=1：专家 0 的第 n 行 */
                    double acc = 0.0;
                    for (int k = 0; k < K; k++) {
                        const int kb = k >> 8, kk = k & 255;
                        if (kk == 0)
                            h_kq_dequant(fmt, hw + (wrow * (size_t)nb + (size_t)kb) * (size_t)blk,
                                         hdec);
                        acc += (double)hdec[kk] * ((double)hxq[(size_t)r * K + k] *
                                                   (double)hxsc[(size_t)r * scw + (k >> 5)]);
                    }
                    href[(size_t)r * N + n] = (float)acc;
                }
            }
            ACE_TEST_CHECK(ace_buffer_write(bw, hw, (size_t)E * (size_t)N * (size_t)nb *
                                                    (size_t)blk) == ACE_OK);
        }
        ace_error_t rc = ace_builtin_moe_gemm(dev, ACE_DTYPE_FLOAT32, fmt,
                                              ACE_ACT_FMT_INT8, E, N, K, TM, cap,
                                              bte, btr, boff, bnt, bxq, bxsc,
                                              bw, NULL, by);
        if (rc == ACE_ERROR_INVALID) {
            ace_test_failf(__FILE__, __LINE__,
                           "%s 每 256 值一块、表里有这一行：没实现应返回 "
                           "NOT_SUPPORTED（可回退），实际 INVALID(%d)",
                           ace_dtype_name(fmt), (int)rc);
            rc_ret = ACE_TEST_FAIL;
            break;
        }
        if (rc == ACE_ERROR_NOT_SUPPORTED || rc == ACE_ERROR_BACKEND ||
            rc == ACE_ERROR_NOT_FOUND) {
            rejected++;   /* 这个后端没这一项能力：SKIP，不算失败 */
            continue;
        }
        if (rc != ACE_OK) {
            ace_test_failf(__FILE__, __LINE__, "%s 返回码 %d：既不是 OK 也不是"
                           " NOT_SUPPORTED/BACKEND/NOT_FOUND",
                           ace_dtype_name(fmt), (int)rc);
            rc_ret = ACE_TEST_FAIL;
            break;
        }
        accepted++;
        if (!has_ref) {
            ace_test_failf(__FILE__, __LINE__,
                           "后端接受了 %s，但本用例没有它的 CPU 参考：表由执行证明，"
                           "接受一种格式就必须补上参考再跑", ace_dtype_name(fmt));
            rc_ret = ACE_TEST_FAIL;
            break;
        }
        ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(by, hgot, (size_t)rows * N * sizeof(float)) == ACE_OK);
        for (size_t i = 0; i < (size_t)rows * N; i++) {
            const float tol = 2e-2f + 2e-3f * fabsf(href[i]);
            if (!(fabsf(hgot[i] - href[i]) <= tol)) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s [%zu] 执行结果与 CPU 参考不符：got %g expect %g",
                               ace_dtype_name(fmt), i, hgot[i], href[i]);
                rc_ret = ACE_TEST_FAIL;
                break;
            }
        }
    }
    if (rc_ret == ACE_TEST_PASS && nfmt == 0) {
        ace_test_failf(__FILE__, __LINE__, "dtype 表里没有任何\"每块 256 值\"的格式："
                       "枚举没覆盖到表");
        rc_ret = ACE_TEST_FAIL;
    }
    if (rc_ret == ACE_TEST_PASS && accepted == 0) {
        if (is_hip) {
            ace_test_failf(__FILE__, __LINE__, "HIP 上 %d 种每块 256 值的格式一个都没"
                           "被接受：能力表与实现脱节", nfmt);
            rc_ret = ACE_TEST_FAIL;
        } else {
            rc_ret = ACE_TEST_SKIP;   /* 非 HIP 后端缺这一项能力：SKIP 而不是 FAIL */
        }
    }

    ace_buffer_free(boff); ace_buffer_free(bte); ace_buffer_free(btr);
    ace_buffer_free(bnt); ace_buffer_free(bxq); ace_buffer_free(bxsc);
    ace_buffer_free(bw); ace_buffer_free(by);
    free(hw); free(hxq); free(hxsc); free(hdec); free(href); free(hgot);
    return rc_ret;
}

/* ============================================================================
 * v1.49.0：T=1 decode 的"K 按 lane 分摊、一个 warp 出一行"两段（阶段 ABI）
 *
 * 形状取真实 decode 的那一档：rows = T*K_top = 8、E = 4（每专家 2 行）、
 * hidden（gu 的 K）= 512、中间维（gu 的 N，也就是 down 的 K）= 256。
 * 判据是**两条互相独立的核对**：
 *
 *  1) 与 CPU 反量化参考按容差对拍。参考 = "反量化到 float 的权重 × 同一份 int8
 *     激活"（gu: g = Σ_k xq·xsc·w，h = silu(g)·u；down: y = Σ_k hq·hsc·w）。
 *     gu 的容差 = 0.5·hsc（每 32 个特征一次对称 int8 量化的半步，这是这条路径
 *     必然引入的量化误差） + 4e-3·|h| + 1e-3（两侧的累加顺序不同 + dtype 是
 *     F16 时 h 先被舍成半精度）。down 两侧用的是同一份 hq/hsc，只差累加顺序，
 *     容差 1e-3 相对 + 2e-3 绝对。
 *  2) **变异核对（必须变红）**：把参考里每个 32 值子块的两半对调（c0/c1 接反，
 *     一个真实的实现 bug 形态），同一容差必须报失败。不红就说明容差松到"怎么
 *     错都过"，这条用例没有护栏作用。变异后 gu 与 down 都要红。
 *
 * 五个格式都跑：Q4_K / Q5_K / Q6_K / IQ4_XS 走原始块数据面（ace_kq_stage32 的
 * 四个解码原语），Q8_PACKED 走打包 int8 数据面；dtype 两种（F32/F16）各跑一遍。
 * 用例还核对 ace_moe_gu_stage 报告的路径号必须是 2（decode 的一行一 warp），
 * 否则这条用例测的就不是新路径。
 * ============================================================================ */
typedef struct {
    ace_dtype_t fmt;
    ace_dtype_t dt;
} dec_row_case_t;

static const int g_dec_counts[4] = {2, 2, 2, 2};

/* 一行的权重矩阵（[nrow, K]），两种数据面共用同一份"反量化到 float"的取法。 */
typedef struct {
    ace_dtype_t fmt;
    int blk;              /* 原始块字节数（Q8_PACKED 时 0） */
    int K;
    int nrow;
    unsigned char* raw;   /* 原始块：nrow * (K/256) * blk */
    unsigned int* pack;   /* 打包 int8：nrow * (K/4) dwords */
    float* psc;           /* 打包 int8：nrow * (K/32) float */
} dec_wmat_t;

static int dec_wmat_alloc(dec_wmat_t* m, ace_dtype_t fmt, int nrow, int K) {
    memset(m, 0, sizeof(*m));
    m->fmt = fmt;
    m->K = K;
    m->nrow = nrow;
    m->blk = (fmt == ACE_DTYPE_Q8_PACKED) ? 0 : (int)ace_dtype_pack_info(fmt).bytes;
    if (m->blk > 0) {
        const int nb = K / 256;
        m->raw = (unsigned char*)malloc((size_t)nrow * (size_t)nb * (size_t)m->blk);
        return m->raw ? 0 : -1;
    }
    m->pack = (unsigned int*)malloc((size_t)nrow * (size_t)(K / 4) * sizeof(unsigned int));
    m->psc = (float*)malloc((size_t)nrow * (size_t)(K / 32) * sizeof(float));
    return (m->pack && m->psc) ? 0 : -1;
}

static void dec_wmat_fill(dec_wmat_t* m, unsigned int seed) {
    unsigned int r = seed;
    if (m->blk > 0) {
        const int nb = m->K / 256;
        for (size_t b = 0; b < (size_t)m->nrow * (size_t)nb; b++)
            h_make_kq_block(m->fmt, m->raw + b * (size_t)m->blk, &r);
        return;
    }
    for (size_t i = 0; i < (size_t)m->nrow * (size_t)(m->K / 4); i++) {
        unsigned int w = 0;
        for (int j = 0; j < 4; j++) {
            r = r * 1664525u + 1013904223u;
            const int q = (int)((r >> 16) % 255u) - 127;
            w |= (unsigned int)(q & 0xFF) << (8 * j);
        }
        m->pack[i] = w;
    }
    for (size_t i = 0; i < (size_t)m->nrow * (size_t)(m->K / 32); i++)
        m->psc[i] = 0.02f + 0.004f * (float)(i & 3u);
}

static void dec_wmat_free(dec_wmat_t* m) {
    free(m->raw);
    free(m->pack);
    free(m->psc);
}

/* 一行反量化到 float。mut != 0 时做变异：每个 32 值子块的两半对调。 */
static void dec_wrow(const dec_wmat_t* m, int row, int mut, float* out) {
    if (m->fmt == ACE_DTYPE_Q8_PACKED) {
        const unsigned int* p = m->pack + (size_t)row * (size_t)(m->K / 4);
        const float* s = m->psc + (size_t)row * (size_t)(m->K / 32);
        for (int k = 0; k < m->K; k++)
            out[k] = (float)(int)(signed char)((p[k >> 2] >> ((k & 3) * 8)) & 0xFFu) * s[k >> 5];
    } else {
        const int nb = m->K / 256;
        const unsigned char* b = m->raw + (size_t)row * (size_t)nb * (size_t)m->blk;
        for (int kb = 0; kb < nb; kb++)
            h_kq_dequant(m->fmt, b + (size_t)kb * (size_t)m->blk, out + kb * 256);
    }
    if (mut) {
        for (int k = 0; k + 31 < m->K; k += 32)
            for (int j = 0; j < 16; j++) {
                const float t = out[k + j];
                out[k + j] = out[k + j + 16];
                out[k + j + 16] = t;
            }
    }
}

/* gu 的 CPU 参考：h[r][c] = silu(g)·u。 */
static void dec_gu_ref(const dec_wmat_t* gw, const dec_wmat_t* uw, const signed char* xq,
                       const float* xsc, const int* hoff, int rows, int N, int K,
                       int mut, float* h) {
    float* gdec = (float*)malloc((size_t)K * sizeof(float));
    float* udec = (float*)malloc((size_t)K * sizeof(float));
    for (int r = 0; r < rows; r++) {
        int e = 0;
        while (e + 1 < gw->nrow / N && hoff[e + 1] <= r) e++;
        for (int c = 0; c < N; c++) {
            dec_wrow(gw, e * N + c, mut, gdec);
            dec_wrow(uw, e * N + c, mut, udec);
            double g = 0.0, u = 0.0;
            for (int k = 0; k < K; k++) {
                const double a = (double)xq[(size_t)r * K + k] * (double)xsc[(size_t)r * (K / 32) + (k >> 5)];
                g += a * (double)gdec[k];
                u += a * (double)udec[k];
            }
            const double gg = g, uu = u;
            h[(size_t)r * N + c] = (float)((gg / (1.0 + exp(-gg))) * uu);
        }
    }
    free(gdec);
    free(udec);
}

/* down 的 CPU 参考：y[r][c] = Σ_k hq·hsc·w（用的是设备给出的 hq/hsc）。 */
static void dec_dn_ref(const dec_wmat_t* w, const signed char* hq, const float* hsc,
                       const int* hoff, int rows, int N, int K, int mut, float* y) {
    float* wdec = (float*)malloc((size_t)K * sizeof(float));
    for (int r = 0; r < rows; r++) {
        int e = 0;
        while (e + 1 < w->nrow / N && hoff[e + 1] <= r) e++;
        for (int c = 0; c < N; c++) {
            dec_wrow(w, e * N + c, mut, wdec);
            double acc = 0.0;
            for (int k = 0; k < K; k++)
                acc += (double)wdec[k] * (double)hq[(size_t)r * K + k] *
                       (double)hsc[(size_t)r * (K / 32) + (k >> 5)];
            y[(size_t)r * N + c] = (float)acc;
        }
    }
    free(wdec);
}

static int run_moe_dec_row(ace_device_t dev, void* ud) {
    const dec_row_case_t* c = (const dec_row_case_t*)ud;
    /* 这条用例测的是 HIP 后端注册的 decode 专用内核（builtin_moe_dec_gu / _dn）；
     * 其它后端没有这项能力、按设计回退到 tile 内核，这里 SKIP（不是失败）。 */
    ace_device_props_t props;
    if (ace_device_props(dev, &props) != ACE_OK || props.type != ACE_DEVICE_HIP)
        return ACE_TEST_SKIP;
    const int E = 4, rows = 8, KH = 512, NI = 256;   /* gu: N=NI,K=KH；down: N=KH,K=NI */
    const int TM = 8, cap = 8;
    const int scw = KH / 32, nq = NI / 32;

    int hoff[E + 1];
    hoff[0] = 0;
    for (int e = 0; e < E; e++) hoff[e + 1] = hoff[e] + g_dec_counts[e];
    int hte[8], htr[8], nt = 0;
    for (int e = 0; e < E; e++)
        for (int r0 = hoff[e]; r0 < hoff[e + 1]; r0 += TM) {
            hte[nt] = e;
            htr[nt] = r0;
            nt++;
        }

    dec_wmat_t gw, uw, dw;
    if (dec_wmat_alloc(&gw, c->fmt, E * NI, KH) != 0 ||
        dec_wmat_alloc(&uw, c->fmt, E * NI, KH) != 0 ||
        dec_wmat_alloc(&dw, c->fmt, E * KH, NI) != 0) {
        ace_test_failf(__FILE__, __LINE__, "权重缓冲分配失败");
        return ACE_TEST_FAIL;
    }
    dec_wmat_fill(&gw, 0x51ed270bu);
    dec_wmat_fill(&uw, 0x2f13a7c9u);
    dec_wmat_fill(&dw, 0x7ae1c35fu);

    signed char* hxq = (signed char*)malloc((size_t)rows * KH);
    float* hxsc = (float*)malloc((size_t)rows * scw * sizeof(float));
    signed char* hhq = (signed char*)malloc((size_t)rows * NI);
    float* hhsc = (float*)malloc((size_t)rows * nq * sizeof(float));
    float* hy = (float*)malloc((size_t)rows * KH * sizeof(float));
    float* href = (float*)malloc((size_t)rows * NI * sizeof(float));
    int fail = 0;
    if (!hxq || !hxsc || !hhq || !hhsc || !hy || !href) {
        ace_test_failf(__FILE__, __LINE__, "激活/输出缓冲分配失败");
        dec_wmat_free(&gw); dec_wmat_free(&uw); dec_wmat_free(&dw);
        return ACE_TEST_FAIL;
    }
    for (size_t i = 0; i < (size_t)rows * KH; i++)
        hxq[i] = (signed char)((int)((i * 2654435761u) % 17u) - 8);
    /* 激活缩放取 1e-3 量级：权重块生成器给的 d≈0.005、6 位缩放满量程，K=512 的
     * 点积把 h 落在 1 附近，down 的 256 项点积把 y 落在 1e2 附近——f16 放得下
     * （上限 65504），gu 的容差（0.5·hsc）相对 |h| 仍是 1e-3 量级，判别力不变。 */
    for (size_t i = 0; i < (size_t)rows * scw; i++)
        hxsc[i] = 1.5e-3f + 1e-4f * (float)(i & 7u);

    const size_t es = (c->dt == ACE_DTYPE_FLOAT32) ? 4u : 2u;
    ace_buffer_t boff = NULL, bte = NULL, btr = NULL, bnt = NULL;
    ace_buffer_t bxq = NULL, bxsc = NULL, bgw = NULL, buw = NULL, bdw = NULL;
    ace_buffer_t bgs = NULL, bus = NULL, bds = NULL;
    ace_buffer_t bhq = NULL, bhsc = NULL, by = NULL, bh = NULL;
    #define DEC_ALLOC(b, sz) ACE_TEST_CHECK(ace_buffer_alloc(dev, (sz), &(b)) == ACE_OK)
    DEC_ALLOC(boff, sizeof(hoff));
    DEC_ALLOC(bte, (size_t)nt * sizeof(int));
    DEC_ALLOC(btr, (size_t)nt * sizeof(int));
    DEC_ALLOC(bnt, sizeof(int));
    DEC_ALLOC(bxq, (size_t)rows * KH);
    DEC_ALLOC(bxsc, (size_t)rows * scw * sizeof(float));
    DEC_ALLOC(bgw, (size_t)gw.nrow * (gw.blk > 0 ? (size_t)(KH / 256) * (size_t)gw.blk
                                                 : (size_t)(KH / 4) * sizeof(unsigned int)));
    DEC_ALLOC(buw, (size_t)gw.nrow * (gw.blk > 0 ? (size_t)(KH / 256) * (size_t)gw.blk
                                                 : (size_t)(KH / 4) * sizeof(unsigned int)));
    DEC_ALLOC(bdw, (size_t)dw.nrow * (dw.blk > 0 ? (size_t)(NI / 256) * (size_t)dw.blk
                                                 : (size_t)(NI / 4) * sizeof(unsigned int)));
    DEC_ALLOC(bhq, (size_t)rows * NI);
    DEC_ALLOC(bhsc, (size_t)rows * nq * sizeof(float));
    DEC_ALLOC(by, (size_t)rows * KH * es);
    DEC_ALLOC(bh, (size_t)rows * NI * es);
    ACE_TEST_CHECK(ace_buffer_write(boff, hoff, sizeof(hoff)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bte, hte, (size_t)nt * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(btr, htr, (size_t)nt * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bnt, &nt, sizeof(nt)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxq, hxq, (size_t)rows * KH) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bxsc, hxsc, (size_t)rows * scw * sizeof(float)) == ACE_OK);
    if (gw.blk > 0) {
        ACE_TEST_CHECK(ace_buffer_write(bgw, gw.raw, (size_t)gw.nrow * (size_t)(KH / 256) *
                                                      (size_t)gw.blk) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(buw, uw.raw, (size_t)uw.nrow * (size_t)(KH / 256) *
                                                      (size_t)uw.blk) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bdw, dw.raw, (size_t)dw.nrow * (size_t)(NI / 256) *
                                                      (size_t)dw.blk) == ACE_OK);
    } else {
        /* 打包数据面：码与缩放是两张表，缩放数组跟着权重一起给 */
        ACE_TEST_CHECK(ace_buffer_write(bgw, gw.pack, (size_t)gw.nrow * (size_t)(KH / 4) *
                                                      sizeof(unsigned int)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(buw, uw.pack, (size_t)uw.nrow * (size_t)(KH / 4) *
                                                      sizeof(unsigned int)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bdw, dw.pack, (size_t)dw.nrow * (size_t)(NI / 4) *
                                                      sizeof(unsigned int)) == ACE_OK);
        DEC_ALLOC(bgs, (size_t)gw.nrow * (size_t)(KH / 32) * sizeof(float));
        DEC_ALLOC(bus, (size_t)uw.nrow * (size_t)(KH / 32) * sizeof(float));
        DEC_ALLOC(bds, (size_t)dw.nrow * (size_t)(NI / 32) * sizeof(float));
        ACE_TEST_CHECK(ace_buffer_write(bgs, gw.psc, (size_t)gw.nrow * (size_t)(KH / 32) *
                                                     sizeof(float)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bus, uw.psc, (size_t)uw.nrow * (size_t)(KH / 32) *
                                                     sizeof(float)) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bds, dw.psc, (size_t)dw.nrow * (size_t)(NI / 32) *
                                                     sizeof(float)) == ACE_OK);
    }
    #undef DEC_ALLOC
    int used = -1;
    ace_error_t rc = ace_moe_gu_stage(dev, c->dt, c->fmt, rows, E, NI, KH, TM, cap,
                                      bte, btr, boff, bnt, bxq, bxsc, bgw, bgs,
                                      buw, bus, bhq, bhsc, &used);
    if (rc != ACE_OK) {
        ace_test_failf(__FILE__, __LINE__, "decode gu %s %s 返回 %d",
                       ace_dtype_name(c->fmt), ace_dtype_name(c->dt), (int)rc);
        fail = 1;
    }
    if (!fail && used != 2) {
        ace_test_failf(__FILE__, __LINE__,
                       "decode gu %s %s 报告的路径号是 %d，不是 2（一行一 warp）："
                       "这条用例测的就不是新路径", ace_dtype_name(c->fmt),
                       ace_dtype_name(c->dt), used);
        fail = 1;
    }
    if (!fail && ace_finish(dev) == ACE_OK &&
        ace_buffer_read(bhq, hhq, (size_t)rows * NI) == ACE_OK &&
        ace_buffer_read(bhsc, hhsc, (size_t)rows * nq * sizeof(float)) == ACE_OK) {
        rc = ace_moe_down_stage(dev, c->dt, c->fmt, rows, E, KH, NI, TM, cap,
                                bte, btr, boff, bnt, bhq, bhsc, bdw, bds, by);
        if (rc != ACE_OK) {
            ace_test_failf(__FILE__, __LINE__, "decode down %s %s 返回 %d",
                           ace_dtype_name(c->fmt), ace_dtype_name(c->dt), (int)rc);
            fail = 1;
        } else if (ace_finish(dev) != ACE_OK ||
                   ace_buffer_read(by, hy, (size_t)rows * KH * es) != ACE_OK) {
            fail = 1;
        }
    } else if (!fail) {
        fail = 1;
    }

    /* ---- 1) gu 与 CPU 参考 ---- */
    dec_gu_ref(&gw, &uw, hxq, hxsc, hoff, rows, NI, KH, 0, href);
    for (int r = 0; r < rows && !fail; r++) {
        for (int n = 0; n < NI; n++) {
            const float got = (float)hhq[(size_t)r * NI + n] * hhsc[(size_t)r * nq + (n >> 5)];
            const float tol = 0.5f * hhsc[(size_t)r * nq + (n >> 5)] +
                              4e-3f * fabsf(href[(size_t)r * NI + n]) + 1e-3f;
            if (!(fabsf(got - href[(size_t)r * NI + n]) <= tol)) {
                ace_test_failf(__FILE__, __LINE__,
                               "decode gu %s %s [%d,%d]: got %g expect %g tol %g",
                               ace_dtype_name(c->fmt), ace_dtype_name(c->dt), r, n,
                               got, href[(size_t)r * NI + n], tol);
                fail = 1;
                break;
            }
        }
    }
    /* ---- 2) down 与 CPU 参考（用设备给出的 hq/hsc） ---- */
    if (!fail) {
        float* y = (float*)malloc((size_t)rows * KH * sizeof(float));
        dec_dn_ref(&dw, hhq, hhsc, hoff, rows, KH, NI, 0, y);
        for (size_t i = 0; i < (size_t)rows * KH && !fail; i++) {
            float got = 0.0f;
            if (c->dt == ACE_DTYPE_FLOAT32) got = hy[i];
            else got = h_half_to_float(*(unsigned short*)&((unsigned char*)hy)[i * 2]);
            const float tol = 2e-3f + 1e-3f * fabsf(y[i]);
            if (!(fabsf(got - y[i]) <= tol)) {
                ace_test_failf(__FILE__, __LINE__,
                               "decode down %s %s [%zu]: got %g expect %g",
                               ace_dtype_name(c->fmt), ace_dtype_name(c->dt), i, got, y[i]);
                fail = 1;
            }
        }
        free(y);
    }
    /* ---- 3) 变异核对：参考故意错解码（子块两半对调），同一容差必须变红 ---- */
    if (!fail) {
        int red_gu = 0;
        dec_gu_ref(&gw, &uw, hxq, hxsc, hoff, rows, NI, KH, 1, href);
        for (int r = 0; r < rows && !red_gu; r++) {
            for (int n = 0; n < NI; n++) {
                const float got = (float)hhq[(size_t)r * NI + n] * hhsc[(size_t)r * nq + (n >> 5)];
                const float tol = 0.5f * hhsc[(size_t)r * nq + (n >> 5)] +
                                  4e-3f * fabsf(href[(size_t)r * NI + n]) + 1e-3f;
                if (!(fabsf(got - href[(size_t)r * NI + n]) <= tol)) red_gu++;
            }
        }
        if (!red_gu) {
            ace_test_failf(__FILE__, __LINE__,
                           "变异核对没变红（gu %s %s）：参考把每个 32 值子块的两半对调"
                           "之后仍然全部落在容差内，说明容差松到没有护栏作用",
                           ace_dtype_name(c->fmt), ace_dtype_name(c->dt));
            fail = 1;
        }
    }
    if (!fail) {
        int red_dn = 0;
        float* y = (float*)malloc((size_t)rows * KH * sizeof(float));
        dec_dn_ref(&dw, hhq, hhsc, hoff, rows, KH, NI, 1, y);
        for (size_t i = 0; i < (size_t)rows * KH; i++) {
            float got = 0.0f;
            if (c->dt == ACE_DTYPE_FLOAT32) got = hy[i];
            else got = h_half_to_float(*(unsigned short*)&((unsigned char*)hy)[i * 2]);
            const float tol = 2e-3f + 1e-3f * fabsf(y[i]);
            if (!(fabsf(got - y[i]) <= tol)) red_dn++;
        }
        free(y);
        if (!red_dn) {
            ace_test_failf(__FILE__, __LINE__,
                           "变异核对没变红（down %s %s）：同上的理由",
                           ace_dtype_name(c->fmt), ace_dtype_name(c->dt));
            fail = 1;
        }
    }

    ace_buffer_free(boff); ace_buffer_free(bte); ace_buffer_free(btr);
    ace_buffer_free(bnt); ace_buffer_free(bxq); ace_buffer_free(bxsc);
    ace_buffer_free(bgw); ace_buffer_free(buw); ace_buffer_free(bdw);
    ace_buffer_free(bgs); ace_buffer_free(bus); ace_buffer_free(bds);
    ace_buffer_free(bhq); ace_buffer_free(bhsc); ace_buffer_free(by);
    ace_buffer_free(bh);
    dec_wmat_free(&gw); dec_wmat_free(&uw); dec_wmat_free(&dw);
    free(hxq); free(hxsc); free(hhq); free(hhsc); free(hy); free(href);
    return fail ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[160];
    static char names[160][96];

    size_t n = 0;

    for (size_t i = 0; i < sizeof(g_route_cases) / sizeof(g_route_cases[0]); i++) {
        snprintf(names[n], sizeof(names[n]), "route+tile T=%d K=%d E=%d TM=%d",
                 g_route_cases[i].T, g_route_cases[i].K,
                 g_route_cases[i].E, g_route_cases[i].TM);
        cases[n].name = names[n];
        cases[n].run = run_route_case;
        cases[n].user_data = &g_route_cases[i];
        n++;
    }
    for (size_t i = 0; i < sizeof(g_gc_cases) / sizeof(g_gc_cases[0]); i++) {
        snprintf(names[n], sizeof(names[n]), "gather+combine %s T=%d K=%d E=%d D=%d",
                 g_dts[g_gc_cases[i].dt].name, g_gc_cases[i].T, g_gc_cases[i].K,
                 g_gc_cases[i].E, g_gc_cases[i].D);
        cases[n].name = names[n];
        cases[n].run = run_gather_combine_case;
        cases[n].user_data = &g_gc_cases[i];
        n++;
    }
    for (size_t i = 0; i < sizeof(g_gemm_cases) / sizeof(g_gemm_cases[0]); i++) {
        snprintf(names[n], sizeof(names[n]), "gemm %s M=%d N=%d K=%d",
                 g_dts[g_gemm_cases[i].dt].name, g_gemm_cases[i].M,
                 g_gemm_cases[i].N, g_gemm_cases[i].K);
        cases[n].name = names[n];
        cases[n].run = run_gemm_i8_case;
        cases[n].user_data = &g_gemm_cases[i];
        n++;
    }
    for (size_t i = 0; i < sizeof(g_mgemm_cases) / sizeof(g_mgemm_cases[0]); i++) {
        const mgemm_case_t* mc = &g_mgemm_cases[i];
        snprintf(names[n], sizeof(names[n]),
                 "moe_gemm %s T=%d K=%d E=%d N=%d KD=%d TM=%d",
                 g_dts[mc->dt].name, mc->T, mc->K, mc->E, mc->N, mc->KD, mc->TM);
        cases[n].name = names[n];
        cases[n].run = run_moe_gemm_case;
        cases[n].user_data = (void*)&g_mgemm_cases[i];
        n++;
    }
    for (size_t i = 0; i < sizeof(g_a8_cases) / sizeof(g_a8_cases[0]); i++) {
        const a8_case_t* ac = &g_a8_cases[i];
        snprintf(names[n], sizeof(names[n]), "gemm_a8 %s M=%d N=%d K=%d",
                 g_dts[ac->dt].name, ac->M, ac->N, ac->K);
        cases[n].name = names[n];
        cases[n].run = run_gemm_i8_a8_case;
        cases[n].user_data = (void*)&g_a8_cases[i];
        n++;
    }
    for (size_t i = 0; i < sizeof(g_mgemm_cases) / sizeof(g_mgemm_cases[0]); i++) {
        const mgemm_case_t* mc = &g_mgemm_cases[i];
        snprintf(names[n], sizeof(names[n]),
                 "moe_gemm_a8 %s T=%d K=%d E=%d N=%d KD=%d TM=%d",
                 g_dts[mc->dt].name, mc->T, mc->K, mc->E, mc->N, mc->KD, mc->TM);
        cases[n].name = names[n];
        cases[n].run = run_moe_gemm_a8_case;
        cases[n].user_data = (void*)&g_mgemm_cases[i];
        n++;
    }
    cases[n].name = "moe e2e topk->route->gather->combine";
    cases[n].run = run_moe_e2e;
    cases[n].user_data = NULL;
    n++;
    cases[n].name = "async stream moe_gemm + gemm_a8";
    cases[n].run = run_async_moe_gemm;
    cases[n].user_data = NULL;
    n++;
    cases[n].name = "async stream moe ops + gemm";
    cases[n].run = run_async_moe_ops;
    cases[n].user_data = NULL;
    n++;
    for (size_t i = 0; i < sizeof(g_kq_cases) / sizeof(g_kq_cases[0]); i++) {
        snprintf(names[n], sizeof(names[n]), "moe_gemm %s 原始块 vs CPU 反量化参考",
                 g_kq_cases[i].name);
        cases[n].name = names[n];
        cases[n].run = run_moe_gemm_kq;
        cases[n].user_data = (void*)&g_kq_cases[i];
        n++;
    }
    cases[n].name = "moe_gemm 块格式护栏：能力缺失 SKIP，接受即对比 CPU 参考";
    cases[n].run = run_moe_gemm_blockfmt_rc;
    cases[n].user_data = NULL;
    n++;
    cases[n].name = "moe Q5_K/Q4_K 镜像（qh 全零）逐位等价：down 与 gate/up";
    cases[n].run = run_moe_kq_mirror;
    cases[n].user_data = NULL;
    n++;
    {
        static const ace_dtype_t fmts[5] = {ACE_DTYPE_Q4_K, ACE_DTYPE_Q5_K, ACE_DTYPE_Q6_K,
                                            ACE_DTYPE_IQ4_XS, ACE_DTYPE_Q8_PACKED};
        static const ace_dtype_t dts[2] = {ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT16};
        static dec_row_case_t dec_cases[10];
        int nd = 0;
        for (int f = 0; f < 5; f++)
            for (int d = 0; d < 2; d++) {
                dec_cases[nd].fmt = fmts[f];
                dec_cases[nd].dt = dts[d];
                snprintf(names[n], sizeof(names[n]),
                         "moe decode 一行一 warp %s %s（rows=8，含变异核对）",
                         ace_dtype_name(fmts[f]), ace_dtype_name(dts[d]));
                cases[n].name = names[n];
                cases[n].run = run_moe_dec_row;
                cases[n].user_data = &dec_cases[nd];
                nd++;
                n++;
            }
    }

    return ace_test_run_devices("MoE Ops & INT8 GEMM Tests", cases, n);
}
