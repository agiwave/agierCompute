/**
 * @file test_moe.c
 * @brief 内置 MoE 路由内核 builtin_topk_softmax 测试
 *
 * 覆盖多种 (T, E, K) 形状、normalize=0/1、同分 tie 场景，以及
 * inline 封装与 ACE_INVOKE 两条调用路径；所有后端都必须实现（CPU 为等价模拟）。
 *
 * 语义：logits[T, E] -> 数值稳定 softmax；取 top-K（降序，同分时较小专家下标
 * 优先）；normalize != 0 时在 top-K 内重新归一化使权重和为 1。
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

typedef struct {
    int T;
    int E;
    int K;
    int normalize;
    int tie;        /* 1 = 构造重复值（tie）场景 */
    int use_invoke; /* 1 = 走 ACE_INVOKE 宏路径 */
} moe_cfg_t;

static uint32_t g_rng = 0x9e3779b9u;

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

/* 与内置内核一致的 host 参考实现。 */
static void host_topk_softmax(int T, int E, int K, int normalize,
                              const float* logits, int* idx, float* weights) {
    for (int t = 0; t < T; t++) {
        const float* row = logits + (size_t)t * (size_t)E;
        int* irow = idx + (size_t)t * (size_t)K;
        float* wrow = weights + (size_t)t * (size_t)K;

        float mx = -FLT_MAX;
        for (int e = 0; e < E; e++) {
            if (row[e] > mx) mx = row[e];
        }
        float den = 0.0f;
        for (int e = 0; e < E; e++) den += expf(row[e] - mx);
        float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;

        float prev_v = FLT_MAX;
        int prev_e = -1;
        float wsum = 0.0f;
        for (int k = 0; k < K; k++) {
            float bv = -FLT_MAX;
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
}

static int run_topk_case(ace_device_t dev, const moe_cfg_t* c) {
    int T = c->T, E = c->E, K = c->K;
    size_t nlog = (size_t)T * (size_t)E;
    size_t nout = (size_t)T * (size_t)K;

    float* hlog = (float*)malloc(nlog * sizeof(float));
    int* hidx_ref = (int*)malloc(nout * sizeof(int));
    float* hw_ref = (float*)malloc(nout * sizeof(float));
    int* hidx = (int*)calloc(nout, sizeof(int));
    float* hw = (float*)calloc(nout, sizeof(float));
    if (!hlog || !hidx_ref || !hw_ref || !hidx || !hw) {
        free(hlog); free(hidx_ref); free(hw_ref); free(hidx); free(hw);
        return ACE_TEST_FAIL;
    }

    for (size_t i = 0; i < nlog; i++) {
        if (c->tie) {
            /* 仅少量不同取值，制造大量同分，检验 tie-break（小下标优先）。 */
            hlog[i] = (float)((int)(rng_next() % 4)) * 0.5f - 0.75f;
        } else {
            hlog[i] = rng_uniform(-4.0f, 4.0f);
        }
    }
    if (c->tie && T == 2 && E == 8) {
        /* 固定一个全同分 token，验证严格按 0..K-1 顺序输出。 */
        for (int e = 0; e < E; e++) hlog[e] = 1.25f;
    }
    host_topk_softmax(T, E, K, c->normalize, hlog, hidx_ref, hw_ref);

    ace_buffer_t blog = NULL, bidx = NULL, bw = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, nlog * sizeof(float), &blog) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, nout * sizeof(int), &bidx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, nout * sizeof(float), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(blog, hlog, nlog * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bidx, hidx, nout * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, nout * sizeof(float)) == ACE_OK);

    ace_error_t rc;
    if (c->use_invoke) {
        ACE_TEST_CHECK(ACE_INVOKE(dev, builtin_topk_softmax, ACE_DTYPE_FLOAT32,
                                  (size_t)T, T, E, K, c->normalize,
                                  blog, bidx, bw) == ACE_OK);
    } else {
        rc = ace_builtin_topk_softmax(dev, T, E, K, c->normalize, blog, bidx, bw);
        ACE_TEST_CHECK_MSG(rc == ACE_OK, "builtin_topk_softmax rc=%d", (int)rc);
    }

    ACE_TEST_CHECK(ace_buffer_read(bidx, hidx, nout * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bw, hw, nout * sizeof(float)) == ACE_OK);

    int failed = 0;
    for (size_t i = 0; i < nout && !failed; i++) {
        if (hidx[i] != hidx_ref[i]) {
            ace_test_failf(__FILE__, __LINE__,
                           "topk idx mismatch (T=%d E=%d K=%d norm=%d tie=%d) "
                           "[%zu]: got %d expect %d",
                           T, E, K, c->normalize, c->tie, i, hidx[i], hidx_ref[i]);
            failed = 1;
            break;
        }
        float tol = 1e-4f + 1e-4f * fabsf(hw_ref[i]);
        if (!(fabsf(hw[i] - hw_ref[i]) <= tol)) {
            ace_test_failf(__FILE__, __LINE__,
                           "topk weight mismatch (T=%d E=%d K=%d norm=%d tie=%d) "
                           "[%zu]: got %g expect %g",
                           T, E, K, c->normalize, c->tie, i, hw[i], hw_ref[i]);
            failed = 1;
            break;
        }
    }

    ace_buffer_free(blog);
    ace_buffer_free(bidx);
    ace_buffer_free(bw);
    free(hlog); free(hidx_ref); free(hw_ref); free(hidx); free(hw);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

static int run_topk_case_dev(ace_device_t dev, void* user_data) {
    return run_topk_case(dev, (const moe_cfg_t*)user_data);
}

static int run_topk_tiny(ace_device_t dev, void* user_data) {
    (void)user_data;
    /* K == E 全选：输出应为所有专家按分数降序（同分小下标优先）。 */
    moe_cfg_t c = {1, 4, 4, 1, 1, 0};
    return run_topk_case(dev, &c);
}

static int run_topk_invoke(ace_device_t dev, void* user_data) {
    (void)user_data;
    moe_cfg_t c = {2, 8, 2, 1, 0, 1};
    return run_topk_case(dev, &c);
}

int main(void) {
    static const moe_cfg_t cfgs[] = {
        {1, 8, 1, 1, 0, 0},     /* decode: 单 token, top-1, 归一化 */
        {4, 16, 4, 1, 0, 0},    /* 小批量, top-4, 归一化 */
        {8, 64, 8, 0, 0, 0},    /* 不归一化 */
        {3, 256, 32, 1, 0, 0},  /* 大专家数, top-32, 归一化 */
        {2, 8, 4, 1, 1, 0},     /* tie-break（含全同分 token） */
        {5, 33, 3, 0, 1, 0},    /* 奇数 E + tie, 不归一化 */
        /* 大词表：E >= 8192 且 T == 1 时走两段式（段内 top-K + 归并），
         * 覆盖跨段归并、段数上限截断与 head 采样的 top-1 情形。 */
        {1, 65536, 8, 1, 0, 0},   /* 64 段 */
        {1, 200000, 4, 1, 0, 0},  /* 196 段 -> 截断到上限 */
        {1, 12000, 16, 0, 1, 0},  /* 大 E + 少量取值：跨段 tie-break */
    };
    const size_t ncfgs = sizeof(cfgs) / sizeof(cfgs[0]);

    ace_test_case_t cases[sizeof(cfgs) / sizeof(cfgs[0]) + 2];
    size_t n = 0;
    static char names[sizeof(cfgs) / sizeof(cfgs[0])][64];
    for (size_t i = 0; i < ncfgs; i++) {
        snprintf(names[i], sizeof(names[i]),
                 "topk T=%d E=%d K=%d norm=%d tie=%d",
                 cfgs[i].T, cfgs[i].E, cfgs[i].K,
                 cfgs[i].normalize, cfgs[i].tie);
        cases[n].name = names[i];
        cases[n].run = run_topk_case_dev;
        cases[n].user_data = (void*)&cfgs[i];
        n++;
    }
    cases[n].name = "topk K==E all-tie";
    cases[n].run = run_topk_tiny;
    cases[n].user_data = NULL;
    n++;
    cases[n].name = "topk ACE_INVOKE path";
    cases[n].run = run_topk_invoke;
    cases[n].user_data = NULL;
    n++;

    return ace_test_run_devices("MoE TopK Softmax Tests", cases, n);
}
