/**
 * @file test_async.c
 * @brief 异步流执行测试：builtin 内核在 stream 上提交与同步
 *
 * 覆盖：
 *   - ace_builtin_topk_softmax_async / ACE_INVOKE_ASYNC(builtin_topk_softmax)
 *   - ace_builtin_gemv_async（Q8_PACKED）
 *   - ace_builtin_attention_async（GQA + int8 KV）
 *   - 同一 stream 上连续提交多个内核，单次 ace_stream_sync 后校验结果
 *
 * CUDA/HIP 上为真正异步入队（非空 stream 不阻塞）；OpenCL 入队到流队列；
 * Vulkan/CPU 语义一致（可能同步执行）。所有后端结果必须与 host 参考一致。
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
#include "ace_test.h"

static uint32_t g_rng = 0x1234567u;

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

/* ---------------- topk_softmax 异步 ---------------- */

#define TOPK_T 4
#define TOPK_E 16
#define TOPK_K 4

static int run_topk_async(ace_device_t dev, ace_stream_t stream) {
    float hlog[TOPK_T * TOPK_E];
    for (int i = 0; i < TOPK_T * TOPK_E; i++) hlog[i] = rng_uniform(-3.0f, 3.0f);

    int hidx_ref[TOPK_T * TOPK_K];
    float hw_ref[TOPK_T * TOPK_K];
    for (int t = 0; t < TOPK_T; t++) {
        const float* row = hlog + t * TOPK_E;
        float mx = -FLT_MAX;
        for (int e = 0; e < TOPK_E; e++) if (row[e] > mx) mx = row[e];
        float den = 0.0f;
        for (int e = 0; e < TOPK_E; e++) den += expf(row[e] - mx);
        float inv = 1.0f / den;
        int used[TOPK_E];
        memset(used, 0, sizeof(used));
        float wsum = 0.0f;
        for (int k = 0; k < TOPK_K; k++) {
            int be = -1;
            float bv = -FLT_MAX;
            for (int e = 0; e < TOPK_E; e++) {
                if (used[e]) continue;
                if (row[e] > bv) { bv = row[e]; be = e; }
            }
            used[be] = 1;
            hidx_ref[t * TOPK_K + k] = be;
            hw_ref[t * TOPK_K + k] = expf(bv - mx) * inv;
            wsum += hw_ref[t * TOPK_K + k];
        }
        for (int k = 0; k < TOPK_K; k++) hw_ref[t * TOPK_K + k] /= wsum;
    }

    ace_buffer_t blog = NULL, bidx = NULL, bw = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hlog), &blog) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hidx_ref), &bidx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hw_ref), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(blog, hlog, sizeof(hlog)) == ACE_OK);

    int T = TOPK_T, E = TOPK_E, K = TOPK_K, normalize = 1;
    ACE_TEST_CHECK(ace_builtin_topk_softmax_async(dev, T, E, K, normalize,
                                                  blog, bidx, bw, stream) == ACE_OK);
    /* 同一 stream 上再提交一次（写不同缓冲）验证多次入队与顺序。 */
    ace_buffer_t bidx2 = NULL, bw2 = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hidx_ref), &bidx2) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hw_ref), &bw2) == ACE_OK);
    ACE_TEST_CHECK(ACE_INVOKE_ASYNC(dev, builtin_topk_softmax, ACE_DTYPE_FLOAT32,
                                    (size_t)T, stream, T, E, K, normalize,
                                    blog, bidx2, bw2) == ACE_OK);

    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);

    int hidx[TOPK_T * TOPK_K];
    float hw[TOPK_T * TOPK_K];
    int hidx2[TOPK_T * TOPK_K];
    float hw2[TOPK_T * TOPK_K];
    ACE_TEST_CHECK(ace_buffer_read(bidx, hidx, sizeof(hidx)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bw, hw, sizeof(hw)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bidx2, hidx2, sizeof(hidx2)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bw2, hw2, sizeof(hw2)) == ACE_OK);

    for (int i = 0; i < TOPK_T * TOPK_K; i++) {
        ACE_TEST_CHECK_MSG(hidx[i] == hidx_ref[i] && hidx2[i] == hidx_ref[i],
                           "async topk idx[%d]: %d/%d vs %d",
                           i, hidx[i], hidx2[i], hidx_ref[i]);
        ACE_TEST_CHECK_MSG(fabsf(hw[i] - hw_ref[i]) <= 1e-4f &&
                           fabsf(hw2[i] - hw_ref[i]) <= 1e-4f,
                           "async topk weight[%d]: %g/%g vs %g",
                           i, hw[i], hw2[i], hw_ref[i]);
    }

    ace_buffer_free(blog);
    ace_buffer_free(bidx);
    ace_buffer_free(bw);
    ace_buffer_free(bidx2);
    ace_buffer_free(bw2);
    return ACE_TEST_PASS;
}

/* ---------------- Q8_PACKED GEMV 异步 ---------------- */

#define GEMV_N 8
#define GEMV_K 32

static int run_gemv_async(ace_device_t dev, ace_stream_t stream) {
    float hx[GEMV_K];
    for (int k = 0; k < GEMV_K; k++) hx[k] = rng_uniform(-1.5f, 1.5f);

    /* 打包 int8 权重：每 4 个 int8 一个小端 uint32 字。 */
    unsigned int hw[(GEMV_N * GEMV_K) / 4];
    signed char q[GEMV_N][GEMV_K];
    for (int r = 0; r < GEMV_N; r++) {
        for (int k = 0; k < GEMV_K; k++) {
            q[r][k] = (signed char)((int)(rng_next() % 201) - 100);
        }
    }
    for (int r = 0; r < GEMV_N; r++) {
        for (int k = 0; k < GEMV_K; k += 4) {
            unsigned int word = 0;
            for (int j = 0; j < 4; j++) {
                word |= ((unsigned int)(unsigned char)q[r][k + j]) << (j * 8);
            }
            hw[(r * GEMV_K + k) / 4] = word;
        }
    }
    /* sc[N][ceil(K/32)]：每行一个缩放（K=32 时仅 1 个）。 */
    float hsc[GEMV_N];
    for (int r = 0; r < GEMV_N; r++) hsc[r] = rng_uniform(0.002f, 0.02f);

    float hy_ref[GEMV_N];
    for (int r = 0; r < GEMV_N; r++) {
        float s = 0.0f;
        for (int k = 0; k < GEMV_K; k++) s += hx[k] * (float)q[r][k] * hsc[r];
        hy_ref[r] = s;
    }

    ace_buffer_t bx = NULL, bw = NULL, bsc = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hx), &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hw), &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hsc), &bsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hy_ref), &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, sizeof(hx)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, sizeof(hw)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsc, hsc, sizeof(hsc)) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_gemv_async(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_PACKED,
                                          bx, bw, bsc, by, GEMV_N, GEMV_K,
                                          stream) == ACE_OK);
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);

    float hy[GEMV_N];
    ACE_TEST_CHECK(ace_buffer_read(by, hy, sizeof(hy)) == ACE_OK);
    for (int r = 0; r < GEMV_N; r++) {
        float tol = 1e-3f + 1e-4f * fabsf(hy_ref[r]);
        ACE_TEST_CHECK_MSG(fabsf(hy[r] - hy_ref[r]) <= tol,
                           "async gemv[%d]: %g vs %g", r, hy[r], hy_ref[r]);
    }

    ace_buffer_free(bx);
    ace_buffer_free(bw);
    ace_buffer_free(bsc);
    ace_buffer_free(by);
    return ACE_TEST_PASS;
}

/* ---------------- GQA + int8 KV 注意力异步 ---------------- */

#define ATT_M 1
#define ATT_N 8
#define ATT_H 2
#define ATT_HKV 1
#define ATT_D 8

static int run_attention_async(ace_device_t dev, ace_stream_t stream) {
    float hq[ATT_M * ATT_H * ATT_D];
    signed char hkq[ATT_N * ATT_HKV * ATT_D];
    signed char hvq[ATT_N * ATT_HKV * ATT_D];
    float hksc[ATT_N * ATT_HKV];
    float hvsc[ATT_N * ATT_HKV];

    for (int i = 0; i < ATT_M * ATT_H * ATT_D; i++) hq[i] = rng_uniform(-1.0f, 1.0f);
    for (int i = 0; i < ATT_N * ATT_HKV * ATT_D; i++) {
        hkq[i] = (signed char)((int)(rng_next() % 200) - 100);
        hvq[i] = (signed char)((int)(rng_next() % 200) - 100);
    }
    for (int i = 0; i < ATT_N * ATT_HKV; i++) {
        hksc[i] = rng_uniform(0.005f, 0.02f);
        hvsc[i] = rng_uniform(0.005f, 0.02f);
    }

    float scale = 1.0f / sqrtf((float)ATT_D);
    float ho_ref[ATT_M * ATT_H * ATT_D];
    int gq = ATT_H / ATT_HKV;
    for (int m = 0; m < ATT_M; m++) {
        int cur = ATT_N - ATT_M + m;
        int hi = cur + 1;
        if (hi > ATT_N) hi = ATT_N;
        for (int h = 0; h < ATT_H; h++) {
            int hk = h / gq;
            size_t qbase = ((size_t)m * ATT_H + h) * ATT_D;
            float acc[ATT_D];
            for (int d = 0; d < ATT_D; d++) acc[d] = 0.0f;
            float mx = -FLT_MAX, den = 0.0f;
            for (int n = 0; n < hi; n++) {
                size_t kvbase = ((size_t)n * ATT_HKV + hk) * ATT_D;
                float score = 0.0f;
                for (int d = 0; d < ATT_D; d++) {
                    score += hq[qbase + d] * (float)hkq[kvbase + d] *
                             hksc[n * ATT_HKV + hk];
                }
                score *= scale;
                float nmx = (score > mx) ? score : mx;
                float alpha = expf(mx - nmx);
                float p = expf(score - nmx);
                den = den * alpha + p;
                for (int d = 0; d < ATT_D; d++) {
                    acc[d] = acc[d] * alpha +
                             p * ((float)hvq[kvbase + d] * hvsc[n * ATT_HKV + hk]);
                }
                mx = nmx;
            }
            float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
            for (int d = 0; d < ATT_D; d++) ho_ref[qbase + d] = acc[d] * inv;
        }
    }

    ace_buffer_t bq = NULL, bkq = NULL, bvq = NULL, bksc = NULL, bvsc = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hq), &bq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hkq), &bkq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hvq), &bvq) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hksc), &bksc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(hvsc), &bvsc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(ho_ref), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bq, hq, sizeof(hq)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bkq, hkq, sizeof(hkq)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bvq, hvq, sizeof(hvq)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bksc, hksc, sizeof(hksc)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bvsc, hvsc, sizeof(hvsc)) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_attention_async(dev, ACE_DTYPE_FLOAT32,
                                               ATT_M, ATT_N, ATT_H, ATT_HKV, ATT_D,
                                               scale, 1, 0,
                                               bq, bkq, bvq, bksc, bvsc, bo,
                                               stream) == ACE_OK);
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);

    float ho[ATT_M * ATT_H * ATT_D];
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, sizeof(ho)) == ACE_OK);
    for (int i = 0; i < ATT_M * ATT_H * ATT_D; i++) {
        float tol = 1e-3f + 1e-3f * fabsf(ho_ref[i]);
        ACE_TEST_CHECK_MSG(fabsf(ho[i] - ho_ref[i]) <= tol,
                           "async attention[%d]: %g vs %g", i, ho[i], ho_ref[i]);
    }

    ace_buffer_free(bq);
    ace_buffer_free(bkq);
    ace_buffer_free(bvq);
    ace_buffer_free(bksc);
    ace_buffer_free(bvsc);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_async_suite(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_stream_t stream = NULL;
    ace_error_t rc = ace_stream_create(dev, &stream);
    if (rc == ACE_ERROR_NOT_SUPPORTED) return ACE_TEST_PASS; /* 后端不支持流则跳过 */
    ACE_TEST_CHECK_MSG(rc == ACE_OK && stream != NULL,
                       "ace_stream_create rc=%d", (int)rc);

    int r = run_topk_async(dev, stream);
    if (r == ACE_TEST_PASS) r = run_gemv_async(dev, stream);
    if (r == ACE_TEST_PASS) r = run_attention_async(dev, stream);

    ace_stream_destroy(stream);
    return r;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"async stream builtin kernels", run_async_suite, NULL},
    };
    return ace_test_run_devices("Async Stream Tests", cases, 1);
}
