/**
 * @file test_gemv_q8_0.c
 * @brief Portability test for built-in GGUF Q8_0 GEMV (builtin_gemv)
 *
 * Block layout: 34 bytes / 32 elements = fp16 d + 32 signed int8.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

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
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? float16_to_float(h) : bfloat16_to_float(h);
}

static void host_write(unsigned char* raw, int idx, const gemv_cfg_t* cfg, float v) {
    unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) { memcpy(p, &v, sizeof(v)); return; }
    uint16_t h = (cfg->dtype == ACE_DTYPE_FLOAT16) ? float_to_float16(v) : float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

static float host_decode_q8_0(const unsigned char* hw, int row, int nb, int k) {
    int b = k >> 5;
    int kk = k & 31;
    const unsigned char* blk = hw + (size_t)(row * nb + b) * 34;
    uint16_t db; memcpy(&db, blk, sizeof(db));
    float d = float16_to_float((ace_float16_t)db);
    int q = (int)(signed char)blk[2 + kk];
    return d * (float)q;
}

static int run_shape(ace_device_t dev, const gemv_cfg_t* cfg, int N, int K) {
    const int nb = (K + 31) >> 5;
    const size_t xbytes = (size_t)K * cfg->elem_size;
    const size_t wbytes = (size_t)N * nb * 34;
    const size_t ybytes = (size_t)N * cfg->elem_size;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes ? xbytes : 1);
    unsigned char* hy = (unsigned char*)calloc(1, ybytes ? ybytes : 1);
    unsigned char* hw = (unsigned char*)calloc(1, wbytes ? wbytes : 1);
    if (!hx || !hy || !hw) { free(hx); free(hy); free(hw); return ACE_TEST_FAIL; }

    for (int k = 0; k < K; k++)
        host_write(hx, k, cfg, (float)(((k * 5) % 9) - 4) * 0.125f);

    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            unsigned char* blk = hw + (size_t)(n * nb + b) * 34;
            uint16_t d = float_to_float16(0.00390625f + (float)((n + b * 3) % 4) * 0.0009765625f);
            blk[0] = (unsigned char)(d & 0xFF);
            blk[1] = (unsigned char)(d >> 8);
            for (int i = 0; i < 32; i++) {
                int q = ((n * 13 + b * 7 + i * 5) % 255) - 127;
                blk[2 + i] = (unsigned char)(signed char)q;
            }
        }
    }

    ace_buffer_t bx = NULL, bw = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, xbytes ? xbytes : 1, &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wbytes ? wbytes : 1, &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes ? ybytes : 1, &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, xbytes ? xbytes : 1) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, wbytes ? wbytes : 1) == ACE_OK);

    ace_error_t kr = ace_builtin_gemv(dev, cfg->dtype, ACE_DTYPE_Q8_0,
                                      bx, bw, nullptr, by, N, K);
    if (kr != ACE_OK) {
        ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
        free(hx); free(hy); free(hw);
        return ACE_TEST_FAIL;
    }
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, ybytes ? ybytes : 1) == ACE_OK);

    for (int n = 0; n < N; n++) {
        double expected = 0.0;
        for (int k = 0; k < K; k++) {
            float xv = host_read(hx, k, cfg);
            expected += (double)xv * (double)host_decode_q8_0(hw, n, nb, k);
        }
        float actual = host_read(hy, n, cfg);
        if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
            ace_test_failf(__FILE__, __LINE__,
                           "%s GEMV_Q8_0 N=%d K=%d at row %d: got %g expected %g",
                           cfg->name, N, K, n, actual, expected);
            ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
            free(hx); free(hy); free(hw);
            return ACE_TEST_FAIL;
        }
    }

    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
    free(hx); free(hy); free(hw);
    return ACE_TEST_PASS;
}

/* small-M batch（一次算 M 列，激活 [M][K]、输出 [M][N]）。
 * K%32==0 的形状走 v1.36.0 的「lane 独占一行」快路径；K%32!=0 的形状由
 * host 判据回退通用 batch 路径，两条都要对。 */
static int run_batch(ace_device_t dev, const gemv_cfg_t* cfg, int N, int K, int M) {
    const int nb = (K + 31) >> 5;
    const size_t xbytes = (size_t)K * cfg->elem_size;
    const size_t wbytes = (size_t)N * nb * 34;
    const size_t ybytes = (size_t)N * cfg->elem_size;

    unsigned char* hx = (unsigned char*)calloc((size_t)M, xbytes);
    unsigned char* hy = (unsigned char*)calloc((size_t)M, ybytes);
    unsigned char* hw = (unsigned char*)calloc(1, wbytes);
    if (!hx || !hy || !hw) { free(hx); free(hy); free(hw); return ACE_TEST_FAIL; }

    for (int m = 0; m < M; m++)
        for (int k = 0; k < K; k++)
            host_write(hx, m * K + k, cfg, (float)(((k * 5 + m * 3) % 11) - 5) * 0.125f);

    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            unsigned char* blk = hw + (size_t)(n * nb + b) * 34;
            uint16_t d = float_to_float16(0.00390625f + (float)((n + b * 3) % 4) * 0.0009765625f);
            blk[0] = (unsigned char)(d & 0xFF);
            blk[1] = (unsigned char)(d >> 8);
            for (int i = 0; i < 32; i++) {
                int q = ((n * 13 + b * 7 + i * 5) % 255) - 127;
                blk[2 + i] = (unsigned char)(signed char)q;
            }
        }
    }

    ace_buffer_t bx = NULL, bw = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * xbytes, &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wbytes, &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)M * ybytes, &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, (size_t)M * xbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, wbytes) == ACE_OK);

    ace_error_t kr = ace_builtin_gemv_batch(dev, cfg->dtype, ACE_DTYPE_Q8_0,
                                            bx, bw, nullptr, by, N, K, M);
    if (kr != ACE_OK) {
        ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
        free(hx); free(hy); free(hw);
        return ACE_TEST_FAIL;
    }
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, (size_t)M * ybytes) == ACE_OK);

    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double expected = 0.0;
            for (int k = 0; k < K; k++) {
                float xv = host_read(hx + (size_t)m * xbytes, k, cfg);
                expected += (double)xv * (double)host_decode_q8_0(hw, n, nb, k);
            }
            float actual = host_read(hy + (size_t)m * ybytes, n, cfg);
            if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s GEMV_Q8_0 batch N=%d K=%d M=%d at col %d row %d: "
                               "got %g expected %g",
                               cfg->name, N, K, M, m, n, actual, expected);
                ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
                free(hx); free(hy); free(hw);
                return ACE_TEST_FAIL;
            }
        }
    }

    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
    free(hx); free(hy); free(hw);
    return ACE_TEST_PASS;
}

static int run_gemv_q8_0(ace_device_t dev, void* user_data) {
    const gemv_cfg_t* cfg = (const gemv_cfg_t*)user_data;
    int rc = run_shape(dev, cfg, 37, 70);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 1, 1);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 9, 33);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 16, 256);
    if (rc != ACE_TEST_PASS) return rc;
    /* batch：整块（K%32==0，快路径）与非整块（回退）各一组，M 覆盖 1/3/6/8 */
    rc = run_batch(dev, cfg, 64, 128, 6);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_batch(dev, cfg, 37, 128, 3);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_batch(dev, cfg, 70, 70, 4);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_batch(dev, cfg, 1, 32, 8);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_batch(dev, cfg, 33, 256, 1);
    return rc;
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_gemv_q8_0;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("GEMV_Q8_0 Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
