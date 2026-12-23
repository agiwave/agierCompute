/**
 * @file test_gemv_q6k.c
 * @brief Portability test for built-in GGUF Q6_K GEMV (builtin_gemv)
 *
 * Block layout: 210 bytes / 256 elements（GGUF 原样，d 在末尾）
 *   ql(128) qh(64) scales(16) d(2)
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

static float host_half(const unsigned char* p) {
    uint16_t h; memcpy(&h, p, sizeof(h));
    return float16_to_float((ace_float16_t)h);
}

static float host_decode_q6k(const unsigned char* hw, int row, int nb, int k) {
    int b = k >> 8, kk = k & 255;
    const unsigned char* blk = hw + (size_t)(row * nb + b) * 210;
    float d = host_half(blk + 208);
    int n = kk >> 7, seg = (kk >> 5) & 3, l = kk & 31;
    int ql = blk[n * 64 + (seg & 1) * 32 + l];
    int lo = (seg >> 1) ? (ql >> 4) : (ql & 15);
    int qh = blk[128 + n * 32 + l];
    int hi = (qh >> (seg * 2)) & 3;
    int q = lo | (hi << 4);
    int si = n * 8 + seg * 2 + (l >> 4);
    int sc = (int)(signed char)blk[192 + si];
    return d * (float)sc * (float)(q - 32);
}

static int run_shape(ace_device_t dev, const gemv_cfg_t* cfg, int N, int K) {
    const int nb = (K + 255) / 256;
    const size_t xbytes = (size_t)K * cfg->elem_size;
    const size_t wbytes = (size_t)N * nb * 210;
    const size_t ybytes = (size_t)N * cfg->elem_size;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* hy = (unsigned char*)calloc(1, ybytes);
    unsigned char* hw = (unsigned char*)calloc(1, wbytes);
    if (!hx || !hy || !hw) { free(hx); free(hy); free(hw); return ACE_TEST_FAIL; }

    for (int k = 0; k < K; k++)
        host_write(hx, k, cfg, (float)(((k * 5) % 9) - 4) * 0.125f);

    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            unsigned char* blk = hw + (size_t)(n * nb + b) * 210;
            uint16_t d = float_to_float16(0.0001220703125f);
            blk[208] = (unsigned char)(d & 0xFF);
            blk[209] = (unsigned char)(d >> 8);
            for (int i = 0; i < 128; i++) blk[i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
            for (int i = 0; i < 64; i++) blk[128 + i] = (unsigned char)((n * 7 + b * 3 + i * 17) & 0xFF);
            for (int i = 0; i < 16; i++) {
                int sc = ((n * 5 + b * 3 + i * 7) % 31) - 15; /* -15..15 */
                blk[192 + i] = (unsigned char)(signed char)sc;
            }
        }
    }

    ace_buffer_t bx = NULL, bw = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, xbytes, &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wbytes, &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, xbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, wbytes) == ACE_OK);

    ACE_TEST_CHECK(ace_builtin_gemv(dev, cfg->dtype, ACE_DTYPE_Q6_K,
                                    bx, bw, nullptr, by, N, K) == ACE_OK);
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, ybytes) == ACE_OK);

    for (int n = 0; n < N; n++) {
        double expected = 0.0;
        for (int k = 0; k < K; k++) {
            float xv = host_read(hx, k, cfg);
            expected += (double)xv * (double)host_decode_q6k(hw, n, nb, k);
        }
        float actual = host_read(hy, n, cfg);
        if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
            ace_test_failf(__FILE__, __LINE__,
                           "%s GEMV_Q6K N=%d K=%d at row %d: got %g expected %g",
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

static int run_gemv_q6k(ace_device_t dev, void* user_data) {
    const gemv_cfg_t* cfg = (const gemv_cfg_t*)user_data;
    int rc = run_shape(dev, cfg, 37, 512);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 1, 256);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 9, 300);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 16, 768);
    if (rc != ACE_TEST_PASS) return rc;
    /* v1.15.0 单列快路径：K>=2*wave*32 才满占用（wave64 即 K>=2048），
     * 512x2048 覆盖 RQ=2、4096x2048 覆盖 RQ=4。 */
    rc = run_shape(dev, cfg, 512, 2048);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 4096, 2048);
    return rc;
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_gemv_q6k;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("GEMV_Q6K Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
