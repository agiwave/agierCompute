/**
 * @file test_gemv_q5k.c
 * @brief Portability test for native GGUF Q5_K GEMV (k_gemv_q5k)
 *
 * Block layout: 176 bytes / 256 elements
 *   d(2) dmin(2) scales(12) qh(32) qs(128)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(gemv_q5k_test,
    void gemv_q5k_test(int N, int K, T* x, unsigned int* wq, T* y) {
        ACE_SHARED(float, work, 256);
        k_gemv_q5k(x, wq, y, N, K, work);
    }
)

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

static float host_decode_q5k(const unsigned char* hw, int row, int nb, int k) {
    int b = k >> 8, kk = k & 255;
    const unsigned char* blk = hw + (size_t)(row * nb + b) * 176;
    float d = host_half(blk);
    float dm = host_half(blk + 2);
    int j = kk >> 5;
    int sc, mn;
    if (j < 4) {
        sc = blk[4 + j] & 63;
        mn = blk[8 + j] & 63;
    } else {
        sc = (blk[8 + j] & 15) | ((blk[j] >> 6) << 4);
        mn = (blk[8 + j] >> 4) | ((blk[4 + j] >> 6) << 4);
    }
    int g = kk >> 6, nib = (kk >> 5) & 1, l = kk & 31;
    int ql = blk[48 + g * 32 + l];
    int lo = nib ? (ql >> 4) : (ql & 15);
    int qh = blk[16 + l];
    int bit = (qh >> (2 * g + nib)) & 1;
    int q = lo + (bit ? 16 : 0);
    return d * (float)sc * (float)q - dm * (float)mn;
}

static int run_shape(ace_device_t dev, const gemv_cfg_t* cfg, int N, int K) {
    const int nb = (K + 255) / 256;
    const size_t xbytes = (size_t)K * cfg->elem_size;
    const size_t wbytes = (size_t)N * nb * 176;
    const size_t ybytes = (size_t)N * cfg->elem_size;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* hy = (unsigned char*)calloc(1, ybytes);
    unsigned char* hw = (unsigned char*)calloc(1, wbytes);
    if (!hx || !hy || !hw) { free(hx); free(hy); free(hw); return ACE_TEST_FAIL; }

    for (int k = 0; k < K; k++)
        host_write(hx, k, cfg, (float)(((k * 5) % 9) - 4) * 0.125f);

    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            unsigned char* blk = hw + (size_t)(n * nb + b) * 176;
            uint16_t d = float_to_float16(0.0001220703125f);
            uint16_t dmin = float_to_float16(0.00006103515625f);
            blk[0] = (unsigned char)(d & 0xFF);
            blk[1] = (unsigned char)(d >> 8);
            blk[2] = (unsigned char)(dmin & 0xFF);
            blk[3] = (unsigned char)(dmin >> 8);
            for (int i = 0; i < 12; i++) blk[4 + i] = (unsigned char)((n * 37 + b * 13 + i * 7) & 0xFF);
            for (int i = 0; i < 32; i++) blk[16 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
            for (int i = 0; i < 128; i++) blk[48 + i] = (unsigned char)((n * 17 + b * 3 + i * 11) & 0xFF);
        }
    }

    ace_buffer_t bx = NULL, bw = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, xbytes, &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wbytes, &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, xbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, wbytes) == ACE_OK);

    int aN = N, aK = K;
    void* args[] = {&aN, &aK, bx, bw, by};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0};
    ace_launch_config_t launch = ace_launch_gemv_q4k(N);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_gemv_q5k_test(), cfg->dtype,
                                     &launch, args, sizes, 5) == ACE_OK);
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, ybytes) == ACE_OK);

    for (int n = 0; n < N; n++) {
        double expected = 0.0;
        for (int k = 0; k < K; k++) {
            float xv = host_read(hx, k, cfg);
            expected += (double)xv * (double)host_decode_q5k(hw, n, nb, k);
        }
        float actual = host_read(hy, n, cfg);
        if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
            ace_test_failf(__FILE__, __LINE__,
                           "%s GEMV_Q5K N=%d K=%d at row %d: got %g expected %g",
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

static int run_gemv_q5k(ace_device_t dev, void* user_data) {
    const gemv_cfg_t* cfg = (const gemv_cfg_t*)user_data;
    int rc = run_shape(dev, cfg, 37, 512);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 1, 256);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 9, 300);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_shape(dev, cfg, 16, 768);
    return rc;
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_gemv_q5k;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("GEMV_Q5K Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
