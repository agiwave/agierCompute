/**
 * @file test_gemv_q4k.c
 * @brief Portability test for the Q4_K quantized GEMV primitive (k_gemv_q4k)
 *
 * One ACE_KERNEL source runs on every backend (CPU/CUDA/HIP/OpenCL/Vulkan)
 * with FLOAT32 / FLOAT16 / BFLOAT16 activations and outputs.
 * Covers K multiple of 256, tail K and tiny shapes.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(gemv_q4k_test,
    void gemv_q4k_test(int N, int K, T* x, unsigned int* wq, T* y) {
        ACE_SHARED(float, work, 256);
        k_gemv_quant(x, wq, ACE_DTYPE_Q4_K, y, N, K, work);
    }
)

ACE_KERNEL(gemv_q4k_batch_test,
    void gemv_q4k_batch_test(int N, int K, int M, T* x, unsigned int* wq, T* y) {
        ACE_SHARED(float, work, 256);
        k_gemv_q4k_batch(x, wq, y, N, K, M, work);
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
        float v;
        memcpy(&v, p, sizeof(v));
        return v;
    }
    uint16_t h;
    memcpy(&h, p, sizeof(h));
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? float16_to_float(h) : bfloat16_to_float(h);
}

static void host_write(unsigned char* raw, int idx, const gemv_cfg_t* cfg, float v) {
    unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        memcpy(p, &v, sizeof(v));
        return;
    }
    uint16_t h = (cfg->dtype == ACE_DTYPE_FLOAT16) ? float_to_float16(v)
                                                    : float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

static int get_scale_min_k4(int j, const int* scales_bytes, int* d, int* m) {
    if (j < 4) {
        *d = scales_bytes[j] & 63;
        *m = scales_bytes[j + 4] & 63;
    } else {
        *d = (scales_bytes[j + 4] & 15) | ((scales_bytes[j - 4] >> 6) << 4);
        *m = (scales_bytes[j + 4] >> 4) | ((scales_bytes[j] >> 6) << 4);
    }
    return 0;
}

static float host_decode_q4k(const unsigned int* wq, int row, int nb, int k) {
    int b = k >> 8;
    int kk = k & 255;
    int base = (row * nb + b) * 36;
    #define QB(off) ((int)((wq[base + ((off) >> 2)] >> (((off) & 3) * 8)) & 255u))
    int scales[12];
    for (int i = 0; i < 12; i++) scales[i] = QB(4 + i);
    int j = kk >> 5;
    int sc, mn;
    get_scale_min_k4(j, scales, &sc, &mn);
    int g = kk >> 6, l = kk & 31;
    int q = QB(16 + 32 * g + l);
    q = (j & 1) ? (q >> 4) : (q & 15);
    unsigned int db = (unsigned int)(QB(0) | (QB(1) << 8));
    unsigned int mb = (unsigned int)(QB(2) | (QB(3) << 8));
    float d = float16_to_float((ace_float16_t)db);
    float dm = float16_to_float((ace_float16_t)mb);
    #undef QB
    return d * (float)sc * (float)q - dm * (float)mn;
}

static int run_gemv_q4k_shape(ace_device_t dev, const gemv_cfg_t* cfg, int N, int K) {
    const int nb = (K + 255) / 256;
    const int kw = nb * 36;
    const size_t xbytes = (size_t)K * cfg->elem_size;
    const size_t wbytes = (size_t)N * kw * sizeof(unsigned int);
    const size_t ybytes = (size_t)N * cfg->elem_size;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* hy = (unsigned char*)calloc(1, ybytes);
    unsigned int* hw = (unsigned int*)calloc(1, wbytes);
    if (!hx || !hy || !hw) {
        free(hx); free(hy); free(hw);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }

    for (int k = 0; k < K; k++)
        host_write(hx, k, cfg, (float)(((k * 5) % 9) - 4) * 0.125f);

    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            unsigned char blk[144];
            uint16_t d = float_to_float16(0.0001220703125f);
            uint16_t dmin = float_to_float16(0.00006103515625f);
            blk[0] = (unsigned char)(d & 0xFF);
            blk[1] = (unsigned char)(d >> 8);
            blk[2] = (unsigned char)(dmin & 0xFF);
            blk[3] = (unsigned char)(dmin >> 8);
            for (int i = 0; i < 12; i++) blk[4 + i] = (unsigned char)((n * 37 + b * 13 + i * 7) & 0xFF);
            for (int i = 0; i < 128; i++) blk[16 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
            for (int i = 0; i < 36; i++) {
                unsigned int w = (unsigned int)blk[4 * i] |
                                 ((unsigned int)blk[4 * i + 1] << 8) |
                                 ((unsigned int)blk[4 * i + 2] << 16) |
                                 ((unsigned int)blk[4 * i + 3] << 24);
                hw[(n * nb + b) * 36 + i] = w;
            }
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
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_gemv_q4k_test(), cfg->dtype,
                                     &launch, args, sizes, 5) == ACE_OK);
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, ybytes) == ACE_OK);

    for (int n = 0; n < N; n++) {
        double expected = 0.0;
        for (int k = 0; k < K; k++) {
            float xv = host_read(hx, k, cfg);
            expected += (double)xv * (double)host_decode_q4k(hw, n, nb, k);
        }
        float actual = host_read(hy, n, cfg);
        if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
            ace_test_failf(__FILE__, __LINE__,
                           "%s GEMV_Q4K N=%d K=%d at row %d: got %g expected %g",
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

static int run_gemv_q4k_batch_shape(ace_device_t dev, const gemv_cfg_t* cfg,
                                    int N, int K, int M) {
    const int nb = (K + 255) / 256;
    const int kw = nb * 36;
    const size_t xbytes = (size_t)M * K * cfg->elem_size;
    const size_t wbytes = (size_t)N * kw * sizeof(unsigned int);
    const size_t ybytes = (size_t)M * N * cfg->elem_size;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* hy = (unsigned char*)calloc(1, ybytes);
    unsigned int* hw = (unsigned int*)calloc(1, wbytes);
    if (!hx || !hy || !hw) {
        free(hx); free(hy); free(hw);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    for (int m = 0; m < M; m++)
        for (int k = 0; k < K; k++)
            host_write(hx, m * K + k, cfg, (float)((((m + 1) * k * 5) % 9) - 4) * 0.125f);

    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            unsigned char blk[144];
            uint16_t d = float_to_float16(0.0001220703125f);
            uint16_t dmin = float_to_float16(0.00006103515625f);
            blk[0] = (unsigned char)(d & 0xFF);
            blk[1] = (unsigned char)(d >> 8);
            blk[2] = (unsigned char)(dmin & 0xFF);
            blk[3] = (unsigned char)(dmin >> 8);
            for (int i = 0; i < 12; i++) blk[4 + i] = (unsigned char)((n * 37 + b * 13 + i * 7) & 0xFF);
            for (int i = 0; i < 128; i++) blk[16 + i] = (unsigned char)((n * 11 + b * 5 + i * 13) & 0xFF);
            for (int i = 0; i < 36; i++) {
                unsigned int w = (unsigned int)blk[4 * i] |
                                 ((unsigned int)blk[4 * i + 1] << 8) |
                                 ((unsigned int)blk[4 * i + 2] << 16) |
                                 ((unsigned int)blk[4 * i + 3] << 24);
                hw[(n * nb + b) * 36 + i] = w;
            }
        }
    }

    ace_buffer_t bx = NULL, bw = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, xbytes, &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wbytes, &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, xbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, wbytes) == ACE_OK);

    int aN = N, aK = K, aM = M;
    void* args[] = {&aN, &aK, &aM, bx, bw, by};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
    ace_launch_config_t launch = ace_launch_gemv_q4k(N);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_gemv_q4k_batch_test(), cfg->dtype,
                                     &launch, args, sizes, 6) == ACE_OK);
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, ybytes) == ACE_OK);

    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double expected = 0.0;
            for (int k = 0; k < K; k++) {
                float xv = host_read(hx, m * K + k, cfg);
                expected += (double)xv * (double)host_decode_q4k(hw, n, nb, k);
            }
            float actual = host_read(hy, m * N + n, cfg);
            if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s GEMV_Q4K_BATCH M=%d N=%d K=%d at (%d,%d): got %g expected %g",
                               cfg->name, M, N, K, m, n, actual, expected);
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

static int run_gemv_q4k(ace_device_t dev, void* user_data) {
    const gemv_cfg_t* cfg = (const gemv_cfg_t*)user_data;
    int rc = run_gemv_q4k_shape(dev, cfg, 37, 512);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q4k_shape(dev, cfg, 1, 256);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q4k_shape(dev, cfg, 9, 300);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q4k_shape(dev, cfg, 16, 768);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q4k_batch_shape(dev, cfg, 5, 512, 1);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q4k_batch_shape(dev, cfg, 17, 512, 4);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q4k_batch_shape(dev, cfg, 9, 300, 8);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q4k_batch_shape(dev, cfg, 1, 256, 2);
    return rc;
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_gemv_q4k;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("GEMV_Q4K Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
