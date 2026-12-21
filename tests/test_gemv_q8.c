/**
 * @file test_gemv_q8.c
 * @brief Portability test for the quantized GEMV primitive (k_gemv_q8)
 *
 * One ACE_KERNEL source runs on every backend (CPU/CUDA/HIP/OpenCL/Vulkan)
 * with FLOAT32 / FLOAT16 / BFLOAT16 activations and outputs.
 * Covers K not a multiple of 32/4 (packed tail and scale tail), tiny shapes,
 * and a medium shape.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(gemv_q8_test,
    void gemv_q8_test(int N, int K, T* x, unsigned int* wq, float* sc, T* y) {
        ACE_SHARED(float, work, 256);
        k_gemv_q8(x, wq, sc, y, N, K, work);
    }
)

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tolerance;
} gemv_cfg_t;

static gemv_cfg_t g_cfgs[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1e-2f},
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

static int run_gemv_q8_shape(ace_device_t dev, const gemv_cfg_t* cfg, int N, int K) {
    const int kw = (K + 3) / 4;
    const int scw = (K + 31) / 32;
    const size_t xbytes = (size_t)K * cfg->elem_size;
    const size_t wbytes = (size_t)N * kw * sizeof(unsigned int);
    const size_t sbytes = (size_t)N * scw * sizeof(float);
    const size_t ybytes = (size_t)N * cfg->elem_size;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* hy = (unsigned char*)calloc(1, ybytes);
    unsigned int* hw = (unsigned int*)calloc(1, wbytes);
    float* hs = (float*)calloc(1, sbytes);
    if (!hx || !hy || !hw || !hs) {
        free(hx); free(hy); free(hw); free(hs);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }

    for (int k = 0; k < K; k++)
        host_write(hx, k, cfg, (float)(((k * 5) % 9) - 4) * 0.125f);
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < scw; b++)
            hs[n * scw + b] = 0.25f + (float)((n + b * 3) % 4) * 0.0625f;
        for (int k = 0; k < K; k++) {
            int q = ((n * 7 + k * 3) % 17) - 8;
            unsigned int* word = &hw[n * kw + (k >> 2)];
            *word |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
        }
    }

    ace_buffer_t bx = NULL, bw = NULL, bs = NULL, by = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, xbytes, &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wbytes, &bw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sbytes, &bs) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &by) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, xbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bw, hw, wbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bs, hs, sbytes) == ACE_OK);

    int aN = N, aK = K;
    void* args[] = {&aN, &aK, bx, bw, bs, by};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
    ace_launch_config_t launch = ace_launch_gemv_q8(N);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_gemv_q8_test(), cfg->dtype,
                                     &launch, args, sizes, 6) == ACE_OK);
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, ybytes) == ACE_OK);

    for (int n = 0; n < N; n++) {
        double expected = 0.0;
        for (int k = 0; k < K; k++) {
            unsigned int word = hw[n * kw + (k >> 2)];
            int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
            if (q >= 128) q -= 256;
            float xv = host_read(hx, k, cfg);
            expected += (double)xv * (double)q * (double)hs[n * scw + (k >> 5)];
        }
        float actual = host_read(hy, n, cfg);
        if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
            ace_test_failf(__FILE__, __LINE__,
                           "%s GEMV_Q8 N=%d K=%d at row %d: got %g expected %g",
                           cfg->name, N, K, n, actual, expected);
            ace_buffer_free(bx); ace_buffer_free(bw);
            ace_buffer_free(bs); ace_buffer_free(by);
            free(hx); free(hy); free(hw); free(hs);
            return ACE_TEST_FAIL;
        }
    }

    ace_buffer_free(bx); ace_buffer_free(bw);
    ace_buffer_free(bs); ace_buffer_free(by);
    free(hx); free(hy); free(hw); free(hs);
    return ACE_TEST_PASS;
}

static int run_gemv_q8(ace_device_t dev, void* user_data) {
    const gemv_cfg_t* cfg = (const gemv_cfg_t*)user_data;
    int rc = run_gemv_q8_shape(dev, cfg, 37, 70);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q8_shape(dev, cfg, 1, 1);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q8_shape(dev, cfg, 9, 33);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemv_q8_shape(dev, cfg, 16, 256);
    return rc;
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_gemv_q8;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("GEMV_Q8 Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
