/**
 * @file test_gemm.c
 * @brief Portability test for the device-agnostic tiled GEMM primitive (k_gemm_tile)
 *
 * One ACE_KERNEL source runs on every backend (CPU/CUDA/HIP/OpenCL/Vulkan)
 * with FLOAT32 / FLOAT16 / BFLOAT16. Covers boundary tiles, non-multiple shapes,
 * and both B layouts (B[K,N] and B[N,K]^T, the LLM projection layout).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(gemm_tiled,
    void gemm_tiled(int M, int N, int K, T* A, T* B, T* C,
                    int lda, int ldb, int ldc, int tb) {
        k_gemm_tile(A, B, C, M, N, K, lda, ldb, ldc, tb, 0);
    }
)

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tolerance;
} gemm_cfg_t;

static gemm_cfg_t g_cfgs[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1e-2f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 0.15f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 0.5f},
};

static float host_read(const unsigned char* raw, int idx, const gemm_cfg_t* cfg) {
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

static void host_write(unsigned char* raw, int idx, const gemm_cfg_t* cfg, float v) {
    unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        memcpy(p, &v, sizeof(v));
        return;
    }
    uint16_t h = (cfg->dtype == ACE_DTYPE_FLOAT16) ? float_to_float16(v)
                                                    : float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

static int run_gemm_shape(ace_device_t dev, const gemm_cfg_t* cfg,
                          int M, int N, int K, int tb) {
    const int lda = K;
    const int ldb = tb ? K : N;
    const int ldc = N;
    const size_t abytes = (size_t)M * lda * cfg->elem_size;
    const size_t bbytes = (size_t)(tb ? N : K) * ldb * cfg->elem_size;
    const size_t cbytes = (size_t)M * ldc * cfg->elem_size;

    unsigned char* hA = (unsigned char*)calloc(1, abytes);
    unsigned char* hB = (unsigned char*)calloc(1, bbytes);
    unsigned char* hC = (unsigned char*)calloc(1, cbytes);
    if (!hA || !hB || !hC) {
        free(hA); free(hB); free(hC);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < M * lda; i++)
        host_write(hA, i, cfg, (float)(((i * 7) % 13) - 6) * 0.125f);
    for (int i = 0; i < (tb ? N : K) * ldb; i++)
        host_write(hB, i, cfg, (float)(((i * 5) % 11) - 5) * 0.125f);

    ace_buffer_t bA = NULL, bB = NULL, bC = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, abytes, &bA) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bbytes, &bB) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, cbytes, &bC) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bA, hA, abytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bB, hB, bbytes) == ACE_OK);

    int aM = M, aN = N, aK = K, alda = lda, aldb = ldb, aldc = ldc, atb = tb;
    void* args[] = {&aM, &aN, &aK, bA, bB, bC, &alda, &aldb, &aldc, &atb};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0,
                   sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
    ace_launch_config_t launch = ace_launch_gemm(M, N);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_gemm_tiled(), cfg->dtype,
                                     &launch, args, sizes, 10) == ACE_OK);
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bC, hC, cbytes) == ACE_OK);

    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double expected = 0.0;
            for (int k = 0; k < K; k++) {
                float av = host_read(hA, m * lda + k, cfg);
                float bv = tb ? host_read(hB, n * ldb + k, cfg)
                              : host_read(hB, k * ldb + n, cfg);
                expected += (double)av * (double)bv;
            }
            float actual = host_read(hC, m * ldc + n, cfg);
            if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s GEMM %dx%dx%d tb=%d at (%d,%d): got %g expected %g",
                               cfg->name, M, N, K, tb, m, n, actual, expected);
                ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
                free(hA); free(hB); free(hC);
                return ACE_TEST_FAIL;
            }
        }
    }

    ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
    free(hA); free(hB); free(hC);
    return ACE_TEST_PASS;
}

static int run_gemm(ace_device_t dev, void* user_data) {
    const gemm_cfg_t* cfg = (const gemm_cfg_t*)user_data;
    int rc = run_gemm_shape(dev, cfg, 70, 65, 40, 0);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemm_shape(dev, cfg, 70, 65, 40, 1);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemm_shape(dev, cfg, 9, 17, 5, 0);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemm_shape(dev, cfg, 9, 17, 5, 1);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_gemm_shape(dev, cfg, 128, 128, 64, 1);
    return rc;
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_gemm;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("GEMM Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
