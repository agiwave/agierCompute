/**
 * @file test_gemm_int8.c
 * @brief Portability test for INT8-input mixed-precision GEMM (k_gemm_int8)
 *
 * One ACE_KERNEL source runs on every backend (CPU/CUDA/HIP/OpenCL/Vulkan):
 * int8 inputs, T outputs (FLOAT32/FLOAT16/BFLOAT16).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(gemm_int8,
    void gemm_int8(int M, int N, int K, signed char* A, signed char* B, T* C,
                   int lda, int ldb, int ldc, int tb) {
        k_gemm_tile(A, B, C, M, N, K, lda, ldb, ldc, tb, 1);
    }
)

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tolerance;
} cfg_t;

static cfg_t g_cfgs[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1e-2f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 0.15f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 0.5f},
};

static float host_read_out(const unsigned char* raw, int idx, const cfg_t* cfg) {
    const unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        float v; memcpy(&v, p, sizeof(v)); return v;
    }
    uint16_t h; memcpy(&h, p, sizeof(h));
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? float16_to_float(h) : bfloat16_to_float(h);
}

static int run_shape(ace_device_t dev, const cfg_t* cfg, int M, int N, int K, int tb) {
    const int lda = K;
    const int ldb = tb ? K : N;
    const int ldc = N;
    const size_t abytes = (size_t)M * lda * sizeof(int8_t);
    const size_t bbytes = (size_t)(tb ? N : K) * ldb * sizeof(int8_t);
    const size_t cbytes = (size_t)M * ldc * cfg->elem_size;

    signed char* hA = (signed char*)calloc(1, abytes ? abytes : 1);
    signed char* hB = (signed char*)calloc(1, bbytes ? bbytes : 1);
    unsigned char* hC = (unsigned char*)calloc(1, cbytes ? cbytes : 1);
    if (!hA || !hB || !hC) { free(hA); free(hB); free(hC); return ACE_TEST_FAIL; }
    for (int i = 0; i < M * lda; i++) hA[i] = (int8_t)(((i * 7) % 13) - 6);
    for (int i = 0; i < (tb ? N : K) * ldb; i++) hB[i] = (int8_t)(((i * 5) % 11) - 5);

    ace_buffer_t bA=NULL,bB=NULL,bC=NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, abytes?abytes:1, &bA) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bbytes?bbytes:1, &bB) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, cbytes?cbytes:1, &bC) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bA, hA, abytes?abytes:1) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bB, hB, bbytes?bbytes:1) == ACE_OK);

    int aM=M,aN=N,aK=K,alda=lda,aldb=ldb,aldc=ldc,atb=tb;
    void* args[] = {&aM,&aN,&aK,bA,bB,bC,&alda,&aldb,&aldc,&atb};
    int sizes[] = {sizeof(int),sizeof(int),sizeof(int),0,0,0,sizeof(int),sizeof(int),sizeof(int),sizeof(int)};
    ace_launch_config_t launch = ace_launch_gemm(M, N);
    ace_error_t _kr = ace_kernel_launch(dev, _ace_get_gemm_int8(), cfg->dtype,
                                     &launch, args, sizes, 10);
    if (_kr != ACE_OK) {
        ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
        free(hA); free(hB); free(hC);
        return ACE_TEST_SKIP;
    }
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bC, hC, cbytes?cbytes:1) == ACE_OK);

    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double expected = 0.0;
            for (int k = 0; k < K; k++) {
                float av = (float)hA[m*lda + k];
                float bv = tb ? (float)hB[n*ldb + k] : (float)hB[k*ldb + n];
                expected += (double)av * (double)bv;
            }
            float actual = host_read_out(hC, m*ldc + n, cfg);
            if (!(fabsf(actual - (float)expected) <= cfg->tolerance * (K>0?K:1) + 1e-2f)) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s GEMM_INT8 %dx%dx%d tb=%d at (%d,%d): got %g expected %g",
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
    cfg_t* cfg = (cfg_t*)user_data;
    int shapes[][3] = {{1,1,1},{2,3,4},{7,5,9},{64,64,64},{5,7,13}};
    for (int si = 0; si < 5; si++) {
        for (int tb = 0; tb < 2; tb++) {
            int r = run_shape(dev, cfg, shapes[si][0], shapes[si][1], shapes[si][2], tb);
            if (r != ACE_TEST_PASS) return r;
        }
    }
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_gemm;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("GEMM_INT8 Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
