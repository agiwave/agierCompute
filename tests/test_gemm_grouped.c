/**
 * @file test_gemm_grouped.c
 * @brief MoE 分组 GEMM (k_gemm_grouped) portability test
 *
 * One ACE_KERNEL source runs on every backend (CPU/CUDA/HIP/OpenCL/Vulkan):
 * int8 inputs, T outputs. Tokens are pre-sorted by expert; each expert owns a
 * K*N weight block. group_start/group_size are tile-aligned (host-side padding).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(gemm_grouped,
    void gemm_grouped(int N, int K, int E, signed char* A, signed char* B, T* C,
                      const int* G, const int* GS,
                      int lda, int ldb, int ldc, int tb) {
        k_gemm_grouped(A, B, C, N, K, E, G, GS, lda, ldb, ldc, tb, 1);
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
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 1e-2f},   /* |sum| <= 1920 < 2048: fp16 exact */
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 16.0f},   /* bf16 mantissa 7 bits */
};

static float host_read_out(const unsigned char* raw, int idx, const cfg_t* cfg) {
    const unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        float v; memcpy(&v, p, sizeof(v)); return v;
    }
    uint16_t h; memcpy(&h, p, sizeof(h));
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? float16_to_float(h) : bfloat16_to_float(h);
}

static int run_case(ace_device_t dev, const cfg_t* cfg, int E, const int* counts, int N, int K) {
    int starts[64], sizes[64];
    if (E > 64) return ACE_TEST_FAIL;
    int M = ace_group_layout(counts, E, starts, sizes);

    size_t abytes = (size_t)M * K;                 /* int8 A[M,K] */
    size_t bbytes = (size_t)E * K * N;             /* int8 B[E][K,N] */
    size_t cbytes = (size_t)M * N * cfg->elem_size;

    signed char* hA = (signed char*)calloc(1, abytes ? abytes : 1);
    signed char* hB = (signed char*)calloc(1, bbytes ? bbytes : 1);
    unsigned char* hC = (unsigned char*)calloc(1, cbytes ? cbytes : 1);
    if (!hA || !hB || !hC) { free(hA); free(hB); free(hC); return ACE_TEST_FAIL; }

    for (int i = 0; i < (int)abytes; i++) hA[i] = (signed char)(((i * 7) % 13) - 6);
    for (int e = 0; e < E; e++)
        for (int i = 0; i < K * N; i++)
            hB[(size_t)e * K * N + i] = (signed char)((((e + 1) * 17 + i * 5) % 11) - 5);

    ace_buffer_t bA=NULL,bB=NULL,bC=NULL,bG=NULL,bGS=NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, abytes, &bA) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bbytes, &bB) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, cbytes, &bC) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int) * E, &bG) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int) * E, &bGS) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bA, hA, abytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bB, hB, bbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bG, starts, sizeof(int) * E) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bGS, sizes, sizeof(int) * E) == ACE_OK);

    int aN=N, aK=K, aE=E, alda=K, aldb=N, aldc=N, atb=0;
    void* args[] = {&aN,&aK,&aE,bA,bB,bC,bG,bGS,&alda,&aldb,&aldc,&atb};
    int arg_sizes[] = {sizeof(int),sizeof(int),sizeof(int),0,0,0,0,0,
                       sizeof(int),sizeof(int),sizeof(int),sizeof(int)};
    ace_launch_config_t launch = ace_launch_gemm_grouped(M, N);
    ace_error_t kr = ace_kernel_launch(dev, _ace_get_gemm_grouped(), cfg->dtype,
                                       &launch, args, arg_sizes, 12);
    if (kr != ACE_OK) {
        ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
        ace_buffer_free(bG); ace_buffer_free(bGS);
        free(hA); free(hB); free(hC);
        return ACE_TEST_SKIP;
    }
    ACE_TEST_CHECK(ace_finish(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bC, hC, cbytes) == ACE_OK);

    int failed = 0;
    for (int m = 0; m < M && !failed; m++) {
        int e = 0;
        for (int i = 0; i < E; i++)
            if (m >= starts[i] && m < starts[i] + sizes[i]) { e = i; break; }
        for (int n = 0; n < N; n++) {
            double expected = 0.0;
            for (int k = 0; k < K; k++)
                expected += (double)hA[m * K + k] *
                            (double)hB[(size_t)e * K * N + k * N + n];
            float actual = host_read_out(hC, m * N + n, cfg);
            if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s GROUPED_GEMM %d experts %dx%dx%d at (%d,%d) expert=%d: got %g expected %g",
                               cfg->name, E, M, N, K, m, n, e, actual, expected);
                failed = 1;
                break;
            }
        }
    }

    ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
    ace_buffer_free(bG); ace_buffer_free(bGS);
    free(hA); free(hB); free(hC);
    return failed ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

static int run_gemm(ace_device_t dev, void* user_data) {
    cfg_t* cfg = (cfg_t*)user_data;
    /* 变长 token 数；按 64 对齐后每个专家恰好一个 tile */
    { int c[4] = {3, 7, 2, 5};  if (run_case(dev, cfg, 4, c, 64, 64) != ACE_TEST_PASS) return ACE_TEST_FAIL; }
    /* 一个专家跨两个 tile，另一个无 token */
    { int c[4] = {70, 0, 5, 1}; if (run_case(dev, cfg, 4, c, 64, 64) != ACE_TEST_PASS) return ACE_TEST_FAIL; }
    /* 单专家退化为稠密 GEMM */
    { int c[1] = {9};           if (run_case(dev, cfg, 1, c, 64, 32) != ACE_TEST_PASS) return ACE_TEST_FAIL; }
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_gemm;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("GEMM_GROUPED Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
