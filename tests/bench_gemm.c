/**
 * @file bench_gemm.c
 * @brief Portable tiled GEMM (k_gemm_tile) throughput benchmark (manual, not CTest)
 *
 * Usage: bench_gemm [device_type]   e.g. bench_gemm HIP
 * Prints GFLOPS for FLOAT32 / FLOAT16 / BFLOAT16 and both B layouts.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"

ACE_KERNEL(bench_gemm_tiled,
    void bench_gemm_tiled(int M, int N, int K, T* A, T* B, T* C,
                          int lda, int ldb, int ldc, int tb) {
        k_gemm_tile(A, B, C, M, N, K, lda, ldb, ldc, tb, 0);
    }
)

/* INT8 输入 / T 输出：CUDA sm_61+ 后端自动选 dp4a 路径（ACE_DISABLE_DP4A=1 可回退对比） */
ACE_KERNEL(bench_gemm_int8,
    void bench_gemm_int8(int M, int N, int K, signed char* A, signed char* B, T* C,
                         int lda, int ldb, int ldc, int tb) {
        k_gemm_tile(A, B, C, M, N, K, lda, ldb, ldc, tb, 1);
    }
)

static const char* dev_type_name(ace_device_type_t t) {
    switch (t) {
        case ACE_DEVICE_CPU: return "CPU";
        case ACE_DEVICE_CUDA: return "CUDA";
        case ACE_DEVICE_OPENCL: return "OPENCL";
        case ACE_DEVICE_VULKAN: return "VULKAN";
        case ACE_DEVICE_HIP: return "HIP";
        default: return "GPU";
    }
}

static int run_case(ace_device_t dev, const char* dev_name,
                    ace_dtype_t dtype, const char* dname, size_t esize,
                    int M, int N, int K, int tb, int iters) {
    int lda = K, ldb = tb ? K : N, ldc = N;
    size_t abytes = (size_t)M * lda * esize;
    size_t bbytes = (size_t)(tb ? N : K) * ldb * esize;
    size_t cbytes = (size_t)M * ldc * esize;
    unsigned char* hA = (unsigned char*)calloc(1, abytes);
    unsigned char* hB = (unsigned char*)calloc(1, bbytes);
    if (!hA || !hB) { free(hA); free(hB); return 1; }
    /* Fill with small finite values (0.5) to avoid overflow in FP16. */
    for (int i = 0; i < M * lda; i++) {
        if (dtype == ACE_DTYPE_FLOAT32) { float v = 0.5f; memcpy(hA + (size_t)i * 4, &v, 4); }
        else { uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(0.5f) : float_to_bfloat16(0.5f);
               memcpy(hA + (size_t)i * 2, &h, 2); }
    }
    for (int i = 0; i < (tb ? N : K) * ldb; i++) {
        if (dtype == ACE_DTYPE_FLOAT32) { float v = 0.25f; memcpy(hB + (size_t)i * 4, &v, 4); }
        else { uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(0.25f) : float_to_bfloat16(0.25f);
               memcpy(hB + (size_t)i * 2, &h, 2); }
    }

    ace_buffer_t bA = NULL, bB = NULL, bC = NULL;
    if (ace_buffer_alloc(dev, abytes, &bA) != ACE_OK ||
        ace_buffer_alloc(dev, bbytes, &bB) != ACE_OK ||
        ace_buffer_alloc(dev, cbytes, &bC) != ACE_OK) {
        free(hA); free(hB);
        return 1;
    }
    ace_buffer_write(bA, hA, abytes);
    ace_buffer_write(bB, hB, bbytes);

    int aM = M, aN = N, aK = K, alda = lda, aldb = ldb, aldc = ldc, atb = tb;
    void* args[] = {&aM, &aN, &aK, bA, bB, bC, &alda, &aldb, &aldc, &atb};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0,
                   sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
    ace_launch_config_t launch = ace_launch_gemm(M, N);
    ace_kernel_t kern = _ace_get_bench_gemm_tiled();

    if (ace_kernel_launch(dev, kern, dtype, &launch, args, sizes, 10) != ACE_OK) {
        printf("  %-8s %-4s %5dx%-5dx%-5d SETUP_FAIL\n", dev_name, dname, M, N, K);
        ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
        free(hA); free(hB);
        return 1;
    }
    /* 预热：让 GPU 时钟进入稳定状态，避免首次测量的低频偏差 */
    for (int i = 0; i < 20; i++)
        ace_kernel_launch(dev, kern, dtype, &launch, args, sizes, 10);
    ace_finish(dev);

    double t0 = ace_bench_ms();
    for (int i = 0; i < iters; i++)
        ace_kernel_launch(dev, kern, dtype, &launch, args, sizes, 10);
    ace_finish(dev);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double gflops = (2.0 * (double)M * (double)N * (double)K / 1e9) / (elapsed / 1000.0);

    printf("  %-8s %-8s %5dx%-5dx%-5d tb=%d  %8.2f GFLOPS  %7.3f ms\n",
           dev_name, dname, M, N, K, tb, gflops, elapsed);

    ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
    free(hA); free(hB);
    return 0;
}

static int run_int8_case(ace_device_t dev, const char* dev_name,
                         ace_dtype_t dtype, const char* dname, size_t esize,
                         int M, int N, int K, int tb) {
    int lda = K, ldb = tb ? K : N, ldc = N;
    size_t abytes = (size_t)M * lda;                 /* int8 */
    size_t bbytes = (size_t)(tb ? N : K) * ldb;      /* int8 */
    size_t cbytes = (size_t)M * ldc * esize;
    signed char* hA = (signed char*)calloc(1, abytes ? abytes : 1);
    signed char* hB = (signed char*)calloc(1, bbytes ? bbytes : 1);
    if (!hA || !hB) { free(hA); free(hB); return 1; }
    for (size_t i = 0; i < abytes; i++) hA[i] = (signed char)((i % 13) - 6);
    for (size_t i = 0; i < bbytes; i++) hB[i] = (signed char)((i % 11) - 5);

    ace_buffer_t bA = NULL, bB = NULL, bC = NULL;
    if (ace_buffer_alloc(dev, abytes, &bA) != ACE_OK ||
        ace_buffer_alloc(dev, bbytes, &bB) != ACE_OK ||
        ace_buffer_alloc(dev, cbytes, &bC) != ACE_OK) {
        free(hA); free(hB); return 1;
    }
    ace_buffer_write(bA, hA, abytes);
    ace_buffer_write(bB, hB, bbytes);

    int aM = M, aN = N, aK = K, alda = lda, aldb = ldb, aldc = ldc, atb = tb;
    void* args[] = {&aM, &aN, &aK, bA, bB, bC, &alda, &aldb, &aldc, &atb};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0,
                   sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
    ace_launch_config_t launch = ace_launch_gemm(M, N);
    ace_kernel_t kern = _ace_get_bench_gemm_int8();

    if (ace_kernel_launch(dev, kern, dtype, &launch, args, sizes, 10) != ACE_OK) {
        printf("  %-8s %-8s %5dx%-5dx%-5d SETUP_FAIL\n", dev_name, dname, M, N, K);
        ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
        free(hA); free(hB); return 1;
    }

    /* 时间驱动预热/测量，避免 GPU 时钟爬升与固定迭代次数带来的偏差 */
    double w0 = ace_bench_ms();
    do {
        for (int i = 0; i < 20; i++)
            ace_kernel_launch(dev, kern, dtype, &launch, args, sizes, 10);
        ace_finish(dev);
    } while (ace_bench_ms() - w0 < 300.0);

    double t0 = ace_bench_ms();
    int iters = 0;
    do {
        for (int i = 0; i < 20; i++)
            ace_kernel_launch(dev, kern, dtype, &launch, args, sizes, 10);
        ace_finish(dev);
        iters += 20;
    } while (ace_bench_ms() - t0 < 200.0);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double gflops = (2.0 * (double)M * (double)N * (double)K / 1e9) / (elapsed / 1000.0);

    printf("  %-8s %-8s %5dx%-5dx%-5d tb=%d  %8.2f GFLOPS  %7.3f ms\n",
           dev_name, dname, M, N, K, tb, gflops, elapsed);

    ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
    free(hA); free(hB);
    return 0;
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int count = 0;
    ace_device_count(ACE_DEVICE_ALL, &count);

    struct { ace_dtype_t t; const char* n; size_t sz; } dts[] = {
        {ACE_DTYPE_FLOAT32, "FLOAT32", 4},
        {ACE_DTYPE_FLOAT16, "FLOAT16", 2},
        {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2},
    };

    for (int i = 0; i < count; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        ace_device_props_t props;
        ace_device_props(dev, &props);
        const char* dn = dev_type_name(props.type);
        if (filter) {
            if (strcmp(filter, dn) != 0) { ace_device_release(dev); continue; }
        } else if (props.type == ACE_DEVICE_CPU) {
            ace_device_release(dev); continue;
        }
        printf("\n[%s] %s\n", dn, props.name);
        for (size_t d = 0; d < sizeof(dts) / sizeof(dts[0]); d++) {
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 512, 2048, 1024, 0, 50);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 512, 4096, 4096, 1, 10);
        }
        /* INT8 输入 + FLOAT32 输出，两种 B 布局 */
        run_int8_case(dev, dn, ACE_DTYPE_FLOAT32, "I8->F32", 4, 512, 2048, 1024, 0);
        run_int8_case(dev, dn, ACE_DTYPE_FLOAT32, "I8->F32", 4, 512, 4096, 4096, 1);
        ace_device_release(dev);
    }
    return 0;
}
