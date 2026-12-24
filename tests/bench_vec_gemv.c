/**
 * @file bench_vec_gemv.c
 * @brief 128-bit 向量访存原语收益微基准：q4_gemv_q8（标量）vs q4_gemv_q8_vec（向量）。
 *
 * 两者使用完全相同的参数布局、grid/block 调度与 Q8_PACKED 权重，
 * 仅内核体内访存方式不同：标量逐 uint 读权重 / 逐 float 读激活，
 * 向量通过 k_vload4u / k_vload4f 一次 128-bit 读 4 个分量。
 *
 * 用法：bench_vec_gemv [CPU|OPENCL|CUDA|HIP|VULKAN] [block]
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"
#include "qwen4_kernels.h"

#define M     1
#define N     1024
#define K     1024
#define ITERS 40

static unsigned int g_rng = 98765u;
static float rand_f32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(int)(g_rng >> 8) / 8388608.0f) - 1.0f;
}

static int bench_one(ace_device_t dev, int vec, size_t bsize,
                     double* out_ms, double* out_bw, double* out_err) {
    const int kw = (K + 3) / 4, scw = (K + 31) / 32;
    float* hx = (float*)calloc((size_t)M * K, sizeof(float));
    float* ho = (float*)calloc((size_t)M * N, sizeof(float));
    unsigned int* hwq = (unsigned int*)calloc((size_t)N * kw, sizeof(unsigned int));
    float* hws = (float*)calloc((size_t)N * scw, sizeof(float));
    if (!hx || !ho || !hwq || !hws) return 0;

    for (int i = 0; i < M * K; i++) hx[i] = rand_f32() * 0.5f;
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < scw; g++) hws[n * scw + g] = 0.01f;
        for (int k = 0; k < K; k++) {
            int q = (int)(rand_f32() * 120.0f);
            hwq[n * kw + (k >> 2)] |= (unsigned int)(q & 255) << ((k & 3) * 8);
        }
    }

    ace_buffer_t bx, bw, bs, bo;
    if (ace_buffer_alloc(dev, (size_t)M * K * sizeof(float), &bx) != ACE_OK) return 0;
    if (ace_buffer_write(bx, hx, (size_t)M * K * sizeof(float)) != ACE_OK) return 0;
    if (ace_buffer_alloc(dev, (size_t)N * kw * sizeof(unsigned int), &bw) != ACE_OK) return 0;
    if (ace_buffer_write(bw, hwq, (size_t)N * kw * sizeof(unsigned int)) != ACE_OK) return 0;
    if (ace_buffer_alloc(dev, (size_t)N * scw * sizeof(float), &bs) != ACE_OK) return 0;
    if (ace_buffer_write(bs, hws, (size_t)N * scw * sizeof(float)) != ACE_OK) return 0;
    if (ace_buffer_alloc(dev, (size_t)M * N * sizeof(float), &bo) != ACE_OK) return 0;

    int aM = M, aN = N, aK = K;
    void* args[] = {&aM, &aN, &aK, bx, bw, bs, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    ace_launch_config_t lcfg = q4_launch((size_t)N, (size_t)M, 1, bsize, 1, 1);
    ace_kernel_t kern = vec ? _ace_get_q4_gemv_q8_vec() : _ace_get_q4_gemv_q8();

    /* 预热一次，确保 JIT 编译完成，不计时 */
    if (ace_kernel_launch(dev, kern, ACE_DTYPE_FLOAT32, &lcfg, args, sizes, 7) != ACE_OK) return 0;

    double t0 = ace_bench_ms();
    for (int it = 0; it < ITERS; it++) {
        if (ace_kernel_launch(dev, kern, ACE_DTYPE_FLOAT32, &lcfg, args, sizes, 7) != ACE_OK) return 0;
    }
    double ms = ace_bench_ms() - t0;
    if (ace_buffer_read(bo, ho, (size_t)M * N * sizeof(float)) != ACE_OK) return 0;

    /* 校验第 0 行前 4 个输出点与主机参考 */
    double err = 0.0;
    for (int n = 0; n < 4; n++) {
        float exp = 0.0f;
        for (int k = 0; k < K; k++) {
            int q = (int)((hwq[n * kw + (k >> 2)] >> ((k & 3) * 8)) & 255u);
            if (q >= 128) q -= 256;
            exp += hx[k] * (float)q * hws[n * scw + (k >> 5)];
        }
        double d = fabs((double)ho[n] - (double)exp);
        if (d > err) err = d;
    }

    size_t wbytes = (size_t)N * kw * sizeof(unsigned int) + (size_t)N * scw * sizeof(float);
    *out_ms = ms / ITERS;
    *out_bw = (double)wbytes * ITERS / (ms * 1e6);
    *out_err = err;

    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bs); ace_buffer_free(bo);
    free(hx); free(ho); free(hwq); free(hws);
    return 1;
}

int main(int argc, char** argv) {
    ace_device_type_t want = ACE_DEVICE_CPU;
    if (argc > 1) {
        if (!strcmp(argv[1], "CUDA")) want = ACE_DEVICE_CUDA;
        else if (!strcmp(argv[1], "OPENCL")) want = ACE_DEVICE_OPENCL;
        else if (!strcmp(argv[1], "CPU")) want = ACE_DEVICE_CPU;
        else if (!strcmp(argv[1], "HIP")) want = ACE_DEVICE_HIP;
        else if (!strcmp(argv[1], "VULKAN")) want = ACE_DEVICE_VULKAN;
    }
    int dev_count = 0;
    if (ace_device_count(want, &dev_count) != ACE_OK || dev_count <= 0) {
        printf("device not available\n");
        ace_cleanup();
        return 1;
    }
    ace_device_t dev = NULL;
    if (ace_device_get(want, 0, &dev) != ACE_OK) { ace_cleanup(); return 1; }
    ace_device_props_t props;
    ace_device_props(dev, &props);

    /* 默认 CPU block=1（走恒等归约路径、由 grid 维并行）、GPU block=64；
     * 可通过第二参数显式指定 block 大小以考察屏障开销。 */
    size_t bsize = (argc > 2) ? (size_t)atoi(argv[2])
                              : ((props.type == ACE_DEVICE_CPU) ? 1 : 64);
    if (bsize == 0) bsize = 1;
    printf("=== Q8 GEMV Scalar vs 128-bit Vector ===\n");
    printf("  device : %s\n", props.name);
    printf("  shape  : M=%d N=%d K=%d, block=%d, iters=%d\n", M, N, K, (int)bsize, ITERS);

    double ms_s = 0, bw_s = 0, err_s = 0;
    double ms_v = 0, bw_v = 0, err_v = 0;
    if (!bench_one(dev, 0, bsize, &ms_s, &bw_s, &err_s)) {
        printf("  scalar kernel failed\n"); ace_device_release(dev); ace_cleanup(); return 1;
    }
    if (!bench_one(dev, 1, bsize, &ms_v, &bw_v, &err_v)) {
        printf("  vector kernel failed\n"); ace_device_release(dev); ace_cleanup(); return 1;
    }

    printf("  scalar : %8.4f ms/iter, %7.2f GB/s, maxerr=%.4g\n", ms_s, bw_s, err_s);
    printf("  vector : %8.4f ms/iter, %7.2f GB/s, maxerr=%.4g\n", ms_v, bw_v, err_v);
    printf("  speedup: %.2fx (bandwidth %.2fx)\n", ms_s / ms_v, bw_v / bw_s);

    ace_device_release(dev);
    ace_cleanup();
    return (err_s < 1e-2 && err_v < 1e-2) ? 0 : 1;
}
