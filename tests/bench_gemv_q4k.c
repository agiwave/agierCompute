/**
 * @file bench_gemv_q4k.c
 * @brief Manual throughput benchmark for the quantized Q4_K GEMV primitive.
 *
 * Usage: bench_gemv_q4k [device_type]   e.g. bench_gemv_q4k HIP
 * Prints effective weight bandwidth (GB/s) and GFLOPS for decode-like shapes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"

ACE_KERNEL(bench_gemv_q4k_tiled,
    void bench_gemv_q4k_tiled(int N, int K, T* x, unsigned int* wq, T* y) {
        ACE_SHARED(float, work, 256);
        k_gemv_q4k(x, wq, y, N, K, work);
    }
)

ACE_KERNEL(bench_gemv_q4k_batch_tiled,
    void bench_gemv_q4k_batch_tiled(int N, int K, int M, T* x, unsigned int* wq, T* y) {
        ACE_SHARED(float, work, 256);
        k_gemv_q4k_batch(x, wq, y, N, K, M, work);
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
                    int N, int K, int iters, int M) {
    const int nb = (K + 255) / 256;
    const int kw = nb * 36;
    size_t xbytes = (size_t)M * K * esize;
    size_t wbytes = (size_t)N * kw * sizeof(unsigned int);
    size_t ybytes = (size_t)M * N * esize;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned int* hw = (unsigned int*)calloc(1, wbytes);
    if (!hx || !hw) { free(hx); free(hw); return 1; }
    for (int k = 0; k < M * K; k++) {
        if (dtype == ACE_DTYPE_FLOAT32) { float v = 0.25f; memcpy(hx + (size_t)k * 4, &v, 4); }
        else {
            uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(0.25f)
                                                    : float_to_bfloat16(0.25f);
            memcpy(hx + (size_t)k * 2, &h, 2);
        }
    }
    for (int i = 0; i < N * kw; i++) hw[i] = 0x11111111u;

    ace_buffer_t bx = NULL, bw = NULL, by = NULL;
    if (ace_buffer_alloc(dev, xbytes, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, wbytes, &bw) != ACE_OK ||
        ace_buffer_alloc(dev, ybytes, &by) != ACE_OK) {
        free(hx); free(hw);
        return 1;
    }
    ace_buffer_write(bx, hx, xbytes);
    ace_buffer_write(bw, hw, wbytes);

    int aN = N, aK = K, aM = M;
    void* args[] = {&aN, &aK, &aM, bx, bw, by};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
    ace_launch_config_t launch = ace_launch_gemv_q4k(N);
    ace_kernel_t kern = (M > 1) ? _ace_get_bench_gemv_q4k_batch_tiled() : _ace_get_bench_gemv_q4k_tiled();
    int nargs = (M > 1) ? 6 : 5;
    void* args1[] = {&aN, &aK, bx, bw, by};
    int sizes1[] = {sizeof(int), sizeof(int), 0, 0, 0};
    if (ace_kernel_launch(dev, kern, dtype, &launch, (M > 1) ? args : args1, (M > 1) ? sizes : sizes1, nargs) != ACE_OK) {
        printf("  %-8s %-4s N=%d K=%d SETUP_FAIL\n", dev_name, dname, N, K);
        ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
        free(hx); free(hw);
        return 1;
    }
    ace_finish(dev);
    /* 预热：至少 300ms，让 GPU 时钟爬升到稳态（否则第一个 dtype 会被低估） */
    {
        double w0 = ace_bench_ms();
        do {
            for (int i = 0; i < 20; i++)
                ace_kernel_launch(dev, kern, dtype, &launch, (M > 1) ? args : args1, (M > 1) ? sizes : sizes1, nargs);
            ace_finish(dev);
        } while (ace_bench_ms() - w0 < 300.0);
    }

    /* 测量：至少累计 200ms 再取平均，降低时钟/调度抖动 */
    double elapsed = 0.0;
    {
        double t0 = ace_bench_ms();
        int done = 0;
        do {
            for (int i = 0; i < iters; i++)
                ace_kernel_launch(dev, kern, dtype, &launch, (M > 1) ? args : args1, (M > 1) ? sizes : sizes1, nargs);
            ace_finish(dev);
            done += iters;
            elapsed = (ace_bench_ms() - t0) / (double)done;
        } while (ace_bench_ms() - t0 < 200.0);
    }
    double bytes = (double)wbytes + (double)xbytes + (double)ybytes;
    double gbs = (bytes / 1e9) / (elapsed / 1000.0);
    double gflops = (2.0 * (double)N * (double)K / 1e9) / (elapsed / 1000.0);
    printf("  %-8s %-8s N=%-5d K=%-5d M=%d %8.2f GB/s  %8.2f GFLOPS  %7.3f ms\n",
           dev_name, dname, N, K, M, gbs, gflops, elapsed);

    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
    free(hx); free(hw);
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
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 4096, 4096, 20, 1);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 4096, 4096, 20, 4);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 4096, 4096, 20, 8);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 8192, 4096, 10, 1);
        }
        ace_device_release(dev);
    }
    return 0;
}
