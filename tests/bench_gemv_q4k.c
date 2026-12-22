/**
 * @file bench_gemv_q4k.c
 * @brief Manual throughput benchmark for the built-in K-quant single-column GEMV.
 *
 * Usage: bench_gemv_q4k [device_type] [q4k|q5k|q6k]  e.g. bench_gemv_q4k HIP q6k
 * Prints effective weight bandwidth (GB/s) and GFLOPS for decode-like shapes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"

static ace_dtype_t g_fmt = ACE_DTYPE_Q4_K;

static int launch_fmt(ace_device_t dev, ace_dtype_t dtype,
                      ace_buffer_t bx, ace_buffer_t bw, ace_buffer_t by,
                      int N, int K, int M) {
    if (M > 1)
        return ace_builtin_gemv_batch(dev, dtype, g_fmt,
                                      bx, bw, nullptr, by, N, K, M) == ACE_OK ? 0 : 1;
    return ace_builtin_gemv(dev, dtype, g_fmt,
                            bx, bw, nullptr, by, N, K) == ACE_OK ? 0 : 1;
}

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

/* 每个 256 元素块的字节数：Q4_K 144（36 字）、Q5_K 176（44 字）、Q6_K 210 */
static size_t blk_bytes(ace_dtype_t fmt) {
    if (fmt == ACE_DTYPE_Q5_K) return 176;
    if (fmt == ACE_DTYPE_Q6_K) return 210;
    return 144;
}

static int run_case(ace_device_t dev, const char* dev_name,
                    ace_dtype_t dtype, const char* dname, size_t esize,
                    int N, int K, int iters, int M) {
    const int nb = (K + 255) / 256;
    const size_t wrow = (size_t)nb * blk_bytes(g_fmt);
    const size_t wwords = (wrow + 3) / 4;   /* 权重按字填充 */
    size_t xbytes = (size_t)M * K * esize;
    size_t wbytes = (size_t)N * wwords * sizeof(unsigned int);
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
    for (size_t i = 0; i < (size_t)N * wwords; i++) hw[i] = 0x11111111u;

    ace_buffer_t bx = NULL, bw = NULL, by = NULL;
    if (ace_buffer_alloc(dev, xbytes, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, wbytes, &bw) != ACE_OK ||
        ace_buffer_alloc(dev, ybytes, &by) != ACE_OK) {
        free(hx); free(hw);
        return 1;
    }
    ace_buffer_write(bx, hx, xbytes);
    ace_buffer_write(bw, hw, wbytes);

    if (launch_fmt(dev, dtype, bx, bw, by, N, K, M) != 0) {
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
                launch_fmt(dev, dtype, bx, bw, by, N, K, M);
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
                launch_fmt(dev, dtype, bx, bw, by, N, K, M);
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
    if (argc > 2) {
        if (strcmp(argv[2], "q5k") == 0) g_fmt = ACE_DTYPE_Q5_K;
        else if (strcmp(argv[2], "q6k") == 0) g_fmt = ACE_DTYPE_Q6_K;
    }
    const char* fname = (g_fmt == ACE_DTYPE_Q5_K) ? "Q5_K"
                      : (g_fmt == ACE_DTYPE_Q6_K) ? "Q6_K" : "Q4_K";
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
        printf("\n[%s] %s  fmt=%s\n", dn, props.name, fname);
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
