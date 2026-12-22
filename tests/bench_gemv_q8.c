/**
 * @file bench_gemv_q8.c
 * @brief Manual throughput benchmark for the built-in packed Q8 GEMV.
 *
 * Usage: bench_gemv_q8 [device_type]   e.g. bench_gemv_q8 HIP
 * Prints effective weight bandwidth (GB/s) and GFLOPS for decode-like shapes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"

static int launch_q8(ace_device_t dev, ace_dtype_t dtype,
                     ace_buffer_t bx, ace_buffer_t bw, ace_buffer_t bs,
                     ace_buffer_t by, int N, int K) {
    return ace_builtin_gemv(dev, dtype, ACE_DTYPE_Q8_PACKED,
                            bx, bw, bs, by, N, K) == ACE_OK ? 0 : 1;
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

static int run_case(ace_device_t dev, const char* dev_name,
                    ace_dtype_t dtype, const char* dname, size_t esize,
                    int N, int K, int iters) {
    const int kw = (K + 3) / 4;
    const int scw = (K + 31) / 32;
    size_t xbytes = (size_t)K * esize;
    size_t wbytes = (size_t)N * kw * sizeof(unsigned int);
    size_t sbytes = (size_t)N * scw * sizeof(float);
    size_t ybytes = (size_t)N * esize;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned int* hw = (unsigned int*)calloc(1, wbytes);
    float* hs = (float*)calloc(1, sbytes);
    if (!hx || !hw || !hs) { free(hx); free(hw); free(hs); return 1; }
    for (int k = 0; k < K; k++) {
        if (dtype == ACE_DTYPE_FLOAT32) { float v = 0.25f; memcpy(hx + (size_t)k * 4, &v, 4); }
        else {
            uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(0.25f)
                                                    : float_to_bfloat16(0.25f);
            memcpy(hx + (size_t)k * 2, &h, 2);
        }
    }
    for (int i = 0; i < N * kw; i++) hw[i] = 0x01010101u;
    for (int i = 0; i < N * scw; i++) hs[i] = 0.03125f;

    ace_buffer_t bx = NULL, bw = NULL, bs = NULL, by = NULL;
    if (ace_buffer_alloc(dev, xbytes, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, wbytes, &bw) != ACE_OK ||
        ace_buffer_alloc(dev, sbytes, &bs) != ACE_OK ||
        ace_buffer_alloc(dev, ybytes, &by) != ACE_OK) {
        free(hx); free(hw); free(hs);
        return 1;
    }
    ace_buffer_write(bx, hx, xbytes);
    ace_buffer_write(bw, hw, wbytes);
    ace_buffer_write(bs, hs, sbytes);

    if (launch_q8(dev, dtype, bx, bw, bs, by, N, K) != 0) {
        printf("  %-8s %-4s N=%d K=%d SETUP_FAIL\n", dev_name, dname, N, K);
        ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bs); ace_buffer_free(by);
        free(hx); free(hw); free(hs);
        return 1;
    }
    ace_finish(dev);
    for (int i = 0; i < 20; i++)
        launch_q8(dev, dtype, bx, bw, bs, by, N, K);
    ace_finish(dev);

    double t0 = ace_bench_ms();
    for (int i = 0; i < iters; i++)
        launch_q8(dev, dtype, bx, bw, bs, by, N, K);
    ace_finish(dev);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double bytes = (double)wbytes + (double)sbytes + (double)xbytes + (double)ybytes;
    double gbs = (bytes / 1e9) / (elapsed / 1000.0);
    double gflops = (2.0 * (double)N * (double)K / 1e9) / (elapsed / 1000.0);
    printf("  %-8s %-8s N=%-5d K=%-5d %8.2f GB/s  %8.2f GFLOPS  %7.3f ms\n",
           dev_name, dname, N, K, gbs, gflops, elapsed);

    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bs); ace_buffer_free(by);
    free(hx); free(hw); free(hs);
    return 0;
}

/* v1.25.0：small-M（投机解码验证窗口）。权重字节只算一次，所以 GB/s 是
 * “有效权重带宽”，同时打印每行的摊销耗时（M 行一次发射）。 */
static int run_batch_case(ace_device_t dev, const char* dev_name,
                          ace_dtype_t dtype, const char* dname, size_t esize,
                          int N, int K, int M, int iters) {
    const int kw = (K + 3) / 4;
    const int scw = (K + 31) / 32;
    size_t xbytes = (size_t)M * (size_t)K * esize;
    size_t wbytes = (size_t)N * kw * sizeof(unsigned int);
    size_t sbytes = (size_t)N * scw * sizeof(float);
    size_t ybytes = (size_t)M * (size_t)N * esize;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned int* hw = (unsigned int*)calloc(1, wbytes);
    float* hs = (float*)calloc(1, sbytes);
    if (!hx || !hw || !hs) { free(hx); free(hw); free(hs); return 1; }
    for (int k = 0; k < M * K; k++) {
        if (dtype == ACE_DTYPE_FLOAT32) { float v = 0.25f; memcpy(hx + (size_t)k * 4, &v, 4); }
        else {
            uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(0.25f)
                                                    : float_to_bfloat16(0.25f);
            memcpy(hx + (size_t)k * 2, &h, 2);
        }
    }
    for (int i = 0; i < N * kw; i++) hw[i] = 0x01010101u;
    for (int i = 0; i < N * scw; i++) hs[i] = 0.03125f;

    ace_buffer_t bx = NULL, bw = NULL, bs = NULL, by = NULL;
    if (ace_buffer_alloc(dev, xbytes, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, wbytes, &bw) != ACE_OK ||
        ace_buffer_alloc(dev, sbytes, &bs) != ACE_OK ||
        ace_buffer_alloc(dev, ybytes, &by) != ACE_OK) {
        free(hx); free(hw); free(hs);
        return 1;
    }
    ace_buffer_write(bx, hx, xbytes);
    ace_buffer_write(bw, hw, wbytes);
    ace_buffer_write(bs, hs, sbytes);

    ace_error_t rc = ACE_OK;
    for (int i = 0; i < 20; i++)
        rc = ace_builtin_gemv_batch(dev, dtype, ACE_DTYPE_Q8_PACKED, bx, bw, bs, by, N, K, M);
    ace_finish(dev);
    if (rc != ACE_OK) {
        printf("  %-8s %-8s N=%-6d K=%-5d M=%d SETUP_FAIL\n", dev_name, dname, N, K, M);
        ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bs); ace_buffer_free(by);
        free(hx); free(hw); free(hs);
        return 1;
    }

    double t0 = ace_bench_ms();
    for (int i = 0; i < iters; i++)
        ace_builtin_gemv_batch(dev, dtype, ACE_DTYPE_Q8_PACKED, bx, bw, bs, by, N, K, M);
    ace_finish(dev);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double bytes = (double)wbytes + (double)sbytes;
    double gbs = (bytes / 1e9) / (elapsed / 1000.0);
    printf("  %-8s %-8s N=%-6d K=%-5d M=%d %8.2f GB/s  %8.3f ms  %7.3f ms/行\n",
           dev_name, dname, N, K, M, gbs, elapsed, elapsed / (double)M);

    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bs); ace_buffer_free(by);
    free(hx); free(hw); free(hs);
    return 0;
}

/* Qwen4 decode 的投影形状（见 bench_qwen4_decode.c 的几何注释） */
static const struct { int N; int K; const char* what; } g_decode_shapes[] = {
    {12352, 2048, "gdn 融合投影"},
    {5120,  2048, "qsa 融合投影"},
    {2048,  4096, "out 投影"},
    {256,   2048, "router"},
    {248320, 2048, "lm head"},
};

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
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 4096, 4096, 20);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 8192, 4096, 10);
        }
        /* small-M：每档形状按 M=1/2/3/4 各跑一次（M=1 即单行 batch 的地板） */
        printf("  -- small-M（Q8_PACKED batch，投机验证窗口） --\n");
        for (size_t s = 0; s < sizeof(g_decode_shapes) / sizeof(g_decode_shapes[0]); s++) {
            for (int M = 1; M <= 4; M++) {
                run_batch_case(dev, dn, ACE_DTYPE_FLOAT16, "FLOAT16", 2,
                               g_decode_shapes[s].N, g_decode_shapes[s].K, M, 10);
            }
        }
        ace_device_release(dev);
    }
    return 0;
}
