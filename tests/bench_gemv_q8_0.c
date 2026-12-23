/**
 * @file bench_gemv_q8_0.c
 * @brief Manual throughput benchmark for the built-in GGUF Q8_0 GEMV.
 *
 * Usage: bench_gemv_q8_0 [device_type] [cols] [batch]
 *        e.g. bench_gemv_q8_0 HIP 1、bench_gemv_q8_0 HIP 6 batch
 *
 * Q8_0 权重布局与 GGUF 一致：每 32 个元素一块，34 字节 = fp16 d + 32 个 int8。
 * 与 Strata-gfx906 的 Q8_0 GEMV 微基准同形状，便于直接对比 GB/s：
 *   2048->8192（decode 投影主力形状）、4096->2048、2048->512、512->2048。
 *
 * cols > 1 且不带 batch 时，每次计时迭代发起 cols 次 GEMV（不同激活、同一权重），
 * 对应 Strata 的 NCOLS 多列内核。带 batch 时改成一次 ace_builtin_gemv_batch
 * （一份激活 [cols][K]、一份输出 [cols][N]），这是验证窗口真正走的调用。
 *
 * 计时走异步接口（ace_builtin_gemv_async + 流结束同步）：同步接口每次调用都
 * hipDeviceSynchronize，MI50 上每调一次约 13 us 固定开销，会把小形状的
 * GB/s 压低一大截（同等内核 8192x2048 F16 实测 37 us -> 记成 51 us）。
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
#include "lib/ace_bench.h"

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

static int launch_q80(ace_device_t dev, ace_dtype_t dtype, ace_buffer_t bx,
                      ace_buffer_t bw, ace_buffer_t by, int N, int K,
                      ace_stream_t s) {
    if (s)
        return ace_builtin_gemv_async(dev, dtype, ACE_DTYPE_Q8_0, bx, bw, NULL, by,
                                      N, K, s) == ACE_OK ? 0 : 1;
    return ace_builtin_gemv(dev, dtype, ACE_DTYPE_Q8_0, bx, bw, NULL, by, N, K) == ACE_OK ? 0 : 1;
}

/* 一次调用算 cols 列（激活 [cols][K]、输出 [cols][N]）。 */
static int launch_q80_batch(ace_device_t dev, ace_dtype_t dtype, ace_buffer_t bx,
                            ace_buffer_t bw, ace_buffer_t by, int N, int K, int cols,
                            ace_stream_t s) {
    if (s)
        return ace_builtin_gemv_batch_async(dev, dtype, ACE_DTYPE_Q8_0, bx, bw, NULL, by,
                                            N, K, cols, s) == ACE_OK ? 0 : 1;
    return ace_builtin_gemv_batch(dev, dtype, ACE_DTYPE_Q8_0, bx, bw, NULL, by, N, K,
                                  cols) == ACE_OK ? 0 : 1;
}

static int run_case(ace_device_t dev, const char* dev_name,
                    ace_dtype_t dtype, const char* dname, size_t esize,
                    int N, int K, int cols, int iters, ace_stream_t s, int batch) {
    const int nb = (K + 31) / 32;
    size_t xbytes = (size_t)K * esize;
    size_t wbytes = (size_t)N * (size_t)nb * 34;
    size_t ybytes = (size_t)N * esize;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned char* hw = (unsigned char*)calloc(1, wbytes);
    if (!hx || !hw) { free(hx); free(hw); return 1; }
    for (int k = 0; k < K; k++) {
        if (dtype == ACE_DTYPE_FLOAT32) { float v = 0.25f; memcpy(hx + (size_t)k * 4, &v, 4); }
        else {
            uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(0.25f)
                                                    : float_to_bfloat16(0.25f);
            memcpy(hx + (size_t)k * 2, &h, 2);
        }
    }
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            unsigned char* blk = hw + (size_t)(n * nb + b) * 34;
            uint16_t d = float_to_float16(0.00390625f);
            blk[0] = (unsigned char)(d & 0xFF);
            blk[1] = (unsigned char)(d >> 8);
            for (int i = 0; i < 32; i++) blk[2 + i] = (unsigned char)1;
        }
    }

    ace_buffer_t bx[8], by[8];
    for (int c = 0; c < 8; c++) { bx[c] = NULL; by[c] = NULL; }
    if (cols > 8) cols = 8;
    ace_buffer_t bw = NULL;
    ace_buffer_t bxb = NULL, byb = NULL;
    unsigned char* hxm = NULL;
    int ok = ace_buffer_alloc(dev, wbytes, &bw) == ACE_OK;
    if (ok && batch) {
        /* 一次 batch 调用：激活 [cols][K]、输出 [cols][N]（各列内容相同，
         * 这里量的是带宽不是数值）。 */
        hxm = (unsigned char*)calloc((size_t)cols, xbytes);
        ok = hxm != NULL &&
             ace_buffer_alloc(dev, xbytes * (size_t)cols, &bxb) == ACE_OK &&
             ace_buffer_alloc(dev, ybytes * (size_t)cols, &byb) == ACE_OK;
        if (ok) {
            for (int c = 0; c < cols; c++) memcpy(hxm + (size_t)c * xbytes, hx, xbytes);
            ace_buffer_write(bxb, hxm, xbytes * (size_t)cols);
            ok = launch_q80_batch(dev, dtype, bxb, bw, byb, N, K, cols, s) == 0;
        }
    } else {
        for (int c = 0; c < cols && ok; c++) {
            bx[c] = NULL; by[c] = NULL;
            ok = ace_buffer_alloc(dev, xbytes, &bx[c]) == ACE_OK &&
                 ace_buffer_alloc(dev, ybytes, &by[c]) == ACE_OK;
            if (ok) {
                ace_buffer_write(bx[c], hx, xbytes);
                ok = launch_q80(dev, dtype, bx[c], bw, by[c], N, K, s) == 0;
            }
        }
    }
    if (!ok) {
        printf("  %-8s %-8s N=%d K=%d cols=%d SETUP_FAIL\n", dev_name, dname, N, K, cols);
        if (bw) ace_buffer_free(bw);
        if (bxb) ace_buffer_free(bxb);
        if (byb) ace_buffer_free(byb);
        for (int c = 0; c < cols; c++) { if (bx[c]) ace_buffer_free(bx[c]); if (by[c]) ace_buffer_free(by[c]); }
        free(hxm); free(hx); free(hw);
        return 1;
    }
    if (s) ace_stream_sync(s); else ace_finish(dev);
    for (int i = 0; i < 20; i++) {
        if (batch) { launch_q80_batch(dev, dtype, bxb, bw, byb, N, K, cols, s); continue; }
        for (int c = 0; c < cols; c++)
            launch_q80(dev, dtype, bx[c], bw, by[c], N, K, s);
    }
    if (s) ace_stream_sync(s); else ace_finish(dev);

    double t0 = ace_bench_ms();
    for (int i = 0; i < iters; i++) {
        if (batch) { launch_q80_batch(dev, dtype, bxb, bw, byb, N, K, cols, s); continue; }
        for (int c = 0; c < cols; c++)
            launch_q80(dev, dtype, bx[c], bw, by[c], N, K, s);
    }
    if (s) ace_stream_sync(s); else ace_finish(dev);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double bytes = (double)cols * ((double)wbytes + (double)xbytes + (double)ybytes);
    double gbs = (bytes / 1e9) / (elapsed / 1000.0);
    double wgbs = ((double)cols * (double)wbytes / 1e9) / (elapsed / 1000.0);
    printf("  %-8s %-8s N=%-6d K=%-6d cols=%d%s %8.2f us  %8.2f GB/s (权重 %8.2f GB/s)\n",
           dev_name, dname, N, K, cols, batch ? " batch" : "", elapsed * 1000.0, gbs, wgbs);

    ace_buffer_free(bw);
    if (bxb) ace_buffer_free(bxb);
    if (byb) ace_buffer_free(byb);
    for (int c = 0; c < cols; c++) { if (bx[c]) ace_buffer_free(bx[c]); if (by[c]) ace_buffer_free(by[c]); }
    free(hxm); free(hx); free(hw);
    return 0;
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int cols = (argc > 2) ? atoi(argv[2]) : 1;
    int batch = (argc > 3 && strcmp(argv[3], "batch") == 0);
    if (cols < 1) cols = 1;
    static const struct { int N, K; } shapes[] = {
        {8192, 2048}, {4096, 2048}, {2048, 2048}, {2048, 4096},
        {512, 2048},  {2048, 512},  {4096, 4096},
    };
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
        printf("\n[%s] %s  cols=%d%s\n", dn, props.name, cols, batch ? "（一次 batch 调用）" : "");
        ace_stream_t st = NULL;
        if (ace_stream_create(dev, &st) != ACE_OK) st = NULL;
        for (size_t d = 0; d < sizeof(dts) / sizeof(dts[0]); d++)
            for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
                run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                         shapes[s].N, shapes[s].K, cols, 20, st, batch);
        if (st) ace_stream_destroy(st);
        ace_device_release(dev);
    }
    return 0;
}
