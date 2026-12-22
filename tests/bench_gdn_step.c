/**
 * @file bench_gdn_step.c
 * @brief Manual throughput benchmark for the GDN (gated delta net) step.
 *
 * Compares the portable custom-kernel baseline (float s[128] per work-item)
 * against the backend built-in kernel (static fatbin/hsaco on CUDA/HIP,
 * native per backend) at Qwen4 geometry.
 *
 * Usage: bench_gdn_step [device_type]   e.g. bench_gdn_step HIP
 * Prints state traffic bandwidth (GB/s) and GFLOPS at Qwen4 geometry.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"

/* Baseline: one work-item owns one (head, column), whole S-column in registers. */
ACE_KERNEL(bench_gdn_step_legacy,
    void bench_gdn_step_legacy(int S, int h_k, int h_v, int pair_mode,
                               T* q, T* k, T* v, float* gate, float* beta,
                               float* state, T* o) {
        int idx = GID;
        int cols = h_v * S;
        if (idx < cols) {
            int h = idx / S;
            int j = idx - h * S;
            int qh = 0;
            if (pair_mode == 0) { qh = h / (h_v / h_k); }
            else { qh = h % h_k; }
            float s[128];
            for (int i = 0; i < S; i++) s[i] = state[((i * h_v) + h) * S + j];
            float g = kexp(gate[h]);
            float b = beta[h];
            float sk = 0.0f;
            for (int i = 0; i < S; i++) sk += (s[i] * g) * k_to_float(k[qh * S + i]);
            float d = (k_to_float(v[h * S + j]) - sk) * b;
            float ov = 0.0f;
            for (int i = 0; i < S; i++) {
                float kk = k_to_float(k[qh * S + i]);
                float si = s[i] * g + kk * d;
                s[i] = si;
                ov += si * k_to_float(q[qh * S + i]);
                state[((i * h_v) + h) * S + j] = si;
            }
            o[h * S + j] = k_from_float(ov * krsqrt((float)S));
        }
    }
)

/* 分块扫描对照：T 个 token 用 1 次 builtin_gdn_scan（一次调用推进整段，state
 * 读写按 T 摊薄）对比逐 token 调用 builtin_gdn_step T 次。 */
static int run_scan_case(ace_device_t dev, const char* dev_name, ace_dtype_t dtype,
                         const char* dname, size_t esize, int S, int h_k, int h_v,
                         int T, int iters) {
    const int qk_tok = h_k * S, v_tok = h_v * S, st = S * h_v * S;
    const size_t qk_bytes = (size_t)qk_tok * T * esize;
    const size_t v_bytes = (size_t)v_tok * T * esize;
    const size_t gb_bytes = (size_t)h_v * T * sizeof(float);
    const size_t st_bytes = (size_t)st * sizeof(float);
    unsigned char* hq = (unsigned char*)malloc(qk_bytes);
    unsigned char* hk = (unsigned char*)malloc(qk_bytes);
    unsigned char* hv = (unsigned char*)malloc(v_bytes);
    unsigned char* ho = (unsigned char*)malloc(v_bytes);
    float* hg = (float*)malloc(gb_bytes);
    float* hb = (float*)malloc(gb_bytes);
    float* hs = (float*)malloc(st_bytes);
    if (!hq || !hk || !hv || !ho || !hg || !hb || !hs) return 1;
    for (int i = 0; i < (int)(qk_bytes / (esize ? esize : 1)); i++) {
        float v = 0.1f * sinf((float)i * 0.37f);
        if (dtype == ACE_DTYPE_FLOAT32) memcpy(hq + (size_t)i * 4, &v, 4);
        else { uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(v) : float_to_bfloat16(v); memcpy(hq + (size_t)i * 2, &h, 2); }
    }
    memcpy(hk, hq, qk_bytes);
    for (int i = 0; i < (int)(v_bytes / (esize ? esize : 1)); i++) {
        float v = 0.2f * cosf((float)i * 0.29f);
        if (dtype == ACE_DTYPE_FLOAT32) memcpy(hv + (size_t)i * 4, &v, 4);
        else { uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(v) : float_to_bfloat16(v); memcpy(hv + (size_t)i * 2, &h, 2); }
    }
    for (int i = 0; i < h_v * T; i++) { hg[i] = -0.2f; hb[i] = 0.5f; }
    for (int i = 0; i < st; i++) hs[i] = 0.01f * sinf((float)i * 0.13f);

    ace_buffer_t bq = NULL, bk = NULL, bv = NULL, bo = NULL, bg = NULL, bb = NULL, bs = NULL;
    int ok = ace_buffer_alloc(dev, qk_bytes, &bq) == ACE_OK &&
             ace_buffer_alloc(dev, qk_bytes, &bk) == ACE_OK &&
             ace_buffer_alloc(dev, v_bytes, &bv) == ACE_OK &&
             ace_buffer_alloc(dev, v_bytes, &bo) == ACE_OK &&
             ace_buffer_alloc(dev, gb_bytes, &bg) == ACE_OK &&
             ace_buffer_alloc(dev, gb_bytes, &bb) == ACE_OK &&
             ace_buffer_alloc(dev, st_bytes, &bs) == ACE_OK;
    if (!ok) { free(hq); free(hk); free(hv); free(ho); free(hg); free(hb); free(hs); return 1; }
    ace_buffer_write(bq, hq, qk_bytes); ace_buffer_write(bk, hk, qk_bytes);
    ace_buffer_write(bv, hv, v_bytes); ace_buffer_write(bg, hg, gb_bytes);
    ace_buffer_write(bb, hb, gb_bytes); ace_buffer_write(bs, hs, st_bytes);

    /* 逐 token 单步：每个 token 一次调用。 */
    {
        double w0 = ace_bench_ms();
        int done = 0;
        do {
            for (int i = 0; i < iters; i++) {
                for (int t = 0; t < T; t++) {
                    if (ace_builtin_gdn_step(dev, dtype, S, h_k, h_v, 0, bq, bk, bv,
                                             bg, bb, bs, bo) != ACE_OK) break;
                }
            }
            ace_finish(dev);
            done += iters;
        } while (ace_bench_ms() - w0 < 200.0);
        double elapsed = (ace_bench_ms() - w0) / (double)(done * T);
        printf("  %-8s %-8s %-10s S=%-4d T=%-4d %8.4f us/token (step x T)\n",
               dev_name, dname, "step", S, T, elapsed * 1000.0);
    }
    /* 分块扫描：整段一次调用。 */
    {
        double w0 = ace_bench_ms();
        int done = 0;
        do {
            for (int i = 0; i < iters; i++) {
                if (ace_builtin_gdn_scan(dev, dtype, S, h_k, h_v, 0, T, bq, bk, bv,
                                         bg, bb, bs, bo, 0) != ACE_OK) break;
            }
            ace_finish(dev);
            done += iters;
        } while (ace_bench_ms() - w0 < 200.0);
        double elapsed = (ace_bench_ms() - w0) / (double)(done);
        printf("  %-8s %-8s %-10s S=%-4d T=%-4d %8.4f us/token (scan, %6.2f us/chunk)\n",
               dev_name, dname, "scan", S, T, elapsed * 1000.0 / (double)T, elapsed * 1000.0);
    }

    ace_buffer_free(bq); ace_buffer_free(bk); ace_buffer_free(bv); ace_buffer_free(bo);
    ace_buffer_free(bg); ace_buffer_free(bb); ace_buffer_free(bs);
    free(hq); free(hk); free(hv); free(ho); free(hg); free(hb); free(hs);
    return 0;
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

static int run_case(ace_device_t dev, const char* dev_name, ace_dtype_t dtype,
                    const char* dname, size_t esize, int S, int h_k, int h_v,
                    int mode, int iters) {
    const int qk = h_k * S, ve = h_v * S, st = S * h_v * S;
    size_t qk_bytes = (size_t)qk * esize, v_bytes = (size_t)ve * esize;
    size_t st_bytes = (size_t)st * sizeof(float);
    unsigned char* hq = (unsigned char*)malloc(qk_bytes);
    unsigned char* hk = (unsigned char*)malloc(qk_bytes);
    unsigned char* hv = (unsigned char*)malloc(v_bytes);
    unsigned char* ho = (unsigned char*)malloc(v_bytes);
    float* hg = (float*)malloc(h_v * sizeof(float));
    float* hb = (float*)malloc(h_v * sizeof(float));
    float* hs = (float*)malloc(st_bytes);
    if (!hq || !hk || !hv || !ho || !hg || !hb || !hs) {
        free(hq); free(hk); free(hv); free(ho); free(hg); free(hb); free(hs);
        return 1;
    }
    for (int i = 0; i < qk; i++) {
        float v = 0.1f * sinf((float)i * 0.37f);
        if (dtype == ACE_DTYPE_FLOAT32) memcpy(hq + (size_t)i * 4, &v, 4);
        else { uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(v) : float_to_bfloat16(v); memcpy(hq + (size_t)i * 2, &h, 2); }
    }
    memcpy(hk, hq, qk_bytes);
    for (int i = 0; i < ve; i++) {
        float v = 0.2f * cosf((float)i * 0.29f);
        if (dtype == ACE_DTYPE_FLOAT32) memcpy(hv + (size_t)i * 4, &v, 4);
        else { uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(v) : float_to_bfloat16(v); memcpy(hv + (size_t)i * 2, &h, 2); }
    }
    for (int h = 0; h < h_v; h++) { hg[h] = -0.2f; hb[h] = 0.5f; }
    for (int i = 0; i < st; i++) hs[i] = 0.01f * sinf((float)i * 0.13f);

    ace_buffer_t bq = NULL, bk = NULL, bv = NULL, bo = NULL, bg = NULL, bb = NULL, bs = NULL;
    int ok = ace_buffer_alloc(dev, qk_bytes, &bq) == ACE_OK &&
             ace_buffer_alloc(dev, qk_bytes, &bk) == ACE_OK &&
             ace_buffer_alloc(dev, v_bytes, &bv) == ACE_OK &&
             ace_buffer_alloc(dev, v_bytes, &bo) == ACE_OK &&
             ace_buffer_alloc(dev, h_v * sizeof(float), &bg) == ACE_OK &&
             ace_buffer_alloc(dev, h_v * sizeof(float), &bb) == ACE_OK &&
             ace_buffer_alloc(dev, st_bytes, &bs) == ACE_OK;
    if (!ok) { free(hq); free(hk); free(hv); free(ho); free(hg); free(hb); free(hs); return 1; }
    ace_buffer_write(bq, hq, qk_bytes); ace_buffer_write(bk, hk, qk_bytes);
    ace_buffer_write(bv, hv, v_bytes); ace_buffer_write(bg, hg, h_v * sizeof(float));
    ace_buffer_write(bb, hb, h_v * sizeof(float)); ace_buffer_write(bs, hs, st_bytes);

    int aS = S, aHK = h_k, aHV = h_v, aPair = 0;
    void* args[] = {&aS, &aHK, &aHV, &aPair, bq, bk, bv, bg, bb, bs, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
    const char* label = (mode == 1) ? "builtin" : "legacy";
    ace_kernel_t kern = (mode == 1) ? ace_builtin_kernel("builtin_gdn_step")
                                    : _ace_get_bench_gdn_step_legacy();
    ace_launch_config_t launch = ace_launch_1d((size_t)ve, 256);
    if (ace_kernel_launch(dev, kern, dtype, &launch, args, sizes, 11) != ACE_OK) {
        printf("  %-8s %-4s %-8s S=%d SETUP_FAIL\n", dev_name, dname, label, S);
    } else {
    ace_finish(dev);
    {
        double w0 = ace_bench_ms();
        do {
            for (int i = 0; i < 20; i++) ace_kernel_launch(dev, kern, dtype, &launch, args, sizes, 11);
            ace_finish(dev);
        } while (ace_bench_ms() - w0 < 300.0);
    }
    double elapsed = 0.0;
    {
        double t0 = ace_bench_ms();
        int done = 0;
        do {
            for (int i = 0; i < iters; i++) ace_kernel_launch(dev, kern, dtype, &launch, args, sizes, 11);
            ace_finish(dev);
            done += iters;
            elapsed = (ace_bench_ms() - t0) / (double)done;
        } while (ace_bench_ms() - t0 < 200.0);
    }
    {
        double bytes = (double)st_bytes * 2.0 + (double)qk_bytes * 2.0 + (double)v_bytes + (double)v_bytes;
        double gbs = (bytes / 1e9) / (elapsed / 1000.0);
        double gflops = (4.0 * (double)st / 1e9) / (elapsed / 1000.0);
        printf("  %-8s %-8s %-10s S=%-4d %8.2f GB/s  %8.2f GFLOPS  %8.4f ms\n",
               dev_name, dname, label, S, gbs, gflops, elapsed);
    }
    }
    ace_buffer_free(bq); ace_buffer_free(bk); ace_buffer_free(bv); ace_buffer_free(bo);
    ace_buffer_free(bg); ace_buffer_free(bb); ace_buffer_free(bs);
    free(hq); free(hk); free(hv); free(ho); free(hg); free(hb); free(hs);
    return 0;
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int count = 0;
    ace_device_count(ACE_DEVICE_ALL, &count);
    struct { ace_dtype_t t; const char* n; size_t sz; } dts[] = {
        {ACE_DTYPE_FLOAT32, "FLOAT32", 4},
        {ACE_DTYPE_FLOAT16, "FLOAT16", 2},
    };
    for (int i = 0; i < count; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        ace_device_props_t props; ace_device_props(dev, &props);
        const char* dn = dev_type_name(props.type);
        if (filter) { if (strcmp(filter, dn) != 0) { ace_device_release(dev); continue; } }
        else if (props.type == ACE_DEVICE_CPU) { ace_device_release(dev); continue; }
        printf("\n[%s] %s  (Qwen4 geometry S=128 h_k=16 h_v=32)\n", dn, props.name);
        for (size_t d = 0; d < sizeof(dts) / sizeof(dts[0]); d++) {
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 128, 16, 32, 0, 10);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 128, 16, 32, 1, 10);
            run_scan_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 128, 16, 32, 8, 8);
            run_scan_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 128, 16, 32, 32, 4);
            run_scan_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz, 128, 16, 32, 64, 4);
        }
        ace_device_release(dev);
    }
    return 0;
}
