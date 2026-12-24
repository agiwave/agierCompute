/**
 * @file bench_attention.c
 * @brief GQA + int8-KV attention benchmark (manual, not CTest)
 *
 * Compares the naive per-token attention kernel (q4_attention_gqa_i8) with
 * the tiled flash split-KV kernel (q4_attention_flash_split + combine) on
 * decode and prefill shapes.
 *
 * Usage: bench_attention [device_type]   e.g. bench_attention HIP
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"
#include "qwen4_kernels.h"

typedef struct {
    const char* name;
    int M, N, H, Hkv, D;
    int causal, winsz, nsplit;
    int iters;
    int verify_naive;
} attn_shape_t;

static const attn_shape_t g_shapes[] = {
    {"decode ", 1, 2048, 16, 2, 128, 1, 0, 4, 1, 1},
    {"prefill", 128, 2048, 16, 2, 128, 1, 0, 4, 1, 0},
};

static const char* dev_type_name(ace_device_type_t t) {
    switch (t) {
        case ACE_DEVICE_CPU: return "CPU";
        case ACE_DEVICE_CUDA: return "CUDA";
        case ACE_DEVICE_HIP: return "HIP";
        case ACE_DEVICE_OPENCL: return "OPENCL";
        case ACE_DEVICE_VULKAN: return "VULKAN";
        default: return "UNKNOWN";
    }
}

static ace_error_t launch_naive(ace_device_t dev, const attn_shape_t* s,
                                int M, int N, float scale,
                                ace_buffer_t bq, ace_buffer_t bkq, ace_buffer_t bvq,
                                ace_buffer_t bks, ace_buffer_t bvs, ace_buffer_t bo) {
    int aM = M, aN = N, aH = s->H, aHkv = s->Hkv, aD = s->D;
    int causal = s->causal, winsz = s->winsz;
    void* args[] = {&aM, &aN, &aH, &aHkv, &aD, &scale, &causal, &winsz,
                    bq, bkq, bvq, bks, bvs, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(float), sizeof(int), sizeof(int),
                   0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_q4_attention_gqa_i8(), ACE_DTYPE_FLOAT32,
                             (size_t)M, args, sizes, 14);
}

static ace_error_t launch_flash(ace_device_t dev, const attn_shape_t* s,
                                int M, int N, float scale,
                                ace_buffer_t bq, ace_buffer_t bkq, ace_buffer_t bvq,
                                ace_buffer_t bks, ace_buffer_t bvs,
                                ace_buffer_t bsc, ace_buffer_t bo) {
    int aM = M, aN = N, aH = s->H, aHkv = s->Hkv, aD = s->D;
    int causal = s->causal, winsz = s->winsz, nsplit = s->nsplit;
    void* args[] = {&aM, &aN, &aH, &aHkv, &aD, &scale, &causal, &winsz, &nsplit,
                    bq, bkq, bvq, bks, bvs, bsc};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(float), sizeof(int), sizeof(int), sizeof(int),
                   0, 0, 0, 0, 0, 0};
    ace_launch_config_t lcfg;
    ace_kernel_t kern;
    if (M <= 4) {
        lcfg = q4_launch((size_t)s->H, (size_t)((M + 3) / 4), (size_t)s->nsplit,
                         512, 1, 1);
        kern = _ace_get_q4_attention_flash_split();
    } else {
        lcfg = q4_attention_tile_launch(M, s->H, s->Hkv, s->nsplit);
        kern = _ace_get_q4_attention_flash_tile();
    }
    ace_error_t err = ace_kernel_launch(dev, kern, ACE_DTYPE_FLOAT32, &lcfg, args, sizes, 15);
    if (err != ACE_OK) return err;
    int cM = M, cH = s->H, cD = s->D, cns = s->nsplit;
    void* cargs[] = {&cM, &cH, &cD, &cns, bsc, bo};
    int csizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0};
    return ace_kernel_invoke(dev, _ace_get_q4_attention_combine(), ACE_DTYPE_FLOAT32,
                             (size_t)(M * s->H), cargs, csizes, 6);
}

static int run_shape(ace_device_t dev, const attn_shape_t* s, int is_cpu) {
    const int M = s->M, N = s->N, H = s->H, Hkv = s->Hkv, D = s->D;
    const size_t qbytes = (size_t)M * H * D * sizeof(float);
    const size_t kvbytes = (size_t)N * Hkv * D;
    const size_t scbytes = (size_t)N * Hkv * sizeof(float);
    float* hq = (float*)calloc(M * H * D, sizeof(float));
    float* hk = (float*)calloc((size_t)N * Hkv, sizeof(float));
    float* hv = (float*)calloc((size_t)N * Hkv, sizeof(float));
    signed char* hkq = (signed char*)calloc(kvbytes, 1);
    signed char* hvq = (signed char*)calloc(kvbytes, 1);
    float* ho0 = (float*)calloc((size_t)M * H * D, sizeof(float));
    float* ho1 = (float*)calloc((size_t)M * H * D, sizeof(float));
    if (!hq || !hk || !hv || !hkq || !hvq || !ho0 || !ho1) {
        free(hq); free(hk); free(hv); free(hkq); free(hvq); free(ho0); free(ho1);
        return 1;
    }
    for (int i = 0; i < M * H * D; i++) hq[i] = (float)((i * 3) % 9 - 4) * 0.05f;
    for (size_t i = 0; i < kvbytes; i++) {
        hkq[i] = (signed char)(((int)(i * 7) % 17) - 8);
        hvq[i] = (signed char)(((int)(i * 5) % 13) - 6);
    }
    for (int i = 0; i < N * Hkv; i++) { hk[i] = 0.1f; hv[i] = 0.2f; }

    ace_buffer_t bq, bkq, bvq, bks, bvs, bo0, bo1, bsc;
    if (ace_buffer_alloc(dev, qbytes, &bq) != ACE_OK ||
        ace_buffer_alloc(dev, kvbytes, &bkq) != ACE_OK ||
        ace_buffer_alloc(dev, kvbytes, &bvq) != ACE_OK ||
        ace_buffer_alloc(dev, scbytes, &bks) != ACE_OK ||
        ace_buffer_alloc(dev, scbytes, &bvs) != ACE_OK ||
        ace_buffer_alloc(dev, qbytes, &bo0) != ACE_OK ||
        ace_buffer_alloc(dev, qbytes, &bo1) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)s->nsplit * M * H * (D + 2) * sizeof(float), &bsc) != ACE_OK) {
        free(hq); free(hk); free(hv); free(hkq); free(hvq); free(ho0); free(ho1);
        return 1;
    }
    ace_buffer_write(bq, hq, qbytes);
    ace_buffer_write(bkq, hkq, kvbytes);
    ace_buffer_write(bvq, hvq, kvbytes);
    ace_buffer_write(bks, hk, scbytes);
    ace_buffer_write(bvs, hv, scbytes);

    float scale = 1.0f / sqrtf((float)D);
    int rc = 0;
    ace_error_t e0 = ACE_OK;
    ace_error_t e1;
    ace_error_t e2;
    if (s->verify_naive) {
        e0 = launch_naive(dev, s, M, N, scale, bq, bkq, bvq, bks, bvs, bo0);
    }
    e1 = launch_flash(dev, s, M, N, scale, bq, bkq, bvq, bks, bvs, bsc, bo1);
    e2 = ace_device_sync(dev);
    if (e0 != ACE_OK || e1 != ACE_OK || e2 != ACE_OK) {
        printf("  %-8s launch FAILED (naive=%d flash=%d sync=%d)\n",
               s->name, (int)e0, (int)e1, (int)e2);
        rc = 1;
    } else if (s->verify_naive) {
        ace_buffer_read(bo0, ho0, qbytes);
        ace_buffer_read(bo1, ho1, qbytes);
        float maxdiff = 0.0f;
        for (int i = 0; i < M * H * D; i++) {
            float d = fabsf(ho0[i] - ho1[i]);
            if (d > maxdiff) maxdiff = d;
        }
        if (maxdiff > 2e-2f) {
            printf("  %-8s correctness FAILED maxdiff=%g\n", s->name, maxdiff);
            rc = 1;
        }
    }
    if (rc == 0 && !is_cpu) {
        double ms0 = 0.0;
        if (s->verify_naive) {
            double t0 = ace_bench_ms();
            int done0 = 0;
            do {
                for (int i = 0; i < s->iters; i++) {
                    launch_naive(dev, s, M, N, scale, bq, bkq, bvq, bks, bvs, bo0);
                    done0++;
                }
                ace_device_sync(dev);
            } while (ace_bench_ms() - t0 < 20.0);
            ms0 = (ace_bench_ms() - t0) / (double)done0;
        }
        double t1 = ace_bench_ms();
        int done1 = 0;
        do {
            for (int i = 0; i < s->iters; i++) {
                launch_flash(dev, s, M, N, scale, bq, bkq, bvq, bks, bvs, bsc, bo1);
                done1++;
            }
            ace_device_sync(dev);
        } while (ace_bench_ms() - t1 < 100.0);
        double ms1 = (ace_bench_ms() - t1) / (double)done1;
        double flops = 4.0 * (double)M * H * N * D;
        if (s->verify_naive) {
            printf("  %-8s M=%-4d N=%-5d H=%-2d Hkv=%-2d D=%-3d  naive %8.3f ms  flash %8.3f ms  speedup %5.2fx  flash %7.1f GFLOPS\n",
                   s->name, M, N, H, Hkv, D, ms0, ms1, ms0 / ms1,
                   (flops / 1e9) / (ms1 / 1000.0));
        } else {
            printf("  %-8s M=%-4d N=%-5d H=%-2d Hkv=%-2d D=%-3d  flash %8.3f ms  flash %7.1f GFLOPS\n",
                   s->name, M, N, H, Hkv, D, ms1,
                   (flops / 1e9) / (ms1 / 1000.0));
        }
    }
    ace_buffer_free(bq); ace_buffer_free(bkq); ace_buffer_free(bvq);
    ace_buffer_free(bks); ace_buffer_free(bvs); ace_buffer_free(bo0);
    ace_buffer_free(bo1); ace_buffer_free(bsc);
    free(hq); free(hk); free(hv); free(hkq); free(hvq); free(ho0); free(ho1);
    return rc;
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int count = 0;
    ace_device_count(ACE_DEVICE_ALL, &count);
    int failures = 0;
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
        for (size_t k = 0; k < sizeof(g_shapes) / sizeof(g_shapes[0]); k++)
            failures += run_shape(dev, &g_shapes[k], props.type == ACE_DEVICE_CPU);
        ace_device_release(dev);
    }
    return failures ? 1 : 0;
}
