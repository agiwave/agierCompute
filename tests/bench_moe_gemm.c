/**
 * @file bench_moe_gemm.c
 * @brief builtin_moe_gemm throughput benchmark (manual, not CTest)
 *
 * Usage: bench_moe_gemm [device_filter]   e.g. bench_moe_gemm HIP
 *
 * Shapes approximate Qwen4-class MoE FFN layers (hidden H, expert IFM
 * I, E experts, TM = rows per tile). Measures:
 *   - builtin_moe_gemm with afmt=T   (T activations x Q8_PACKED weights)
 *   - builtin_moe_gemm with afmt=INT8 (int8 quantized activations, dp4a/sdot4)
 *   - ace_llm_moe_ffn_i8 full chain  (topk->route->gather->3x gemm->combine)
 * Reports effective TFLOPS (2 * rows * N * K) and ms per call.
 *
 * NOTE: compiled as C++ (ace_llm.h composed wrappers require C++).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_llm.h"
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

/* ------------------------------------------------------------------ */
/* Synthetic MoE workload: expert assignment + tile allocation (host). */
/* ------------------------------------------------------------------ */
typedef struct {
    int E, TM;
    int* hte;    /* cap */
    int* htr;    /* cap */
    int* hoff;   /* E+1 */
    int nt;
    int cap;
} moe_plan_t;

static void moe_plan_free(moe_plan_t* p) {
    free(p->hte); free(p->htr); free(p->hoff);
}

/* Distribute `rows` tokens over E experts (round-robin + jitter), then
 * build the tile list exactly like builtin_moe_tile_alloc. */
static int moe_plan_build(int rows, int E, int TM, moe_plan_t* p) {
    memset(p, 0, sizeof(*p));
    p->E = E; p->TM = TM;
    int cap = E + rows / TM + 4;
    p->cap = cap;
    p->hte = (int*)calloc((size_t)cap, sizeof(int));
    p->htr = (int*)calloc((size_t)cap, sizeof(int));
    p->hoff = (int*)calloc((size_t)(E + 1), sizeof(int));
    if (!p->hte || !p->htr || !p->hoff) { moe_plan_free(p); return 1; }

    for (int r = 0; r < rows; r++) {
        int e = r % E;
        if (r % 7 == 3) e = (e + 1) % E;   /* mild imbalance */
        p->hoff[e + 1]++;
    }
    for (int e = 0; e < E; e++) p->hoff[e + 1] += p->hoff[e];

    int nt = 0;
    for (int e = 0; e < E; e++) {
        int cnt = p->hoff[e + 1] - p->hoff[e];
        for (int b = 0; b < cnt; b += TM) {
            p->hte[nt] = e;
            p->htr[nt] = p->hoff[e] + b;
            nt++;
        }
    }
    p->nt = nt;
    return 0;
}

/* MoE GEMM 提交封装：有流时异步入队，无流时同步调用。 */
static ace_error_t moe_gemm_launch(ace_device_t dev, ace_stream_t st, ace_dtype_t dt,
                                   ace_act_fmt_t afmt, int E, int N, int K, int TM, int cap,
                                   ace_buffer_t bte, ace_buffer_t btr, ace_buffer_t boff,
                                   ace_buffer_t bnt, ace_buffer_t a_in, ace_buffer_t a_sc,
                                   ace_buffer_t bw, ace_buffer_t bsc, ace_buffer_t bsy) {
    if (!st)
        return ace_builtin_moe_gemm(dev, dt, ACE_DTYPE_Q8_PACKED, afmt, E, N, K, TM, cap,
                                    bte, btr, boff, bnt, a_in, a_sc, bw, bsc, bsy);
    return ace_builtin_moe_gemm_async(dev, dt, ACE_DTYPE_Q8_PACKED, afmt, E, N, K, TM, cap,
                                      bte, btr, boff, bnt, a_in, a_sc, bw, bsc, bsy, st);
}

static void moe_gemm_sync(ace_device_t dev, ace_stream_t st) {
    if (st) ace_stream_sync(st);
    else ace_finish(dev);
}

typedef struct { ace_dtype_t t; const char* n; size_t es; } dt_cfg_t;

/* ------------------------------------------------------------------ */
/* One moe_gemm shape benchmark.                                      */
/* ------------------------------------------------------------------ */
static int bench_moe_gemm_shape(ace_device_t dev, const char* dev_name,
                                const dt_cfg_t* dt, int is_int8,
                                int E, int N, int K, int rows, int TM,
                                int warm_ms) {
    size_t es = dt->es;
    int kw = (K + 3) / 4;
    int scw = (K + 31) / 32;
    moe_plan_t plan;
    int rc = 1;
    if (moe_plan_build(rows, E, TM, &plan)) {
        printf("  %-8s %-6s %5dx%-5dx%-5d rows=%-5d TM=%-3d PLAN_FAIL\n",
               dev_name, dt->n, E, N, K, rows, TM);
        return 1;
    }

    unsigned char* hsx = (unsigned char*)malloc((size_t)rows * K * es);
    signed char* hxq = (signed char*)malloc((size_t)rows * K);
    float* hxsc = (float*)malloc((size_t)rows * scw * sizeof(float));
    unsigned char* hw = (unsigned char*)malloc((size_t)E * N * kw * sizeof(unsigned int));
    unsigned char* hsc = (unsigned char*)malloc((size_t)E * N * scw * sizeof(float));
    ace_buffer_t bte = NULL, btr = NULL, bnt = NULL, bsx = NULL, bsxq = NULL;
    ace_buffer_t bsxsc = NULL, bw = NULL, bsc = NULL, bsy = NULL, boff = NULL;
    ace_act_fmt_t afmt = is_int8 ? ACE_ACT_FMT_INT8 : ACE_ACT_FMT_T;
    ace_buffer_t a_in = NULL, a_sc = NULL;
    /* 计时走异步接口 + 流同步：同步接口每次调用都做一次设备同步（MI50 上约
     * 13 us 固定开销），decode 形状只有 0.1 ms 量级，会把它抬高一到两成。 */
    ace_stream_t st = NULL;
    double w0 = 0.0, t0 = 0.0, elapsed = 0.0, flops = 0.0, tflops = 0.0;
    int iters = 0;
    if (ace_stream_create(dev, &st) != ACE_OK) st = NULL;
    if (!hsx || !hxq || !hxsc || !hw || !hsc ||
        ace_buffer_alloc(dev, (size_t)plan.cap * sizeof(int), &bte) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)plan.cap * sizeof(int), &btr) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(int), &bnt) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)rows * K * es, &bsx) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)rows * K, &bsxq) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)rows * scw * sizeof(float), &bsxsc) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * N * kw * sizeof(unsigned int), &bw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * N * scw * sizeof(float), &bsc) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)rows * N * es, &bsy) != ACE_OK)
        goto cleanup;

    for (size_t i = 0; i < (size_t)rows * K; i++) {
        if (es == 4) { float v = 0.25f * ((float)(i % 5) - 2); memcpy(hsx + i * 4, &v, 4); }
        else { uint16_t h = dt->t == ACE_DTYPE_FLOAT16 ? float_to_float16(0.25f)
                                                       : float_to_bfloat16(0.25f);
               memcpy(hsx + i * 2, &h, 2); }
        hxq[i] = (signed char)((int)(i % 13) - 6);
    }
    for (size_t i = 0; i < (size_t)rows * scw; i++) hxsc[i] = 0.125f;
    for (size_t i = 0; i < (size_t)E * N * kw; i++)
        hw[i] = (unsigned char)(i * 37 + 11);
    for (size_t i = 0; i < (size_t)E * N * scw; i++)
        hsc[i] = 0.0625f + (float)(i % 3) * 0.03125f;

    ace_buffer_write(bte, plan.hte, (size_t)plan.cap * sizeof(int));
    ace_buffer_write(btr, plan.htr, (size_t)plan.cap * sizeof(int));
    ace_buffer_write(bnt, &plan.nt, sizeof(int));
    if (ace_buffer_alloc(dev, (size_t)(plan.E + 1) * sizeof(int), &boff) != ACE_OK ||
        ace_buffer_write(boff, plan.hoff,
                         (size_t)(plan.E + 1) * sizeof(int)) != ACE_OK)
        goto cleanup;
    ace_buffer_write(bsx, hsx, (size_t)rows * K * es);
    ace_buffer_write(bsxq, hxq, (size_t)rows * K);
    ace_buffer_write(bsxsc, hxsc, (size_t)rows * scw * sizeof(float));
    ace_buffer_write(bw, hw, (size_t)E * N * kw * sizeof(unsigned int));
    ace_buffer_write(bsc, hsc, (size_t)E * N * scw * sizeof(float));

    a_in = is_int8 ? bsxq : bsx;
    a_sc = is_int8 ? bsxsc : NULL;

    if (moe_gemm_launch(dev, st, dt->t, afmt, E, N, K, TM, plan.cap,
                        bte, btr, boff, bnt, a_in, a_sc, bw, bsc, bsy)
        != ACE_OK) {
        printf("  %-8s %-6s %5dx%-5dx%-5d rows=%-5d TM=%-3d LAUNCH_FAIL\n",
               dev_name, dt->n, E, N, K, rows, TM);
        goto cleanup;
    }
    for (int i = 0; i < 5; i++)
        moe_gemm_launch(dev, st, dt->t, afmt, E, N, K, TM, plan.cap,
                        bte, btr, boff, bnt, a_in, a_sc, bw, bsc, bsy);
    moe_gemm_sync(dev, st);

    w0 = ace_bench_ms();
    do {
        for (int i = 0; i < 20; i++)
            moe_gemm_launch(dev, st, dt->t, afmt, E, N, K, TM, plan.cap,
                            bte, btr, boff, bnt, a_in, a_sc, bw, bsc, bsy);
        moe_gemm_sync(dev, st);
    } while (ace_bench_ms() - w0 < (double)warm_ms);

    t0 = ace_bench_ms();
    do {
        for (int i = 0; i < 20; i++)
            moe_gemm_launch(dev, st, dt->t, afmt, E, N, K, TM, plan.cap,
                            bte, btr, boff, bnt, a_in, a_sc, bw, bsc, bsy);
        moe_gemm_sync(dev, st);
        iters += 20;
    } while (ace_bench_ms() - t0 < 200.0);
    elapsed = (ace_bench_ms() - t0) / (double)iters;
    flops = 2.0 * (double)rows * (double)N * (double)K;
    tflops = (flops / 1e12) / (elapsed / 1000.0);
    printf("  %-8s %-8s %-4s E=%-4d N=%-5d K=%-5d rows=%-5d TM=%-3d  "
           "%7.3f ms  %6.2f TFLOPS\n",
           dev_name, dt->n, is_int8 ? "I8" : "T", E, N, K, rows, TM,
           elapsed, tflops);
    rc = 0;

cleanup:
    if (st) ace_stream_destroy(st);
    ace_buffer_free(bte); ace_buffer_free(btr); ace_buffer_free(bnt);
    ace_buffer_free(boff);
    ace_buffer_free(bsx); ace_buffer_free(bsxq); ace_buffer_free(bsxsc);
    ace_buffer_free(bw); ace_buffer_free(bsc); ace_buffer_free(bsy);
    free(hsx); free(hxq); free(hxsc); free(hw); free(hsc);
    moe_plan_free(&plan);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Full MoE FFN chain benchmark (ace_llm_moe_ffn_i8).                 */
/* ------------------------------------------------------------------ */
static int bench_moe_ffn(ace_device_t dev, const char* dev_name,
                         const dt_cfg_t* dt, int T, int E, int K_top,
                         int H, int I, int TM, int warm_ms) {
    size_t es = dt->es;
    int kwH = (H + 3) / 4, scwH = (H + 31) / 32;
    int kwI = (I + 3) / 4, scwI = (I + 31) / 32;

    unsigned char* hx = (unsigned char*)malloc((size_t)T * H * es);
    float* logits = (float*)malloc((size_t)T * E * sizeof(float));
    unsigned char* gw = (unsigned char*)malloc((size_t)E * I * kwH * sizeof(unsigned int));
    unsigned char* gsc = (unsigned char*)malloc((size_t)E * I * scwH * sizeof(float));
    unsigned char* uw = (unsigned char*)malloc((size_t)E * I * kwH * sizeof(unsigned int));
    unsigned char* usc = (unsigned char*)malloc((size_t)E * I * scwH * sizeof(float));
    unsigned char* dw = (unsigned char*)malloc((size_t)E * H * kwI * sizeof(unsigned int));
    unsigned char* dsc = (unsigned char*)malloc((size_t)E * H * scwI * sizeof(float));
    ace_buffer_t bx = NULL, blog = NULL, bgw = NULL, bgsc = NULL;
    ace_buffer_t buw = NULL, busc = NULL, bdw = NULL, bdsc = NULL, bout = NULL;
    double w0 = 0.0, t0 = 0.0, elapsed = 0.0, flops = 0.0, tflops = 0.0;
    int iters = 0;
    int rc = 1;
    if (!hx || !logits || !gw || !gsc || !uw || !usc || !dw || !dsc ||
        ace_buffer_alloc(dev, (size_t)T * H * es, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)T * E * sizeof(float), &blog) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * I * kwH * sizeof(unsigned int), &bgw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * I * scwH * sizeof(float), &bgsc) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * I * kwH * sizeof(unsigned int), &buw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * I * scwH * sizeof(float), &busc) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * H * kwI * sizeof(unsigned int), &bdw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * H * scwI * sizeof(float), &bdsc) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)T * H * es, &bout) != ACE_OK)
        goto cleanup;

    for (size_t i = 0; i < (size_t)T * H; i++) {
        if (es == 4) { float v = 0.1f * ((float)(i % 5) - 2); memcpy(hx + i * 4, &v, 4); }
        else { uint16_t h = dt->t == ACE_DTYPE_FLOAT16 ? float_to_float16(0.1f)
                                                       : float_to_bfloat16(0.1f);
               memcpy(hx + i * 2, &h, 2); }
    }
    for (size_t i = 0; i < (size_t)T * E; i++)
        logits[i] = (float)((i * 7919) % 1000) / 1000.0f;
    for (size_t i = 0; i < (size_t)E * I * kwH; i++) gw[i] = (unsigned char)(i * 31 + 7);
    for (size_t i = 0; i < (size_t)E * I * scwH; i++) gsc[i] = 0.03125f;
    for (size_t i = 0; i < (size_t)E * I * kwH; i++) uw[i] = (unsigned char)(i * 17 + 3);
    for (size_t i = 0; i < (size_t)E * I * scwH; i++) usc[i] = 0.03125f;
    for (size_t i = 0; i < (size_t)E * H * kwI; i++) dw[i] = (unsigned char)(i * 13 + 5);
    for (size_t i = 0; i < (size_t)E * H * scwI; i++) dsc[i] = 0.0625f;

    ace_buffer_write(bx, hx, (size_t)T * H * es);
    ace_buffer_write(blog, logits, (size_t)T * E * sizeof(float));
    ace_buffer_write(bgw, gw, (size_t)E * I * kwH * sizeof(unsigned int));
    ace_buffer_write(bgsc, gsc, (size_t)E * I * scwH * sizeof(float));
    ace_buffer_write(buw, uw, (size_t)E * I * kwH * sizeof(unsigned int));
    ace_buffer_write(busc, usc, (size_t)E * I * scwH * sizeof(float));
    ace_buffer_write(bdw, dw, (size_t)E * H * kwI * sizeof(unsigned int));
    ace_buffer_write(bdsc, dsc, (size_t)E * H * scwI * sizeof(float));

    if (ace_llm_moe_ffn_i8(dev, dt->t, T, E, K_top, H, I, TM,
                           bx, blog, bgw, bgsc, buw, busc, bdw, bdsc, bout)
        != ACE_OK) {
        printf("  %-8s %-8s ffn T=%-4d E=%-4d Kt=%d H=%-5d I=%-5d FFN_FAIL\n",
               dev_name, dt->n, T, E, K_top, H, I);
        goto cleanup;
    }
    for (int i = 0; i < 3; i++)
        ace_llm_moe_ffn_i8(dev, dt->t, T, E, K_top, H, I, TM,
                           bx, blog, bgw, bgsc, buw, busc, bdw, bdsc, bout);
    ace_finish(dev);

    w0 = ace_bench_ms();
    do {
        for (int i = 0; i < 5; i++)
            ace_llm_moe_ffn_i8(dev, dt->t, T, E, K_top, H, I, TM,
                               bx, blog, bgw, bgsc, buw, busc, bdw, bdsc, bout);
        ace_finish(dev);
    } while (ace_bench_ms() - w0 < (double)warm_ms);

    t0 = ace_bench_ms();
    do {
        for (int i = 0; i < 5; i++)
            ace_llm_moe_ffn_i8(dev, dt->t, T, E, K_top, H, I, TM,
                               bx, blog, bgw, bgsc, buw, busc, bdw, bdsc, bout);
        ace_finish(dev);
        iters += 5;
    } while (ace_bench_ms() - t0 < 200.0);
    elapsed = (ace_bench_ms() - t0) / (double)iters;
    /* 3 grouped GEMMs per token*topk: gate(I,H) + up(I,H) + down(H,I) */
    flops = 2.0 * (double)T * (double)K_top *
            (3.0 * (double)I * (double)H);
    tflops = (flops / 1e12) / (elapsed / 1000.0);
    printf("  %-8s %-8s ffn  T=%-4d E=%-4d Kt=%-2d H=%-5d I=%-5d TM=%-3d  "
           "%7.3f ms  %6.2f TFLOPS\n",
           dev_name, dt->n, T, E, K_top, H, I, TM, elapsed, tflops);
    rc = 0;

cleanup:
    ace_buffer_free(bx); ace_buffer_free(blog);
    ace_buffer_free(bgw); ace_buffer_free(bgsc);
    ace_buffer_free(buw); ace_buffer_free(busc);
    ace_buffer_free(bdw); ace_buffer_free(bdsc); ace_buffer_free(bout);
    free(hx); free(logits);
    free(gw); free(gsc); free(uw); free(usc); free(dw); free(dsc);
    return rc;
}

/* ------------------------------------------------------------------ */
/* T=1 专家 FFN 两段（ace_llm_moe_gu / ace_llm_moe_down）的定向计时。      */
/*                                                                    */
/* 为什么单独一档：Qwen4 decode 一层 MoE 的专家权重是 8 个专家 x         */
/* (gate+up+down)，全部只读一遍，所以这一档就是纯权重带宽；gu 与 down     */
/* 的几何完全不同（gu 每行读一段 H 的 gate+up、down 每行读 K_top 段 I），  */
/* 必须分开量才能看出是哪一段拖后腿。                                    */
/* ------------------------------------------------------------------ */
static int bench_moe_decode(ace_device_t dev, const char* dev_name,
                            const dt_cfg_t* dt, int Ktop, int H, int I,
                            int warm_ms) {
    size_t es = dt->es;
    int kwH = (H + 3) / 4, scwH = (H + 31) / 32;
    int kwI = (I + 3) / 4, scwI = (I + 31) / 32;
    int E = 64;
    size_t gw_bytes = (size_t)E * I * kwH * sizeof(unsigned int);
    size_t gs_bytes = (size_t)E * I * scwH * sizeof(float);
    size_t dw_bytes = (size_t)E * H * kwI * sizeof(unsigned int);
    size_t ds_bytes = (size_t)E * H * scwI * sizeof(float);
    double gu_b = 0.0, dn_b = 0.0;

    unsigned char* hx = (unsigned char*)malloc((size_t)H * es);
    unsigned char* hact = (unsigned char*)malloc((size_t)Ktop * I * es);
    int* hidx = (int*)malloc((size_t)Ktop * sizeof(int));
    float* hwt = (float*)malloc((size_t)Ktop * sizeof(float));
    unsigned char* hgw = (unsigned char*)malloc(gw_bytes);
    unsigned char* hgs = (unsigned char*)malloc(gs_bytes);
    unsigned char* huw = (unsigned char*)malloc(gw_bytes);
    unsigned char* hus = (unsigned char*)malloc(gs_bytes);
    unsigned char* hdw = (unsigned char*)malloc(dw_bytes);
    unsigned char* hds = (unsigned char*)malloc(ds_bytes);
    ace_buffer_t bx = NULL, bact = NULL, bidx = NULL, bwt = NULL;
    ace_buffer_t bgw = NULL, bgs = NULL, buw = NULL, bus = NULL;
    ace_buffer_t bdw = NULL, bds = NULL, bout = NULL;
    ace_stream_t st = NULL;
    int rc = 1;
    if (!hx || !hact || !hidx || !hwt || !hgw || !hgs || !huw || !hus || !hdw || !hds)
        goto cleanup;
    for (int i = 0; i < H; i++) {
        if (es == 4) { float v = 0.1f * ((float)(i % 5) - 2); memcpy(hx + (size_t)i * 4, &v, 4); }
        else { uint16_t h = dt->t == ACE_DTYPE_FLOAT16 ? float_to_float16(0.1f)
                                                       : float_to_bfloat16(0.1f);
               memcpy(hx + (size_t)i * 2, &h, 2); }
    }
    for (int i = 0; i < Ktop * I; i++) {
        if (es == 4) { float v = 0.05f * ((float)(i % 7) - 3); memcpy(hact + (size_t)i * 4, &v, 4); }
        else { uint16_t h = dt->t == ACE_DTYPE_FLOAT16 ? float_to_float16(0.05f)
                                                       : float_to_bfloat16(0.05f);
               memcpy(hact + (size_t)i * 2, &h, 2); }
    }
    for (int s = 0; s < Ktop; s++) { hidx[s] = (s * 7 + 3) % E; hwt[s] = 0.125f * (float)(s + 1); }
    for (size_t i = 0; i < gw_bytes; i++) { hgw[i] = (unsigned char)(i * 31 + 7); huw[i] = (unsigned char)(i * 17 + 3); }
    for (size_t i = 0; i < gs_bytes / sizeof(float); i++) { ((float*)hgs)[i] = 0.03125f; ((float*)hus)[i] = 0.03125f; }
    for (size_t i = 0; i < dw_bytes; i++) hdw[i] = (unsigned char)(i * 13 + 5);
    for (size_t i = 0; i < ds_bytes / sizeof(float); i++) ((float*)hds)[i] = 0.0625f;

    if (ace_stream_create(dev, &st) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)H * es, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)Ktop * I * es, &bact) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)Ktop * sizeof(int), &bidx) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)Ktop * sizeof(float), &bwt) != ACE_OK ||
        ace_buffer_alloc(dev, gw_bytes, &bgw) != ACE_OK ||
        ace_buffer_alloc(dev, gs_bytes, &bgs) != ACE_OK ||
        ace_buffer_alloc(dev, gw_bytes, &buw) != ACE_OK ||
        ace_buffer_alloc(dev, gs_bytes, &bus) != ACE_OK ||
        ace_buffer_alloc(dev, dw_bytes, &bdw) != ACE_OK ||
        ace_buffer_alloc(dev, ds_bytes, &bds) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)H * es, &bout) != ACE_OK)
        goto cleanup;
    ace_buffer_write(bx, hx, (size_t)H * es);
    ace_buffer_write(bact, hact, (size_t)Ktop * I * es);
    ace_buffer_write(bidx, hidx, (size_t)Ktop * sizeof(int));
    ace_buffer_write(bwt, hwt, (size_t)Ktop * sizeof(float));
    ace_buffer_write(bgw, hgw, gw_bytes); ace_buffer_write(bgs, hgs, gs_bytes);
    ace_buffer_write(buw, huw, gw_bytes); ace_buffer_write(bus, hus, gs_bytes);
    ace_buffer_write(bdw, hdw, dw_bytes); ace_buffer_write(bds, hds, ds_bytes);

    /* 每段读的权重字节：gu = K_top 段 I 行的 gate 和 up 两份（int8 + 每 32 一个
     * float 缩放）；down = K_top 段 H 行的 I（同上）。 */
    gu_b = 2.0 * (double)Ktop * I * (H + scwH * 4);
    dn_b = (double)Ktop * H * (I + scwI * 4);

    for (int which = 0; which < 2; which++) {
        const int is_down = (which == 1);
        const double bytes = is_down ? dn_b : gu_b;
        const size_t n = is_down ? (size_t)H : (size_t)Ktop * (size_t)I;
        double t0 = 0.0, elapsed = 0.0;
        int iters = 0;
        for (int i = 0; i < 20; i++) {
            if (is_down)
                ACE_INVOKE_ASYNC(dev, ace_llm_moe_down, dt->t, n, st, Ktop, H, I,
                                 bact, bidx, bwt, bdw, bds, bout);
            else
                ACE_INVOKE_ASYNC(dev, ace_llm_moe_gu, dt->t, n, st, Ktop, H, I,
                                 bx, bidx, bgw, bgs, buw, bus, bact);
        }
        ace_stream_sync(st);
        t0 = ace_bench_ms();
        do {
            for (int i = 0; i < 20; i++) {
                if (is_down)
                    ACE_INVOKE_ASYNC(dev, ace_llm_moe_down, dt->t, n, st, Ktop, H, I,
                                     bact, bidx, bwt, bdw, bds, bout);
                else
                    ACE_INVOKE_ASYNC(dev, ace_llm_moe_gu, dt->t, n, st, Ktop, H, I,
                                     bx, bidx, bgw, bgs, buw, bus, bact);
            }
            ace_stream_sync(st);
            iters += 20;
        } while (ace_bench_ms() - t0 < (double)warm_ms);
        elapsed = (ace_bench_ms() - t0) / (double)iters;
        printf("  %-8s %-8s %-4s Ktop=%d H=%-5d I=%-4d  %7.3f us  %6.1f GB/s\n",
               dev_name, dt->n, is_down ? "down" : "gu", Ktop, H, I,
               elapsed * 1000.0, bytes / (elapsed / 1000.0) / 1e9);
    }
    rc = 0;

cleanup:
    if (st) ace_stream_destroy(st);
    ace_buffer_free(bx); ace_buffer_free(bact); ace_buffer_free(bidx); ace_buffer_free(bwt);
    ace_buffer_free(bgw); ace_buffer_free(bgs); ace_buffer_free(buw); ace_buffer_free(bus);
    ace_buffer_free(bdw); ace_buffer_free(bds); ace_buffer_free(bout);
    free(hx); free(hact); free(hidx); free(hwt);
    free(hgw); free(hgs); free(huw); free(hus); free(hdw); free(hds);
    return rc;
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int count = 0;
    ace_device_count(ACE_DEVICE_ALL, &count);

    static const dt_cfg_t dts[] = {
        {ACE_DTYPE_FLOAT32,  "FLOAT32",  4},
        {ACE_DTYPE_FLOAT16,  "FLOAT16",  2},
    };

    for (int i = 0; i < count; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        ace_device_props_t props;
        ace_device_props(dev, &props);
        const char* dn = dev_type_name(props.type);
        if (filter && strcmp(filter, dn) != 0) { ace_device_release(dev); continue; }
        printf("\n[%s] %s\n", dn, props.name);

        /* Qwen4-class MoE FFN shapes (decode T=8, prefill T=512).
         * E=64 experts, H=2048 hidden, I=768 expert intermediate, TM=8. */
        for (size_t d = 0; d < sizeof(dts) / sizeof(dts[0]); d++) {
            bench_moe_gemm_shape(dev, dn, &dts[d], 0,
                                 64, 768, 2048, 8 * 4, 8, 200);
            bench_moe_gemm_shape(dev, dn, &dts[d], 1,
                                 64, 768, 2048, 8 * 4, 8, 200);
            bench_moe_gemm_shape(dev, dn, &dts[d], 0,
                                 64, 2048, 768, 512 * 4, 8, 200);
            bench_moe_gemm_shape(dev, dn, &dts[d], 1,
                                 64, 2048, 768, 512 * 4, 8, 200);
            bench_moe_ffn(dev, dn, &dts[d], 8, 64, 4, 2048, 768, 8, 200);
            bench_moe_ffn(dev, dn, &dts[d], 512, 64, 4, 2048, 768, 8, 200);
            /* Qwen4 decode 的真实形状：E=256、top-8、H=2048、I=512。
             * 引擎里 gu 带共享专家（9 个 slot），down 只有 8 个，两档都量。 */
            bench_moe_decode(dev, dn, &dts[d], 9, 2048, 512, 200);
            bench_moe_decode(dev, dn, &dts[d], 8, 2048, 512, 200);
        }
        ace_device_release(dev);
    }
    return 0;
}