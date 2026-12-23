/**
 * @file bench_strata.c
 * @brief Qwen4-35B-A3B (q4_lite geometry) shape-parity benchmark vs Strata-gfx906
 *
 * 用与 Strata-gfx906 相同的模型形状测量 agierCompute 内置内核在 decode /
 * prefill 上的绝对性能，便于与 Strata MI50 实测数字直接对比：
 *
 *   decode 投影 GEMV（Q8_PACKED，Qwen4 q4_lite 全部投影形状）：
 *     2048->8192 (GDN qkv / QSA q)   2048->4096 (GDN gate)
 *     4096->2048 (GDN/QSA out)       2048->512  (QSA k/v、共享专家 gate/up)
 *     512->2048  (shared down)
 *     2048->248320 (head)
 *     对标 Strata：native_q8_0_packed_wave_kernel 微基准
 *       2048->8192 38.7us(smem) / 47.7us(base)；head 1290us(smem)。
 *       （Strata 单位 us，来源 engine/src/kernels/cuda/native_mmvq.cu 注释
 *        与 bench/README.md q8_gemv_bench 表）
 *
 *   decode 投机验证窗口（M = T 行激活共享权重解码，DFlash2 spec=6 -> M=7）：
 *   builtin_gemv_batch，权重用受支持的 Q4_K（Q8_PACKED 的 batch ABI 没有 sc
 *   参数，五端只支持单行 builtin_gemv；bench 不再把空操作当吞吐）。
 *
 *   prefill MoE gate/up 分组 GEMM（E=256、K_top=8、n_ff=512、n_embd=2048）：
 *     decode 窗口 rows=8*8=64 与 prefill chunk 4096 行（每专家 ~128 行，
 *     对应 Strata "an expert carries 40-390 rows"）。
 *     对标 Strata：i8 expert kernel（tile 8 / BM=128 / K-stage 128 / dp4a），
 *     4K prefill trace 中 i8 内核合计 854ms/31%（engine bench/README.md）。
 *
 *   QSA 形状注意力（H=16 Hkv=2 D=256 int8 KV）：builtin_attention 当前
 *   限制 D<=128，此处测 D=128 与 D=256 两档（D=256 预期 SETUP_FAIL，
 *   作为差距证据）。
 *     对标 Strata：qsa_decode_attn.cu（HD=256、G=8、query swizzle、
 *     reduce12 蝶形归约），4K prefill 注意力 610ms（swizzle 前 1006ms）。
 *
 * Usage: bench_strata [device_type]   e.g. bench_strata HIP
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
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
/* 1. decode 投影 GEMV（Q8_PACKED）                                     */
/* ------------------------------------------------------------------ */
static int bench_gemv_shape(ace_device_t dev, const char* dn, int N, int K,
                            int iters, int warm) {
    const int kw = (K + 3) / 4;
    const int scw = (K + 31) / 32;
    size_t xbytes = (size_t)K * 2;          /* FLOAT16 激活 */
    size_t wbytes = (size_t)N * kw * sizeof(unsigned int);
    size_t sbytes = (size_t)N * scw * sizeof(float);
    size_t ybytes = (size_t)N * 2;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned int* hw = (unsigned int*)calloc(1, wbytes);
    float* hs = (float*)calloc(1, sbytes);
    if (!hx || !hw || !hs) { free(hx); free(hw); free(hs); return 1; }
    /* 非零填充避免全零特化（Q8_PACKED 无特化，但保持数据真实） */
    for (int k = 0; k < K; k++) {
        uint16_t h = 0x2C00; /* fp16 ~0.25 量级 */
        memcpy(hx + (size_t)k * 2, &h, 2);
    }
    for (int i = 0; i < N * kw; i++) hw[i] = 0x01020304u + (unsigned)i;
    for (int i = 0; i < N * scw; i++) hs[i] = 0.03125f;

    ace_buffer_t bx = NULL, bw = NULL, bs = NULL, by = NULL;
    int rc = 1;
    if (ace_buffer_alloc(dev, xbytes, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, wbytes, &bw) != ACE_OK ||
        ace_buffer_alloc(dev, sbytes, &bs) != ACE_OK ||
        ace_buffer_alloc(dev, ybytes, &by) != ACE_OK) goto cleanup;
    ace_buffer_write(bx, hx, xbytes);
    ace_buffer_write(bw, hw, wbytes);
    ace_buffer_write(bs, hs, sbytes);

    for (int i = 0; i < warm; i++)
        ace_builtin_gemv(dev, ACE_DTYPE_FLOAT16, ACE_DTYPE_Q8_PACKED,
                         bx, bw, bs, by, N, K);
    ace_finish(dev);
    double t0 = ace_bench_ms();
    for (int i = 0; i < iters; i++)
        ace_builtin_gemv(dev, ACE_DTYPE_FLOAT16, ACE_DTYPE_Q8_PACKED,
                         bx, bw, bs, by, N, K);
    ace_finish(dev);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double bytes = (double)wbytes + (double)sbytes + (double)xbytes + (double)ybytes;
    double gbs = (bytes / 1e9) / (elapsed / 1000.0);
    printf("  GEMV  %-8s %6d -> %-6d %9.3f ms  %8.1f GB/s\n",
           dn, K, N, elapsed, gbs);
    rc = 0;
cleanup:
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(bs); ace_buffer_free(by);
    free(hx); free(hw); free(hs);
    return rc;
}

/* ------------------------------------------------------------------ */
/* 2. 投机验证窗口 GEMV batch（M 行共享权重解码）                        */
/* ------------------------------------------------------------------ */
static int bench_gemv_batch(ace_device_t dev, const char* dn, int N, int K,
                            int M, int iters, int warm) {
    /* Q4_K：256 元素 = 144 B = 36 个 unsigned int */
    const int nb = (K + 255) / 256;
    const int kw = nb * 36;
    size_t xbytes = (size_t)M * K * 2;
    size_t wbytes = (size_t)N * kw * sizeof(unsigned int);
    size_t ybytes = (size_t)M * N * 2;

    unsigned char* hx = (unsigned char*)calloc(1, xbytes);
    unsigned int* hw = (unsigned int*)calloc(1, wbytes);
    if (!hx || !hw) { free(hx); free(hw); return 1; }
    for (size_t i = 0; i < (size_t)M * K; i++) {
        uint16_t h = 0x2C00;
        memcpy(hx + i * 2, &h, 2);
    }
    for (int i = 0; i < N * kw; i++) hw[i] = 0x11111111u;

    ace_buffer_t bx = NULL, bw = NULL, by = NULL;
    int rc = 1;
    if (ace_buffer_alloc(dev, xbytes, &bx) != ACE_OK ||
        ace_buffer_alloc(dev, wbytes, &bw) != ACE_OK ||
        ace_buffer_alloc(dev, ybytes, &by) != ACE_OK) goto cleanup;
    ace_buffer_write(bx, hx, xbytes);
    ace_buffer_write(bw, hw, wbytes);

    if (ace_builtin_gemv_batch(dev, ACE_DTYPE_FLOAT16, ACE_DTYPE_Q4_K,
                               bx, bw, NULL, by, N, K, M) != ACE_OK) {
        printf("  GEMVb %-8s M=%d %6d -> %-6d SETUP_FAIL (Q4_K)\n",
               dn, M, K, N);
        goto cleanup;
    }
    for (int i = 0; i < warm; i++)
        ace_builtin_gemv_batch(dev, ACE_DTYPE_FLOAT16, ACE_DTYPE_Q4_K,
                               bx, bw, NULL, by, N, K, M);
    ace_finish(dev);
    double t0 = ace_bench_ms();
    for (int i = 0; i < iters; i++)
        ace_builtin_gemv_batch(dev, ACE_DTYPE_FLOAT16, ACE_DTYPE_Q4_K,
                               bx, bw, NULL, by, N, K, M);
    ace_finish(dev);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double bytes = (double)wbytes + (double)xbytes + (double)ybytes;
    double gbs = (bytes / 1e9) / (elapsed / 1000.0);
    printf("  GEMVb %-8s Q4_K M=%d %6d -> %-6d %9.3f ms  %8.1f GB/s\n",
           dn, M, K, N, elapsed, gbs);
    rc = 0;
cleanup:
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
    free(hx); free(hw);
    return rc;
}

/* ------------------------------------------------------------------ */
/* 3. prefill MoE gate/up 分组 GEMM（afmt=T，E=256 K_top=8）            */
/* ------------------------------------------------------------------ */
typedef struct {
    int E, TM;
    int* hte; int* htr; int* hoff;
    int nt, cap;
} plan_t;

static void plan_free(plan_t* p) { free(p->hte); free(p->htr); free(p->hoff); }

/* 与 bench_moe_gemm.c 相同的分配方式：round-robin + 轻微不均衡 */
static int plan_build(int rows, int E, int TM, plan_t* p) {
    memset(p, 0, sizeof(*p));
    p->E = E; p->TM = TM;
    int cap = E + rows / TM + 4;
    p->cap = cap;
    p->hte = (int*)calloc((size_t)cap, sizeof(int));
    p->htr = (int*)calloc((size_t)cap, sizeof(int));
    p->hoff = (int*)calloc((size_t)(E + 1), sizeof(int));
    if (!p->hte || !p->htr || !p->hoff) { plan_free(p); return 1; }
    for (int r = 0; r < rows; r++) {
        int e = r % E;
        if (r % 7 == 3) e = (e + 1) % E;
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

static int bench_moe_gemm(ace_device_t dev, const char* dn, int E, int N, int K,
                          int rows, int TM, int iters, int warm) {
    const int kw = (K + 3) / 4;
    const int scw = (K + 31) / 32;
    plan_t plan;
    if (plan_build(rows, E, TM, &plan)) return 1;

    unsigned char* hsx = (unsigned char*)calloc((size_t)rows * K, 2);
    unsigned char* hw = (unsigned char*)calloc((size_t)E * N * kw, sizeof(unsigned int));
    float* hsc = (float*)calloc((size_t)E * N * scw, sizeof(float));
    int* hte = plan.hte; int* htr = plan.htr; int* hoff = plan.hoff;
    int* hnt = (int*)calloc(1, sizeof(int));
    *hnt = plan.nt;
    if (!hsx || !hw || !hsc || !hnt) { free(hsx); free(hw); free(hsc); free(hnt); plan_free(&plan); return 1; }
    for (size_t i = 0; i < (size_t)rows * K; i++) {
        uint16_t h = 0x2C00;
        memcpy(hsx + i * 2, &h, 2);
    }
    for (size_t i = 0; i < (size_t)E * N * kw; i++) hw[i] = 0x01020304u + (unsigned)i;
    for (size_t i = 0; i < (size_t)E * N * scw; i++) hsc[i] = 0.03125f;

    ace_buffer_t bte = NULL, btr = NULL, bnt = NULL, boff = NULL;
    ace_buffer_t bsx = NULL, bsxsc = NULL, bw = NULL, bsc = NULL, bsy = NULL;
    int rc = 1;
    if (ace_buffer_alloc(dev, (size_t)plan.cap * sizeof(int), &bte) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)plan.cap * sizeof(int), &btr) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(int), &bnt) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)rows * K * 2, &bsx) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)rows * K, &bsxsc) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * N * kw * sizeof(unsigned int), &bw) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)E * N * scw * sizeof(float), &bsc) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)rows * N * 2, &bsy) != ACE_OK) goto cleanup;
    ace_buffer_write(bte, hte, (size_t)plan.cap * sizeof(int));
    ace_buffer_write(btr, htr, (size_t)plan.cap * sizeof(int));
    ace_buffer_write(bnt, hnt, sizeof(int));
    ace_buffer_write(boff, hoff, (size_t)(E + 1) * sizeof(int));
    ace_buffer_write(bsx, hsx, (size_t)rows * K * 2);
    ace_buffer_write(bw, hw, (size_t)E * N * kw * sizeof(unsigned int));
    ace_buffer_write(bsc, hsc, (size_t)E * N * scw * sizeof(float));

#define LAUNCH() ace_builtin_moe_gemm(dev, ACE_DTYPE_FLOAT16, ACE_DTYPE_Q8_PACKED, \
        ACE_ACT_FMT_T, E, N, K, TM, plan.cap, bte, btr, boff, bnt, \
        bsx, bsxsc, bw, bsc, bsy)
    for (int i = 0; i < warm; i++) LAUNCH();
    ace_finish(dev);
    double t0 = ace_bench_ms();
    for (int i = 0; i < iters; i++) LAUNCH();
    ace_finish(dev);
#undef LAUNCH
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double flops = 2.0 * (double)rows * (double)N * (double)K;
    double tflops = (flops / 1e12) / (elapsed / 1000.0);
    /* 当前 kernel 每个 tile 读取所覆盖专家的一整份 N 列权重 + 缩放；
     * 只统计 plan.nt 个有效 tile，而不是全部 E 个专家（decode 窗口只有
     * 少数活跃专家，按 E 统计会把不到 1/4 的真实流量放大 4~5 倍）。 */
    double wbytes_tile = (double)plan.nt * (double)N *
                         ((double)kw * sizeof(unsigned int) +
                          (double)scw * sizeof(float));
    double bytes = (double)rows * K * 2 + wbytes_tile + (double)rows * N * 2;
    double gbs = (bytes / 1e9) / (elapsed / 1000.0);
    printf("  MoE   %-8s E=%d N=%-4d K=%-4d rows=%-5d TM=%d %9.3f ms  %6.2f TFLOPS  %7.1f GB/s\n",
           dn, E, N, K, rows, TM, elapsed, tflops, gbs);
    rc = 0;
cleanup:
    ace_buffer_free(bte); ace_buffer_free(btr); ace_buffer_free(bnt); ace_buffer_free(boff);
    ace_buffer_free(bsx); ace_buffer_free(bsxsc); ace_buffer_free(bw); ace_buffer_free(bsc);
    ace_buffer_free(bsy);
    free(hsx); free(hw); free(hsc); free(hnt);
    plan_free(&plan);
    return rc;
}

/* ------------------------------------------------------------------ */
/* 4. QSA 形状注意力（H=16 Hkv=2，int8 KV）                             */
/* ------------------------------------------------------------------ */
static int bench_attention(ace_device_t dev, const char* dn, int M, int N,
                           int H, int Hkv, int D, int iters) {
    size_t qbytes = (size_t)M * H * D * 2;
    size_t kvbytes = (size_t)N * Hkv * D;
    size_t scbytes = (size_t)N * Hkv * sizeof(float) * 2;
    size_t obytes = qbytes;

    unsigned char* hq = (unsigned char*)calloc(1, qbytes);
    signed char* hk = (signed char*)calloc(1, kvbytes);
    signed char* hv = (signed char*)calloc(1, kvbytes);
    float* hks = (float*)calloc(1, scbytes / 2);
    float* hvs = (float*)calloc(1, scbytes / 2);
    if (!hq || !hk || !hv || !hks || !hvs) {
        free(hq); free(hk); free(hv); free(hks); free(hvs); return 1;
    }
    for (size_t i = 0; i < (size_t)M * H * D; i++) {
        uint16_t h = 0x2C00;
        memcpy(hq + i * 2, &h, 2);
    }
    for (size_t i = 0; i < kvbytes; i++) { hk[i] = (signed char)(i & 0x7f); hv[i] = (signed char)(i & 0x7f); }
    for (size_t i = 0; i < (size_t)N * Hkv; i++) { hks[i] = 0.03125f; hvs[i] = 0.03125f; }

    ace_buffer_t bq = NULL, bk = NULL, bv = NULL, bks = NULL, bvs = NULL, bo = NULL;
    int rc = 1;
    if (ace_buffer_alloc(dev, qbytes, &bq) != ACE_OK ||
        ace_buffer_alloc(dev, kvbytes, &bk) != ACE_OK ||
        ace_buffer_alloc(dev, kvbytes, &bv) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)N * Hkv * sizeof(float), &bks) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)N * Hkv * sizeof(float), &bvs) != ACE_OK ||
        ace_buffer_alloc(dev, obytes, &bo) != ACE_OK) goto cleanup;
    ace_buffer_write(bq, hq, qbytes);
    ace_buffer_write(bk, hk, kvbytes);
    ace_buffer_write(bv, hv, kvbytes);
    ace_buffer_write(bks, hks, (size_t)N * Hkv * sizeof(float));
    ace_buffer_write(bvs, hvs, (size_t)N * Hkv * sizeof(float));

    float scale = 1.0f / sqrtf((float)D);
    if (ace_builtin_attention(dev, ACE_DTYPE_FLOAT16, M, N, H, Hkv, D,
                              scale, 1, 0, bq, bk, bv, bks, bvs, bo) != ACE_OK) {
        printf("  ATTN  %-8s M=%-4d N=%-6d H=%d Hkv=%d D=%-3d SETUP_FAIL (D>128 不受支持)\n",
               dn, M, N, H, Hkv, D);
        goto cleanup;
    }
    ace_finish(dev);
    double t0 = ace_bench_ms();
    for (int i = 0; i < iters; i++)
        ace_builtin_attention(dev, ACE_DTYPE_FLOAT16, M, N, H, Hkv, D,
                              scale, 1, 0, bq, bk, bv, bks, bvs, bo);
    ace_finish(dev);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double kv_read = 2.0 * (double)N * Hkv * D;
    double gbs = (kv_read / 1e9) / (elapsed / 1000.0);
    double flops = 2.0 * 2.0 * (double)M * (double)H * (double)N * (double)D;
    double gflops = (flops / 1e9) / (elapsed / 1000.0);
    printf("  ATTN  %-8s M=%-4d N=%-6d H=%d Hkv=%d D=%-3d %9.3f ms  %7.1f GB/s(KV)  %7.1f GFLOPS\n",
           dn, M, N, H, Hkv, D, elapsed, gbs, gflops);
    rc = 0;
cleanup:
    ace_buffer_free(bq); ace_buffer_free(bk); ace_buffer_free(bv);
    ace_buffer_free(bks); ace_buffer_free(bvs); ace_buffer_free(bo);
    free(hq); free(hk); free(hv); free(hks); free(hvs);
    return rc;
}

/* ------------------------------------------------------------------ */
int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int count = 0;
    ace_device_count(ACE_DEVICE_ALL, &count);

    for (int i = 0; i < count; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        ace_device_props_t props;
        ace_device_props(dev, &props);
        const char* dn = dev_type_name(props.type);
        if (filter && strcmp(filter, dn) != 0) { ace_device_release(dev); continue; }
        if (!filter && props.type == ACE_DEVICE_CPU) { ace_device_release(dev); continue; }
        printf("\n[%s] %s\n", dn, props.name);

        /* --- decode 投影 GEMV（Qwen4 q4_lite 形状，FLOAT16 激活） --- */
        bench_gemv_shape(dev, dn, 8192, 2048, 50, 10);   /* GDN qkv / QSA q */
        bench_gemv_shape(dev, dn, 4096, 2048, 50, 10);   /* GDN gate */
        bench_gemv_shape(dev, dn, 2048, 4096, 50, 10);   /* GDN/QSA out */
        bench_gemv_shape(dev, dn, 512, 2048, 100, 10);   /* QSA k/v、共享专家 gate/up */
        bench_gemv_shape(dev, dn, 2048, 512, 100, 10);   /* shared down */
        bench_gemv_shape(dev, dn, 248320, 2048, 5, 2);   /* head */

        /* --- 投机验证窗口（DFlash2 spec=6 -> M=7；M=1 对照） --- */
        bench_gemv_batch(dev, dn, 8192, 2048, 7, 50, 10);
        bench_gemv_batch(dev, dn, 2048, 4096, 7, 50, 10);

        /* --- prefill MoE gate/up（E=256，K_top=8，n_ff=512，n_embd=2048） --- */
        bench_moe_gemm(dev, dn, 256, 512, 2048, 64, 8, 20, 5);     /* decode 窗口 8 token x top8 */
        bench_moe_gemm(dev, dn, 256, 512, 2048, 4096, 8, 10, 3);   /* prefill chunk ~128 行/专家 */

        /* --- QSA 注意力（H=16 Hkv=2；D=128 支持、D=256 为 Qwen4 真实 head_dim） --- */
        bench_attention(dev, dn, 1, 4096, 16, 2, 128, 50);
        bench_attention(dev, dn, 1, 4096, 16, 2, 256, 5);
        bench_attention(dev, dn, 128, 4096, 16, 2, 128, 10);
        bench_attention(dev, dn, 128, 4096, 16, 2, 256, 5);
        /* 长上下文 prefill：智能体场景常见的 30k 级输入（上下文窗口常常到 256k） */
        bench_attention(dev, dn, 128, 16384, 16, 2, 256, 3);
        bench_attention(dev, dn, 128, 32768, 16, 2, 256, 2);
        bench_attention(dev, dn, 512, 32768, 16, 2, 256, 2);
        /* decode 在长上下文下：注意力随 N 线性增长，256k 窗口时是单 token 的主项 */
        bench_attention(dev, dn, 1, 32768, 16, 2, 256, 10);
        bench_attention(dev, dn, 1, 131072, 16, 2, 256, 3);

        ace_device_release(dev);
    }
    return 0;
}