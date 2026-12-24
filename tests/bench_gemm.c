/**
 * @file bench_gemm.c
 * @brief 自定义 GEMM 内核性能测试（原内置 k_gemm_tile / k_gemm_grouped 移出为测试用例）
 *
 * 这里的内核全部是普通用户级 ACE_KERNEL 源码，只使用公开原语
 * （ACE_SHARED / BARRIER / k_to_float / k_from_float / k_dot4_i8），
 * 不再由框架内置注入。每个内核先做一次小形状正确性校验，再做吞吐计时。
 *
 * 用法: bench_gemm [device_type]   例如 bench_gemm CUDA / bench_gemm OPENCL
 * 输出: FLOAT32 / FLOAT16 / BFLOAT16 tiled GEMM 与 INT8 GEMM 的 GFLOPS。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"

/* ============================================================================
 * 内核 1: 通用 tiled GEMM（FP32/FP16/BF16 输入，T 输出，FP32 累加）
 *   C[M,N] = A[M,K] * B；tb=0 时 B[K,N]，tb!=0 时 B[N,K]^T
 *   启动: block=(16,16,1)（256 线程）, grid=(ceil(N/64), ceil(M/64), 1)
 * ============================================================================ */
ACE_KERNEL(bench_gemm_tile,
    void bench_gemm_tile(int M, int N, int K, T* A, T* B, T* C,
                         int lda, int ldb, int ldc, int tb) {
        ACE_SHARED(float, As, 64 * 16);
        ACE_SHARED(float, Bs, 16 * 64);
        int lid = LID;
        int tx = lid & 15;
        int ty = lid >> 4;
        int bm = BID_Y * 64;
        int bn = BID_X * 64;
        float acc[4][4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 16) {
            for (int e = 0; e < 4; e++) {
                int ix = lid + e * 256;
                int r = ix >> 4;
                int c = ix & 15;
                int gm = bm + r;
                int gk = k0 + c;
                As[r * 16 + c] = (gm < M && gk < K) ? k_to_float(A[gm * lda + gk]) : 0.0f;
            }
            if (tb) {
                for (int e = 0; e < 4; e++) {
                    int ix = lid + e * 256;
                    int cn = ix >> 4;
                    int rk = ix & 15;
                    int gk = k0 + rk;
                    int gn = bn + cn;
                    float v = 0.0f;
                    if (gk < K && gn < N) v = k_to_float(B[gn * ldb + gk]);
                    Bs[rk * 64 + cn] = v;
                }
            } else {
                for (int e = 0; e < 4; e++) {
                    int ix = lid + e * 256;
                    int rk = ix >> 6;
                    int cn = ix & 63;
                    int gk = k0 + rk;
                    int gn = bn + cn;
                    float v = 0.0f;
                    if (gk < K && gn < N) v = k_to_float(B[gk * ldb + gn]);
                    Bs[rk * 64 + cn] = v;
                }
            }
            BARRIER();
            for (int kk = 0; kk < 16; kk++) {
                float a[4];
                float b[4];
                for (int i = 0; i < 4; i++)
                    a[i] = As[(ty * 4 + i) * 16 + kk];
                for (int j = 0; j < 4; j++)
                    b[j] = Bs[kk * 64 + (tx * 4 + j)];
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
            }
            BARRIER();
        }
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                int gm = bm + ty * 4 + i;
                int gn = bn + tx * 4 + j;
                if (gm < M && gn < N) C[gm * ldc + gn] = k_from_float(acc[i][j]);
            }
    }
)

/* ============================================================================
 * 内核 2: INT8 GEMM（signed char A/B，T 输出），用公开原语 k_dot4_i8 做 4 路点积
 *   CUDA 映射到 __dp4a，HIP 映射到 sdot4，其余后端标量展开。
 * ============================================================================ */
ACE_KERNEL(bench_gemm_int8,
    void bench_gemm_int8(int M, int N, int K, signed char* A, signed char* B, T* C,
                         int lda, int ldb, int ldc, int tb) {
        ACE_SHARED(int, As, 64 * 4);
        ACE_SHARED(int, Bs, 64 * 4);
        int lid = LID;
        int tx = lid & 15;
        int ty = lid >> 4;
        int bm = BID_Y * 64;
        int bn = BID_X * 64;
        int acc[4][4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) acc[i][j] = 0;
        for (int k0 = 0; k0 < K; k0 += 16) {
            {
                int r = lid >> 2;
                int kg = lid & 3;
                int gm = bm + r;
                int kb = k0 + kg * 4;
                int v0 = 0;
                int v1 = 0;
                int v2 = 0;
                int v3 = 0;
                if (gm < M) {
                    if (kb + 0 < K) v0 = (int)A[gm * lda + kb + 0];
                    if (kb + 1 < K) v1 = (int)A[gm * lda + kb + 1];
                    if (kb + 2 < K) v2 = (int)A[gm * lda + kb + 2];
                    if (kb + 3 < K) v3 = (int)A[gm * lda + kb + 3];
                }
                As[r * 4 + kg] = (v0 & 255) | ((v1 & 255) << 8) |
                                 ((v2 & 255) << 16) | ((v3 & 255) << 24);
            }
            {
                int cn = lid >> 2;
                int kg = lid & 3;
                int gn = bn + cn;
                int kb = k0 + kg * 4;
                int v0 = 0;
                int v1 = 0;
                int v2 = 0;
                int v3 = 0;
                if (gn < N) {
                    if (tb) {
                        if (kb + 0 < K) v0 = (int)B[gn * ldb + kb + 0];
                        if (kb + 1 < K) v1 = (int)B[gn * ldb + kb + 1];
                        if (kb + 2 < K) v2 = (int)B[gn * ldb + kb + 2];
                        if (kb + 3 < K) v3 = (int)B[gn * ldb + kb + 3];
                    } else {
                        if (kb + 0 < K) v0 = (int)B[(kb + 0) * ldb + gn];
                        if (kb + 1 < K) v1 = (int)B[(kb + 1) * ldb + gn];
                        if (kb + 2 < K) v2 = (int)B[(kb + 2) * ldb + gn];
                        if (kb + 3 < K) v3 = (int)B[(kb + 3) * ldb + gn];
                    }
                }
                Bs[cn * 4 + kg] = (v0 & 255) | ((v1 & 255) << 8) |
                                  ((v2 & 255) << 16) | ((v3 & 255) << 24);
            }
            BARRIER();
            for (int kg = 0; kg < 4; kg++) {
                int a[4];
                int b[4];
                for (int i = 0; i < 4; i++)
                    a[i] = As[(ty * 4 + i) * 4 + kg];
                for (int j = 0; j < 4; j++)
                    b[j] = Bs[(tx * 4 + j) * 4 + kg];
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        acc[i][j] = k_dot4_i8(a[i], b[j], acc[i][j]);
            }
            BARRIER();
        }
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                int gm = bm + ty * 4 + i;
                int gn = bn + tx * 4 + j;
                if (gm < M && gn < N) C[gm * ldc + gn] = k_from_float((float)acc[i][j]);
            }
    }
)

/* ============================================================================
 * 内核 3: MoE 分组 GEMM（INT8 输入），按 BID_Y 查专家并给 B 加专家偏移
 *   G[e]/GS[e] 为按 64 对齐后的全局行起始/行数；B 为 E 个 K*N 权重块连续存放。
 * ============================================================================ */
ACE_KERNEL(bench_gemm_grouped,
    void bench_gemm_grouped(int N, int K, int E, signed char* A, signed char* B, T* C,
                            const int* G, const int* GS,
                            int lda, int ldb, int ldc, int tb) {
        int gt = BID_Y * 64;
        int e = 0;
        for (int i = 0; i < E; i++) {
            if (gt >= G[i] && gt < G[i] + GS[i]) { e = i; break; }
        }
        int me = G[e] + GS[e];
        int mlim = gt + 64;
        if (mlim > me) mlim = me;
        if (mlim <= gt) return;

        ACE_SHARED(int, As, 64 * 4);
        ACE_SHARED(int, Bs, 64 * 4);
        int lid = LID;
        int tx = lid & 15;
        int ty = lid >> 4;
        int bm = gt;
        int bn = BID_X * 64;
        size_t boff = (size_t)e * (size_t)K * (size_t)N;
        int acc[4][4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) acc[i][j] = 0;
        for (int k0 = 0; k0 < K; k0 += 16) {
            {
                int r = lid >> 2;
                int kg = lid & 3;
                int gm = bm + r;
                int kb = k0 + kg * 4;
                int v0 = 0;
                int v1 = 0;
                int v2 = 0;
                int v3 = 0;
                if (gm < mlim) {
                    if (kb + 0 < K) v0 = (int)A[gm * lda + kb + 0];
                    if (kb + 1 < K) v1 = (int)A[gm * lda + kb + 1];
                    if (kb + 2 < K) v2 = (int)A[gm * lda + kb + 2];
                    if (kb + 3 < K) v3 = (int)A[gm * lda + kb + 3];
                }
                As[r * 4 + kg] = (v0 & 255) | ((v1 & 255) << 8) |
                                 ((v2 & 255) << 16) | ((v3 & 255) << 24);
            }
            {
                int cn = lid >> 2;
                int kg = lid & 3;
                int gn = bn + cn;
                int kb = k0 + kg * 4;
                int v0 = 0;
                int v1 = 0;
                int v2 = 0;
                int v3 = 0;
                if (gn < N) {
                    if (tb) {
                        if (kb + 0 < K) v0 = (int)B[boff + gn * ldb + kb + 0];
                        if (kb + 1 < K) v1 = (int)B[boff + gn * ldb + kb + 1];
                        if (kb + 2 < K) v2 = (int)B[boff + gn * ldb + kb + 2];
                        if (kb + 3 < K) v3 = (int)B[boff + gn * ldb + kb + 3];
                    } else {
                        if (kb + 0 < K) v0 = (int)B[boff + (kb + 0) * ldb + gn];
                        if (kb + 1 < K) v1 = (int)B[boff + (kb + 1) * ldb + gn];
                        if (kb + 2 < K) v2 = (int)B[boff + (kb + 2) * ldb + gn];
                        if (kb + 3 < K) v3 = (int)B[boff + (kb + 3) * ldb + gn];
                    }
                }
                Bs[cn * 4 + kg] = (v0 & 255) | ((v1 & 255) << 8) |
                                  ((v2 & 255) << 16) | ((v3 & 255) << 24);
            }
            BARRIER();
            for (int kg = 0; kg < 4; kg++) {
                int a[4];
                int b[4];
                for (int i = 0; i < 4; i++)
                    a[i] = As[(ty * 4 + i) * 4 + kg];
                for (int j = 0; j < 4; j++)
                    b[j] = Bs[(tx * 4 + j) * 4 + kg];
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        acc[i][j] = k_dot4_i8(a[i], b[j], acc[i][j]);
            }
            BARRIER();
        }
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                int gm = bm + ty * 4 + i;
                int gn = bn + tx * 4 + j;
                if (gm < mlim && gn < N) C[gm * ldc + gn] = k_from_float((float)acc[i][j]);
            }
    }
)

/* ============================================================================
 * 测试驱动
 * ============================================================================ */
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

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tolerance;
} gemm_cfg_t;

static gemm_cfg_t g_cfgs[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1e-2f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 0.15f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 0.5f},
};

static float host_read(const unsigned char* raw, int idx, const gemm_cfg_t* cfg) {
    const unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) {
        float v; memcpy(&v, p, sizeof(v)); return v;
    }
    uint16_t h; memcpy(&h, p, sizeof(h));
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? ace_float16_to_float(h) : ace_bfloat16_to_float(h);
}

static void host_write(unsigned char* raw, int idx, const gemm_cfg_t* cfg, float v) {
    unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) { memcpy(p, &v, sizeof(v)); return; }
    uint16_t h = (cfg->dtype == ACE_DTYPE_FLOAT16) ? ace_float_to_float16(v)
                                                    : ace_float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

static ace_launch_config_t gemm_launch(int M, int N) {
    ace_launch_config_t cfg;
    cfg.grid[0] = (size_t)((N + 63) / 64);
    cfg.grid[1] = (size_t)((M + 63) / 64);
    cfg.grid[2] = 1;
    cfg.block[0] = 16;
    cfg.block[1] = 16;
    cfg.block[2] = 1;
    cfg.shared_mem = 0;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    return cfg;
}

/* ---- 正确性校验（小形状） ---- */
static int verify_tile(ace_device_t dev, const gemm_cfg_t* cfg) {
    const int M = 70, N = 65, K = 40;
    int shapes[2][2] = {{M, N}, {9, 17}};
    for (int si = 0; si < 2; si++) {
        int m = shapes[si][0], n = shapes[si][1];
        int kk = (si == 0) ? K : 5;
        for (int tb = 0; tb < 2; tb++) {
            const int lda = kk;
            const int ldb = tb ? kk : n;
            const int ldc = n;
            size_t abytes = (size_t)m * lda * cfg->elem_size;
            size_t bbytes = (size_t)(tb ? n : kk) * ldb * cfg->elem_size;
            size_t cbytes = (size_t)m * ldc * cfg->elem_size;
            unsigned char* hA = (unsigned char*)calloc(1, abytes);
            unsigned char* hB = (unsigned char*)calloc(1, bbytes);
            unsigned char* hC = (unsigned char*)calloc(1, cbytes);
            if (!hA || !hB || !hC) { free(hA); free(hB); free(hC); return 1; }
            for (int i = 0; i < m * lda; i++)
                host_write(hA, i, cfg, (float)(((i * 7) % 13) - 6) * 0.125f);
            for (int i = 0; i < (tb ? n : kk) * ldb; i++)
                host_write(hB, i, cfg, (float)(((i * 5) % 11) - 5) * 0.125f);
            ace_buffer_t bA = NULL, bB = NULL, bC = NULL;
            if (ace_buffer_alloc(dev, abytes, &bA) != ACE_OK ||
                ace_buffer_alloc(dev, bbytes, &bB) != ACE_OK ||
                ace_buffer_alloc(dev, cbytes, &bC) != ACE_OK) {
                free(hA); free(hB); free(hC); return 1;
            }
            ace_buffer_write(bA, hA, abytes);
            ace_buffer_write(bB, hB, bbytes);
            int aM = m, aN = n, aK = kk, alda = lda, aldb = ldb, aldc = ldc, atb = tb;
            void* args[] = {&aM, &aN, &aK, bA, bB, bC, &alda, &aldb, &aldc, &atb};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0,
                           sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
            ace_launch_config_t launch = gemm_launch(m, n);
            int bad = 0;
            if (ace_kernel_launch(dev, _ace_get_bench_gemm_tile(), cfg->dtype,
                                  &launch, args, sizes, 10) != ACE_OK ||
                ace_device_sync(dev) != ACE_OK ||
                ace_buffer_read(bC, hC, cbytes) != ACE_OK) {
                printf("  FAIL tile %s setup\n", cfg->name);
                bad = 1;
            }
            if (!bad) {
                for (int mi = 0; mi < m && !bad; mi++)
                    for (int ni = 0; ni < n && !bad; ni++) {
                        double expected = 0.0;
                        for (int k = 0; k < kk; k++) {
                            float av = host_read(hA, mi * lda + k, cfg);
                            float bv = tb ? host_read(hB, ni * ldb + k, cfg)
                                          : host_read(hB, k * ldb + ni, cfg);
                            expected += (double)av * (double)bv;
                        }
                        float actual = host_read(hC, mi * ldc + ni, cfg);
                        if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
                            printf("  FAIL tile %s %dx%dx%d tb=%d (%d,%d) got %g exp %g\n",
                                   cfg->name, m, n, kk, tb, mi, ni, actual, expected);
                            bad = 1;
                        }
                    }
            }
            ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
            free(hA); free(hB); free(hC);
            if (bad) return 1;
        }
    }
    return 0;
}

static int verify_int8(ace_device_t dev, const gemm_cfg_t* cfg, int grouped) {
    const int M = 70, N = 65, K = 40;
    int shapes[2][2] = {{M, N}, {9, 17}};
    for (int si = 0; si < 2; si++) {
        int m = shapes[si][0], n = shapes[si][1];
        int kk = (si == 0) ? K : 5;
        for (int tb = 0; tb < 2; tb++) {
            const int lda = kk;
            const int ldb = tb ? kk : n;
            const int ldc = n;
            const int E = grouped ? 2 : 1;
            int G[2] = {0, 0}, GS[2] = {0, 0};
            int rows = m;
            if (grouped) {
                int e0 = ((m / 2 + 63) / 64) * 64;
                if (e0 > m) e0 = m;
                G[0] = 0; GS[0] = e0;
                G[1] = e0; GS[1] = m - e0;
                rows = m;
            }
            size_t abytes = (size_t)rows * lda;
            size_t bbytes = (size_t)E * (size_t)kk * (size_t)n;
            size_t cbytes = (size_t)m * ldc * cfg->elem_size;
            signed char* hA = (signed char*)calloc(1, abytes ? abytes : 1);
            signed char* hB = (signed char*)calloc(1, bbytes ? bbytes : 1);
            unsigned char* hC = (unsigned char*)calloc(1, cbytes ? cbytes : 1);
            if (!hA || !hB || !hC) { free(hA); free(hB); free(hC); return 1; }
            for (int i = 0; i < rows * lda; i++) hA[i] = (signed char)(((i * 3) % 9) - 4);
            for (int i = 0; i < (int)bbytes; i++) hB[i] = (signed char)(((i * 5) % 7) - 3);
            ace_buffer_t bA = NULL, bB = NULL, bC = NULL;
            if (ace_buffer_alloc(dev, abytes ? abytes : 1, &bA) != ACE_OK ||
                ace_buffer_alloc(dev, bbytes ? bbytes : 1, &bB) != ACE_OK ||
                ace_buffer_alloc(dev, cbytes ? cbytes : 1, &bC) != ACE_OK) {
                free(hA); free(hB); free(hC); return 1;
            }
            ace_buffer_write(bA, hA, abytes);
            ace_buffer_write(bB, hB, bbytes);
            int aN = n, aK = kk, alda = lda, aldb = ldb, aldc = ldc, atb = tb;
            ace_launch_config_t launch = gemm_launch(m, n);
            int bad = 0;
            if (!grouped) {
                int aM = m;
                void* args[] = {&aM, &aN, &aK, bA, bB, bC, &alda, &aldb, &aldc, &atb};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0,
                               sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
                if (ace_kernel_launch(dev, _ace_get_bench_gemm_int8(), cfg->dtype,
                                      &launch, args, sizes, 10) != ACE_OK) bad = 1;
            } else {
                int aE = E;
                ace_buffer_t bG = NULL, bGS = NULL;
                if (ace_buffer_alloc(dev, sizeof(G), &bG) != ACE_OK ||
                    ace_buffer_alloc(dev, sizeof(GS), &bGS) != ACE_OK) bad = 1;
                if (!bad) {
                    ace_buffer_write(bG, G, sizeof(G));
                    ace_buffer_write(bGS, GS, sizeof(GS));
                    void* args[] = {&aN, &aK, &aE, bA, bB, bC, bG, bGS,
                                    &alda, &aldb, &aldc, &atb};
                    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0,
                                   sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
                    if (ace_kernel_launch(dev, _ace_get_bench_gemm_grouped(), cfg->dtype,
                                          &launch, args, sizes, 12) != ACE_OK) bad = 1;
                }
                if (bG) ace_buffer_free(bG);
                if (bGS) ace_buffer_free(bGS);
            }
            if (!bad && (ace_device_sync(dev) != ACE_OK || ace_buffer_read(bC, hC, cbytes) != ACE_OK)) bad = 1;
            if (!bad) {
                for (int mi = 0; mi < m && !bad; mi++) {
                    int e = 0;
                    if (grouped && mi >= G[0] + GS[0]) e = 1;
                    for (int ni = 0; ni < n && !bad; ni++) {
                        int expected = 0;
                        for (int k = 0; k < kk; k++) {
                            int av = (int)hA[mi * lda + k];
                            int bv = tb ? (int)hB[(size_t)e * kk * n + ni * ldb + k]
                                        : (int)hB[(size_t)e * kk * n + k * ldb + ni];
                            expected += av * bv;
                        }
                        float actual = host_read(hC, mi * ldc + ni, cfg);
                        if (!(fabsf(actual - (float)expected) <= cfg->tolerance)) {
                            printf("  FAIL %s %s %dx%dx%d tb=%d (%d,%d) got %g exp %d\n",
                                   grouped ? "grouped" : "int8", cfg->name, m, n, kk, tb,
                                   mi, ni, actual, expected);
                            bad = 1;
                        }
                    }
                }
            }
            ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
            free(hA); free(hB); free(hC);
            if (bad) return 1;
        }
    }
    return 0;
}

/* ---- 计时 ---- */
static void time_gemm(ace_device_t dev, const char* dev_name, const gemm_cfg_t* cfg,
                      int M, int N, int K, int tb) {
    const int lda = K, ldb = tb ? K : N, ldc = N;
    size_t abytes = (size_t)M * lda * cfg->elem_size;
    size_t bbytes = (size_t)(tb ? N : K) * ldb * cfg->elem_size;
    size_t cbytes = (size_t)M * ldc * cfg->elem_size;
    unsigned char* hA = (unsigned char*)calloc(1, abytes);
    unsigned char* hB = (unsigned char*)calloc(1, bbytes);
    if (!hA || !hB) { free(hA); free(hB); return; }
    for (int i = 0; i < M * lda; i++)
        host_write(hA, i, cfg, 0.5f);
    for (int i = 0; i < (tb ? N : K) * ldb; i++)
        host_write(hB, i, cfg, 0.25f);
    ace_buffer_t bA = NULL, bB = NULL, bC = NULL;
    if (ace_buffer_alloc(dev, abytes, &bA) != ACE_OK ||
        ace_buffer_alloc(dev, bbytes, &bB) != ACE_OK ||
        ace_buffer_alloc(dev, cbytes, &bC) != ACE_OK) {
        free(hA); free(hB); return;
    }
    ace_buffer_write(bA, hA, abytes);
    ace_buffer_write(bB, hB, bbytes);
    int aM = M, aN = N, aK = K, alda = lda, aldb = ldb, aldc = ldc, atb = tb;
    void* args[] = {&aM, &aN, &aK, bA, bB, bC, &alda, &aldb, &aldc, &atb};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0,
                   sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
    ace_launch_config_t launch = gemm_launch(M, N);
    ace_kernel_t kern = _ace_get_bench_gemm_tile();
    if (ace_kernel_launch(dev, kern, cfg->dtype, &launch, args, sizes, 10) != ACE_OK) {
        printf("  %-8s %-8s %5dx%-5dx%-5d tb=%d  SETUP_FAIL\n", dev_name, cfg->name, M, N, K, tb);
        ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
        free(hA); free(hB);
        return;
    }
    double w0 = ace_bench_ms();
    do {
        for (int i = 0; i < 10; i++)
            ace_kernel_launch(dev, kern, cfg->dtype, &launch, args, sizes, 10);
        ace_device_sync(dev);
    } while (ace_bench_ms() - w0 < 300.0);
    double t0 = ace_bench_ms();
    int iters = 0;
    do {
        for (int i = 0; i < 10; i++)
            ace_kernel_launch(dev, kern, cfg->dtype, &launch, args, sizes, 10);
        ace_device_sync(dev);
        iters += 10;
    } while (ace_bench_ms() - t0 < 200.0);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double gflops = (2.0 * (double)M * (double)N * (double)K / 1e9) / (elapsed / 1000.0);
    printf("  %-8s %-8s %5dx%-5dx%-5d tb=%d  %8.2f GFLOPS  %7.3f ms\n",
           dev_name, cfg->name, M, N, K, tb, gflops, elapsed);
    ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
    free(hA); free(hB);
}

static void time_int8(ace_device_t dev, const char* dev_name, const gemm_cfg_t* cfg,
                      int M, int N, int K, int tb) {
    const int lda = K, ldb = tb ? K : N, ldc = N;
    size_t abytes = (size_t)M * lda;
    size_t bbytes = (size_t)(tb ? N : K) * ldb;
    size_t cbytes = (size_t)M * ldc * cfg->elem_size;
    signed char* hA = (signed char*)calloc(1, abytes);
    signed char* hB = (signed char*)calloc(1, bbytes);
    if (!hA || !hB) { free(hA); free(hB); return; }
    for (size_t i = 0; i < abytes; i++) hA[i] = (signed char)((i % 13) - 6);
    for (size_t i = 0; i < bbytes; i++) hB[i] = (signed char)((i % 11) - 5);
    ace_buffer_t bA = NULL, bB = NULL, bC = NULL;
    if (ace_buffer_alloc(dev, abytes, &bA) != ACE_OK ||
        ace_buffer_alloc(dev, bbytes, &bB) != ACE_OK ||
        ace_buffer_alloc(dev, cbytes, &bC) != ACE_OK) {
        free(hA); free(hB); return;
    }
    ace_buffer_write(bA, hA, abytes);
    ace_buffer_write(bB, hB, bbytes);
    int aM = M, aN = N, aK = K, alda = lda, aldb = ldb, aldc = ldc, atb = tb;
    void* args[] = {&aM, &aN, &aK, bA, bB, bC, &alda, &aldb, &aldc, &atb};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0,
                   sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
    ace_launch_config_t launch = gemm_launch(M, N);
    ace_kernel_t kern = _ace_get_bench_gemm_int8();
    if (ace_kernel_launch(dev, kern, cfg->dtype, &launch, args, sizes, 10) != ACE_OK) {
        printf("  %-8s %-8s %5dx%-5dx%-5d tb=%d  SETUP_FAIL\n", dev_name, "I8->F32", M, N, K, tb);
        ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
        free(hA); free(hB);
        return;
    }
    double w0 = ace_bench_ms();
    do {
        for (int i = 0; i < 10; i++)
            ace_kernel_launch(dev, kern, cfg->dtype, &launch, args, sizes, 10);
        ace_device_sync(dev);
    } while (ace_bench_ms() - w0 < 300.0);
    double t0 = ace_bench_ms();
    int iters = 0;
    do {
        for (int i = 0; i < 10; i++)
            ace_kernel_launch(dev, kern, cfg->dtype, &launch, args, sizes, 10);
        ace_device_sync(dev);
        iters += 10;
    } while (ace_bench_ms() - t0 < 200.0);
    double elapsed = (ace_bench_ms() - t0) / (double)iters;
    double gflops = (2.0 * (double)M * (double)N * (double)K / 1e9) / (elapsed / 1000.0);
    printf("  %-8s %-8s %5dx%-5dx%-5d tb=%d  %8.2f GFLOPS  %7.3f ms\n",
           dev_name, "I8->F32", M, N, K, tb, gflops, elapsed);
    ace_buffer_free(bA); ace_buffer_free(bB); ace_buffer_free(bC);
    free(hA); free(hB);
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
        for (size_t d = 0; d < sizeof(g_cfgs) / sizeof(g_cfgs[0]); d++) {
            failures += verify_tile(dev, &g_cfgs[d]);
            failures += verify_int8(dev, &g_cfgs[d], 0);
            failures += verify_int8(dev, &g_cfgs[d], 1);
        }
        if (failures) {
            printf("  correctness FAILED (%d), skipping timing\n", failures);
            ace_device_release(dev);
            continue;
        }
        printf("  correctness OK\n");
        if (props.type == ACE_DEVICE_CPU) {
            printf("  CPU: verification only (skip timing)\n");
            ace_device_release(dev);
            continue;
        }
        for (size_t d = 0; d < sizeof(g_cfgs) / sizeof(g_cfgs[0]); d++) {
            time_gemm(dev, dn, &g_cfgs[d], 512, 2048, 1024, 0);
            time_gemm(dev, dn, &g_cfgs[d], 512, 4096, 4096, 1);
        }
        time_int8(dev, dn, &g_cfgs[0], 512, 2048, 1024, 0);
        time_int8(dev, dn, &g_cfgs[0], 512, 4096, 4096, 1);
        ace_device_release(dev);
    }
    return failures ? 1 : 0;
}
