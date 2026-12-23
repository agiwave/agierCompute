/**
 * @file bench_attention.c
 * @brief Manual throughput benchmark for GQA + int8-KV attention.
 *
 * Compares the portable custom-kernel baseline (one work-item per (m, h),
 * streaming all visible KV with a float acc[128] register array) against the
 * backend built-in kernel (static fatbin/hsaco on CUDA/HIP, wave-parallel KV +
 * register online softmax) at Qwen-like geometry:
 *   decode  M=1   N=2048 H=16 Hkv=4 D=128 causal
 *   prefill M=128 N=2048 H=16 Hkv=4 D=128 causal
 *   window  M=1   N=4096 H=16 Hkv=4 D=128 causal winsz=512
 *
 * Usage: bench_attention [device_type]   e.g. bench_attention HIP
 * Prints per-call latency, effective KV bandwidth (GB/s) and attention GFLOPS.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"

ACE_KERNEL(bench_attn_legacy,
    void bench_attn_legacy(int M, int N, int H, int Hkv, int D,
                           float scale, int causal, int winsz,
                           T* Q, signed char* Kq, signed char* Vq,
                           float* Ksc, float* Vsc, T* O) {
        int idx = GID;
        if (idx >= M * H) return;
        int m = idx / H;
        int h = idx - m * H;
        int gq = H / Hkv;
        int hk = h / gq;
        float acc[128];
        float mx = -1e30f;
        float den = 0.0f;
        for (int d = 0; d < 128; d++) acc[d] = 0.0f;
        int qbase = idx * D;
        int cur = N - M + m;
        int lo = 0;
        int hi = N;
        if (causal != 0 && hi > cur + 1) hi = cur + 1;
        if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
        if (lo < 0) lo = 0;
        for (int n = lo; n < hi; n++) {
            int kvbase = (n * Hkv + hk) * D;
            float ks = Ksc[n * Hkv + hk];
            float vs = Vsc[n * Hkv + hk];
            float score = 0.0f;
            for (int d = 0; d < D; d++)
                score += k_to_float(Q[qbase + d]) * (float)Kq[kvbase + d] * ks;
            score = score * scale;
            float nmx = kmax(score, mx);
            float alpha = kexp(mx - nmx);
            float p = kexp(score - nmx);
            for (int d = 0; d < D; d++) {
                float v = (float)Vq[kvbase + d] * vs;
                acc[d] = acc[d] * alpha + p * v;
            }
            den = den * alpha + p;
            mx = nmx;
        }
        float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
        for (int d = 0; d < D; d++)
            O[qbase + d] = k_from_float(acc[d] * inv);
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

static int run_case(ace_device_t dev, const char* dev_name, ace_dtype_t dtype,
                    const char* dname, size_t esize, const char* shape,
                    int M, int N, int H, int Hkv, int D,
                    int causal, int winsz, int mode, int nblocks, int iters) {
    float scale = 1.0f / sqrtf((float)D);
    size_t qo_elems = (size_t)M * H * D;
    size_t kv_elems = (size_t)N * Hkv * D;
    size_t sc_elems = (size_t)N * Hkv;
    size_t qo_bytes = qo_elems * esize;
    /* mode 2（稀疏选择）：每行 nblocks 个 4-token 块（QSA 的池化块大小）。 */
    int sel_stride = (mode == 2) ? (nblocks * 4) : 0;

    unsigned char* hq = (unsigned char*)malloc(qo_bytes);
    unsigned char* ho = (unsigned char*)malloc(qo_bytes);
    signed char* hkq = (signed char*)malloc(kv_elems);
    signed char* hvq = (signed char*)malloc(kv_elems);
    float* hksc = (float*)malloc(sc_elems * sizeof(float));
    float* hvsc = (float*)malloc(sc_elems * sizeof(float));
    if (!hq || !ho || !hkq || !hvq || !hksc || !hvsc) {
        free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
        return 1;
    }
    for (size_t i = 0; i < qo_elems; i++) {
        float v = 0.5f * sinf((float)i * 0.37f);
        if (dtype == ACE_DTYPE_FLOAT32) memcpy(hq + i * 4, &v, 4);
        else {
            uint16_t h = dtype == ACE_DTYPE_FLOAT16 ? float_to_float16(v)
                                                    : float_to_bfloat16(v);
            memcpy(hq + i * 2, &h, 2);
        }
    }
    for (size_t i = 0; i < kv_elems; i++) {
        hkq[i] = (signed char)(80.0f * sinf((float)i * 0.29f + 0.5f));
        hvq[i] = (signed char)(90.0f * cosf((float)i * 0.23f));
    }
    for (size_t i = 0; i < sc_elems; i++) {
        hksc[i] = 0.012f + 0.004f * sinf((float)i * 0.11f);
        hvsc[i] = 0.010f + 0.003f * cosf((float)i * 0.13f);
    }
    memset(ho, 0, qo_bytes);

    /* 稀疏选择列表：把 N 段等分成 nblocks 段，每段取开头 4 个位置（QSA 的
     * 4-token 池化块），升序。这样 KV 访问模式与 QSA 的实施方式一致
     * （scattered 4-token 块），而不只是一个尾部窗口。 */
    int* hcells = NULL;
    int* hnc = NULL;
    if (mode == 2) {
        hcells = (int*)malloc((size_t)M * (size_t)sel_stride * sizeof(int));
        hnc = (int*)malloc((size_t)M * sizeof(int));
        if (!hcells || !hnc) {
            free(hcells); free(hnc);
            free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
            return 1;
        }
        for (int m = 0; m < M; m++) {
            int cur = N - M + m;
            int hi = (causal) ? (cur + 1) : N;
            if (hi > N) hi = N;
            int* row = hcells + (size_t)m * (size_t)sel_stride;
            int cnt = 0;
            for (int b = 0; b < nblocks; b++) {
                int base = (int)((long long)b * (long long)N / (long long)nblocks);
                for (int j = 0; j < 4; j++) {
                    int n = base + j;
                    if (n < hi) row[cnt++] = n;
                }
            }
            hnc[m] = cnt;
        }
    }

    ace_buffer_t bq = NULL, bo = NULL, bkq = NULL, bvq = NULL, bksc = NULL, bvsc = NULL;
    ace_buffer_t bcells = NULL, bnc = NULL;
    int ok = ace_buffer_alloc(dev, qo_bytes, &bq) == ACE_OK &&
             ace_buffer_alloc(dev, qo_bytes, &bo) == ACE_OK &&
             ace_buffer_alloc(dev, kv_elems, &bkq) == ACE_OK &&
             ace_buffer_alloc(dev, kv_elems, &bvq) == ACE_OK &&
             ace_buffer_alloc(dev, sc_elems * sizeof(float), &bksc) == ACE_OK &&
             ace_buffer_alloc(dev, sc_elems * sizeof(float), &bvsc) == ACE_OK;
    if (ok && mode == 2) {
        ok = ace_buffer_alloc(dev, (size_t)M * (size_t)sel_stride * sizeof(int),
                              &bcells) == ACE_OK &&
             ace_buffer_alloc(dev, (size_t)M * sizeof(int), &bnc) == ACE_OK;
    }
    if (!ok) {
        free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
        free(hcells); free(hnc);
        return 1;
    }
    ace_buffer_write(bq, hq, qo_bytes); ace_buffer_write(bo, ho, qo_bytes);
    ace_buffer_write(bkq, hkq, kv_elems); ace_buffer_write(bvq, hvq, kv_elems);
    ace_buffer_write(bksc, hksc, sc_elems * sizeof(float));
    ace_buffer_write(bvsc, hvsc, sc_elems * sizeof(float));
    if (mode == 2) {
        ace_buffer_write(bcells, hcells, (size_t)M * (size_t)sel_stride * sizeof(int));
        ace_buffer_write(bnc, hnc, (size_t)M * sizeof(int));
    }

    int aM = M, aN = N, aH = H, aHkv = Hkv, aD = D, aCausal = causal, aWin = winsz;
    int aStride = sel_stride;
    void* args[] = {&aM, &aN, &aH, &aHkv, &aD, &scale, &aCausal, &aWin,
                    bq, bkq, bvq, bksc, bvsc, bo};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(float), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
    /* 稀疏入口 17 参：Ksc/Vsc 之后是 cells、ncells、sel_stride，最后是 O。 */
    void* sargs[] = {&aM, &aN, &aH, &aHkv, &aD, &scale, &aCausal, &aWin,
                     bq, bkq, bvq, bksc, bvsc, bcells, bnc, &aStride, bo};
    int ssizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                    sizeof(float), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0,
                    sizeof(int), 0};
    const char* label = (mode == 1) ? "builtin" : (mode == 2 ? "sparse" : "legacy");
    ace_kernel_t kern = (mode == 1) ? ace_builtin_kernel("builtin_attention")
                                    : (mode == 2 ? ace_builtin_kernel("builtin_attention_sel")
                                                 : _ace_get_bench_attn_legacy());
    ace_launch_config_t launch = ace_launch_1d((size_t)M * (size_t)H, 64);
    void** use_args = (mode == 2) ? sargs : args;
    int* use_sizes = (mode == 2) ? ssizes : sizes;
    int use_nargs = (mode == 2) ? 17 : 14;
    if (ace_kernel_launch(dev, kern, dtype, &launch, use_args, use_sizes, use_nargs) != ACE_OK) {
        printf("  %-8s %-8s %-8s %-10s SETUP_FAIL\n", dev_name, dname, label, shape);
        ace_buffer_free(bq); ace_buffer_free(bo); ace_buffer_free(bkq);
        ace_buffer_free(bvq); ace_buffer_free(bksc); ace_buffer_free(bvsc);
        ace_buffer_free(bcells); ace_buffer_free(bnc);
        free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
        free(hcells); free(hnc);
        return 1;
    }
    ace_finish(dev);
    {
        double w0 = ace_bench_ms();
        do {
            for (int i = 0; i < 5; i++)
                ace_kernel_launch(dev, kern, dtype, &launch, use_args, use_sizes, use_nargs);
            ace_finish(dev);
        } while (ace_bench_ms() - w0 < 300.0);
    }
    double elapsed = 0.0;
    {
        double t0 = ace_bench_ms();
        int done = 0;
        do {
            for (int i = 0; i < iters; i++)
                ace_kernel_launch(dev, kern, dtype, &launch, use_args, use_sizes, use_nargs);
            ace_finish(dev);
            done += iters;
            elapsed = (ace_bench_ms() - t0) / (double)done;
        } while (ace_bench_ms() - t0 < 200.0);
    }

    /* Visible KV tokens summed over all query rows (attention work). */
    double vis = 0.0;
    if (mode == 2) {
        for (int m = 0; m < M; m++) vis += (double)hnc[m];
    } else {
        for (int m = 0; m < M; m++) {
            int cur = N - M + m;
            int lo = 0, hi = N;
            if (causal && hi > cur + 1) hi = cur + 1;
            if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
            if (lo < 0) lo = 0;
            if (hi > lo) vis += (double)(hi - lo);
        }
    }
    double pairs = vis * (double)H;
    double bytes = pairs * ((double)D * 2.0 + 2.0 * sizeof(float)) +
                   (double)qo_bytes * 2.0;
    double flops = pairs * 4.0 * (double)D;
    double gbs = (bytes / 1e9) / (elapsed / 1000.0);
    double gflops = (flops / 1e9) / (elapsed / 1000.0);
    printf("  %-8s %-8s %-8s %-10s %9.3f ms  %8.2f GB/s  %8.2f GFLOPS\n",
           dev_name, dname, label, shape, elapsed, gbs, gflops);

    ace_buffer_free(bq); ace_buffer_free(bo); ace_buffer_free(bkq);
    ace_buffer_free(bvq); ace_buffer_free(bksc); ace_buffer_free(bvsc);
    ace_buffer_free(bcells); ace_buffer_free(bnc);
    free(hq); free(ho); free(hkq); free(hvq); free(hksc); free(hvsc);
    free(hcells); free(hnc);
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
        printf("\n[%s] %s  (H=16 Hkv=4 D=128)\n", dn, props.name);
        for (size_t d = 0; d < sizeof(dts) / sizeof(dts[0]); d++) {
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "decode", 1, 2048, 16, 4, 128, 1, 0, 0, 0, 20);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "decode", 1, 2048, 16, 4, 128, 1, 0, 1, 0, 20);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "prefill", 128, 2048, 16, 4, 128, 1, 0, 0, 0, 2);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "prefill", 128, 2048, 16, 4, 128, 1, 0, 1, 0, 2);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "window", 1, 4096, 16, 4, 128, 1, 512, 0, 0, 20);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "window", 1, 4096, 16, 4, 128, 1, 512, 1, 0, 20);
        }
        /* Qwen4 QSA 形状（D=256）：长上下文 attention 是热点。
         * 稀疏只用每行 512 块 × 4 = 2048 个位置（QSA_TOP_K 位置预算）。
         * H=16 Hkv=2（gq=8）在 wave64 下刚好填满 gq 快路径的 512 线程，dense
         * 有可比的最快路径；H=24 Hkv=2（gq=12 → 768 线程）超出 gq 系列的
         * __launch_bounds__(512)，dense 只能退回逐 (m,h) 的 fn 路径，所以
         * 单独列稀疏的绝对数字，不做同形状 A/B。 */
        printf("\n[%s] Qwen4 QSA shape, dense vs sparse (512 blocks x 4 = 2048 pos)\n",
               dn);
        for (size_t d = 0; d < sizeof(dts) / sizeof(dts[0]); d++) {
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "p32k16", 512, 32768, 16, 2, 256, 1, 0, 1, 0, 1);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "p32k16", 512, 32768, 16, 2, 256, 1, 0, 2, 512, 1);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "d128k16", 1, 131072, 16, 2, 256, 1, 0, 1, 0, 20);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "d128k16", 1, 131072, 16, 2, 256, 1, 0, 2, 512, 20);
            /* 真实 Qwen4 QSA 头布局（24 q head / 2 kv head），稀疏路径单列。 */
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "p32k24", 512, 32768, 24, 2, 256, 1, 0, 2, 512, 1);
            run_case(dev, dn, dts[d].t, dts[d].n, dts[d].sz,
                     "d128k24", 1, 131072, 24, 2, 256, 1, 0, 2, 512, 20);
        }
        ace_device_release(dev);
    }
    return 0;
}
