/**
 * @file bench_ple_wrap.c
 * @brief 零拷贝导入的只读表按行随机取：微基准（manual，不是 CTest）
 *
 * 测的是接进 Strata 的关键假设：Qwen4 的 PLE 表（10.7 GiB）留在主机内存、
 * 用 hipHostMalloc 锁页分配，按 ACE_BUF_F_DEVICE 交给 ace（ace_buffer_wrap），
 * 每个 token 每层只随机取一行 —— **按行随机取，不是顺序扫全表**。
 *
 * 三个数字：行粒度随机读的有效带宽、单次读的延迟（含一次内核发射）、
 * 以及"行号随机、访问分布很散"与"行号顺序"的对照。对照组是同一份数据放在
 * 设备显存（HBM）里，跑同一个内核。
 *
 * 口径限制（写进输出，不许改成别的话）：
 *   - 这是**微基准**：表大小、行宽、token 数都是参数，不代表端到端；
 *   - 不换算 tok/s，不和任何模型的实测比；
 *   - 表大小受本机内存限制，默认 1 GiB（真实 PLE 表 10.7 GiB，见 --rows/--row-bytes）。
 *
 * 构建与运行见 tests/CMakeLists.txt 的 bench_ple_wrap 目标：
 *   ./build/bin/bench_ple_wrap [--rows N] [--row-bytes B] [--tokens T] [--iters I]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ace.h"

#ifdef ACE_BENCH_PLE_HIP
#include <hip/hip_runtime.h>
#endif

/* ============================================================================
 * 内核：一个 token 取一行，64 个线程各读一段并各自写出部分和（不做跨线程归约，
 * 只测取数，不给 epilogue 记账）。
 * ============================================================================ */

#define PLE_THREADS_PER_ROW 64

ACE_KERNEL(ple_row_read,
    void ple_row_read(int tokens, int rows, int row_elems,
                      const int* ids, const T* table, float* acc) {
        int g = GID;
        int t = g / 64;
        int lane = g % 64;
        if (t >= tokens) return;
        int r = ids[t];
        if (r < 0 || r >= rows) r = 0;
        const T* row = table + (size_t)r * (size_t)row_elems;
        float s = 0.0f;
        for (int k = lane; k < row_elems; k += 64) s += (float)row[k];
        acc[t * 64 + lane] = s;
    }
)

/* 表内容：两端必须用同一个函数生成，校验才能对得上 */
static float cell_value(int row, int k) {
    return (float)((int)(((unsigned)row * 7u + (unsigned)k * 13u) % 251u) - 125) * 0.01f;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x < y) ? -1 : (x > y);
}

typedef struct {
    double launch_ms;   /* 每次发射（tokens 个 token）的墙钟 */
    double per_row_us;  /* launch_ms / tokens */
    double gbps;        /* tokens * row_bytes / launch_ms */
} result_t;

/* 跑一个用例：write ids → 发射 → 记时间；返回 min/median（median 用 iters 次的中位数） */
static int run_case(ace_device_t dev, ace_buffer_t table, ace_buffer_t ids,
                    ace_buffer_t acc, int rows, int row_elems, int tokens,
                    int iters, int sequential, result_t* out) {
    const size_t row_bytes = (size_t)row_elems * sizeof(float);
    int* hids = (int*)malloc((size_t)tokens * sizeof(int));
    if (!hids) return -1;
    if (tokens > rows && sequential) { free(hids); return -1; }

    double* times = (double*)malloc((size_t)iters * sizeof(double));
    if (!times) { free(hids); return -1; }

    ace_kernel_t k = _ace_get_ple_row_read();
    int a_tokens = tokens, a_rows = rows, a_elems = row_elems;
    const size_t nthreads = (size_t)tokens * PLE_THREADS_PER_ROW;

    unsigned rng = 0x1234567u;
    for (int it = 0; it < iters; it++) {
        if (sequential) {
            for (int t = 0; t < tokens; t++) hids[t] = (int)(((size_t)it * (size_t)tokens + (size_t)t) % (size_t)rows);
        } else {
            for (int t = 0; t < tokens; t++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                hids[t] = (int)(rng % (unsigned)rows);
            }
        }
        if (ace_buffer_write(ids, hids, (size_t)tokens * sizeof(int)) != ACE_OK) {
            free(times); free(hids);
            return -1;
        }

        void* args[] = {&a_tokens, &a_rows, &a_elems, ids, table, acc};
        int sizes[] = {(int)sizeof(int), (int)sizeof(int), (int)sizeof(int), 0, 0, 0};

        double t0 = now_ms();
        ace_error_t rc = ace_kernel_invoke(dev, k, ACE_DTYPE_FLOAT32, nthreads,
                                           args, sizes, 6);
        double t1 = now_ms();
        if (rc != ACE_OK) {
            free(times); free(hids);
            fprintf(stderr, "kernel failed: %s\n", ace_error_string(rc));
            return -1;
        }
        times[it] = t1 - t0;
    }

    qsort(times, (size_t)iters, sizeof(double), cmp_double);
    double median = times[iters / 2];
    double best = times[0];
    free(times);
    free(hids);

    out->launch_ms = median;
    out->per_row_us = median * 1000.0 / (double)tokens;
    out->gbps = (double)tokens * (double)row_bytes / (median * 1e6);
    (void)best;
    return 0;
}

/* 校验：随机取几个行号，比设备返回的行和与主机算出的行和 */
static int validate_case(ace_device_t dev, ace_buffer_t table, ace_buffer_t ids,
                         ace_buffer_t acc, int rows, int row_elems, int tokens) {
    const int n = tokens < 8 ? tokens : 8;
    int* hids = (int*)malloc((size_t)n * sizeof(int));
    float* hacc = (float*)malloc((size_t)n * PLE_THREADS_PER_ROW * sizeof(float));
    if (!hids || !hacc) { free(hids); free(hacc); return -1; }

    unsigned rng = 0x9e3779b9u;
    for (int t = 0; t < n; t++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        hids[t] = (int)(rng % (unsigned)rows);
    }
    if (ace_buffer_write(ids, hids, (size_t)n * sizeof(int)) != ACE_OK) {
        free(hids); free(hacc); return -1;
    }

    int a_tokens = n, a_rows = rows, a_elems = row_elems;
    void* args[] = {&a_tokens, &a_rows, &a_elems, ids, table, acc};
    int sizes[] = {(int)sizeof(int), (int)sizeof(int), (int)sizeof(int), 0, 0, 0};
    if (ace_kernel_invoke(dev, _ace_get_ple_row_read(), ACE_DTYPE_FLOAT32,
                          (size_t)n * PLE_THREADS_PER_ROW, args, sizes, 6) != ACE_OK) {
        free(hids); free(hacc);
        return -1;
    }
    if (ace_buffer_read(acc, hacc, (size_t)n * PLE_THREADS_PER_ROW * sizeof(float)) != ACE_OK) {
        free(hids); free(hacc);
        return -1;
    }

    int ok = 1;
    for (int t = 0; t < n && ok; t++) {
        double expect = 0.0;
        for (int k = 0; k < row_elems; k++) expect += (double)cell_value(hids[t], k);
        double got = 0.0;
        for (int l = 0; l < PLE_THREADS_PER_ROW; l++)
            got += (double)hacc[t * PLE_THREADS_PER_ROW + l];
        double scale = (expect < 0 ? -expect : expect);
        if (scale < 1.0) scale = 1.0;
        if (((got - expect) < 0 ? (expect - got) : (got - expect)) > 0.01 * scale) {
            fprintf(stderr, "校验失败: token %d row %d expect %.3f got %.3f\n",
                    t, hids[t], expect, got);
            ok = 0;
        }
    }
    free(hids);
    free(hacc);
    return ok ? 0 : -1;
}

static void print_row(const char* what, const result_t* r) {
    printf("  %-34s %8.3f ms   %8.2f us   %7.2f GB/s\n",
           what, r->launch_ms, r->per_row_us, r->gbps);
}

int main(int argc, char** argv) {
    long rows = 262144;          /* 默认 1 GiB / 4 KiB 行 */
    long row_bytes = 4096;
    long tokens = 1024;
    int iters = 20;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rows") && i + 1 < argc) rows = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--row-bytes") && i + 1 < argc) row_bytes = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = (int)strtol(argv[++i], NULL, 10);
        else {
            fprintf(stderr, "用法: %s [--rows N] [--row-bytes B] [--tokens T] [--iters I]\n", argv[0]);
            return 2;
        }
    }
    if (row_bytes % 4 || rows <= 0 || tokens <= 0 || iters < 3) {
        fprintf(stderr, "参数非法（row-bytes 必须是 4 的倍数）\n");
        return 2;
    }
    const int row_elems = (int)(row_bytes / 4);
    const size_t table_bytes = (size_t)rows * (size_t)row_bytes;

    printf("\n=== PLE 微基准：只读大表按行随机取（ace_buffer_wrap 零拷贝）===\n");
    printf("口径：微基准，不代表端到端；不换算 tok/s；表大小/行宽是参数。\n\n");

#ifndef ACE_BENCH_PLE_HIP
    printf("not run: 本机没有 HIP（hipHostMalloc 需要 ROCm），这个基准不适用。\n");
    (void)row_elems; (void)table_bytes;
    return 0;
#else
    ace_device_t dev = NULL;
    if (ace_device_get(ACE_DEVICE_HIP, 0, &dev) != ACE_OK || !dev) {
        printf("not run: 没有 HIP 设备。\n");
        return 0;
    }
    ace_device_props_t props;
    memset(&props, 0, sizeof(props));
    ace_device_props(dev, &props);

    unsigned int caps = 0;
    if (ace_buffer_wrap_caps(dev, &caps) != ACE_OK || !(caps & ACE_CAPF_WRAP_DEVICE)) {
        printf("not run: 该后端不承诺设备地址零拷贝（caps=0x%x）。\n", caps);
        ace_device_release(dev);
        return 0;
    }

    printf("设备: HIP %s；表: %ld 行 × %ld B = %.1f MiB；tokens/launch=%ld iters=%d\n\n",
           props.name[0] ? props.name : "(unnamed)", rows, row_bytes,
           (double)table_bytes / (1024.0 * 1024.0), tokens, iters);

    /* 1. 锁页主机内存（调用方自己的分配）→ F_DEVICE 只读导入 */
    void* pinned = NULL;
    hipError_t herr = hipHostMalloc(&pinned, table_bytes, hipHostMallocDefault);
    if (herr != hipSuccess || !pinned) {
        printf("not run: hipHostMalloc(%zu B) 失败: %s\n", table_bytes,
               hipGetErrorString(herr));
        ace_device_release(dev);
        return 0;
    }
    {
        float* p = (float*)pinned;
        for (long r = 0; r < rows; r++)
            for (int k = 0; k < row_elems; k++)
                p[(size_t)r * (size_t)row_elems + (size_t)k] = cell_value((int)r, k);
    }

    ace_buffer_t host_tbl = NULL;
    ace_error_t rc = ace_buffer_wrap(dev, pinned, table_bytes, ACE_DTYPE_FLOAT32,
                                     ACE_BUF_OWN_NONE,
                                     ACE_BUF_F_DEVICE | ACE_BUF_F_READONLY, &host_tbl);
    if (rc != ACE_OK) {
        printf("not run: ace_buffer_wrap(F_DEVICE) 失败: %s\n", ace_error_string(rc));
        hipHostFree(pinned);
        ace_device_release(dev);
        return 0;
    }

    /* 2. 对照组：同样数据在设备显存里 */
    ace_buffer_t dev_tbl = NULL;
    if (ace_buffer_alloc(dev, table_bytes, &dev_tbl) != ACE_OK) {
        printf("not run: 设备显存分配 %zu B 失败\n", table_bytes);
        ace_buffer_free(host_tbl);
        hipHostFree(pinned);
        ace_device_release(dev);
        return 0;
    }
    {
        const size_t chunk = (size_t)64 * 1024 * 1024;
        size_t done = 0;
        while (done < table_bytes) {
            size_t n = table_bytes - done < chunk ? table_bytes - done : chunk;
            ace_buffer_t dst = NULL;
            if (ace_buffer_slice(dev_tbl, done, n, &dst) != ACE_OK ||
                ace_buffer_write(dst, (const unsigned char*)pinned + done, n) != ACE_OK) {
                printf("not run: 设备表写入失败\n");
                ace_buffer_free(host_tbl);
                ace_buffer_free(dev_tbl);
                hipHostFree(pinned);
                ace_device_release(dev);
                return 0;
            }
            ace_buffer_free(dst);
            done += n;
        }
    }
    ace_finish(dev);

    /* ids / acc 缓冲 */
    ace_buffer_t ids = NULL, acc = NULL;
    if (ace_buffer_alloc(dev, (size_t)tokens * sizeof(int), &ids) != ACE_OK ||
        ace_buffer_alloc(dev, (size_t)tokens * PLE_THREADS_PER_ROW * sizeof(float), &acc) != ACE_OK) {
        printf("not run: ids/acc 分配失败\n");
        ace_buffer_free(host_tbl); ace_buffer_free(dev_tbl);
        hipHostFree(pinned); ace_device_release(dev);
        return 0;
    }

    result_t r;
    printf("%-2s %-32s %12s %12s %11s\n", "", "case", "median", "per-row", "eff BW");

    if (run_case(dev, dev_tbl, ids, acc, (int)rows, row_elems, (int)tokens, iters, 0, &r) == 0)
        print_row("设备显存(HBM)，随机行号", &r);
    if (run_case(dev, dev_tbl, ids, acc, (int)rows, row_elems, (int)tokens, iters, 1, &r) == 0)
        print_row("设备显存(HBM)，顺序行号", &r);
    if (run_case(dev, host_tbl, ids, acc, (int)rows, row_elems, (int)tokens, iters, 0, &r) == 0)
        print_row("锁页主机(F_DEVICE)，随机行号", &r);
    if (run_case(dev, host_tbl, ids, acc, (int)rows, row_elems, (int)tokens, iters, 1, &r) == 0)
        print_row("锁页主机(F_DEVICE)，顺序行号", &r);

    /* 单次读的延迟：tokens = 1，含一次内核发射 */
    printf("\n单次随机行读延迟（tokens=1，含一次内核发射的墙钟）：\n");
    {
        ace_buffer_t ids1 = NULL, acc1 = NULL;
        double t_dev = -1.0, t_host = -1.0, t_empty = -1.0;
        if (ace_buffer_alloc(dev, sizeof(int), &ids1) == ACE_OK &&
            ace_buffer_alloc(dev, PLE_THREADS_PER_ROW * sizeof(float), &acc1) == ACE_OK) {
            if (run_case(dev, dev_tbl, ids1, acc1, (int)rows, row_elems, 1, iters, 0, &r) == 0)
                t_dev = r.launch_ms;
            if (run_case(dev, host_tbl, ids1, acc1, (int)rows, row_elems, 1, iters, 0, &r) == 0)
                t_host = r.launch_ms;
            /* 空内核（row_elems = 0，一个字节都不读）= 一次发射的固定开销 */
            if (run_case(dev, dev_tbl, ids1, acc1, (int)rows, 0, 1, iters, 0, &r) == 0)
                t_empty = r.launch_ms;
            if (t_dev >= 0)
                printf("  设备显存(HBM)            %8.4f ms\n", t_dev);
            if (t_host >= 0)
                printf("  锁页主机(F_DEVICE)       %8.4f ms\n", t_host);
            if (t_empty >= 0)
                printf("  空内核（不取数，只算一次发射）%8.4f ms\n", t_empty);
            if (t_dev >= 0 && t_host >= 0 && t_empty >= 0) {
                printf("  扣掉发射开销后的一行：设备显存 %8.2f us，锁页主机(F_DEVICE) %8.2f us\n",
                       (t_dev - t_empty) * 1000.0, (t_host - t_empty) * 1000.0);
                /* 一行 4 KiB 由 64 个线程各取 row_elems/64 次，累加是依赖链：单 token 的
                 * 墙钟 ≈ 依赖加载次数 × 单次加载延迟，不是一次内存事务的延迟。 */
                printf("  口径提醒：一行 %ld B 由 64 线程各取 %d 次、彼此依赖，"
                       "单 token 的墙钟 ≈ %d 次依赖加载，不是一次访存的延迟。\n",
                       row_bytes, row_elems / PLE_THREADS_PER_ROW,
                       row_elems / PLE_THREADS_PER_ROW);
                if (row_elems >= PLE_THREADS_PER_ROW) {
                    printf("  折算单次依赖加载：设备显存 %6.0f ns，锁页主机(F_DEVICE) %6.0f ns\n",
                           (t_dev - t_empty) * 1e6 / (double)(row_elems / PLE_THREADS_PER_ROW),
                           (t_host - t_empty) * 1e6 / (double)(row_elems / PLE_THREADS_PER_ROW));
                }
            }
        }
        ace_buffer_free(ids1);
        ace_buffer_free(acc1);
    }

    /* 校验：真的读到的是那行数据（防止"能跑但读回 0"） */
    {
        int v_device = validate_case(dev, dev_tbl, ids, acc, (int)rows, row_elems, (int)tokens);
        int v_host = validate_case(dev, host_tbl, ids, acc, (int)rows, row_elems, (int)tokens);
        printf("\n数值校验（8 个随机行，比值 1e-2）：设备显存 %s，锁页主机(F_DEVICE) %s\n",
               v_device == 0 ? "OK" : "FAILED", v_host == 0 ? "OK" : "FAILED");
        if (v_host != 0) {
            printf("注意：锁页主机那条路数值不对，上面的带宽/延迟不能当成有效读数。\n");
        }
    }

    printf("\n离散度：行号在 [0, %ld) 上均匀随机，一次发射 %ld 个 token，"
           "去重后约 %ld 个不同行（表共 %ld 行）。\n",
           rows, tokens, tokens, rows);

    ace_buffer_free(ids);
    ace_buffer_free(acc);
    ace_buffer_free(host_tbl);
    ace_buffer_free(dev_tbl);
    hipHostFree(pinned);
    ace_device_release(dev);

    printf("\n口径：微基准；表大小/行宽/token 数是参数；不含端到端；不换算 tok/s。\n\n");
    return 0;
#endif
}
