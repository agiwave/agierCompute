/**
 * @file engine_cpu_ops.c
 * @brief CPU 块级语义原语实现（归约 / 前缀扫描 / 分块 GEMM）
 *
 * 量化 GEMV 与 GDN step 等重度计算已迁移为各后端内置内核
 * （src/cpu/cpu_builtin_kernels.c 等），core 侧不再持有这些计算源码。
 * 本文件只保留与通用内核语义原语（k_reduce_* / k_prefix_scan / k_gemm_tile）
 * 对应的 CPU 参考实现。
 */
#include "ace.h"

#include <stddef.h>
#include <math.h>

static float ace_cpu_load_elem(const void* base, size_t idx, ace_dtype_t dtype) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32: return ((const float*)base)[idx];
        case ACE_DTYPE_FLOAT64: return (float)((const double*)base)[idx];
        case ACE_DTYPE_INT32:   return (float)((const int32_t*)base)[idx];
        case ACE_DTYPE_INT64:   return (float)((const int64_t*)base)[idx];
        case ACE_DTYPE_FLOAT16: return float16_to_float(((const ace_float16_t*)base)[idx]);
        case ACE_DTYPE_BFLOAT16: return bfloat16_to_float(((const ace_bfloat16_t*)base)[idx]);
        case ACE_DTYPE_INT8:    return (float)((const int8_t*)base)[idx];
        case ACE_DTYPE_UINT8:
        case ACE_DTYPE_BOOL:    return (float)((const uint8_t*)base)[idx];
        case ACE_DTYPE_INT16:   return (float)((const int16_t*)base)[idx];
        default:                return 0.0f;
    }
}

static void ace_cpu_store_elem(void* base, size_t idx, ace_dtype_t dtype, float v) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32: ((float*)base)[idx] = v; break;
        case ACE_DTYPE_FLOAT64: ((double*)base)[idx] = (double)v; break;
        case ACE_DTYPE_INT32:   ((int32_t*)base)[idx] = (int32_t)v; break;
        case ACE_DTYPE_INT64:   ((int64_t*)base)[idx] = (int64_t)v; break;
        case ACE_DTYPE_FLOAT16: ((ace_float16_t*)base)[idx] = float_to_float16(v); break;
        case ACE_DTYPE_BFLOAT16: ((ace_bfloat16_t*)base)[idx] = float_to_bfloat16(v); break;
        case ACE_DTYPE_INT8:    ((int8_t*)base)[idx] = (int8_t)v; break;
        case ACE_DTYPE_UINT8:
        case ACE_DTYPE_BOOL:    ((uint8_t*)base)[idx] = (uint8_t)v; break;
        case ACE_DTYPE_INT16:   ((int16_t*)base)[idx] = (int16_t)v; break;
        default: break;
    }
}

ACE_API void ace_cpu_reduce(ace_dtype_t dtype, void* work, int op, int bsize, int lid) {
    ace_cpu_barrier();
    for (int n = bsize; n > 1; ) {
        int h = (n + 1) >> 1;
        if (lid < h && lid + h < n) {
            float a = ace_cpu_load_elem(work, (size_t)lid, dtype);
            float b = ace_cpu_load_elem(work, (size_t)(lid + h), dtype);
            float r = (op == 1) ? (a > b ? a : b) : ((op == 2) ? (a < b ? a : b) : (a + b));
            ace_cpu_store_elem(work, (size_t)lid, dtype, r);
        }
        ace_cpu_barrier();
        n = h;
    }
}

ACE_API void ace_cpu_prefix_scan(ace_dtype_t dtype, void* work, int bsize, int lid) {
    ace_cpu_barrier();
    for (int o = 1; o < bsize; o <<= 1) {
        double t = (lid >= o) ? (double)ace_cpu_load_elem(work, (size_t)(lid - o), dtype) : 0.0;
        ace_cpu_barrier();
        if (lid >= o) {
            double cur = (double)ace_cpu_load_elem(work, (size_t)lid, dtype);
            ace_cpu_store_elem(work, (size_t)lid, dtype, (float)(cur + t));
        }
        ace_cpu_barrier();
    }
}

ACE_API void ace_cpu_gemm_tile(ace_dtype_t out_dtype, int in_dtype, const void* A, const void* B, void* C,
                               int M, int N, int K, int lda, int ldb, int ldc, int tb,
                               int bid_x, int bid_y, int lid, int bsize,
                               void* shared_a, void* shared_b) {
    (void)bsize;
    ace_dtype_t in_dt = (in_dtype == 1) ? ACE_DTYPE_INT8 : out_dtype;
    int tx = lid & 15, ty = lid >> 4;
    int bm = bid_y * 64, bn = bid_x * 64;
    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    float* sa = (float*)shared_a;
    float* sb = (float*)shared_b;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int e = 0; e < 4; e++) {
            int ix = lid + e * 256;
            int r = ix >> 4, c = ix & 15;
            int gm = bm + r, gk = k0 + c;
            float v = (gm < M && gk < K) ? ace_cpu_load_elem(A, (size_t)gm * lda + gk, in_dt) : 0.0f;
            sa[r * 17 + c] = v;
        }
        if (tb) {
            for (int e = 0; e < 4; e++) {
                int ix = lid + e * 256;
                int cn = ix >> 4, rk = ix & 15;
                int gk = k0 + rk, gn = bn + cn;
                float v = 0.0f;
                if (gk < K && gn < N) v = ace_cpu_load_elem(B, (size_t)gn * ldb + gk, in_dt);
                sb[rk * 65 + cn] = v;
            }
        } else {
            for (int e = 0; e < 4; e++) {
                int ix = lid + e * 256;
                int rk = ix >> 6, cn = ix & 63;
                int gk = k0 + rk, gn = bn + cn;
                float v = 0.0f;
                if (gk < K && gn < N) v = ace_cpu_load_elem(B, (size_t)gk * ldb + gn, in_dt);
                sb[rk * 65 + cn] = v;
            }
        }
        ace_cpu_barrier();
        for (int kk = 0; kk < 16; kk++) {
            float a[4], b[4];
            for (int i = 0; i < 4; i++)
                a[i] = sa[(ty * 4 + i) * 17 + kk];
            for (int j = 0; j < 4; j++)
                b[j] = sb[kk * 65 + (tx * 4 + j)];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        ace_cpu_barrier();
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            int gm = bm + ty * 4 + i, gn = bn + tx * 4 + j;
            if (gm < M && gn < N)
                ace_cpu_store_elem(C, (size_t)gm * ldc + gn, out_dtype, acc[i][j]);
        }
}
