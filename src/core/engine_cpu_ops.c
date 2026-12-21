/**
 * @file engine_cpu_ops.c
 * @brief CPU 后端量化 GEMV 原语实现（k_gemv_q8 / k_gemv_q4k / k_gemv_quant）
 *
 * 通过 ace_dtype_t 参数支持不同元素类型，ACE_KERNEL 头文件只保留转发接口。
 */
#include "ace.h"

#include <stddef.h>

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

static void ace_cpu_reduce_sum(float* work, int lid, int bsize, float v) {
    work[lid] = v;
    ace_cpu_barrier();
    for (int n = bsize; n > 1; ) {
        int h = (n + 1) >> 1;
        if (lid < h && lid + h < n) work[lid] += work[lid + h];
        ace_cpu_barrier();
        n = h;
    }
}

static int ace_cpu_q4k_byte(const unsigned int* wq, int base, int off) {
    return (int)((wq[base + (off >> 2)] >> ((off & 3) * 8)) & 255u);
}

static void cpu_gemv_q8_impl(ace_dtype_t dtype, const void* x, const unsigned int* wq,
                             const float* sc, void* y, int N, int K,
                             int row, int lid, int bsize, float* work) {
    if (row >= N) return;
    int kw = (K + 3) >> 2;
    int scw = (K + 31) >> 5;
    float sum = 0.0f;
    for (int k = lid; k < K; k += bsize) {
        unsigned int word = wq[row * kw + (k >> 2)];
        int q = (int)((word >> ((k & 3) * 8)) & 0xFFu);
        if (q >= 128) q -= 256;
        float xv = ace_cpu_load_elem(x, (size_t)k, dtype);
        sum += xv * (float)q * sc[row * scw + (k >> 5)];
    }
    ace_cpu_reduce_sum(work, lid, bsize, sum);
    if (lid == 0) ace_cpu_store_elem(y, (size_t)row, dtype, work[0]);
}

static void cpu_gemv_q4k_impl(ace_dtype_t dtype, const void* x, const unsigned int* wq,
                              void* y, int N, int K,
                              int row, int lid, int bsize, float* work) {
    if (row >= N) return;
    int nb = (K + 255) >> 8;
    float sum = 0.0f;
    for (int k = lid; k < K; k += bsize) {
        int b = k >> 8;
        int kk = k & 255;
        int base = (row * nb + b) * 36;
        int j = kk >> 5;
        int sc, mn;
        if (j < 4) {
            sc = ace_cpu_q4k_byte(wq, base, 4 + j) & 63;
            mn = ace_cpu_q4k_byte(wq, base, 8 + j) & 63;
        } else {
            sc = (ace_cpu_q4k_byte(wq, base, 8 + j) & 15) |
                 ((ace_cpu_q4k_byte(wq, base, j) >> 6) << 4);
            mn = (ace_cpu_q4k_byte(wq, base, 8 + j) >> 4) |
                 ((ace_cpu_q4k_byte(wq, base, 4 + j) >> 6) << 4);
        }
        int g = kk >> 6, l = kk & 31;
        int q = ace_cpu_q4k_byte(wq, base, 16 + 32 * g + l);
        q = (j & 1) ? (q >> 4) : (q & 15);
        unsigned int db = (unsigned int)(ace_cpu_q4k_byte(wq, base, 0) |
                                         (ace_cpu_q4k_byte(wq, base, 1) << 8));
        unsigned int mb = (unsigned int)(ace_cpu_q4k_byte(wq, base, 2) |
                                         (ace_cpu_q4k_byte(wq, base, 3) << 8));
        float d = float16_to_float((ace_float16_t)db);
        float dm = float16_to_float((ace_float16_t)mb);
        float wgt = d * (float)sc * (float)q - dm * (float)mn;
        sum += ace_cpu_load_elem(x, (size_t)k, dtype) * wgt;
    }
    ace_cpu_reduce_sum(work, lid, bsize, sum);
    if (lid == 0) ace_cpu_store_elem(y, (size_t)row, dtype, work[0]);
}

static void cpu_gemv_q4k_batch_impl(ace_dtype_t dtype, const void* x, const unsigned int* wq,
                                    void* y, int N, int K, int M,
                                    int row, int lid, int bsize, float* work) {
    if (row >= N) return;
    int nb = (K + 255) >> 8;
    for (int mb = 0; mb < M; mb += 8) {
        int mc = M - mb;
        if (mc > 8) mc = 8;
        float acc[8] = {0};
        for (int k = lid; k < K; k += bsize) {
            int b = k >> 8;
            int kk = k & 255;
            int base = (row * nb + b) * 36;
            int j = kk >> 5;
            int sc, mn;
            if (j < 4) {
                sc = ace_cpu_q4k_byte(wq, base, 4 + j) & 63;
                mn = ace_cpu_q4k_byte(wq, base, 8 + j) & 63;
            } else {
                sc = (ace_cpu_q4k_byte(wq, base, 8 + j) & 15) |
                     ((ace_cpu_q4k_byte(wq, base, j) >> 6) << 4);
                mn = (ace_cpu_q4k_byte(wq, base, 8 + j) >> 4) |
                     ((ace_cpu_q4k_byte(wq, base, 4 + j) >> 6) << 4);
            }
            int g = kk >> 6, l = kk & 31;
            int q = ace_cpu_q4k_byte(wq, base, 16 + 32 * g + l);
            q = (j & 1) ? (q >> 4) : (q & 15);
            unsigned int db = (unsigned int)(ace_cpu_q4k_byte(wq, base, 0) |
                                             (ace_cpu_q4k_byte(wq, base, 1) << 8));
            unsigned int mbv = (unsigned int)(ace_cpu_q4k_byte(wq, base, 2) |
                                              (ace_cpu_q4k_byte(wq, base, 3) << 8));
            float wgt = float16_to_float((ace_float16_t)db) * (float)sc * (float)q -
                        float16_to_float((ace_float16_t)mbv) * (float)mn;
            for (int m = 0; m < mc; m++)
                acc[m] += ace_cpu_load_elem(x, (size_t)(mb + m) * K + k, dtype) * wgt;
        }
        for (int m = 0; m < mc; m++) {
            ace_cpu_reduce_sum(work, lid, bsize, acc[m]);
            if (lid == 0) ace_cpu_store_elem(y, (size_t)(mb + m) * N + row, dtype, work[0]);
        }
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

static void cpu_gemv_q4_0_impl(ace_dtype_t dtype, const void* x, const void* wq,
                              const float* sc, void* y, int N, int K,
                              int row, int lid, int bsize, float* work) {
    if (row >= N) return;
    int nb = (K + 31) >> 5;
    float sum = 0.0f;
    const unsigned char* base_w = (const unsigned char*)wq;
    for (int k = lid; k < K; k += bsize) {
        int q = (base_w[(row * nb * 16) + (k >> 1)] >> ((k & 1) * 4)) & 15;
        float xv = ace_cpu_load_elem(x, (size_t)k, dtype);
        sum += xv * (float)(q - 8) * sc[row * nb + (k >> 5)];
    }
    ace_cpu_reduce_sum(work, lid, bsize, sum);
    if (lid == 0) ace_cpu_store_elem(y, (size_t)row, dtype, work[0]);
}

ACE_API void ace_cpu_gemv(ace_dtype_t act_dtype, ace_dtype_t weight_dtype,
                          const void* x, const unsigned int* w, const float* aux,
                          void* y, int N, int K, int row, int lid, int bsize, float* work) {
    if (weight_dtype == ACE_DTYPE_Q8_PACKED || weight_dtype == ACE_DTYPE_Q8_0) {
        cpu_gemv_q8_impl(act_dtype, x, w, aux, y, N, K, row, lid, bsize, work);
    } else if (weight_dtype == ACE_DTYPE_Q4_K) {
        cpu_gemv_q4k_impl(act_dtype, x, w, y, N, K, row, lid, bsize, work);
    } else if (weight_dtype == ACE_DTYPE_Q4_0) {
        cpu_gemv_q4_0_impl(act_dtype, x, w, (const float*)aux, y, N, K, row, lid, bsize, work);
    }
}

ACE_API void ace_cpu_gemv_batch(ace_dtype_t act_dtype, ace_dtype_t weight_dtype,
                                const void* x, const unsigned int* w,
                                void* y, int N, int K, int M,
                                int row, int lid, int bsize, float* work) {
    if (weight_dtype == ACE_DTYPE_Q4_K) {
        cpu_gemv_q4k_batch_impl(act_dtype, x, w, y, N, K, M, row, lid, bsize, work);
    }
}
