/**
 * @file engine_cpu_ops.c
 * @brief CPU 后端量化 GEMV 原语实现（GGUF 量化家族）
 *
 * 与 GPU DSL（src/ace_gemv_dsl.h）逐元素解码语义完全一致：
 *   Q4_K (144B/256) / Q5_K (176B/256) / Q6_K (210B/256)
 *   Q4_0 (18B/32)   / Q8_0 (34B/32)  / Q8_PACKED（打包 int8 + float 缩放）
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

/* ---- 字节/半精度读取（与 DSL 的 _acegByteAt / _acegHalfAt 一致） ---- */
static int ace_cpu_byte(const unsigned int* w, int off) {
    return (int)((w[off >> 2] >> ((off & 3) * 8)) & 255u);
}

static float ace_cpu_half(const unsigned int* w, int off) {
    unsigned int h = (unsigned int)(ace_cpu_byte(w, off) | (ace_cpu_byte(w, off + 1) << 8));
    return float16_to_float((ace_float16_t)h);
}

/* ---- 各格式单元素权重解码 ---- */
static float ace_cpu_w_q4k(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 255) >> 8;
    int b = k >> 8, kk = k & 255;
    int base = (row * nb + b) * 144; /* 字节基址 */
    int j = kk >> 5;
    int sc, mn;
    if (j < 4) {
        sc = ace_cpu_byte(wq, base + 4 + j) & 63;
        mn = ace_cpu_byte(wq, base + 8 + j) & 63;
    } else {
        sc = (ace_cpu_byte(wq, base + 8 + j) & 15) | ((ace_cpu_byte(wq, base + j) >> 6) << 4);
        mn = (ace_cpu_byte(wq, base + 8 + j) >> 4) | ((ace_cpu_byte(wq, base + 4 + j) >> 6) << 4);
    }
    int g = kk >> 6, l = kk & 31;
    int q = ace_cpu_byte(wq, base + 16 + 32 * g + l);
    q = (j & 1) ? (q >> 4) : (q & 15);
    return ace_cpu_half(wq, base) * (float)sc * (float)q - ace_cpu_half(wq, base + 2) * (float)mn;
}

static float ace_cpu_w_q5k(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 255) >> 8;
    int b = k >> 8, kk = k & 255;
    int bb = (row * nb + b) * 176;
    int j = kk >> 5;
    int sc, mn;
    if (j < 4) {
        sc = ace_cpu_byte(wq, bb + 4 + j) & 63;
        mn = ace_cpu_byte(wq, bb + 8 + j) & 63;
    } else {
        sc = (ace_cpu_byte(wq, bb + 8 + j) & 15) | ((ace_cpu_byte(wq, bb + j) >> 6) << 4);
        mn = (ace_cpu_byte(wq, bb + 8 + j) >> 4) | ((ace_cpu_byte(wq, bb + 4 + j) >> 6) << 4);
    }
    int g = kk >> 6, nib = (kk >> 5) & 1, l = kk & 31;
    int ql = ace_cpu_byte(wq, bb + 48 + g * 32 + l);
    int lo = nib ? (ql >> 4) : (ql & 15);
    int qh = ace_cpu_byte(wq, bb + 16 + l);
    int bit = (qh >> (2 * g + nib)) & 1;
    int q = lo + (bit ? 16 : 0);
    return ace_cpu_half(wq, bb) * (float)sc * (float)q - ace_cpu_half(wq, bb + 2) * (float)mn;
}

static float ace_cpu_w_q6k(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 255) >> 8;
    int b = k >> 8, kk = k & 255;
    int bb = (row * nb + b) * 210;
    int n = kk >> 7, seg = (kk >> 5) & 3, l = kk & 31;
    int ql = ace_cpu_byte(wq, bb + 2 + n * 64 + (seg & 1) * 32 + l);
    int lo = (seg >> 1) ? (ql >> 4) : (ql & 15);
    int qh = ace_cpu_byte(wq, bb + 130 + n * 32 + l);
    int hi = (qh >> (seg * 2)) & 3;
    int q = lo | (hi << 4);
    int si = n * 8 + seg * 2 + (l >> 4);
    int sb = ace_cpu_byte(wq, bb + 194 + si);
    int sc = (sb >= 128) ? (sb - 256) : sb;
    return ace_cpu_half(wq, bb) * (float)sc * (float)(q - 32);
}

static float ace_cpu_w_q4_0(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 31) >> 5;
    int b = k >> 5, kk = k & 31;
    int bb = (row * nb + b) * 18;
    int qb = ace_cpu_byte(wq, bb + 2 + (kk & 15));
    int q = (kk < 16) ? (qb & 15) : (qb >> 4);
    return ace_cpu_half(wq, bb) * (float)(q - 8);
}

static float ace_cpu_w_q8_0(const unsigned int* wq, int row, int K, int k) {
    int nb = (K + 31) >> 5;
    int b = k >> 5, kk = k & 31;
    int bb = (row * nb + b) * 34;
    int qb = ace_cpu_byte(wq, bb + 2 + kk);
    int q = (qb >= 128) ? (qb - 256) : qb;
    return ace_cpu_half(wq, bb) * (float)q;
}

typedef float (*ace_cpu_wfn_t)(const unsigned int*, int, int, int);

static ace_cpu_wfn_t ace_cpu_wfn_for(ace_dtype_t wd) {
    switch (wd) {
        case ACE_DTYPE_Q4_K: return ace_cpu_w_q4k;
        case ACE_DTYPE_Q5_K: return ace_cpu_w_q5k;
        case ACE_DTYPE_Q6_K: return ace_cpu_w_q6k;
        case ACE_DTYPE_Q4_0: return ace_cpu_w_q4_0;
        case ACE_DTYPE_Q8_0: return ace_cpu_w_q8_0;
        default: return NULL;
    }
}

static void cpu_gemv_q8_packed_impl(ace_dtype_t dtype, const void* x, const unsigned int* wq,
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

static void cpu_gemv_quant_impl(ace_dtype_t dtype, ace_dtype_t wd, const void* x,
                                const unsigned int* wq, void* y, int N, int K,
                                int row, int lid, int bsize, float* work) {
    if (row >= N) return;
    ace_cpu_wfn_t wf = ace_cpu_wfn_for(wd);
    if (!wf) return;
    float sum = 0.0f;
    for (int k = lid; k < K; k += bsize) {
        float xv = ace_cpu_load_elem(x, (size_t)k, dtype);
        sum += xv * wf(wq, row, K, k);
    }
    ace_cpu_reduce_sum(work, lid, bsize, sum);
    if (lid == 0) ace_cpu_store_elem(y, (size_t)row, dtype, work[0]);
}

static void cpu_gemv_quant_batch_impl(ace_dtype_t dtype, ace_dtype_t wd, const void* x,
                                      const unsigned int* wq, void* y, int N, int K, int M,
                                      int row, int lid, int bsize, float* work) {
    if (row >= N) return;
    ace_cpu_wfn_t wf = ace_cpu_wfn_for(wd);
    if (!wf) return;
    for (int mb = 0; mb < M; mb += 8) {
        int mc = M - mb;
        if (mc > 8) mc = 8;
        float acc[8] = {0};
        for (int k = lid; k < K; k += bsize) {
            float wgt = wf(wq, row, K, k);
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

ACE_API void ace_cpu_gemv(ace_dtype_t act_dtype, ace_dtype_t weight_dtype,
                          const void* x, const unsigned int* w, const float* aux,
                          void* y, int N, int K, int row, int lid, int bsize, float* work) {
    if (weight_dtype == ACE_DTYPE_Q8_PACKED) {
        cpu_gemv_q8_packed_impl(act_dtype, x, w, aux, y, N, K, row, lid, bsize, work);
    } else {
        cpu_gemv_quant_impl(act_dtype, weight_dtype, x, w, y, N, K, row, lid, bsize, work);
    }
}

ACE_API void ace_cpu_gemv_batch(ace_dtype_t act_dtype, ace_dtype_t weight_dtype,
                                const void* x, const unsigned int* w,
                                void* y, int N, int K, int M,
                                int row, int lid, int bsize, float* work) {
    cpu_gemv_quant_batch_impl(act_dtype, weight_dtype, x, w, y, N, K, M, row, lid, bsize, work);
}

/* ============================================================================
 * GDN step 语义原语（CPU 参考实现，与 src/ace_gdn_dsl.h 数学语义一致）
 *
 * GPU DSL 用 row-group + 共享内存归约来降低每线程寄存器占用；CPU 参考后端
 * 不追求该路径性能，改为「每列一个线程串行完成」：
 *   - 只有 lid_y == 0 的线程工作，其余 row-group 线程直接返回；
 *   - 不使用 work[] 与块内屏障，避免 OpenMP 跨 work-item 的共享内存竞态；
 *   - 两遍扫描 state：先算 sk，再原地更新 state 并累加 readout。
 *     第二遍写 state[i] 不会影响后续 i 的读取，因此无需本地副本。
 * 这样的语义与 GPU DSL / 既有 llm_gdn_step 完全一致，且对任意 S 都成立。
 * ============================================================================ */
ACE_API void ace_cpu_gdn_step(ace_dtype_t dtype,
                              const void* q, const void* k, const void* v,
                              const float* gate, const float* beta, float* state, void* o,
                              int S, int h_k, int h_v, int pair_mode, float* work,
                              int bid_x, int bid_y, int lid_x, int lid_y) {
    (void)work;
    const int CB = 32;
    int head = bid_x;
    int col = bid_y * CB + lid_x;
    if (head >= h_v || col >= S || lid_y != 0) return;

    int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k);
    float g = expf(gate[head]);
    float b = beta[head];

    /* 第一遍：decay 后的 k·state 投影 */
    float sk = 0.0f;
    for (int i = 0; i < S; i++) {
        float si = state[((size_t)i * h_v + head) * S + col];
        sk += (si * g) * ace_cpu_load_elem(k, (size_t)qh * S + i, dtype);
    }
    float delta = (ace_cpu_load_elem(v, (size_t)head * S + col, dtype) - sk) * b;

    /* 第二遍：rank-1 更新（原地在 state 中），并用更新后的 state 做 readout */
    float ov = 0.0f;
    for (int i = 0; i < S; i++) {
        float kk = ace_cpu_load_elem(k, (size_t)qh * S + i, dtype);
        size_t off = ((size_t)i * h_v + head) * S + col;
        float si = state[off] * g + kk * delta;
        state[off] = si;
        ov += si * ace_cpu_load_elem(q, (size_t)qh * S + i, dtype);
    }
    ace_cpu_store_elem(o, (size_t)head * S + col, dtype,
                       ov * (1.0f / sqrtf((float)S)));
}
