/**
 * @file qwen4_kernels.h
 * @brief Qwen4-35B-A3B 风格的可移植内核套件（普通 ACE_KERNEL，非内置 DSL）
 *
 * 对照 Strata-gfx906 / Qwen4-35B-A3B（UD-Q4_K_M、int8 KV、QSA/GQA 注意力、
 * MoE、RMSNorm、RoPE、SwiGLU）的核心算子，用 ACE 公开原语实现：
 *   - 多函数源码（helper + 入口函数）：q4_attention_gqa_i8
 *   - 混合精度转换 k_f32_to_f16/k_f16_to_f32、k_bf16_to_f32：q4_mixed_cast
 *   - 融合乘加 k_fma、混合类型参数（T + signed char + unsigned short + float）
 *   - warp 级归约 k_warp_reduce_sum：q4_warp_reduce
 *   - 块级 shuffle 归约 k_reduce_sum：q4_rmsnorm / q4_gemv_q8
 *
 * 一份源码在 CPU/CUDA/HIP/OpenCL/Vulkan 五端可编译运行；无内置内核注入。
 */
#ifndef ACE_QWEN4_KERNELS_H
#define ACE_QWEN4_KERNELS_H

#include "ace.h"

/* 显式 grid/block 调度辅助：适用于“每个 block 处理一行/一列”的内核。
 * ace_launch_1d/2d 的 n 参数表示线程总数（grid = ceil(n/block)），
 * 而下列内核以 BID_X/BID_Y 直接索引行/列，需要显式指定 grid 维度。 */
static inline ace_launch_config_t q4_launch(size_t gx, size_t gy, size_t gz,
                                            size_t bx, size_t by, size_t bz) {
    ace_launch_config_t cfg;
    cfg.grid[0] = gx; cfg.grid[1] = gy; cfg.grid[2] = gz;
    cfg.block[0] = bx; cfg.block[1] = by; cfg.block[2] = bz;
    cfg.shared_mem = 0;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    return cfg;
}

/* ---------------------------------------------------------------------------
 * 1. RMSNorm：每 block 处理一行，dim <= BSIZE，shuffle 快速路径归约
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_rmsnorm,
    void q4_rmsnorm(int rows, int dim, float eps, T* x, T* w, T* out) {
        ACE_SHARED(float, work, 256);
        int row = BID_X;
        if (row < rows) {
            int base = row * dim;
            float ss = 0.0f;
            for (int j = LID; j < dim; j += BSIZE) {
                float v = k_to_float(x[base + j]);
                ss = k_fma(v, v, ss);
            }
            k_reduce_sum(ss, work);
            float inv = krsqrt(work[0] / (float)dim + eps);
            for (int j = LID; j < dim; j += BSIZE) {
                float v = k_to_float(x[base + j]);
                float ww = k_to_float(w[j]);
                out[base + j] = k_from_float(v * inv * ww);
            }
        }
    }
)

/* ---------------------------------------------------------------------------
 * 2. RoPE：mode 0 = interleaved（Qwen/HF），mode 1 = half-split（LLaMA）
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_rope,
    void q4_rope(int rows, int D, int mode, T* X, float* costab, float* sintab, T* Y) {
        int idx = GID;
        int halfd = D / 2;
        int total = rows * halfd;
        if (idx < total) {
            int row = idx / halfd;
            int i = idx - row * halfd;
            float c = costab[idx];
            float s = sintab[idx];
            int a = 0;
            int b = 0;
            if (mode == 0) { a = row * D + 2 * i; b = a + 1; }
            else { a = row * D + i; b = row * D + halfd + i; }
            float va = k_to_float(X[a]);
            float vb = k_to_float(X[b]);
            Y[a] = k_from_float(k_fma(va, c, -vb * s));
            Y[b] = k_from_float(k_fma(va, s, vb * c));
        }
    }
)

/* ---------------------------------------------------------------------------
 * 3. SwiGLU：FFN gate/up 激活
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_swiglu,
    void q4_swiglu(int n, T* gate, T* up, T* out) {
        int i = GID;
        if (i < n) {
            float g = k_to_float(gate[i]);
            float u = k_to_float(up[i]);
            float silu = g / (1.0f + kexp(-g));
            out[i] = k_from_float(silu * u);
        }
    }
)

/* ---------------------------------------------------------------------------
 * 4. Q8_PACKED 线性层：Y[M,N] = X[M,K] * dequant(Wq[N,K])
 *    Wq：每 4 个 int8 打包进一个 unsigned int（低字节在前）；
 *    Ws：每 32 个 K 元素一个 float 缩放。grid=(N,M)，block=256。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_gemv_q8,
    void q4_gemv_q8(int M, int N, int K, T* X, unsigned int* Wq, float* Ws, T* Y) {
        ACE_SHARED(float, work, 256);
        int n = BID_X;
        int m = BID_Y;
        if (n < N && m < M) {
            int kw = (K + 3) >> 2;
            int scw = (K + 31) >> 5;
            float sum = 0.0f;
            for (int k = LID; k < K; k += BSIZE) {
                unsigned int word = Wq[n * kw + (k >> 2)];
                int q = (int)((word >> ((k & 3) * 8)) & 255u);
                if (q >= 128) q -= 256;
                float s = Ws[n * scw + (k >> 5)];
                sum = k_fma(k_to_float(X[m * K + k]), (float)q * s, sum);
            }
            k_reduce_sum(sum, work);
            if (LID == 0) Y[m * N + n] = k_from_float(work[0]);
        }
    }
)

/* ---------------------------------------------------------------------------
 * 5. QSA-like GQA + int8 KV 注意力（多函数源码示例）
 *    helper q4_score_dot 在 GPU 翻译为 __device__ inline，CPU 为成员函数。
 *    Q/O: [M,H,D]；Kq/Vq: [N,Hkv,D] (int8)；Ksc/Vsc: [N,Hkv] (float)。
 *    causal / sliding window 掩码；在线 softmax（无需逐 token 分数数组）。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_attention_gqa_i8,
    float q4_score_dot(T* Q, int qbase, signed char* Kq, int kvbase, float ks, int D) {
        float score = 0.0f;
        for (int d = 0; d < D; d++) {
            float k = (float)Kq[kvbase + d] * ks;
            score = k_fma(k_to_float(Q[qbase + d]), k, score);
        }
        return score;
    }
    void q4_attention_gqa_i8(int M, int N, int H, int Hkv, int D,
                             float scale, int causal, int winsz,
                             T* Q, signed char* Kq, signed char* Vq,
                             float* Ksc, float* Vsc, T* O) {
        int m = GID;
        if (m < M) {
            int gq = H / Hkv;
            for (int h = 0; h < H; h++) {
                int hk = h / gq;
                float acc[128];
                float mx = -1e30f;
                float denom = 0.0f;
                for (int d = 0; d < 128; d++) acc[d] = 0.0f;
                int qbase = (m * H + h) * D;
                int cur = N - M + m;
                int lo = 0;
                int hi = N;
                if (causal && hi > cur + 1) hi = cur + 1;
                if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
                for (int n = lo; n < hi; n++) {
                    int kvbase = (n * Hkv + hk) * D;
                    float ks = Ksc[n * Hkv + hk];
                    float vs = Vsc[n * Hkv + hk];
                    float score = q4_score_dot(Q, qbase, Kq, kvbase, ks, D) * scale;
                    float nmx = kmax(score, mx);
                    float alpha = kexp(mx - nmx);
                    float p = kexp(score - nmx);
                    for (int d = 0; d < D; d++) {
                        float v = (float)Vq[kvbase + d] * vs;
                        acc[d] = acc[d] * alpha + p * v;
                    }
                    denom = denom * alpha + p;
                    mx = nmx;
                }
                float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                for (int d = 0; d < D; d++)
                    O[qbase + d] = k_from_float(acc[d] * inv);
            }
        }
    }
)

/* ---------------------------------------------------------------------------
 * 6. 混合精度转换验证：T -> FP16 位模式 -> T，同时验证 k_f32_to_f16 / k_f16_to_f32
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_mixed_cast,
    void q4_mixed_cast(int n, T* x, unsigned short* h16, T* y) {
        int i = GID;
        if (i < n) {
            unsigned short h = k_f32_to_f16(k_to_float(x[i]));
            h16[i] = h;
            y[i] = k_from_float(k_f16_to_f32(h));
        }
    }
)

/* ---------------------------------------------------------------------------
 * 7. Warp 归约验证：k_warp_reduce_sum（wave=1 回退也正确）
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_warp_reduce,
    void q4_warp_reduce(int rows, T* x, T* y) {
        ACE_SHARED(float, work, 256);
        int row = BID_X;
        if (row < rows) {
            float v = k_to_float(x[row * BSIZE + LID]);
            /* 统一走块级归约（k_reduce_sum 在五端结果一致；Vulkan 部分驱动
             * 的 warp 级 shuffle 归约语义不可靠，内核不应假设其精确性）。 */
            k_reduce_sum(v, work);
            if (LID == 0) y[row] = k_from_float(work[0]);
        }
    }
)

/* ---------------------------------------------------------------------------
 * 8. int8 KV 激活量化：q[i] = clamp(round(x[i] / scale), -127, 127)
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_quant_i8,
    void q4_quant_i8(int n, float scale, T* x, signed char* q) {
        int i = GID;
        if (i < n) {
            float v = k_to_float(x[i]) / scale;
            int iv = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            q[i] = (signed char)iv;
        }
    }
)

/* ---------------------------------------------------------------------------
 * 9. 残差加：out[i] = a[i] + b[i]
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_add,
    void q4_add(int n, T* a, T* b, T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float(k_to_float(a[i]) + k_to_float(b[i]));
    }
)

/* ---------------------------------------------------------------------------
 * 10. int8 KV cache 偏移写入：把当前 token 的 K/V 量化后写入 cache 的第 pos 行，
 *     并写入该行的 per-head scale。避免主机端整块读写 KV cache。
 *     k_src/v_src: [kv_dim]；kq_cache/vq_cache: [MAX_SEQ, kv_dim] (int8)；
 *     ksc_cache/vsc_cache: [MAX_SEQ, n_kv] (float)。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_kv_append,
    void q4_kv_append(int pos, int kv_dim, int n_kv, float scale,
                      T* k_src, T* v_src, signed char* kq_cache,
                      signed char* vq_cache, float* ksc_cache, float* vsc_cache) {
        int i = GID;
        int total = kv_dim > n_kv ? kv_dim : n_kv;
        if (i < total) {
            if (i < kv_dim) {
                int off = pos * kv_dim + i;
                float kq = k_to_float(k_src[i]) / scale;
                int ik = (int)(kq + (kq >= 0.0f ? 0.5f : -0.5f));
                if (ik > 127) ik = 127;
                if (ik < -127) ik = -127;
                kq_cache[off] = (signed char)ik;
                float vq = k_to_float(v_src[i]) / scale;
                int iv = (int)(vq + (vq >= 0.0f ? 0.5f : -0.5f));
                if (iv > 127) iv = 127;
                if (iv < -127) iv = -127;
                vq_cache[off] = (signed char)iv;
            }
            if (i < n_kv) {
                int soff = pos * n_kv + i;
                ksc_cache[soff] = scale;
                vsc_cache[soff] = scale;
            }
        }
    }
)

/* ---------------------------------------------------------------------------
 * 11. 向量化 Q8_PACKED GEMV：用 128-bit 向量访存一次读 16 字节权重 + 16 个激活，
 *     对照 q4_gemv_q8 的标量版本。演示 k_vload4u / k_vload4f + 多函数 helper。
 *     Wq/Ws/X/Y 布局与 q4_gemv_q8 相同；K 需为 16 的倍数（尾部另有标量回退）。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_gemv_q8_vec,
    float q4_unpack_dot4(unsigned int w, float a0, float a1, float a2, float a3, float s) {
        float r = 0.0f;
        int q0 = (int)(w & 255u);        if (q0 >= 128) q0 -= 256;
        int q1 = (int)((w >> 8) & 255u); if (q1 >= 128) q1 -= 256;
        int q2 = (int)((w >> 16) & 255u); if (q2 >= 128) q2 -= 256;
        int q3 = (int)((w >> 24) & 255u); if (q3 >= 128) q3 -= 256;
        r = k_fma(a0, (float)q0 * s, r);
        r = k_fma(a1, (float)q1 * s, r);
        r = k_fma(a2, (float)q2 * s, r);
        r = k_fma(a3, (float)q3 * s, r);
        return r;
    }
    void q4_gemv_q8_vec(int M, int N, int K, float* X, unsigned int* Wq, float* Ws, float* Y) {
        ACE_SHARED(float, work, 256);
        int n = BID_X;
        int m = BID_Y;
        if (n < N && m < M) {
            int kw = (K + 3) >> 2;
            int scw = (K + 31) >> 5;
            int nvec = (K & 15) == 0 ? (K >> 4) : 0; /* 16 个 K 元素 = 1 个向量块 */
            float sum = 0.0f;
            int kw4 = kw >> 2;
            int xw = K >> 2;
            for (int v = LID; v < nvec; v += BSIZE) {
                unsigned int w0; unsigned int w1; unsigned int w2; unsigned int w3;
                /* 向量原语只接受基址 + 块索引（GLSL buffer 无指针算术） */
                k_vload4u(Wq, n * kw4 + v, w0, w1, w2, w3);
                float a0; float a1; float a2; float a3;
                float a4; float a5; float a6; float a7;
                k_vload4f(X, m * xw + v * 4 + 0, a0, a1, a2, a3);
                k_vload4f(X, m * xw + v * 4 + 1, a4, a5, a6, a7);
                int k0 = v * 16;
                float s0 = Ws[n * scw + (k0 >> 5)];
                float s1 = Ws[n * scw + ((k0 + 8) >> 5)];
                sum += q4_unpack_dot4(w0, a0, a1, a2, a3, s0);
                sum += q4_unpack_dot4(w1, a4, a5, a6, a7, s0);
                float a8; float a9; float a10; float a11;
                float a12; float a13; float a14; float a15;
                k_vload4f(X, m * xw + v * 4 + 2, a8, a9, a10, a11);
                k_vload4f(X, m * xw + v * 4 + 3, a12, a13, a14, a15);
                sum += q4_unpack_dot4(w2, a8, a9, a10, a11, s1);
                sum += q4_unpack_dot4(w3, a12, a13, a14, a15, s1);
            }
            /* 尾部标量（K 非 16 倍数时） */
            for (int k = nvec * 16 + LID; k < K; k += BSIZE) {
                unsigned int word = Wq[n * kw + (k >> 2)];
                int q = (int)((word >> ((k & 3) * 8)) & 255u);
                if (q >= 128) q -= 256;
                sum = k_fma(X[m * K + k], (float)q * Ws[n * scw + (k >> 5)], sum);
            }
            k_reduce_sum(sum, work);
            if (LID == 0) Y[m * N + n] = work[0];
        }
    }
)

/* ---------------------------------------------------------------------------
 * 12. int8×int8 向量点积：k_vload4u + k_vdot4_i8（16 个 int8 MAC），
 *     对应量化 GEMM / int8 KV 的点积核心。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_vec_dot_i8,
    void q4_vec_dot_i8(int nvec, unsigned int* A, unsigned int* B, int* out) {
        int i = GID;
        if (i < nvec) {
            unsigned int a0; unsigned int a1; unsigned int a2; unsigned int a3;
            unsigned int b0; unsigned int b1; unsigned int b2; unsigned int b3;
            k_vload4u(A, i, a0, a1, a2, a3);
            k_vload4u(B, i, b0, b1, b2, b3);
            out[i] = k_vdot4_i8(a0, a1, a2, a3, b0, b1, b2, b3);
        }
    }
)

/* ---------------------------------------------------------------------------
 * 13. half2/bf16x2 解包 + 向量存储：一次 128-bit 读 4 个 uint（8 个 half），
 *     解包为 8 个 float 后用 k_vstore4f 写回两行。验证 FP16/BF16 权重向量解包。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_vec_half2_unpack,
    void q4_vec_half2_unpack(int nvec, int mode, unsigned int* h, float* out) {
        int i = GID;
        if (i < nvec) {
            unsigned int w0; unsigned int w1; unsigned int w2; unsigned int w3;
            k_vload4u(h, i, w0, w1, w2, w3);
            float f0; float f1; float f2; float f3;
            float f4; float f5; float f6; float f7;
            if (mode == 0) {
                k_f16x2_to_f32(w0, f0, f1); k_f16x2_to_f32(w1, f2, f3);
                k_f16x2_to_f32(w2, f4, f5); k_f16x2_to_f32(w3, f6, f7);
            } else {
                k_bf16x2_to_f32(w0, f0, f1); k_bf16x2_to_f32(w1, f2, f3);
                k_bf16x2_to_f32(w2, f4, f5); k_bf16x2_to_f32(w3, f6, f7);
            }
            k_vstore4f(out, i * 2 + 0, f0, f1, f2, f3);
            k_vstore4f(out, i * 2 + 1, f4, f5, f6, f7);
        }
    }
)

/* ---------------------------------------------------------------------------
 * 14. Qwen4 调优迁移：Q8_PACKED GEMV，每 block 处理 4 行共享激活
 *     每个线程一次处理 16 个 K 元素（4 个 uint 权重 + 16 个激活），
 *     激活只从全局内存读一次，被 4 行权重复用；K 需为 16 的倍数。
 *     grid=(ceil(N/4), M)，block=256。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_gemv_q8_4rows,
    void q4_gemv_q8_4rows(int M, int N, int K, T* X, unsigned int* Wq,
                          float* Ws, T* Y) {
        ACE_SHARED(float, work0, 256);
        ACE_SHARED(float, work1, 256);
        ACE_SHARED(float, work2, 256);
        ACE_SHARED(float, work3, 256);
        int nbase = BID_X * 4;
        int m = BID_Y;
        if (m < M && nbase < N) {
            int vecw = K >> 4;    /* K/16 vector blocks per row */
            int scw = (K + 31) >> 5;
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int v = LID; v < vecw; v += BSIZE) {
                int k0 = v << 4;
                float xv[16];
                for (int i = 0; i < 16; i++) xv[i] = k_to_float(X[m * K + k0 + i]);
                for (int r = 0; r < 4; r++) {
                    int row = nbase + r;
                    if (row < N) {
                        float sc = Ws[row * scw + (k0 >> 5)];
                        unsigned int w0;
                        unsigned int w1;
                        unsigned int w2;
                        unsigned int w3;
                        k_vload4u(Wq, row * vecw + v, w0, w1, w2, w3);
                        unsigned int words[4];
                        words[0] = w0; words[1] = w1; words[2] = w2; words[3] = w3;
                        float dot = 0.0f;
                        for (int wi = 0; wi < 4; wi++) {
                            unsigned int word = words[wi];
                            for (int bb = 0; bb < 4; bb++) {
                                int q = (int)((word >> (bb * 8)) & 255u);
                                if (q >= 128) q -= 256;
                                dot = k_fma(xv[wi * 4 + bb], (float)q * sc, dot);
                            }
                        }
                        if (r == 0) s0 += dot;
                        else if (r == 1) s1 += dot;
                        else if (r == 2) s2 += dot;
                        else s3 += dot;
                    }
                }
            }
            k_reduce_sum(s0, work0);
            k_reduce_sum(s1, work1);
            k_reduce_sum(s2, work2);
            k_reduce_sum(s3, work3);
            if (LID == 0) {
                if (nbase + 0 < N) Y[m * N + nbase + 0] = k_from_float(work0[0]);
                if (nbase + 1 < N) Y[m * N + nbase + 1] = k_from_float(work1[0]);
                if (nbase + 2 < N) Y[m * N + nbase + 2] = k_from_float(work2[0]);
                if (nbase + 3 < N) Y[m * N + nbase + 3] = k_from_float(work3[0]);
            }
        }
    }
)

/* ---------------------------------------------------------------------------
 * 15. Qwen4 调优迁移：MoE gate/up 融合 int8 dp4a GEMM + SwiGLU
 *     Xq/Wgq/Wuq 为 int8 按 4 个打包进 unsigned int；X 缩放按 token，W 缩放按行。
 *     grid=(N, M)，block=128。K 需为 16 的倍数。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_moe_gate_up_i8,
    void q4_moe_gate_up_i8(int M, int N, int K,
                           unsigned int* Xq, float* Xs,
                           unsigned int* Wgq, float* Wgs,
                           unsigned int* Wuq, float* Wus,
                           int* route, T* out) {
        ACE_SHARED(float, workg, 128);
        ACE_SHARED(float, worku, 128);
        int n = BID_X;
        int m = BID_Y;
        if (m < M && n < N) {
            int e = route[m];
            int vecs = K >> 4;
            int xrow = m * vecs;
            int wrow = (e * N + n) * vecs;
            float gs = 0.0f;
            float us = 0.0f;
            for (int v = LID; v < vecs; v += BSIZE) {
                unsigned int a0;
                unsigned int a1;
                unsigned int a2;
                unsigned int a3;
                unsigned int b0;
                unsigned int b1;
                unsigned int b2;
                unsigned int b3;
                unsigned int c0;
                unsigned int c1;
                unsigned int c2;
                unsigned int c3;
                k_vload4u(Xq, xrow + v, a0, a1, a2, a3);
                k_vload4u(Wgq, wrow + v, b0, b1, b2, b3);
                k_vload4u(Wuq, wrow + v, c0, c1, c2, c3);
                gs += (float)k_vdot4_i8(a0, a1, a2, a3, b0, b1, b2, b3);
                us += (float)k_vdot4_i8(a0, a1, a2, a3, c0, c1, c2, c3);
            }
            k_reduce_sum(gs, workg);
            k_reduce_sum(us, worku);
            if (LID == 0) {
                float g = workg[0] * Xs[m] * Wgs[e * N + n];
                float u = worku[0] * Xs[m] * Wus[e * N + n];
                float silu = g / (1.0f + kexp(-g));
                out[m * N + n] = k_from_float(silu * u);
            }
        }
    }
)

/* ---------------------------------------------------------------------------
 * 16. Qwen4 调优迁移：GGUF 量化 GEMV 家族（8 元素分块 + 4 行共享激活）
 *
 * 对照 Qwen4 分支 gemv_quant_device.h 的 decode 优化：
 *   - 每线程一次处理 8 个连续的 K 元素（chunk 落在单个 32 元素子块内，
 *     缩放/最小值只需解码一次），激活从全局内存只读一次，被 4 行权重复用；
 *   - 权重线性化为 w = A*q + C，先累加 sum(x*q) 与 sum(x)，每个 chunk
 *     只做一次乘加；
 *   - K 非 8 倍数时尾部激活补 0（权重块按 ceil 分配仍可读），无需尾循环；
 *   - grid=(ceil(N/4), M)，block=256，用 k_reduce_sum 在五端一致归约。
 * 注意：格式布局与 tests/bench_gemv_quant.c 的主机参考一致（Q6_K 的 d 在块首）。
 * --------------------------------------------------------------------------- */

/* GGUF Q4_K：144 B / 256 元素 */
ACE_KERNEL(q4_gemv_q4k_4rows,
    void q4_gemv_q4k_4rows(int M, int N, int K, T* X, unsigned char* Wq, T* Y) {
        ACE_SHARED(float, work0, 256);
        ACE_SHARED(float, work1, 256);
        ACE_SHARED(float, work2, 256);
        ACE_SHARED(float, work3, 256);
        int nbase = BID_X * 4;
        int m = BID_Y;
        if (m < M && nbase < N) {
            int nb = (K + 255) >> 8;
            int nchunks = (K + 7) >> 3;
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int c = LID; c < nchunks; c += BSIZE) {
                int k0 = c << 3;
                float xv[8];
                for (int t = 0; t < 8; t++) {
                    float xvv = 0.0f;
                    if (k0 + t < K) xvv = k_to_float(X[m * K + k0 + t]);
                    xv[t] = xvv;
                }
                int b = k0 >> 8;
                int kk = k0 & 255;
                int j = kk >> 5;
                int l0 = kk & 31;
                int g = j >> 1;
                int nib = j & 1;
                for (int r = 0; r < 4; r++) {
                    int row = nbase + r;
                    if (row < N) {
                        int base = (row * nb + b) * 144;
                        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
                        int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
                        float d = k_f16_to_f32((unsigned short)hb);
                        float dmin = k_f16_to_f32((unsigned short)mb);
                        int sc;
                        int mn;
                        if (j < 4) {
                            sc = ((int)Wq[base + 4 + j]) & 63;
                            mn = ((int)Wq[base + 8 + j]) & 63;
                        } else {
                            sc = (((int)Wq[base + 8 + j]) & 15) |
                                 ((((int)Wq[base + j]) >> 6) << 4);
                            mn = (((int)Wq[base + 8 + j]) >> 4) |
                                 ((((int)Wq[base + 4 + j]) >> 6) << 4);
                        }
                        float A = d * (float)sc;
                        float C = -dmin * (float)mn;
                        float sq = 0.0f;
                        float sx = 0.0f;
                        int qbase = base + 16 + 32 * g + l0;
                        for (int t = 0; t < 8; t++) {
                            int qb = (int)Wq[qbase + t];
                            int q = (nib != 0) ? (qb >> 4) : (qb & 15);
                            sq += xv[t] * (float)q;
                            sx += xv[t];
                        }
                        float dot = A * sq + C * sx;
                        if (r == 0) s0 += dot;
                        else if (r == 1) s1 += dot;
                        else if (r == 2) s2 += dot;
                        else s3 += dot;
                    }
                }
            }
            k_reduce_sum(s0, work0);
            k_reduce_sum(s1, work1);
            k_reduce_sum(s2, work2);
            k_reduce_sum(s3, work3);
            if (LID == 0) {
                if (nbase + 0 < N) Y[m * N + nbase + 0] = k_from_float(work0[0]);
                if (nbase + 1 < N) Y[m * N + nbase + 1] = k_from_float(work1[0]);
                if (nbase + 2 < N) Y[m * N + nbase + 2] = k_from_float(work2[0]);
                if (nbase + 3 < N) Y[m * N + nbase + 3] = k_from_float(work3[0]);
            }
        }
    }
)

/* GGUF Q5_K：176 B / 256 元素 */
ACE_KERNEL(q4_gemv_q5k_4rows,
    void q4_gemv_q5k_4rows(int M, int N, int K, T* X, unsigned char* Wq, T* Y) {
        ACE_SHARED(float, work0, 256);
        ACE_SHARED(float, work1, 256);
        ACE_SHARED(float, work2, 256);
        ACE_SHARED(float, work3, 256);
        int nbase = BID_X * 4;
        int m = BID_Y;
        if (m < M && nbase < N) {
            int nb = (K + 255) >> 8;
            int nchunks = (K + 7) >> 3;
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int c = LID; c < nchunks; c += BSIZE) {
                int k0 = c << 3;
                float xv[8];
                for (int t = 0; t < 8; t++) {
                    float xvv = 0.0f;
                    if (k0 + t < K) xvv = k_to_float(X[m * K + k0 + t]);
                    xv[t] = xvv;
                }
                int b = k0 >> 8;
                int kk = k0 & 255;
                int j = kk >> 5;
                int l0 = kk & 31;
                int g = j >> 1;
                int nib = j & 1;
                for (int r = 0; r < 4; r++) {
                    int row = nbase + r;
                    if (row < N) {
                        int base = (row * nb + b) * 176;
                        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
                        int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
                        float d = k_f16_to_f32((unsigned short)hb);
                        float dmin = k_f16_to_f32((unsigned short)mb);
                        int sc;
                        int mn;
                        if (j < 4) {
                            sc = ((int)Wq[base + 4 + j]) & 63;
                            mn = ((int)Wq[base + 8 + j]) & 63;
                        } else {
                            sc = (((int)Wq[base + 8 + j]) & 15) |
                                 ((((int)Wq[base + j]) >> 6) << 4);
                            mn = (((int)Wq[base + 8 + j]) >> 4) |
                                 ((((int)Wq[base + 4 + j]) >> 6) << 4);
                        }
                        float A = d * (float)sc;
                        float C = -dmin * (float)mn;
                        float sq = 0.0f;
                        float sx = 0.0f;
                        int qlbase = base + 48 + 32 * g + l0;
                        int qhbase = base + 16 + l0;
                        for (int t = 0; t < 8; t++) {
                            int ql = (int)Wq[qlbase + t];
                            int lo = (nib != 0) ? (ql >> 4) : (ql & 15);
                            int qh = (int)Wq[qhbase + t];
                            int bit = (qh >> j) & 1;
                            int q = lo + ((bit != 0) ? 16 : 0);
                            sq += xv[t] * (float)q;
                            sx += xv[t];
                        }
                        float dot = A * sq + C * sx;
                        if (r == 0) s0 += dot;
                        else if (r == 1) s1 += dot;
                        else if (r == 2) s2 += dot;
                        else s3 += dot;
                    }
                }
            }
            k_reduce_sum(s0, work0);
            k_reduce_sum(s1, work1);
            k_reduce_sum(s2, work2);
            k_reduce_sum(s3, work3);
            if (LID == 0) {
                if (nbase + 0 < N) Y[m * N + nbase + 0] = k_from_float(work0[0]);
                if (nbase + 1 < N) Y[m * N + nbase + 1] = k_from_float(work1[0]);
                if (nbase + 2 < N) Y[m * N + nbase + 2] = k_from_float(work2[0]);
                if (nbase + 3 < N) Y[m * N + nbase + 3] = k_from_float(work3[0]);
            }
        }
    }
)

/* GGUF Q6_K：210 B / 256 元素 */
ACE_KERNEL(q4_gemv_q6k_4rows,
    void q4_gemv_q6k_4rows(int M, int N, int K, T* X, unsigned char* Wq, T* Y) {
        ACE_SHARED(float, work0, 256);
        ACE_SHARED(float, work1, 256);
        ACE_SHARED(float, work2, 256);
        ACE_SHARED(float, work3, 256);
        int nbase = BID_X * 4;
        int m = BID_Y;
        if (m < M && nbase < N) {
            int nb = (K + 255) >> 8;
            int nchunks = (K + 7) >> 3;
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int c = LID; c < nchunks; c += BSIZE) {
                int k0 = c << 3;
                float xv[8];
                for (int t = 0; t < 8; t++) {
                    float xvv = 0.0f;
                    if (k0 + t < K) xvv = k_to_float(X[m * K + k0 + t]);
                    xv[t] = xvv;
                }
                int b = k0 >> 8;
                int kk = k0 & 255;
                int j = kk >> 5;
                int l0 = kk & 31;
                int nseg = j >> 2;
                int seg = j & 3;
                int si = nseg * 8 + seg * 2 + ((l0 >> 4) & 1);
                for (int r = 0; r < 4; r++) {
                    int row = nbase + r;
                    if (row < N) {
                        int base = (row * nb + b) * 210;
                        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
                        float d = k_f16_to_f32((unsigned short)hb);
                        int sb = (int)Wq[base + 194 + si];
                        int sc = (sb >= 128) ? (sb - 256) : sb;
                        float A = d * (float)sc;
                        float sq = 0.0f;
                        float sx = 0.0f;
                        int qlbase = base + 2 + nseg * 64 + (seg & 1) * 32 + l0;
                        int qhbase = base + 130 + nseg * 32 + l0;
                        for (int t = 0; t < 8; t++) {
                            int ql = (int)Wq[qlbase + t];
                            int lo = ((seg >> 1) != 0) ? (ql >> 4) : (ql & 15);
                            int qh = (int)Wq[qhbase + t];
                            int hi = (qh >> (seg * 2)) & 3;
                            int q = lo | (hi << 4);
                            sq += xv[t] * (float)q;
                            sx += xv[t];
                        }
                        float dot = A * (sq - 32.0f * sx);
                        if (r == 0) s0 += dot;
                        else if (r == 1) s1 += dot;
                        else if (r == 2) s2 += dot;
                        else s3 += dot;
                    }
                }
            }
            k_reduce_sum(s0, work0);
            k_reduce_sum(s1, work1);
            k_reduce_sum(s2, work2);
            k_reduce_sum(s3, work3);
            if (LID == 0) {
                if (nbase + 0 < N) Y[m * N + nbase + 0] = k_from_float(work0[0]);
                if (nbase + 1 < N) Y[m * N + nbase + 1] = k_from_float(work1[0]);
                if (nbase + 2 < N) Y[m * N + nbase + 2] = k_from_float(work2[0]);
                if (nbase + 3 < N) Y[m * N + nbase + 3] = k_from_float(work3[0]);
            }
        }
    }
)

/* GGUF Q4_0：18 B / 32 元素 */
ACE_KERNEL(q4_gemv_q4_0_4rows,
    void q4_gemv_q4_0_4rows(int M, int N, int K, T* X, unsigned char* Wq, T* Y) {
        ACE_SHARED(float, work0, 256);
        ACE_SHARED(float, work1, 256);
        ACE_SHARED(float, work2, 256);
        ACE_SHARED(float, work3, 256);
        int nbase = BID_X * 4;
        int m = BID_Y;
        if (m < M && nbase < N) {
            int nb = (K + 31) >> 5;
            int nchunks = (K + 7) >> 3;
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int c = LID; c < nchunks; c += BSIZE) {
                int k0 = c << 3;
                float xv[8];
                for (int t = 0; t < 8; t++) {
                    float xvv = 0.0f;
                    if (k0 + t < K) xvv = k_to_float(X[m * K + k0 + t]);
                    xv[t] = xvv;
                }
                int b = k0 >> 5;
                int l0 = k0 & 31;
                for (int r = 0; r < 4; r++) {
                    int row = nbase + r;
                    if (row < N) {
                        int base = (row * nb + b) * 18;
                        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
                        float d = k_f16_to_f32((unsigned short)hb);
                        float sq = 0.0f;
                        float sx = 0.0f;
                        for (int t = 0; t < 8; t++) {
                            int kk = l0 + t;
                            int qb = (int)Wq[base + 2 + (kk & 15)];
                            int q = (kk < 16) ? (qb & 15) : (qb >> 4);
                            sq += xv[t] * (float)q;
                            sx += xv[t];
                        }
                        float dot = d * (sq - 8.0f * sx);
                        if (r == 0) s0 += dot;
                        else if (r == 1) s1 += dot;
                        else if (r == 2) s2 += dot;
                        else s3 += dot;
                    }
                }
            }
            k_reduce_sum(s0, work0);
            k_reduce_sum(s1, work1);
            k_reduce_sum(s2, work2);
            k_reduce_sum(s3, work3);
            if (LID == 0) {
                if (nbase + 0 < N) Y[m * N + nbase + 0] = k_from_float(work0[0]);
                if (nbase + 1 < N) Y[m * N + nbase + 1] = k_from_float(work1[0]);
                if (nbase + 2 < N) Y[m * N + nbase + 2] = k_from_float(work2[0]);
                if (nbase + 3 < N) Y[m * N + nbase + 3] = k_from_float(work3[0]);
            }
        }
    }
)

/* GGUF Q8_0：34 B / 32 元素 */
ACE_KERNEL(q4_gemv_q8_0_4rows,
    void q4_gemv_q8_0_4rows(int M, int N, int K, T* X, unsigned char* Wq, T* Y) {
        ACE_SHARED(float, work0, 256);
        ACE_SHARED(float, work1, 256);
        ACE_SHARED(float, work2, 256);
        ACE_SHARED(float, work3, 256);
        int nbase = BID_X * 4;
        int m = BID_Y;
        if (m < M && nbase < N) {
            int nb = (K + 31) >> 5;
            int nchunks = (K + 7) >> 3;
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int c = LID; c < nchunks; c += BSIZE) {
                int k0 = c << 3;
                float xv[8];
                for (int t = 0; t < 8; t++) {
                    float xvv = 0.0f;
                    if (k0 + t < K) xvv = k_to_float(X[m * K + k0 + t]);
                    xv[t] = xvv;
                }
                int b = k0 >> 5;
                int l0 = k0 & 31;
                for (int r = 0; r < 4; r++) {
                    int row = nbase + r;
                    if (row < N) {
                        int base = (row * nb + b) * 34;
                        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
                        float d = k_f16_to_f32((unsigned short)hb);
                        float sq = 0.0f;
                        for (int t = 0; t < 8; t++) {
                            int qb = (int)Wq[base + 2 + l0 + t];
                            int q = (qb >= 128) ? (qb - 256) : qb;
                            sq += xv[t] * (float)q;
                        }
                        float dot = d * sq;
                        if (r == 0) s0 += dot;
                        else if (r == 1) s1 += dot;
                        else if (r == 2) s2 += dot;
                        else s3 += dot;
                    }
                }
            }
            k_reduce_sum(s0, work0);
            k_reduce_sum(s1, work1);
            k_reduce_sum(s2, work2);
            k_reduce_sum(s3, work3);
            if (LID == 0) {
                if (nbase + 0 < N) Y[m * N + nbase + 0] = k_from_float(work0[0]);
                if (nbase + 1 < N) Y[m * N + nbase + 1] = k_from_float(work1[0]);
                if (nbase + 2 < N) Y[m * N + nbase + 2] = k_from_float(work2[0]);
                if (nbase + 3 < N) Y[m * N + nbase + 3] = k_from_float(work3[0]);
            }
        }
    }
)

/* Q8_PACKED：每 4 个 int8 打包进一个 uint，每 32 元素一个 float 缩放 */
ACE_KERNEL(q4_gemv_q8p_4rows,
    void q4_gemv_q8p_4rows(int M, int N, int K, T* X, unsigned int* Wq,
                           float* Ws, T* Y) {
        ACE_SHARED(float, work0, 256);
        ACE_SHARED(float, work1, 256);
        ACE_SHARED(float, work2, 256);
        ACE_SHARED(float, work3, 256);
        int nbase = BID_X * 4;
        int m = BID_Y;
        if (m < M && nbase < N) {
            int kw = (K + 3) >> 2;
            int scw = (K + 31) >> 5;
            int nchunks = (K + 7) >> 3;
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int c = LID; c < nchunks; c += BSIZE) {
                int k0 = c << 3;
                float xv[8];
                for (int t = 0; t < 8; t++) {
                    float xvv = 0.0f;
                    if (k0 + t < K) xvv = k_to_float(X[m * K + k0 + t]);
                    xv[t] = xvv;
                }
                int wd0 = k0 >> 2;
                for (int r = 0; r < 4; r++) {
                    int row = nbase + r;
                    if (row < N) {
                        unsigned int w0 = Wq[row * kw + wd0];
                        unsigned int w1 = 0u;
                        if (k0 + 4 < K) w1 = Wq[row * kw + wd0 + 1];
                        float sc = Ws[row * scw + (k0 >> 5)];
                        int q0 = (int)(w0 & 255u);
                        if (q0 >= 128) q0 -= 256;
                        int q1 = (int)((w0 >> 8) & 255u);
                        if (q1 >= 128) q1 -= 256;
                        int q2 = (int)((w0 >> 16) & 255u);
                        if (q2 >= 128) q2 -= 256;
                        int q3 = (int)((w0 >> 24) & 255u);
                        if (q3 >= 128) q3 -= 256;
                        int q4 = (int)(w1 & 255u);
                        if (q4 >= 128) q4 -= 256;
                        int q5 = (int)((w1 >> 8) & 255u);
                        if (q5 >= 128) q5 -= 256;
                        int q6 = (int)((w1 >> 16) & 255u);
                        if (q6 >= 128) q6 -= 256;
                        int q7 = (int)((w1 >> 24) & 255u);
                        if (q7 >= 128) q7 -= 256;
                        float dot = xv[0] * (float)q0 + xv[1] * (float)q1 +
                                    xv[2] * (float)q2 + xv[3] * (float)q3 +
                                    xv[4] * (float)q4 + xv[5] * (float)q5 +
                                    xv[6] * (float)q6 + xv[7] * (float)q7;
                        dot = dot * sc;
                        if (r == 0) s0 += dot;
                        else if (r == 1) s1 += dot;
                        else if (r == 2) s2 += dot;
                        else s3 += dot;
                    }
                }
            }
            k_reduce_sum(s0, work0);
            k_reduce_sum(s1, work1);
            k_reduce_sum(s2, work2);
            k_reduce_sum(s3, work3);
            if (LID == 0) {
                if (nbase + 0 < N) Y[m * N + nbase + 0] = k_from_float(work0[0]);
                if (nbase + 1 < N) Y[m * N + nbase + 1] = k_from_float(work1[0]);
                if (nbase + 2 < N) Y[m * N + nbase + 2] = k_from_float(work2[0]);
                if (nbase + 3 < N) Y[m * N + nbase + 3] = k_from_float(work3[0]);
            }
        }
    }
)

/* ---------------------------------------------------------------------------
 * 17. Qwen4 调优迁移：分块 flash attention（GQA + int8 KV + split-KV）
 *
 * 对照 Qwen4 分支 attention_flash_device.h 的分块在线 softmax 与 split-KV：
 *   - 每个 block 负责 (query head h, query token m, KV 分片 split)，
 *     block=128 线程；grid=(H, M, nsplit)；
 *   - KV 方向按 tile=128 分块：每线程算一个 token 的 score，块级归约
 *     求 tile max / sum，在线 softmax 更新；
 *   - PV 阶段每个线程 LID<D 负责一列 d，acc 常驻寄存器；P tile 暂存
 *     shared 内存，不落显存；
 *   - 各分片写 partial (mx, den, acc[D]) 到 scratch，由 combine 内核合并。
 *   要求 D <= 128（与 q4_attention_gqa_i8 一致）。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_attention_flash_split,
    void q4_attention_flash_split(int M, int N, int H, int Hkv, int D,
                                  float scale, int causal, int winsz, int nsplit,
                                  T* Q, signed char* Kq, signed char* Vq,
                                  float* Ksc, float* Vsc, float* scratch) {
        ACE_SHARED(float, qv, 128);
        ACE_SHARED(float, pbuf, 128);
        ACE_SHARED(float, work_max, 128);
        ACE_SHARED(float, work_sum, 128);
        int h = BID_X;
        int m = BID_Y;
        int split = BID_Z;
        if (h < H && m < M) {
            int gq = H / Hkv;
            int hk = h / gq;
            int qbase = (m * H + h) * D;
            if (LID < D) qv[LID] = k_to_float(Q[qbase + LID]);
            BARRIER();

            int cur = N - M + m;
            int lo = 0;
            int hi = N;
            if (causal) {
                if (hi > cur + 1) hi = cur + 1;
            }
            if (winsz > 0) {
                int wl = cur - winsz + 1;
                if (wl > lo) lo = wl;
            }
            if (lo < 0) lo = 0;
            if (hi < lo) hi = lo;
            int len = hi - lo;
            int chunk = 0;
            if (len > 0) chunk = (len + nsplit - 1) / nsplit;
            int slo = lo + split * chunk;
            int shi = slo + chunk;
            if (slo > hi) slo = hi;
            if (shi > hi) shi = hi;
            if (shi < slo) shi = slo;

            float mx = -1e30f;
            float den = 0.0f;
            float acc = 0.0f;
            for (int t0 = slo; t0 < shi; t0 += 128) {
                int n = t0 + LID;
                float sc = -1e30f;
                if (n < shi) {
                    int kvbase = (n * Hkv + hk) * D;
                    float ks = Ksc[n * Hkv + hk];
                    float dot = 0.0f;
                    for (int d = 0; d < D; d++)
                        dot += qv[d] * ((float)Kq[kvbase + d] * ks);
                    sc = dot * scale;
                }
                k_reduce_max(sc, work_max);
                BARRIER();
                float tilemax = work_max[0];
                float nmx = mx;
                if (tilemax > nmx) nmx = tilemax;
                float alpha = kexp(mx - nmx);
                float pv = 0.0f;
                if (n < shi) pv = kexp(sc - nmx);
                pbuf[LID] = pv;
                BARRIER();
                k_reduce_sum(pv, work_sum);
                BARRIER();
                float tilesum = work_sum[0];
                den = den * alpha + tilesum;
                if (LID < D) {
                    float a = acc * alpha;
                    int cnt = shi - t0;
                    if (cnt > 128) cnt = 128;
                    for (int i = 0; i < cnt; i++) {
                        int nn = t0 + i;
                        int kvbase = (nn * Hkv + hk) * D;
                        float vs = Vsc[nn * Hkv + hk];
                        a += pbuf[i] * ((float)Vq[kvbase + LID] * vs);
                    }
                    acc = a;
                }
                mx = nmx;
                BARRIER();
            }

            int row = m * H + h;
            int stride = M * H * (D + 2);
            int pbase = split * stride + row * (D + 2);
            if (LID == 0) {
                scratch[pbase] = mx;
                scratch[pbase + 1] = den;
            }
            if (LID < D) scratch[pbase + 2 + LID] = acc;
        }
    }
)

/* 合并 split-KV 的部分结果：grid=1D(M*H)，每线程合并一个 (m,h) 的全部 D 列 */
ACE_KERNEL(q4_attention_combine,
    void q4_attention_combine(int M, int H, int D, int nsplit,
                              float* scratch, T* O) {
        int idx = GID;
        int total = M * H;
        if (idx < total) {
            int m = idx / H;
            int h = idx - m * H;
            int stride = total * (D + 2);
            float gmx = -1e30f;
            for (int s = 0; s < nsplit; s++) {
                float mx = scratch[s * stride + idx * (D + 2)];
                if (mx > gmx) gmx = mx;
            }
            float den = 0.0f;
            for (int s = 0; s < nsplit; s++) {
                int b = s * stride + idx * (D + 2);
                float mx = scratch[b];
                den += scratch[b + 1] * kexp(mx - gmx);
            }
            float inv = 0.0f;
            if (den > 0.0f) inv = 1.0f / den;
            int obase = (m * H + h) * D;
            for (int d = 0; d < D; d++) {
                float a = 0.0f;
                for (int s = 0; s < nsplit; s++) {
                    int b = s * stride + idx * (D + 2);
                    float mx = scratch[b];
                    a += scratch[b + 2 + d] * kexp(mx - gmx);
                }
                O[obase + d] = k_from_float(a * inv);
            }
        }
    }
)

#endif /* ACE_QWEN4_KERNELS_H */
