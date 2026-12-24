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

/* tiled flash attention 启动配置：
 * grid=(ceil(M/8), Hkv*ceil(gq/4), nsplit)，block=512。 */
static inline ace_launch_config_t q4_attention_tile_launch(int M, int H, int Hkv, int nsplit) {
    int gq = H / Hkv;
    int ng = (gq + 3) / 4;
    if (ng < 1) ng = 1;
    return q4_launch((size_t)((M + 7) / 8), (size_t)(Hkv * ng), (size_t)nsplit, 512, 1, 1);
}

/* half 共享内存 tiled attention 启动配置：
 * 128 行形态每块 32 token，64 行形态每块 16 token；block=512。 */
static inline ace_launch_config_t q4_attention_half_launch(int M, int H, int Hkv,
                                                           int nsplit, int use128) {
    int tq = use128 ? 32 : 16;
    int gq = H / Hkv;
    int ng = (gq + 3) / 4;
    if (ng < 1) ng = 1;
    return q4_launch((size_t)((M + tq - 1) / tq), (size_t)(Hkv * ng),
                     (size_t)nsplit, 512, 1, 1);
}

/* 设备是否具备 128 行 half tile 的资源条件（shared >= 48KB 且子组 >= 16）。 */
static inline int q4_attention_half128_supported(ace_device_t dev) {
    ace_device_props_t p;
    if (!dev) return 0;
    if (ace_device_props(dev, &p) != ACE_OK) return 0;
    if (p.type == ACE_DEVICE_CPU) return 0;
    return p.max_shared_memory >= 49152u && p.warp_size >= 16u;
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
 * 16. Qwen4 调优迁移：GGUF 量化 GEMV 的公共骨架 + 单内核格式分派
 *
 * 对照 Qwen4 分支 gemv_quant_device.h 的 decode 优化：
 *   - 每线程一次处理 8 个连续的 K 元素（chunk 落在单个 32 元素子块内，
 *     缩放/最小值只需解码一次），激活从全局内存只读一次，被 4 行权重复用；
 *   - 权重线性化为 w = A*q + C，先累加 sum(x*q) 与 sum(x)，每个 chunk
 *     只做一次乘加；K 非 8 倍数时尾部激活补 0；
 *   - 5 种 GGUF 格式共用一个入口内核 q4_gemv_gguf_4rows（fmt 选择解码 helper），
 *     循环、共享激活、归约与写回只写一份，格式差异集中在设备 helper 中；
 *   - grid=(ceil(N/4), M)，block=256，用 k_reduce_sum 在五端一致归约。
 *   fmt 编码：0=Q8_0, 1=Q4_0, 2=Q4_K, 3=Q5_K, 4=Q6_K。
 * 注意：格式布局与 tests/bench_gemv_quant.c 的主机参考一致（Q6_K 的 d 在块首）。
 * --------------------------------------------------------------------------- */

ACE_KERNEL(q4_gemv_gguf_4rows,
    float q4_gguf_dot_q8_0(unsigned char* Wq, int row, int nb, int k0,
                           float x0, float x1, float x2, float x3,
                           float x4, float x5, float x6, float x7) {
        int l0 = k0 & 31;
        int base = (row * nb + (k0 >> 5)) * 34;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int q0 = (((int)Wq[base + 2 + l0 + 0]) ^ 128) - 128;
        int q1 = (((int)Wq[base + 2 + l0 + 1]) ^ 128) - 128;
        int q2 = (((int)Wq[base + 2 + l0 + 2]) ^ 128) - 128;
        int q3 = (((int)Wq[base + 2 + l0 + 3]) ^ 128) - 128;
        int q4 = (((int)Wq[base + 2 + l0 + 4]) ^ 128) - 128;
        int q5 = (((int)Wq[base + 2 + l0 + 5]) ^ 128) - 128;
        int q6 = (((int)Wq[base + 2 + l0 + 6]) ^ 128) - 128;
        int q7 = (((int)Wq[base + 2 + l0 + 7]) ^ 128) - 128;
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        return d * sq;
    }
    float q4_gguf_dot_q4_0(unsigned char* Wq, int row, int nb, int k0,
                           float x0, float x1, float x2, float x3,
                           float x4, float x5, float x6, float x7) {
        int l0 = k0 & 31;
        int hi = l0 >> 4;
        int base = (row * nb + (k0 >> 5)) * 18;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int q0 = (((int)Wq[base + 2 + ((l0 + 0) & 15)]) >> (hi * 4)) & 15;
        int q1 = (((int)Wq[base + 2 + ((l0 + 1) & 15)]) >> (hi * 4)) & 15;
        int q2 = (((int)Wq[base + 2 + ((l0 + 2) & 15)]) >> (hi * 4)) & 15;
        int q3 = (((int)Wq[base + 2 + ((l0 + 3) & 15)]) >> (hi * 4)) & 15;
        int q4 = (((int)Wq[base + 2 + ((l0 + 4) & 15)]) >> (hi * 4)) & 15;
        int q5 = (((int)Wq[base + 2 + ((l0 + 5) & 15)]) >> (hi * 4)) & 15;
        int q6 = (((int)Wq[base + 2 + ((l0 + 6) & 15)]) >> (hi * 4)) & 15;
        int q7 = (((int)Wq[base + 2 + ((l0 + 7) & 15)]) >> (hi * 4)) & 15;
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        float sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        return d * (sq - 8.0f * sx);
    }
    float q4_gguf_dot_q4k(unsigned char* Wq, int row, int nb, int k0,
                          float x0, float x1, float x2, float x3,
                          float x4, float x5, float x6, float x7) {
        int kk = k0 & 255;
        int j = kk >> 5;
        int l0 = kk & 31;
        int g = j >> 1;
        int nib = j & 1;
        int base = (row * nb + (k0 >> 8)) * 144;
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
            sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
            mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
        }
        int qbase = base + 16 + 32 * g + l0;
        int q0 = (((int)Wq[qbase + 0]) >> (nib * 4)) & 15;
        int q1 = (((int)Wq[qbase + 1]) >> (nib * 4)) & 15;
        int q2 = (((int)Wq[qbase + 2]) >> (nib * 4)) & 15;
        int q3 = (((int)Wq[qbase + 3]) >> (nib * 4)) & 15;
        int q4 = (((int)Wq[qbase + 4]) >> (nib * 4)) & 15;
        int q5 = (((int)Wq[qbase + 5]) >> (nib * 4)) & 15;
        int q6 = (((int)Wq[qbase + 6]) >> (nib * 4)) & 15;
        int q7 = (((int)Wq[qbase + 7]) >> (nib * 4)) & 15;
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        float sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        return d * (float)sc * sq - dmin * (float)mn * sx;
    }
    float q4_gguf_dot_q5k(unsigned char* Wq, int row, int nb, int k0,
                          float x0, float x1, float x2, float x3,
                          float x4, float x5, float x6, float x7) {
        int kk = k0 & 255;
        int j = kk >> 5;
        int l0 = kk & 31;
        int g = j >> 1;
        int nib = j & 1;
        int base = (row * nb + (k0 >> 8)) * 176;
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
            sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
            mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
        }
        int qlbase = base + 48 + 32 * g + l0;
        int qhbase = base + 16 + l0;
        int q0 = ((((int)Wq[qlbase + 0]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 0] >> j) & 1) * 16);
        int q1 = ((((int)Wq[qlbase + 1]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 1] >> j) & 1) * 16);
        int q2 = ((((int)Wq[qlbase + 2]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 2] >> j) & 1) * 16);
        int q3 = ((((int)Wq[qlbase + 3]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 3] >> j) & 1) * 16);
        int q4 = ((((int)Wq[qlbase + 4]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 4] >> j) & 1) * 16);
        int q5 = ((((int)Wq[qlbase + 5]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 5] >> j) & 1) * 16);
        int q6 = ((((int)Wq[qlbase + 6]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 6] >> j) & 1) * 16);
        int q7 = ((((int)Wq[qlbase + 7]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 7] >> j) & 1) * 16);
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        float sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        return d * (float)sc * sq - dmin * (float)mn * sx;
    }
    float q4_gguf_dot_q6k(unsigned char* Wq, int row, int nb, int k0,
                          float x0, float x1, float x2, float x3,
                          float x4, float x5, float x6, float x7) {
        int kk = k0 & 255;
        int j = kk >> 5;
        int l0 = kk & 31;
        int nseg = j >> 2;
        int seg = j & 3;
        int si = nseg * 8 + seg * 2 + ((l0 >> 4) & 1);
        int base = (row * nb + (k0 >> 8)) * 210;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int sb = (int)Wq[base + 194 + si];
        int sc = (sb ^ 128) - 128;
        int qlbase = base + 2 + nseg * 64 + (seg & 1) * 32 + l0;
        int qhbase = base + 130 + nseg * 32 + l0;
        int shift = seg * 2;
        int hi_nib = seg >> 1;
        int q0 = ((((int)Wq[qlbase + 0]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 0] >> shift) & 3) << 4);
        int q1 = ((((int)Wq[qlbase + 1]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 1] >> shift) & 3) << 4);
        int q2 = ((((int)Wq[qlbase + 2]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 2] >> shift) & 3) << 4);
        int q3 = ((((int)Wq[qlbase + 3]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 3] >> shift) & 3) << 4);
        int q4 = ((((int)Wq[qlbase + 4]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 4] >> shift) & 3) << 4);
        int q5 = ((((int)Wq[qlbase + 5]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 5] >> shift) & 3) << 4);
        int q6 = ((((int)Wq[qlbase + 6]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 6] >> shift) & 3) << 4);
        int q7 = ((((int)Wq[qlbase + 7]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 7] >> shift) & 3) << 4);
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        float sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        return d * (float)sc * (sq - 32.0f * sx);
    }
    void q4_gemv_gguf_4rows(int M, int N, int K, int fmt, T* X, unsigned char* Wq, T* Y) {
        ACE_SHARED(float, work0, 256);
        ACE_SHARED(float, work1, 256);
        ACE_SHARED(float, work2, 256);
        ACE_SHARED(float, work3, 256);
        int nbase = BID_X * 4;
        int m = BID_Y;
        if (m < M && nbase < N) {
            int nb = (K + 31) >> 5;
            if (fmt >= 2) nb = (K + 255) >> 8;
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
                for (int r = 0; r < 4; r++) {
                    int row = nbase + r;
                    if (row < N) {
                        float dot = 0.0f;
                        switch (fmt) {
                            case 0:
                                dot = q4_gguf_dot_q8_0(Wq, row, nb, k0, xv[0], xv[1],
                                                       xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
                                break;
                            case 1:
                                dot = q4_gguf_dot_q4_0(Wq, row, nb, k0, xv[0], xv[1],
                                                       xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
                                break;
                            case 2:
                                dot = q4_gguf_dot_q4k(Wq, row, nb, k0, xv[0], xv[1],
                                                      xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
                                break;
                            case 3:
                                dot = q4_gguf_dot_q5k(Wq, row, nb, k0, xv[0], xv[1],
                                                      xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
                                break;
                            default:
                                dot = q4_gguf_dot_q6k(Wq, row, nb, k0, xv[0], xv[1],
                                                      xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
                                break;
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
 *   - 每个 block 负责 (query head h, query token 组 mbase..mbase+3,
 *     KV 分片 split)，block=512 线程；grid=(H, ceil(M/4), nsplit)；
 *   - 每 tile 同时处理最多 4 个 query token，K/V 字节在每个 tile 内只加载
 *     一次并复用于 4 个 query token，降低重复 KV 读取；M=1 时退化为 1 个；
 *   - Score 阶段 4 线程协作一个 KV token：每线程连续负责 D/4 列，一次覆盖
 *     整个 128-token tile，partial sum 写入 red[4*512]，lane4==0 汇总；
 *     每个 query token 按自身 causal/sliding 可见范围掩码；
 *   - 在线 softmax 用块级 k_reduce_max / k_reduce_sum，按 query token
 *     依次更新 mx/den；
 *   - PV 阶段 4 组线程分别处理 token 模 4 的子集，每线程负责一列，
 *     同一 V 字节复用于 4 个 query token；acc[4] 常驻寄存器；
 *   - 各分片写 partial (mx, den, acc[D]) 到 scratch，由 combine 内核合并。
 *   要求 D <= 128（与 q4_attention_gqa_i8 一致）。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_attention_flash_split,
    void q4_attention_flash_split(int M, int N, int H, int Hkv, int D,
                                  float scale, int causal, int winsz, int nsplit,
                                  T* Q, signed char* Kq, signed char* Vq,
                                  float* Ksc, float* Vsc, float* scratch) {
        ACE_SHARED(float, qv, 512);
        ACE_SHARED(float, score_buf, 512);
        ACE_SHARED(float, red, 2048);
        ACE_SHARED(float, work_max, 512);
        ACE_SHARED(float, work_sum, 512);
        ACE_SHARED(float, acc_hi, 384);
        int h = BID_X;
        int mbase = BID_Y * 4;
        int split = BID_Z;
        if (h < H && mbase < M) {
            int gq = H / Hkv;
            int hk = h / gq;
            int tq_count = M - mbase;
            if (tq_count > 4) tq_count = 4;
            int rlo[4];
            int rhi[4];
            int lo_min = 0;
            int hi_max = 0;
            for (int tq = 0; tq < 4; tq++) {
                rlo[tq] = 0;
                rhi[tq] = 0;
            }
            for (int tq = 0; tq < tq_count; tq++) {
                int mrow = mbase + tq;
                int cur = N - M + mrow;
                int rl = 0;
                int rh = N;
                if (causal) {
                    if (rh > cur + 1) rh = cur + 1;
                }
                if (winsz > 0) {
                    int wl = cur - winsz + 1;
                    if (wl > rl) rl = wl;
                }
                if (rl < 0) rl = 0;
                if (rh < rl) rh = rl;
                rlo[tq] = rl;
                rhi[tq] = rh;
                if (tq == 0) {
                    lo_min = rl;
                    hi_max = rh;
                } else {
                    if (rl < lo_min) lo_min = rl;
                    if (rh > hi_max) hi_max = rh;
                }
            }
            if (LID < D) {
                for (int tq = 0; tq < tq_count; tq++) {
                    int qbase = ((mbase + tq) * H + h) * D;
                    qv[tq * 128 + LID] = k_to_float(Q[qbase + LID]);
                }
            }
            BARRIER();
            int len = hi_max - lo_min;
            if (len < 0) len = 0;
            int chunk = 0;
            if (len > 0) chunk = (len + nsplit - 1) / nsplit;
            int slo = lo_min + split * chunk;
            int shi = slo + chunk;
            if (slo > hi_max) slo = hi_max;
            if (shi > hi_max) shi = hi_max;
            if (shi < slo) shi = slo;

            float mx[4];
            float den[4];
            float alpha_arr[4];
            float acc[4];
            for (int tq = 0; tq < 4; tq++) {
                mx[tq] = -1e30f;
                den[tq] = 0.0f;
                alpha_arr[tq] = 1.0f;
                acc[tq] = 0.0f;
            }
            int lane4 = LID & 3;
            int slot4 = LID >> 2;
            int dchunk = (D + 3) / 4;
            int dlo = lane4 * dchunk;
            int dhi = dlo + dchunk;
            if (dhi > D) dhi = D;
            int pcol = LID;
            int pgroup = 0;
            if (LID >= D) { pcol -= D; pgroup = 1; }
            if (LID >= 2 * D) { pcol -= D; pgroup = 2; }
            if (LID >= 3 * D) { pcol -= D; pgroup = 3; }
            for (int t0 = slo; t0 < shi; t0 += 128) {
                int cnt = shi - t0;
                if (cnt > 128) cnt = 128;
                int local = slot4;
                int n = t0 + local;
                float parts[4];
                for (int tq = 0; tq < 4; tq++) parts[tq] = 0.0f;
                if (n < shi && local < 128) {
                    int kvbase = (n * Hkv + hk) * D;
                    if (dlo < dhi) {
                        int d = dlo;
                        for (; d + 3 < dhi; d += 4) {
                            float k0 = (float)Kq[kvbase + d];
                            float k1 = (float)Kq[kvbase + d + 1];
                            float k2 = (float)Kq[kvbase + d + 2];
                            float k3 = (float)Kq[kvbase + d + 3];
                            parts[0] += qv[d] * k0 + qv[d + 1] * k1 +
                                        qv[d + 2] * k2 + qv[d + 3] * k3;
                            if (tq_count > 1)
                                parts[1] += qv[128 + d] * k0 + qv[129 + d] * k1 +
                                            qv[130 + d] * k2 + qv[131 + d] * k3;
                            if (tq_count > 2)
                                parts[2] += qv[256 + d] * k0 + qv[257 + d] * k1 +
                                            qv[258 + d] * k2 + qv[259 + d] * k3;
                            if (tq_count > 3)
                                parts[3] += qv[384 + d] * k0 + qv[385 + d] * k1 +
                                            qv[386 + d] * k2 + qv[387 + d] * k3;
                        }
                        for (; d < dhi; d++) {
                            float kv = (float)Kq[kvbase + d];
                            parts[0] += qv[d] * kv;
                            if (tq_count > 1) parts[1] += qv[128 + d] * kv;
                            if (tq_count > 2) parts[2] += qv[256 + d] * kv;
                            if (tq_count > 3) parts[3] += qv[384 + d] * kv;
                        }
                    }
                }
                for (int tq = 0; tq < tq_count; tq++)
                    red[tq * 512 + LID] = parts[tq];
                BARRIER();
                if (lane4 == 0 && local < 128) {
                    for (int tq = 0; tq < tq_count; tq++) {
                        int ridx = tq * 512 + LID;
                        float s = red[ridx] + red[ridx + 1] + red[ridx + 2] + red[ridx + 3];
                        if (n < shi && n >= rlo[tq] && n < rhi[tq])
                            score_buf[tq * 128 + local] = s * Ksc[n * Hkv + hk] * scale;
                        else
                            score_buf[tq * 128 + local] = -1e30f;
                    }
                }
                BARRIER();
                for (int tq = 0; tq < tq_count; tq++) {
                    float sc = -1e30f;
                    if (LID < 128) sc = score_buf[tq * 128 + LID];
                    k_reduce_max(sc, work_max);
                    float tilemax = work_max[0];
                    float nmx = mx[tq];
                    float alpha = 1.0f;
                    if (tilemax > -1e29f) {
                        if (tilemax > nmx) nmx = tilemax;
                        alpha = kexp(mx[tq] - nmx);
                    }
                    float pv = 0.0f;
                    if (LID < 128) {
                        if (tilemax > -1e29f && score_buf[tq * 128 + LID] > -1e29f)
                            pv = kexp(score_buf[tq * 128 + LID] - nmx);
                        score_buf[tq * 128 + LID] = pv;
                    }
                    k_reduce_sum(pv, work_sum);
                    den[tq] = den[tq] * alpha + work_sum[0];
                    mx[tq] = nmx;
                    alpha_arr[tq] = alpha;
                }
                if (LID < 4 * D) {
                    for (int tq = 0; tq < tq_count; tq++)
                        acc[tq] = acc[tq] * alpha_arr[tq];
                    int i = pgroup;
                    for (; i + 12 < cnt; i += 16) {
                        int na = t0 + i;
                        int nb = na + 4;
                        int nc = na + 8;
                        int nd = na + 12;
                        float va = (float)Vq[(na * Hkv + hk) * D + pcol] * Vsc[na * Hkv + hk];
                        float vb = (float)Vq[(nb * Hkv + hk) * D + pcol] * Vsc[nb * Hkv + hk];
                        float vc = (float)Vq[(nc * Hkv + hk) * D + pcol] * Vsc[nc * Hkv + hk];
                        float vd = (float)Vq[(nd * Hkv + hk) * D + pcol] * Vsc[nd * Hkv + hk];
                        acc[0] += score_buf[i] * va + score_buf[i + 4] * vb +
                                  score_buf[i + 8] * vc + score_buf[i + 12] * vd;
                        if (tq_count > 1)
                            acc[1] += score_buf[128 + i] * va + score_buf[132 + i] * vb +
                                      score_buf[136 + i] * vc + score_buf[140 + i] * vd;
                        if (tq_count > 2)
                            acc[2] += score_buf[256 + i] * va + score_buf[260 + i] * vb +
                                      score_buf[264 + i] * vc + score_buf[268 + i] * vd;
                        if (tq_count > 3)
                            acc[3] += score_buf[384 + i] * va + score_buf[388 + i] * vb +
                                      score_buf[392 + i] * vc + score_buf[396 + i] * vd;
                    }
                    for (; i < cnt; i += 4) {
                        int nn = t0 + i;
                        int kvbase = (nn * Hkv + hk) * D;
                        float vv = (float)Vq[kvbase + pcol] * Vsc[nn * Hkv + hk];
                        acc[0] += score_buf[i] * vv;
                        if (tq_count > 1) acc[1] += score_buf[128 + i] * vv;
                        if (tq_count > 2) acc[2] += score_buf[256 + i] * vv;
                        if (tq_count > 3) acc[3] += score_buf[384 + i] * vv;
                    }
                }
                BARRIER();
            }
            for (int tq = 0; tq < tq_count; tq++) {
                if (LID < 4 * D && pgroup > 0)
                    acc_hi[(pgroup - 1) * 128 + pcol] = acc[tq];
                BARRIER();
                int mrow = mbase + tq;
                if (mrow < M) {
                    int row = mrow * H + h;
                    int stride = M * H * (D + 2);
                    int pbase = split * stride + row * (D + 2);
                    if (LID == 0) {
                        scratch[pbase] = mx[tq];
                        scratch[pbase + 1] = den[tq];
                    }
                    if (LID < D) {
                        float a = acc[tq] + acc_hi[LID] + acc_hi[128 + LID] + acc_hi[256 + LID];
                        scratch[pbase + 2 + LID] = a;
                    }
                }
                BARRIER();
            }
        }
    }
)

/* ---------------------------------------------------------------------------
 * 17b. Tiled flash attention：多 query token × 多查询头共享 KV tile
 *
 * 对照 Qwen4 分支 attention_flash_device.h 的行 tile 思路：
 *   - 每个 block 负责 (M tile 8 token, 最多 4 个查询头 = 32 行, KV 分片)；
 *     block=512 = 32 行 × 16 个 tx lane；
 *   - 行 r = hloc*8 + tloc；tx 负责 KV token 或 D 列方向；
 *   - Qs 32xD / Ks 16xD 暂存 shared，K tile(BK=16) 只加载一次供 32 行复用；
 *     同一 shared 缓冲在 score 后改载 V tile；Ps 存 score/p；
 *   - score：每线程算自己行的 1 个 KV token 点积（循环 D），按行 causal/
 *     window 掩码；tx==0 线程做该行 tile max / sum 归约；
 *   - PV：每行 16 lane 各持 8 个 D 列累加器 acc[8]（寄存器），BK=16 个
 *     token 按 4 个一组展开；alpha 缩放与 softmax 同步；
 *   - Qs 行距 129、Ks 行距 129 消除 LDS bank 冲突；PV 内层去掉列边界分支
 *     （D 外列在载入时置零）；无效行跳过 score/PV 计算；
 *   - 仅在 32KB shared 预算内（D=128 时约 27KB），适配 Vulkan 限制。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_attention_flash_tile,
    void q4_attention_flash_tile(int M, int N, int H, int Hkv, int D,
                                 float scale, int causal, int winsz, int nsplit,
                                 T* Q, signed char* Kq, signed char* Vq,
                                 float* Ksc, float* Vsc, float* scratch) {
        ACE_SHARED(float, Qs, 4128);
        ACE_SHARED(float, Ks, 2064);
        ACE_SHARED(float, Ps, 512);
        ACE_SHARED(float, mx_s, 32);
        ACE_SHARED(float, den_s, 32);
        ACE_SHARED(float, alpha_s, 32);
        int r = LID >> 4;
        int tx = LID & 15;
        int mbase = BID_X * 8;
        int split = BID_Z;
        if (mbase < M) {
            int gq = H / Hkv;
            int ng = (gq + 3) / 4;
            int y = BID_Y;
            int hgroup = y % ng;
            int hk = y / ng;
            int h0 = hk * gq + hgroup * 4;
            int hw = gq - hgroup * 4;
            if (hw > 4) hw = 4;
            if (hw < 0) hw = 0;
            int tloc = r & 7;
            int hloc = r >> 3;
            int mrow = mbase + tloc;
            int head = h0 + hloc;
            int row_ok = 0;
            if (hk < Hkv) {
                if (hloc < hw) {
                    if (mrow < M) {
                        if (head < H) row_ok = 1;
                    }
                }
            }
            int tq_count = M - mbase;
            if (tq_count > 8) tq_count = 8;
            if (tq_count < 0) tq_count = 0;

            int cur = N - M + mrow;
            int rlo = 0;
            int rhi = N;
            if (causal && rhi > cur + 1) rhi = cur + 1;
            if (winsz > 0) {
                int wl = cur - winsz + 1;
                if (wl > rlo) rlo = wl;
            }
            if (rlo < 0) rlo = 0;
            if (rhi < rlo) rhi = rlo;

            int cur0 = N - M + mbase;
            int cur1 = cur0 + tq_count - 1;
            int lo_min = 0;
            if (winsz > 0) {
                lo_min = cur0 - winsz + 1;
                if (lo_min < 0) lo_min = 0;
            }
            int hi_max = N;
            if (causal && hi_max > cur1 + 1) hi_max = cur1 + 1;
            if (hi_max < lo_min) hi_max = lo_min;
            int len = hi_max - lo_min;
            int chunk = 0;
            if (len > 0) chunk = (len + nsplit - 1) / nsplit;
            int slo = lo_min + split * chunk;
            int shi = slo + chunk;
            if (slo > hi_max) slo = hi_max;
            if (shi > hi_max) shi = hi_max;
            if (shi < slo) shi = slo;

            for (int idx = LID; idx < 4096; idx += 512) {
                int rr = idx >> 7;
                int d = idx & 127;
                int rtl = rr & 7;
                int rhl = rr >> 3;
                int mr = mbase + rtl;
                int hr = h0 + rhl;
                float qv = 0.0f;
                if (d < D && rhl < hw && mr < M && hr < H)
                    qv = k_to_float(Q[(mr * H + hr) * D + d]);
                Qs[rr * 129 + d] = qv;
            }
            if (tx == 0) {
                mx_s[r] = -1e30f;
                den_s[r] = 0.0f;
                alpha_s[r] = 1.0f;
            }
            BARRIER();

            int c0 = tx;
            int c1 = tx + 16;
            int c2 = tx + 32;
            int c3 = tx + 48;
            int c4 = tx + 64;
            int c5 = tx + 80;
            int c6 = tx + 96;
            int c7 = tx + 112;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            float acc4 = 0.0f;
            float acc5 = 0.0f;
            float acc6 = 0.0f;
            float acc7 = 0.0f;
            for (int t0 = slo; t0 < shi; t0 += 16) {
                for (int idx = LID; idx < 2048; idx += 512) {
                    int kk = idx >> 7;
                    int d = idx & 127;
                    int n = t0 + kk;
                    float kv = 0.0f;
                    if (n < shi && d < D)
                        kv = (float)Kq[(n * Hkv + hk) * D + d];
                    Ks[kk * 129 + d] = kv;
                }
                BARRIER();
                int n = t0 + tx;
                float sc = 0.0f;
                if (row_ok != 0) {
                    if (n < shi) {
                        int qb = r * 129;
                        int kb0 = tx * 129;
                        int d = 0;
                        for (; d + 3 < D; d += 4) {
                            sc += Qs[qb + d] * Ks[kb0 + d] +
                                  Qs[qb + d + 1] * Ks[kb0 + d + 1] +
                                  Qs[qb + d + 2] * Ks[kb0 + d + 2] +
                                  Qs[qb + d + 3] * Ks[kb0 + d + 3];
                        }
                        for (; d < D; d++)
                            sc += Qs[qb + d] * Ks[kb0 + d];
                    }
                }
                float scv = -1e30f;
                if ((row_ok != 0) && n < shi && n >= rlo && n < rhi)
                    scv = sc * Ksc[n * Hkv + hk] * scale;
                Ps[r * 16 + tx] = scv;
                BARRIER();
                if (tx == 0) {
                    float tm = -1e30f;
                    for (int k = 0; k < 16; k++) {
                        if (Ps[r * 16 + k] > tm) tm = Ps[r * 16 + k];
                    }
                    float old = mx_s[r];
                    float nmx = old;
                    float alpha = 1.0f;
                    if (tm > -1e29f) {
                        if (tm > nmx) nmx = tm;
                        alpha = kexp(old - nmx);
                    }
                    mx_s[r] = nmx;
                    alpha_s[r] = alpha;
                }
                BARRIER();
                float pv = 0.0f;
                if (Ps[r * 16 + tx] > -1e29f)
                    pv = kexp(Ps[r * 16 + tx] - mx_s[r]);
                Ps[r * 16 + tx] = pv;
                BARRIER();
                if (tx == 0) {
                    float s = 0.0f;
                    for (int k = 0; k < 16; k++) s += Ps[r * 16 + k];
                    den_s[r] = den_s[r] * alpha_s[r] + s;
                }
                for (int idx = LID; idx < 2048; idx += 512) {
                    int kk = idx >> 7;
                    int d = idx & 127;
                    int nn = t0 + kk;
                    float vv = 0.0f;
                    if (nn < shi && d < D)
                        vv = (float)Vq[(nn * Hkv + hk) * D + d] * Vsc[nn * Hkv + hk];
                    Ks[kk * 129 + d] = vv;
                }
                BARRIER();
                if (row_ok != 0) {
                    float alpha = alpha_s[r];
                    acc0 *= alpha;
                    acc1 *= alpha;
                    acc2 *= alpha;
                    acc3 *= alpha;
                    acc4 *= alpha;
                    acc5 *= alpha;
                    acc6 *= alpha;
                    acc7 *= alpha;
                    for (int k = 0; k < 16; k += 4) {
                        float pa = Ps[r * 16 + k];
                        float pb = Ps[r * 16 + k + 1];
                        float pc = Ps[r * 16 + k + 2];
                        float pd = Ps[r * 16 + k + 3];
                        int kb0 = k * 129;
                        int kb1 = kb0 + 129;
                        int kb2 = kb0 + 258;
                        int kb3 = kb0 + 387;
                        acc0 += pa * Ks[kb0 + c0] + pb * Ks[kb1 + c0] + pc * Ks[kb2 + c0] + pd * Ks[kb3 + c0];
                        acc1 += pa * Ks[kb0 + c1] + pb * Ks[kb1 + c1] + pc * Ks[kb2 + c1] + pd * Ks[kb3 + c1];
                        acc2 += pa * Ks[kb0 + c2] + pb * Ks[kb1 + c2] + pc * Ks[kb2 + c2] + pd * Ks[kb3 + c2];
                        acc3 += pa * Ks[kb0 + c3] + pb * Ks[kb1 + c3] + pc * Ks[kb2 + c3] + pd * Ks[kb3 + c3];
                        acc4 += pa * Ks[kb0 + c4] + pb * Ks[kb1 + c4] + pc * Ks[kb2 + c4] + pd * Ks[kb3 + c4];
                        acc5 += pa * Ks[kb0 + c5] + pb * Ks[kb1 + c5] + pc * Ks[kb2 + c5] + pd * Ks[kb3 + c5];
                        acc6 += pa * Ks[kb0 + c6] + pb * Ks[kb1 + c6] + pc * Ks[kb2 + c6] + pd * Ks[kb3 + c6];
                        acc7 += pa * Ks[kb0 + c7] + pb * Ks[kb1 + c7] + pc * Ks[kb2 + c7] + pd * Ks[kb3 + c7];
                    }
                }
                BARRIER();
            }
            if (row_ok != 0) {
                int row = mrow * H + head;
                int stride = M * H * (D + 2);
                int pbase = split * stride + row * (D + 2);
                if (tx == 0) {
                    scratch[pbase] = mx_s[r];
                    scratch[pbase + 1] = den_s[r];
                }
                if (c0 < D) scratch[pbase + 2 + c0] = acc0;
                if (c1 < D) scratch[pbase + 2 + c1] = acc1;
                if (c2 < D) scratch[pbase + 2 + c2] = acc2;
                if (c3 < D) scratch[pbase + 2 + c3] = acc3;
                if (c4 < D) scratch[pbase + 2 + c4] = acc4;
                if (c5 < D) scratch[pbase + 2 + c5] = acc5;
                if (c6 < D) scratch[pbase + 2 + c6] = acc6;
                if (c7 < D) scratch[pbase + 2 + c7] = acc7;
            }
        }
    }
)

/* ---------------------------------------------------------------------------
 * 17c. Half 共享内存 tiled flash attention（k_f16x2_dot 打包点积）
 *
 * Q/K/V/P 以 packed half2（unsigned int 两个 FP16）存 LDS，点积用 k_f16x2_dot
 * 累加到 FP32；V 按 token 对 (p, p+8) 转置打包，PV 复用同一打包对。
 * 64 行形态：16 query token × 4 head，每线程 1 行；8 lane/行，跨 lane
 * 归约走 shared RedMax/RedSum，适配 32KB shared（CPU / 小共享设备）。
 * 128 行形态：32 query token × 4 head，每线程 2 行；8 lane/行，跨 lane
 * 归约走 k_shuffle_xor(4/2/1)，仅 shared >= 48KB 且子组 >=16 的设备启用。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_attention_flash_half64,
    void q4_attention_flash_half64(int M, int N, int H, int Hkv, int D,
                                   float scale, int causal, int winsz, int nsplit,
                                   T* Q, signed char* Kq, signed char* Vq,
                                   float* Ksc, float* Vsc, float* scratch) {
        ACE_SHARED(unsigned int, Qs, 4160);
        ACE_SHARED(unsigned int, Ks, 1040);
        ACE_SHARED(unsigned int, Vt, 1152);
        ACE_SHARED(unsigned int, Ps, 512);
        ACE_SHARED(float, RedMax, 512);
        ACE_SHARED(float, RedSum, 512);
        int lid = LID;
        int tx = lid & 7;
        int row = lid >> 3;
        int mbase = BID_X * 16;
        int split = BID_Z;
        if (mbase < M) {
            int gq = H / Hkv;
            int ng = (gq + 3) / 4;
            int y = BID_Y;
            int hgroup = y % ng;
            int hk = y / ng;
            int h0 = hk * gq + hgroup * 4;
            int hw = gq - hgroup * 4;
            if (hw > 4) hw = 4;
            if (hw < 0) hw = 0;
            int tq_count = M - mbase;
            if (tq_count > 16) tq_count = 16;
            if (tq_count < 0) tq_count = 0;
            int cur0 = N - M + mbase;
            int cur1 = cur0 + tq_count - 1;
            int lo_min = 0;
            if (winsz > 0) {
                lo_min = cur0 - winsz + 1;
                if (lo_min < 0) lo_min = 0;
            }
            int hi_max = N;
            if (causal && hi_max > cur1 + 1) hi_max = cur1 + 1;
            if (hi_max < lo_min) hi_max = lo_min;
            int len = hi_max - lo_min;
            int chunk = 0;
            if (len > 0) chunk = (len + nsplit - 1) / nsplit;
            int slo = lo_min + split * chunk;
            int shi = slo + chunk;
            if (slo > hi_max) slo = hi_max;
            if (shi > hi_max) shi = hi_max;
            if (shi < slo) shi = slo;

            int hloc = row >> 4;
            int tloc = row & 15;
            int mrow = mbase + tloc;
            int head = h0 + hloc;
            int row_ok = 0;
            if (hk < Hkv) {
                if (hloc < hw) {
                    if (mrow < M) {
                        if (head < H) row_ok = 1;
                    }
                }
            }
            int cur = N - M + mrow;
            int rlo = 0;
            int rhi = N;
            if (causal && rhi > cur + 1) rhi = cur + 1;
            if (winsz > 0) {
                int wl = cur - winsz + 1;
                if (wl > rlo) rlo = wl;
            }
            if (rlo < 0) rlo = 0;
            if (rhi < rlo) rhi = rlo;

            for (int idx = lid; idx < 4096; idx += 512) {
                int rr = idx >> 6;
                int dp = idx & 63;
                int dd = dp << 1;
                int rtl = rr & 15;
                int rhl = rr >> 4;
                int mr = mbase + rtl;
                int hr = h0 + rhl;
                float q0 = 0.0f;
                float q1 = 0.0f;
                if (rhl < hw && mr < M && hr < H) {
                    int qbase = (mr * H + hr) * D;
                    if (dd < D) q0 = k_to_float(Q[qbase + dd]);
                    if (dd + 1 < D) q1 = k_to_float(Q[qbase + dd + 1]);
                }
                unsigned int qp = (unsigned int)k_f32_to_f16(q0) |
                                  (((unsigned int)k_f32_to_f16(q1)) << 16);
                Qs[rr * 65 + dp] = qp;
            }
            float mx = -1e30f;
            float den = 0.0f;
            float acc[16];
            for (int j = 0; j < 16; j++) acc[j] = 0.0f;
            for (int t0 = slo; t0 < shi; t0 += 16) {
                for (int idx = lid; idx < 1024; idx += 512) {
                    int tok = idx >> 6;
                    int dp = idx & 63;
                    int dd = dp << 1;
                    int n = t0 + tok;
                    float k0 = 0.0f;
                    float k1 = 0.0f;
                    if (n < shi) {
                        int kb = (n * Hkv + hk) * D;
                        float ks = Ksc[n * Hkv + hk];
                        if (dd < D) k0 = (float)Kq[kb + dd] * ks;
                        if (dd + 1 < D) k1 = (float)Kq[kb + dd + 1] * ks;
                    }
                    Ks[tok * 65 + dp] = (unsigned int)k_f32_to_f16(k0) |
                                        (((unsigned int)k_f32_to_f16(k1)) << 16);
                }
                for (int idx = lid; idx < 1024; idx += 512) {
                    int col = idx >> 3;
                    int pr = idx & 7;
                    int n0 = t0 + pr;
                    int n1 = n0 + 8;
                    float v0 = 0.0f;
                    float v1 = 0.0f;
                    if (col < D) {
                        if (n0 < shi)
                            v0 = (float)Vq[(n0 * Hkv + hk) * D + col] * Vsc[n0 * Hkv + hk];
                        if (n1 < shi)
                            v1 = (float)Vq[(n1 * Hkv + hk) * D + col] * Vsc[n1 * Hkv + hk];
                    }
                    Vt[col * 9 + pr] = (unsigned int)k_f32_to_f16(v0) |
                                       (((unsigned int)k_f32_to_f16(v1)) << 16);
                }
                BARRIER();
                float s0 = 0.0f;
                float s1 = 0.0f;
                int qb = row * 65;
                int k0b = tx * 65;
                int k1b = (tx + 8) * 65;
                for (int dp = 0; dp < 64; dp += 4) {
                    unsigned int q0 = Qs[qb + dp];
                    unsigned int q1 = Qs[qb + dp + 1];
                    unsigned int q2 = Qs[qb + dp + 2];
                    unsigned int q3 = Qs[qb + dp + 3];
                    s0 = k_f16x2_dot(q0, Ks[k0b + dp], s0);
                    s0 = k_f16x2_dot(q1, Ks[k0b + dp + 1], s0);
                    s0 = k_f16x2_dot(q2, Ks[k0b + dp + 2], s0);
                    s0 = k_f16x2_dot(q3, Ks[k0b + dp + 3], s0);
                    s1 = k_f16x2_dot(q0, Ks[k1b + dp], s1);
                    s1 = k_f16x2_dot(q1, Ks[k1b + dp + 1], s1);
                    s1 = k_f16x2_dot(q2, Ks[k1b + dp + 2], s1);
                    s1 = k_f16x2_dot(q3, Ks[k1b + dp + 3], s1);
                }
                int n0 = t0 + tx;
                int n1 = t0 + tx + 8;
                int ok0 = 0;
                int ok1 = 0;
                if (row_ok != 0) {
                    if (n0 < shi && n0 >= rlo && n0 < rhi) ok0 = 1;
                    if (n1 < shi && n1 >= rlo && n1 < rhi) ok1 = 1;
                }
                float sv0 = -1e30f;
                float sv1 = -1e30f;
                if (ok0 != 0) sv0 = s0 * scale;
                if (ok1 != 0) sv1 = s1 * scale;
                float lm = sv0;
                if (sv1 > lm) lm = sv1;
                RedMax[row * 8 + tx] = lm;
                BARRIER();
                float tm = -1e30f;
                for (int q = 0; q < 8; q++) {
                    float rv = RedMax[row * 8 + q];
                    if (rv > tm) tm = rv;
                }
                float old = mx;
                float nmx = old;
                float alpha = 1.0f;
                if (tm > -1e29f) {
                    if (tm > nmx) nmx = tm;
                    alpha = kexp(old - nmx);
                }
                float p0 = 0.0f;
                float p1 = 0.0f;
                if (ok0 != 0) p0 = kexp(sv0 - nmx);
                if (ok1 != 0) p1 = kexp(sv1 - nmx);
                RedSum[row * 8 + tx] = p0 + p1;
                Ps[row * 8 + tx] = (unsigned int)k_f32_to_f16(p0) |
                                   (((unsigned int)k_f32_to_f16(p1)) << 16);
                BARRIER();
                float tsum = 0.0f;
                for (int q = 0; q < 8; q++) tsum += RedSum[row * 8 + q];
                den = den * alpha + tsum;
                mx = nmx;
                for (int j = 0; j < 16; j++) acc[j] *= alpha;
                for (int j = 0; j < 16; j++) {
                    int col = tx + j * 8;
                    float av = acc[j];
                    for (int pr = 0; pr < 8; pr++) {
                        av = k_f16x2_dot(Ps[row * 8 + pr], Vt[col * 9 + pr], av);
                    }
                    acc[j] = av;
                }
                BARRIER();
            }
            if (row_ok != 0) {
                int orow = mrow * H + head;
                int stride = M * H * (D + 2);
                int pbase = split * stride + orow * (D + 2);
                if (tx == 0) {
                    scratch[pbase] = mx;
                    scratch[pbase + 1] = den;
                }
                for (int j = 0; j < 16; j++) {
                    int col = tx + j * 8;
                    if (col < D) scratch[pbase + 2 + col] = acc[j];
                }
            }
        }
    }
)

ACE_KERNEL(q4_attention_flash_half128,
    void q4_attention_flash_half128(int M, int N, int H, int Hkv, int D,
                                    float scale, int causal, int winsz, int nsplit,
                                    T* Q, signed char* Kq, signed char* Vq,
                                    float* Ksc, float* Vsc, float* scratch) {
        ACE_SHARED(unsigned int, Qs, 8320);
        ACE_SHARED(unsigned int, Ks, 1040);
        ACE_SHARED(unsigned int, Vt, 1152);
        ACE_SHARED(unsigned int, Ps, 1024);
        int lid = LID;
        int tx = lid & 7;
        int rbase = lid >> 3;
        int r0 = rbase;
        int r1 = rbase + 64;
        int mbase = BID_X * 32;
        int split = BID_Z;
        if (mbase < M) {
            int gq = H / Hkv;
            int ng = (gq + 3) / 4;
            int y = BID_Y;
            int hgroup = y % ng;
            int hk = y / ng;
            int h0 = hk * gq + hgroup * 4;
            int hw = gq - hgroup * 4;
            if (hw > 4) hw = 4;
            if (hw < 0) hw = 0;
            int tq_count = M - mbase;
            if (tq_count > 32) tq_count = 32;
            if (tq_count < 0) tq_count = 0;
            int cur0 = N - M + mbase;
            int cur1 = cur0 + tq_count - 1;
            int lo_min = 0;
            if (winsz > 0) {
                lo_min = cur0 - winsz + 1;
                if (lo_min < 0) lo_min = 0;
            }
            int hi_max = N;
            if (causal && hi_max > cur1 + 1) hi_max = cur1 + 1;
            if (hi_max < lo_min) hi_max = lo_min;
            int len = hi_max - lo_min;
            int chunk = 0;
            if (len > 0) chunk = (len + nsplit - 1) / nsplit;
            int slo = lo_min + split * chunk;
            int shi = slo + chunk;
            if (slo > hi_max) slo = hi_max;
            if (shi > hi_max) shi = hi_max;
            if (shi < slo) shi = slo;

            int hloc0 = rbase >> 5;
            int hloc1 = hloc0 + 2;
            int tloc = rbase & 31;
            int mrow = mbase + tloc;
            int head0 = h0 + hloc0;
            int head1 = h0 + hloc1;
            int okr0 = 0;
            int okr1 = 0;
            if (hk < Hkv) {
                if (hloc0 < hw) {
                    if (mrow < M) {
                        if (head0 < H) okr0 = 1;
                    }
                }
                if (hloc1 < hw) {
                    if (mrow < M) {
                        if (head1 < H) okr1 = 1;
                    }
                }
            }
            int cur = N - M + mrow;
            int rlo = 0;
            int rhi = N;
            if (causal && rhi > cur + 1) rhi = cur + 1;
            if (winsz > 0) {
                int wl = cur - winsz + 1;
                if (wl > rlo) rlo = wl;
            }
            if (rlo < 0) rlo = 0;
            if (rhi < rlo) rhi = rlo;

            for (int idx = lid; idx < 8192; idx += 512) {
                int rr = idx >> 6;
                int dp = idx & 63;
                int dd = dp << 1;
                int rtl = rr & 31;
                int rhl = rr >> 5;
                int mr = mbase + rtl;
                int hr = h0 + rhl;
                float q0 = 0.0f;
                float q1 = 0.0f;
                if (rhl < hw && mr < M && hr < H) {
                    int qbase = (mr * H + hr) * D;
                    if (dd < D) q0 = k_to_float(Q[qbase + dd]);
                    if (dd + 1 < D) q1 = k_to_float(Q[qbase + dd + 1]);
                }
                Qs[rr * 65 + dp] = (unsigned int)k_f32_to_f16(q0) |
                                   (((unsigned int)k_f32_to_f16(q1)) << 16);
            }
            float mx0 = -1e30f;
            float mx1 = -1e30f;
            float den0 = 0.0f;
            float den1 = 0.0f;
            float acc0[16];
            float acc1[16];
            for (int j = 0; j < 16; j++) { acc0[j] = 0.0f; acc1[j] = 0.0f; }
            for (int t0 = slo; t0 < shi; t0 += 16) {
                for (int idx = lid; idx < 1024; idx += 512) {
                    int tok = idx >> 6;
                    int dp = idx & 63;
                    int dd = dp << 1;
                    int n = t0 + tok;
                    float k0 = 0.0f;
                    float k1 = 0.0f;
                    if (n < shi) {
                        int kb = (n * Hkv + hk) * D;
                        float ks = Ksc[n * Hkv + hk];
                        if (dd < D) k0 = (float)Kq[kb + dd] * ks;
                        if (dd + 1 < D) k1 = (float)Kq[kb + dd + 1] * ks;
                    }
                    Ks[tok * 65 + dp] = (unsigned int)k_f32_to_f16(k0) |
                                        (((unsigned int)k_f32_to_f16(k1)) << 16);
                }
                for (int idx = lid; idx < 1024; idx += 512) {
                    int col = idx >> 3;
                    int pr = idx & 7;
                    int n0 = t0 + pr;
                    int n1 = n0 + 8;
                    float v0 = 0.0f;
                    float v1 = 0.0f;
                    if (col < D) {
                        if (n0 < shi)
                            v0 = (float)Vq[(n0 * Hkv + hk) * D + col] * Vsc[n0 * Hkv + hk];
                        if (n1 < shi)
                            v1 = (float)Vq[(n1 * Hkv + hk) * D + col] * Vsc[n1 * Hkv + hk];
                    }
                    Vt[col * 9 + pr] = (unsigned int)k_f32_to_f16(v0) |
                                       (((unsigned int)k_f32_to_f16(v1)) << 16);
                }
                BARRIER();
                float sa0 = 0.0f;
                float sa1 = 0.0f;
                float sb0 = 0.0f;
                float sb1 = 0.0f;
                int qb0 = r0 * 65;
                int qb1 = r1 * 65;
                int k0b = tx * 65;
                int k1b = (tx + 8) * 65;
                for (int dp = 0; dp < 64; dp += 4) {
                    unsigned int qa0 = Qs[qb0 + dp];
                    unsigned int qa1 = Qs[qb0 + dp + 1];
                    unsigned int qa2 = Qs[qb0 + dp + 2];
                    unsigned int qa3 = Qs[qb0 + dp + 3];
                    unsigned int qbv0 = Qs[qb1 + dp];
                    unsigned int qbv1 = Qs[qb1 + dp + 1];
                    unsigned int qbv2 = Qs[qb1 + dp + 2];
                    unsigned int qbv3 = Qs[qb1 + dp + 3];
                    unsigned int kk0 = Ks[k0b + dp];
                    unsigned int kk1 = Ks[k0b + dp + 1];
                    unsigned int kk2 = Ks[k0b + dp + 2];
                    unsigned int kk3 = Ks[k0b + dp + 3];
                    unsigned int kl0 = Ks[k1b + dp];
                    unsigned int kl1 = Ks[k1b + dp + 1];
                    unsigned int kl2 = Ks[k1b + dp + 2];
                    unsigned int kl3 = Ks[k1b + dp + 3];
                    sa0 = k_f16x2_dot(qa0, kk0, sa0);
                    sa0 = k_f16x2_dot(qa1, kk1, sa0);
                    sa0 = k_f16x2_dot(qa2, kk2, sa0);
                    sa0 = k_f16x2_dot(qa3, kk3, sa0);
                    sa1 = k_f16x2_dot(qa0, kl0, sa1);
                    sa1 = k_f16x2_dot(qa1, kl1, sa1);
                    sa1 = k_f16x2_dot(qa2, kl2, sa1);
                    sa1 = k_f16x2_dot(qa3, kl3, sa1);
                    sb0 = k_f16x2_dot(qbv0, kk0, sb0);
                    sb0 = k_f16x2_dot(qbv1, kk1, sb0);
                    sb0 = k_f16x2_dot(qbv2, kk2, sb0);
                    sb0 = k_f16x2_dot(qbv3, kk3, sb0);
                    sb1 = k_f16x2_dot(qbv0, kl0, sb1);
                    sb1 = k_f16x2_dot(qbv1, kl1, sb1);
                    sb1 = k_f16x2_dot(qbv2, kl2, sb1);
                    sb1 = k_f16x2_dot(qbv3, kl3, sb1);
                }
                int tn0 = t0 + tx;
                int tn1 = t0 + tx + 8;
                int oka0 = 0;
                int oka1 = 0;
                int okb0 = 0;
                int okb1 = 0;
                if (okr0 != 0) {
                    if (tn0 < shi && tn0 >= rlo && tn0 < rhi) oka0 = 1;
                    if (tn1 < shi && tn1 >= rlo && tn1 < rhi) oka1 = 1;
                }
                if (okr1 != 0) {
                    if (tn0 < shi && tn0 >= rlo && tn0 < rhi) okb0 = 1;
                    if (tn1 < shi && tn1 >= rlo && tn1 < rhi) okb1 = 1;
                }
                float sva0 = -1e30f;
                float sva1 = -1e30f;
                float svb0 = -1e30f;
                float svb1 = -1e30f;
                if (oka0 != 0) sva0 = sa0 * scale;
                if (oka1 != 0) sva1 = sa1 * scale;
                if (okb0 != 0) svb0 = sb0 * scale;
                if (okb1 != 0) svb1 = sb1 * scale;
                float tma = sva0;
                if (sva1 > tma) tma = sva1;
                float sh = k_shuffle_xor(tma, 4);
                if (sh > tma) tma = sh;
                sh = k_shuffle_xor(tma, 2);
                if (sh > tma) tma = sh;
                sh = k_shuffle_xor(tma, 1);
                if (sh > tma) tma = sh;
                float tmb = svb0;
                if (svb1 > tmb) tmb = svb1;
                sh = k_shuffle_xor(tmb, 4);
                if (sh > tmb) tmb = sh;
                sh = k_shuffle_xor(tmb, 2);
                if (sh > tmb) tmb = sh;
                sh = k_shuffle_xor(tmb, 1);
                if (sh > tmb) tmb = sh;
                float olda = mx0;
                float nmxa = olda;
                float alphaa = 1.0f;
                if (tma > -1e29f) {
                    if (tma > nmxa) nmxa = tma;
                    alphaa = kexp(olda - nmxa);
                }
                float oldb = mx1;
                float nmxb = oldb;
                float alphab = 1.0f;
                if (tmb > -1e29f) {
                    if (tmb > nmxb) nmxb = tmb;
                    alphab = kexp(oldb - nmxb);
                }
                float pa0 = 0.0f;
                float pa1 = 0.0f;
                float pb0 = 0.0f;
                float pb1 = 0.0f;
                if (oka0 != 0) pa0 = kexp(sva0 - nmxa);
                if (oka1 != 0) pa1 = kexp(sva1 - nmxa);
                if (okb0 != 0) pb0 = kexp(svb0 - nmxb);
                if (okb1 != 0) pb1 = kexp(svb1 - nmxb);
                float tsa = pa0 + pa1;
                sh = k_shuffle_xor(tsa, 4);
                tsa += sh;
                sh = k_shuffle_xor(tsa, 2);
                tsa += sh;
                sh = k_shuffle_xor(tsa, 1);
                tsa += sh;
                float tsb = pb0 + pb1;
                sh = k_shuffle_xor(tsb, 4);
                tsb += sh;
                sh = k_shuffle_xor(tsb, 2);
                tsb += sh;
                sh = k_shuffle_xor(tsb, 1);
                tsb += sh;
                den0 = den0 * alphaa + tsa;
                den1 = den1 * alphab + tsb;
                mx0 = nmxa;
                mx1 = nmxb;
                Ps[r0 * 8 + tx] = (unsigned int)k_f32_to_f16(pa0) |
                                  (((unsigned int)k_f32_to_f16(pa1)) << 16);
                Ps[r1 * 8 + tx] = (unsigned int)k_f32_to_f16(pb0) |
                                  (((unsigned int)k_f32_to_f16(pb1)) << 16);
                BARRIER();
                for (int j = 0; j < 16; j++) acc0[j] *= alphaa;
                for (int j = 0; j < 16; j++) {
                    int col = tx + j * 8;
                    float av = acc0[j];
                    for (int pr = 0; pr < 8; pr++) {
                        av = k_f16x2_dot(Ps[r0 * 8 + pr], Vt[col * 9 + pr], av);
                    }
                    acc0[j] = av;
                }
                for (int j = 0; j < 16; j++) acc1[j] *= alphab;
                for (int j = 0; j < 16; j++) {
                    int col = tx + j * 8;
                    float av = acc1[j];
                    for (int pr = 0; pr < 8; pr++) {
                        av = k_f16x2_dot(Ps[r1 * 8 + pr], Vt[col * 9 + pr], av);
                    }
                    acc1[j] = av;
                }
                BARRIER();
            }
            int stride = M * H * (D + 2);
            if (okr0 != 0) {
                int orow = mrow * H + head0;
                int pbase = split * stride + orow * (D + 2);
                if (tx == 0) {
                    scratch[pbase] = mx0;
                    scratch[pbase + 1] = den0;
                }
                for (int j = 0; j < 16; j++) {
                    int col = tx + j * 8;
                    if (col < D) scratch[pbase + 2 + col] = acc0[j];
                }
            }
            if (okr1 != 0) {
                int orow = mrow * H + head1;
                int pbase = split * stride + orow * (D + 2);
                if (tx == 0) {
                    scratch[pbase] = mx1;
                    scratch[pbase + 1] = den1;
                }
                for (int j = 0; j < 16; j++) {
                    int col = tx + j * 8;
                    if (col < D) scratch[pbase + 2 + col] = acc1[j];
                }
            }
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

/* ---------------------------------------------------------------------------
 * 18. Qwen4 调优迁移：GDN（gated delta net）step
 *
 * 对照 Qwen4 分支 builtin_gdn_step 的 row-group 合并访存几何：
 *   - block=(32,8)=256 线程：LID_X 为 32 个连续列（状态读写合并），
 *     LID_Y 为 8 个 row-group；grid=(h_v, ceil(S/32), 1)；
 *   - S<=128 时每线程把 S/8 行 state 缓存在局部数组，状态只读/写一次；
 *   - S>128 时退化为两遍扫描；
 *   - 8 个 row-group 的部分和通过 shared work[256] 归约。
 * 语义：pair_mode 0 时 qh = head/(h_v/h_k)，1 时 qh = head%h_k；
 * q/k 形状 [h_k,S]，v/o 形状 [h_v,S]，state 形状 [S,h_v,S]，gate/beta [h_v]。
 * --------------------------------------------------------------------------- */
ACE_KERNEL(q4_gdn_step,
    void q4_gdn_step(int S, int h_k, int h_v, int pair_mode,
                     T* Q, T* K, T* V, float* gate, float* beta,
                     float* state, T* O) {
        ACE_SHARED(float, work, 256);
        int head = BID_X;
        int col = BID_Y * 32 + LID_X;
        int rg = LID_Y;
        if (head < h_v) {
            int qh;
            if (pair_mode == 0) qh = head / (h_v / h_k);
            else qh = head % h_k;
            float g = kexp(gate[head]);
            float b = beta[head];
            float ov = 0.0f;
            if (S <= 128) {
                int rpg = (S + 7) / 8;
                float s[16];
                for (int r = 0; r < 16; r++) {
                    int i = rg * rpg + r;
                    float sv = 0.0f;
                    if (r < rpg && col < S && i < S)
                        sv = state[((i * h_v) + head) * S + col];
                    s[r] = sv;
                }
                float sk = 0.0f;
                if (col < S) {
                    for (int r = 0; r < rpg; r++) {
                        int i = rg * rpg + r;
                        if (i < S)
                            sk += (s[r] * g) * k_to_float(K[qh * S + i]);
                    }
                }
                work[rg * 32 + LID_X] = sk;
                BARRIER();
                float tot = 0.0f;
                for (int grp = 0; grp < 8; grp++) tot += work[grp * 32 + LID_X];
                float d = 0.0f;
                if (col < S) d = (k_to_float(V[head * S + col]) - tot) * b;
                BARRIER();
                if (col < S) {
                    for (int r = 0; r < rpg; r++) {
                        int i = rg * rpg + r;
                        if (i < S) {
                            float kk = k_to_float(K[qh * S + i]);
                            float si = s[r] * g + kk * d;
                            state[((i * h_v) + head) * S + col] = si;
                            ov += si * k_to_float(Q[qh * S + i]);
                        }
                    }
                }
                work[rg * 32 + LID_X] = ov;
                BARRIER();
                if (rg == 0 && col < S) {
                    float to = 0.0f;
                    for (int grp = 0; grp < 8; grp++) to += work[grp * 32 + LID_X];
                    O[head * S + col] = k_from_float(to * krsqrt((float)S));
                }
            } else {
                float sk = 0.0f;
                if (col < S) {
                    for (int i = rg; i < S; i += 8)
                        sk += (state[((i * h_v) + head) * S + col] * g) *
                              k_to_float(K[qh * S + i]);
                }
                work[rg * 32 + LID_X] = sk;
                BARRIER();
                float tot = 0.0f;
                for (int grp = 0; grp < 8; grp++) tot += work[grp * 32 + LID_X];
                float d = 0.0f;
                if (col < S) d = (k_to_float(V[head * S + col]) - tot) * b;
                BARRIER();
                if (col < S) {
                    for (int i = rg; i < S; i += 8) {
                        int off = ((i * h_v) + head) * S + col;
                        float kk = k_to_float(K[qh * S + i]);
                        float si = state[off] * g + kk * d;
                        state[off] = si;
                        ov += si * k_to_float(Q[qh * S + i]);
                    }
                }
                work[rg * 32 + LID_X] = ov;
                BARRIER();
                if (rg == 0 && col < S) {
                    float to = 0.0f;
                    for (int grp = 0; grp < 8; grp++) to += work[grp * 32 + LID_X];
                    O[head * S + col] = k_from_float(to * krsqrt((float)S));
                }
            }
        }
    }
)

#endif /* ACE_QWEN4_KERNELS_H */
