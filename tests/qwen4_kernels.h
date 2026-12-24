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
            float w = k_warp_reduce_sum(v);
            int ws = k_wave_size();
            int lane = LID % ws;
            int wid = LID / ws;
            if (lane == 0) work[wid] = w;
            BARRIER();
            if (LID == 0) {
                int nw = BSIZE / ws;
                float t = 0.0f;
                for (int i = 0; i < nw; i++) t += work[i];
                y[row] = k_from_float(t);
            }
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

#endif /* ACE_QWEN4_KERNELS_H */
