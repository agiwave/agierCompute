/**
 * @file ace_llm.h
 * @brief AgierCompute 可复用 LLM 算子头文件（Qwen4 类模型常用算子）
 *
 * 设计原则：
 *   - 一份源码五端通用：算子内核用可移植 DSL（ACE_KERNEL）编写，CPU/CUDA/HIP/
 *     OpenCL/Vulkan 自动生成各自实现，调用方不需要区分设备。
 *   - 重度计算复用后端内置内核（builtin_gemv / builtin_gemm / builtin_attention /
 *     builtin_topk_softmax / builtin_moe_*），这里只提供可组合的 host 侧封装。
 *   - 需要 C++ 编译单元（ACE_KERNEL 的 CPU 参考实现使用 C++ 模板）。
 *
 * 提供内容：
 *   可移植算子内核 + 内联启动封装：
 *     ace_llm_rmsnorm       RMSNorm：rows 行 x[rows,dim] * weight[dim] -> out
 *     ace_llm_residual_add  out = a + b（逐元素）
 *     ace_llm_swiglu        out = silu(gate) * up（逐元素）
 *     ace_llm_softmax       行 softmax：x[rows,dim] -> out[rows,dim]
 *     ace_llm_rope          RoPE（mode 0 交错对 / mode 1 半切分），cos/sin 表 [rows,D/2]
 *     ace_llm_embedding     按 token id 取 embedding 行
 *     ace_llm_quantize_q8   行/32 元素块对称 int8 量化（激活 -> xq + xsc）
 *     ace_llm_kv_quantize   int8 KV cache 量化（per (token,head) 缩放，供 builtin_attention）
 *   组合封装：
 *     ace_llm_moe_ffn_i8    MoE 专家 FFN 全链路（topk -> route -> tile_alloc -> gather ->
 *                           gate/up 分组 INT8 GEMM -> SwiGLU -> down 分组 INT8 GEMM -> combine）
 *
 * 量化布局（与 builtin_gemm / builtin_moe_gemm 的 Q8_PACKED 格式一致）：
 *   - Q8_PACKED 权重：每行 kw=(K+3)/4 个 unsigned int，每字 4 个 int8（小端）；
 *   - 缩放 sc：每行 scw=(K+31)/32 个 float，每 32 个 K 元素一个缩放；
 *   - MoE 权重按专家堆叠：w 为 [E, N, kw]，sc 为 [E, N, scw]。
 */
#ifndef ACE_LLM_H
#define ACE_LLM_H

#include "ace.h"

#ifdef __cplusplus

/* ============================================================================
 * 可移植算子内核
 * ============================================================================ */

/* RMSNorm：每行独立（一工作项一行）。
 *
 * 这是可移植回退实现：decode 时 rows=1，整行的两遍循环只有一个线程跑。
 * MI50 实测 2048 维一次 754 us（每 token 97 次 = 73 ms，占总 118 ms 的 62%），
 * 因为单 lane 循环里每次加载都等满内存延迟。HIP/CUDA 后端注册了同名内置内核
 * （src/builtin_rtc_src.h 的 ACE_BUILTIN_RMSNORM_SRC，一个线程块一行、块内
 * 归约），经 ace_engine_try_builtin 优先命中；CPU/OpenCL/Vulkan 走这份源码。 */
ACE_KERNEL(ace_llm_rmsnorm,
    void ace_llm_rmsnorm(int rows, int dim, float eps, T* x, T* weight, T* out) {
        int row = GID;
        if (row < rows) {
            int base = row * dim;
            float sum = 0.0f;
            for (int j = 0; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                sum += v * v;
            }
            float inv = krsqrt(sum / (float)dim + eps);
            for (int j = 0; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                float w = k_to_float(weight[j]);
                out[base + j] = k_from_float(v * inv * w);
            }
        }
    }
)

/* 残差相加：out[i] = a[i] + b[i]。 */
ACE_KERNEL(ace_llm_residual_add,
    void ace_llm_residual_add(int n, T* a, T* b, T* out) {
        int i = GID;
        if (i < n) {
            out[i] = k_from_float(k_to_float(a[i]) + k_to_float(b[i]));
        }
    }
)

/* SwiGLU：out[i] = silu(gate[i]) * up[i]，silu(x) = x / (1 + exp(-x))。 */
ACE_KERNEL(ace_llm_swiglu,
    void ace_llm_swiglu(int n, T* gate, T* up, T* out) {
        int i = GID;
        if (i < n) {
            float g = k_to_float(gate[i]);
            float u = k_to_float(up[i]);
            float silu = g / (1.0f + kexp(-g));
            out[i] = k_from_float(silu * u);
        }
    }
)

/* 行 softmax（一工作项一行，数值稳定）。 */
ACE_KERNEL(ace_llm_softmax,
    void ace_llm_softmax(int rows, int dim, T* x, T* out) {
        int row = GID;
        if (row < rows) {
            int base = row * dim;
            float maxv = k_to_float(x[base]);
            for (int j = 1; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                maxv = kmax(maxv, v);
            }
            float sum = 0.0f;
            for (int j = 0; j < dim; j++) {
                sum += kexp(k_to_float(x[base + j]) - maxv);
            }
            float inv = 1.0f / sum;
            for (int j = 0; j < dim; j++) {
                out[base + j] = k_from_float(kexp(k_to_float(x[base + j]) - maxv) * inv);
            }
        }
    }
)

/* RoPE：cos/sin 表布局 [rows, D/2]（每行一对旋转参数）。
 *   mode 0 = 交错对（Qwen/HF：维 2i 与 2i+1）；
 *   mode 1 = 半切分（LLaMA：维 i 与 i + D/2）。 */
ACE_KERNEL(ace_llm_rope,
    void ace_llm_rope(int rows, int D, int mode, T* X, float* costab, float* sintab, T* Y) {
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
            Y[a] = k_from_float(va * c - vb * s);
            Y[b] = k_from_float(va * s + vb * c);
        }
    }
)

/* Embedding 查表：out[t, d] = table[tokens[t], d]。 */
ACE_KERNEL(ace_llm_embedding,
    void ace_llm_embedding(int n_tokens, int dim, int* tokens, T* table, T* out) {
        int idx = GID;
        int total = n_tokens * dim;
        if (idx < total) {
            int t = idx / dim;
            int d = idx - t * dim;
            int tid = tokens[t];
            out[idx] = table[tid * dim + d];
        }
    }
)

/* 对称 int8 量化（每 32 个 K 元素一个 float 缩放）：
 *   scale = amax / 127（amax=0 时 scale=1，量化值 0）；
 *   q = clamp(round(x / scale), -127, 127)。
 *   一工作项处理一个 (row, 32 元素块)；xq[rows, K] int8，xsc[rows, scw] float。 */
ACE_KERNEL(ace_llm_quantize_q8,
    void ace_llm_quantize_q8(int rows, int K, T* x, signed char* xq, float* xsc) {
        int idx = GID;
        int scw = (K + 31) / 32;
        int total = rows * scw;
        if (idx < total) {
            int row = idx / scw;
            int kb = idx - row * scw;
            int k0 = kb * 32;
            int k1 = k0 + 32;
            if (k1 > K) k1 = K;
            int base = row * K;
            float amax = 0.0f;
            for (int k = k0; k < k1; k++) {
                float v = k_to_float(x[base + k]);
                float av = v < 0.0f ? -v : v;
                amax = kmax(amax, av);
            }
            float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            float inv = 1.0f / scale;
            xsc[idx] = scale;
            for (int k = k0; k < k1; k++) {
                float v = k_to_float(x[base + k]) * inv;
                int q = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                xq[base + k] = (signed char)q;
            }
        }
    }
)

/* int8 KV cache 量化（供 builtin_attention 的 int8 KV 布局）：
 *   K/V 布局 [N, H, D]；对每个 (token, head) 的 D 个元素做对称 int8 量化，
 *   缩放写入 Ksc/Vsc[N, H]；Kq/Vq[N, H, D] 为 signed char。 */
ACE_KERNEL(ace_llm_kv_quantize,
    void ace_llm_kv_quantize(int N, int H, int D, T* K, T* V,
                             signed char* Kq, signed char* Vq,
                             float* Ksc, float* Vsc) {
        int idx = GID;
        int total = N * H;
        if (idx < total) {
            int base = idx * D;
            float amax_k = 0.0f;
            float amax_v = 0.0f;
            for (int d = 0; d < D; d++) {
                float kv = k_to_float(K[base + d]);
                float vv = k_to_float(V[base + d]);
                float ak = kv < 0.0f ? -kv : kv;
                float av = vv < 0.0f ? -vv : vv;
                amax_k = kmax(amax_k, ak);
                amax_v = kmax(amax_v, av);
            }
            float sk = amax_k > 0.0f ? (amax_k / 127.0f) : 1.0f;
            float sv = amax_v > 0.0f ? (amax_v / 127.0f) : 1.0f;
            Ksc[idx] = sk;
            Vsc[idx] = sv;
            float ik = 1.0f / sk;
            float iv = 1.0f / sv;
            for (int d = 0; d < D; d++) {
                float kv = k_to_float(K[base + d]) * ik;
                float vv = k_to_float(V[base + d]) * iv;
                int qk = (int)(kv >= 0.0f ? (kv + 0.5f) : (kv - 0.5f));
                int qv = (int)(vv >= 0.0f ? (vv + 0.5f) : (vv - 0.5f));
                if (qk > 127) qk = 127;
                if (qk < -127) qk = -127;
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                Kq[base + d] = (signed char)qk;
                Vq[base + d] = (signed char)qv;
            }
        }
    }
)

/* 残差 + RMSNorm 融合：out_res = a + b + (c ? c : 0)，
 * out_norm = rmsnorm(out_res) * weight。decode 里 "x += mixer(xn)" 紧跟
 * "xn = rmsnorm(x)" 是固定配对，两次发射各自只有 4 KB 数据，融合后省掉一次
 * 发射与一次整行读写（MI50：2.3 + 4.0 us -> 4.3 us）。
 * c / out_res / out_norm 任一可传 NULL（NULL 表示不参与 / 不写）。 */
ACE_KERNEL(ace_llm_resid_rmsnorm,
    void ace_llm_resid_rmsnorm(int rows, int dim, float eps, T* a, T* b, T* c,
                               T* weight, T* out_res, T* out_norm) {
        int row = GID;
        if (row < rows) {
            int base = row * dim;
            float sum = 0.0f;
            for (int j = 0; j < dim; j++) {
                float v = k_to_float(a[base + j]) + k_to_float(b[base + j]);
                if (c) v += k_to_float(c[base + j]);
                if (out_res) out_res[base + j] = k_from_float(v);
                sum += v * v;
            }
            if (out_norm) {
                float inv = krsqrt(sum / (float)dim + eps);
                for (int j = 0; j < dim; j++) {
                    float v = k_to_float(a[base + j]) + k_to_float(b[base + j]);
                    if (c) v += k_to_float(c[base + j]);
                    out_norm[base + j] = k_from_float(v * inv * k_to_float(weight[j]));
                }
            }
        }
    }
)

/* ============================================================================
 * Host 内联封装（参数/启动配置固定，调用方无需手写 args/sizes）
 * ============================================================================ */

/* 宿主按"一行一个工作项"启动可移植路径；GPU 后端的同名内置内核自己算几何。 */
static inline ace_error_t ace_llm_rmsnorm(ace_device_t dev, ace_dtype_t dtype,
                                          int rows, int dim, float eps,
                                          ace_buffer_t x, ace_buffer_t weight,
                                          ace_buffer_t out) {
    int arows = rows, adim = dim;
    float aeps = eps;
    void* args[] = {&arows, &adim, &aeps, x, weight, out};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(float), 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_rmsnorm(), dtype,
                             (size_t)rows, args, sizes, 6);
}

static inline ace_error_t ace_llm_resid_rmsnorm(ace_device_t dev, ace_dtype_t dtype,
                                                int rows, int dim, float eps,
                                                ace_buffer_t a, ace_buffer_t b,
                                                ace_buffer_t c, ace_buffer_t weight,
                                                ace_buffer_t out_res,
                                                ace_buffer_t out_norm) {
    int arows = rows, adim = dim;
    float aeps = eps;
    void* args[] = {&arows, &adim, &aeps, a, b, c, weight, out_res, out_norm};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(float), 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_resid_rmsnorm(), dtype,
                             (size_t)rows, args, sizes, 9);
}

static inline ace_error_t ace_llm_residual_add(ace_device_t dev, ace_dtype_t dtype,
                                               int n, ace_buffer_t a, ace_buffer_t b,
                                               ace_buffer_t out) {
    int an = n;
    void* args[] = {&an, a, b, out};
    int sizes[] = {sizeof(int), 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_residual_add(), dtype,
                             (size_t)n, args, sizes, 4);
}

static inline ace_error_t ace_llm_swiglu(ace_device_t dev, ace_dtype_t dtype,
                                         int n, ace_buffer_t gate, ace_buffer_t up,
                                         ace_buffer_t out) {
    int an = n;
    void* args[] = {&an, gate, up, out};
    int sizes[] = {sizeof(int), 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_swiglu(), dtype,
                             (size_t)n, args, sizes, 4);
}

static inline ace_error_t ace_llm_softmax(ace_device_t dev, ace_dtype_t dtype,
                                          int rows, int dim, ace_buffer_t x,
                                          ace_buffer_t out) {
    int arows = rows, adim = dim;
    void* args[] = {&arows, &adim, x, out};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_softmax(), dtype,
                             (size_t)rows, args, sizes, 4);
}

static inline ace_error_t ace_llm_rope(ace_device_t dev, ace_dtype_t dtype,
                                       int rows, int D, int mode,
                                       ace_buffer_t x, ace_buffer_t costab,
                                       ace_buffer_t sintab, ace_buffer_t y) {
    int arows = rows, aD = D, amode = mode;
    void* args[] = {&arows, &aD, &amode, x, costab, sintab, y};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_rope(), dtype,
                             (size_t)rows * (size_t)(D / 2), args, sizes, 7);
}

static inline ace_error_t ace_llm_embedding(ace_device_t dev, ace_dtype_t dtype,
                                            int n_tokens, int dim,
                                            ace_buffer_t tokens, ace_buffer_t table,
                                            ace_buffer_t out) {
    int an = n_tokens, adim = dim;
    void* args[] = {&an, &adim, tokens, table, out};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_embedding(), dtype,
                             (size_t)n_tokens * (size_t)dim, args, sizes, 5);
}

/* 量化激活到 Q8：x[rows, K]（dtype 类型）-> xq[rows, K] int8 + xsc[rows, (K+31)/32] float。 */
static inline ace_error_t ace_llm_quantize_q8(ace_device_t dev, ace_dtype_t dtype,
                                              int rows, int K, ace_buffer_t x,
                                              ace_buffer_t xq, ace_buffer_t xsc) {
    int arows = rows, aK = K;
    void* args[] = {&arows, &aK, x, xq, xsc};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0};
    int scw = (K + 31) / 32;
    return ace_kernel_invoke(dev, _ace_get_ace_llm_quantize_q8(), dtype,
                             (size_t)rows * (size_t)scw, args, sizes, 5);
}

/* 量化 KV cache：K/V[N, H, D] -> Kq/Vq int8 + Ksc/Vsc[N, H] float。 */
static inline ace_error_t ace_llm_kv_quantize(ace_device_t dev, ace_dtype_t dtype,
                                              int N, int H, int D,
                                              ace_buffer_t K, ace_buffer_t V,
                                              ace_buffer_t Kq, ace_buffer_t Vq,
                                              ace_buffer_t Ksc, ace_buffer_t Vsc) {
    int aN = N, aH = H, aD = D;
    void* args[] = {&aN, &aH, &aD, K, V, Kq, Vq, Ksc, Vsc};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_kv_quantize(), dtype,
                             (size_t)N * (size_t)H, args, sizes, 9);
}

/* ============================================================================
 * 稠密 SwiGLU FFN（单专家，decode 用）：
 *   x[H] --gate/up (Q8_PACKED)--> [I] --swiglu--> [I] --down--> out[H]
 *
 * 为什么需要：`ace_llm_moe_ffn_i8` 一条链要 9 次内核启动（topk_softmax ->
 * route -> tile_alloc -> gather -> gate/up grouped GEMM -> swiglu ->
 * down grouped GEMM -> combine），其中 4 个只是搬 8/256 个元素。T=1 时这条链
 * 在 MI50 上一层 460 us，而 E=1 的"共享专家"本质就是这条稠密链路（4 次启动，
 * 实测 61 us）。MoE 的共享专家、以及任何单专家 FFN 都应该走这里。
 *
 * 只做 T=1（decode）：权重布局与 ace_llm_moe_ffn_i8 的 Q8_PACKED 完全一致，
 * gate/up 是调用方给的 I 元素暂存（本头不分配缓冲区）。
 * ============================================================================ */
static inline ace_error_t ace_llm_ffn_i8(ace_device_t dev, ace_dtype_t dtype,
                                         int H, int I, ace_buffer_t x,
                                         ace_buffer_t gate_w, ace_buffer_t gate_sc,
                                         ace_buffer_t up_w, ace_buffer_t up_sc,
                                         ace_buffer_t down_w, ace_buffer_t down_sc,
                                         ace_buffer_t gate, ace_buffer_t up,
                                         ace_buffer_t out) {
    if (!dev || H <= 0 || I <= 0) return ACE_ERROR_INVALID;
    ace_error_t rc = ace_builtin_gemv(dev, dtype, ACE_DTYPE_Q8_PACKED, x, gate_w, gate_sc,
                                      gate, I, H);
    if (rc != ACE_OK) return rc;
    rc = ace_builtin_gemv(dev, dtype, ACE_DTYPE_Q8_PACKED, x, up_w, up_sc, up, I, H);
    if (rc != ACE_OK) return rc;
    rc = ace_llm_swiglu(dev, dtype, I, gate, up, gate);   /* 原地：out[i] 只依赖 gate[i] */
    if (rc != ACE_OK) return rc;
    return ace_builtin_gemv(dev, dtype, ACE_DTYPE_Q8_PACKED, gate, down_w, down_sc, out, H, I);
}

/* ============================================================================
 * MoE 专家 FFN 全链路（单次调用完成一个 MoE 层的前向）
 *
 *   x[T, H] --topk_softmax--> idx[T, K_top], weights[T, K_top]
 *            --route/tile_alloc--> offsets[E+1], slot_map[T*K_top], tile 列表
 *            --gather--> sorted_x[T*K_top, H]
 *            --moe_gemm(gate/up)--> sorted_gate/up[T*K_top, I]
 *            --swiglu--> sorted_act[T*K_top, I]
 *            --moe_gemm(down)--> sorted_y[T*K_top, H]
 *            --combine--> out[T, H]
 *
 * 权重布局：
 *   gate_w/up_w: [E, I, kwH]，gate_sc/up_sc: [E, I, scwH]（kwH=(H+3)/4, scwH=(H+31)/32）
 *   down_w:      [E, H, kwI]，down_sc:      [E, H, scwI]
 * 中间缓冲区在函数内部分配并释放（便于示例与中小批量；高吞吐场景可复用下层
 * builtin 自行预分配工作区）。要求 dtype ∈ {FLOAT32, FLOAT16, BFLOAT16}。
 * ============================================================================ */
static inline ace_error_t ace_llm_moe_ffn_i8(
    ace_device_t dev, ace_dtype_t dtype,
    int T, int E, int K_top, int H, int I, int TM,
    ace_buffer_t x, ace_buffer_t logits,
    ace_buffer_t gate_w, ace_buffer_t gate_sc,
    ace_buffer_t up_w, ace_buffer_t up_sc,
    ace_buffer_t down_w, ace_buffer_t down_sc,
    ace_buffer_t out) {
    if (!dev || T <= 0 || E <= 0 || K_top <= 0 || K_top > E || H <= 0 || I <= 0 || TM <= 0)
        return ACE_ERROR_INVALID;
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16)
        return ACE_ERROR_INVALID;
    size_t es = (dtype == ACE_DTYPE_FLOAT32) ? 4u : 2u;
    int TK = T * K_top;
    int cap = E + (TK + TM - 1) / TM + 1;

    ace_buffer_t bidx = NULL, bwt = NULL, boff = NULL, bslot = NULL;
    ace_buffer_t bte = NULL, btr = NULL, bnt = NULL;
    ace_buffer_t bsx = NULL, bsw = NULL, bsg = NULL, bsu = NULL;
    ace_buffer_t bsa = NULL, bsy = NULL;
    ace_error_t rc = ACE_OK;

    do {
        rc = ace_buffer_alloc(dev, (size_t)TK * sizeof(int), &bidx);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)TK * sizeof(float), &bwt);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)(E + 1) * sizeof(int), &boff);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)TK * sizeof(int), &bslot);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &bte);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)cap * sizeof(int), &btr);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, sizeof(int), &bnt);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)TK * (size_t)H * es, &bsx);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)TK * sizeof(float), &bsw);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)TK * (size_t)I * es, &bsg);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)TK * (size_t)I * es, &bsu);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)TK * (size_t)I * es, &bsa);
        if (rc != ACE_OK) break;
        rc = ace_buffer_alloc(dev, (size_t)TK * (size_t)H * es, &bsy);
        if (rc != ACE_OK) break;

        rc = ace_builtin_topk_softmax(dev, T, E, K_top, 1, logits, bidx, bwt);
        if (rc != ACE_OK) break;
        rc = ace_builtin_moe_route(dev, T, K_top, E, bidx, boff, bslot);
        if (rc != ACE_OK) break;
        rc = ace_builtin_moe_tile_alloc(dev, E, TM, boff, bte, btr, bnt);
        if (rc != ACE_OK) break;
        rc = ace_builtin_moe_gather(dev, dtype, T, K_top, H, x, bslot, bwt, bsx, bsw);
        if (rc != ACE_OK) break;
        rc = ace_builtin_moe_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_T,
                                  E, I, H, TM, cap,
                                  bte, btr, boff, bnt, bsx, NULL, gate_w, gate_sc, bsg);
        if (rc != ACE_OK) break;
        rc = ace_builtin_moe_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_T,
                                  E, I, H, TM, cap,
                                  bte, btr, boff, bnt, bsx, NULL, up_w, up_sc, bsu);
        if (rc != ACE_OK) break;
        rc = ace_llm_swiglu(dev, dtype, TK * I, bsg, bsu, bsa);
        if (rc != ACE_OK) break;
        rc = ace_builtin_moe_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_T,
                                  E, H, I, TM, cap,
                                  bte, btr, boff, bnt, bsa, NULL, down_w, down_sc, bsy);
        if (rc != ACE_OK) break;
        rc = ace_builtin_moe_combine(dev, dtype, T, K_top, H, bsy, bslot, bwt, out);
    } while (0);

    ace_buffer_free(bidx); ace_buffer_free(bwt); ace_buffer_free(boff);
    ace_buffer_free(bslot); ace_buffer_free(bte); ace_buffer_free(btr);
    ace_buffer_free(bnt); ace_buffer_free(bsx); ace_buffer_free(bsw);
    ace_buffer_free(bsg); ace_buffer_free(bsu); ace_buffer_free(bsa);
    ace_buffer_free(bsy);
    return rc;
}

/* ============================================================================
 * T=1 专家 FFN 快路径（decode 专用，两个内核）
 *
 * 为什么需要：`ace_llm_moe_ffn_i8` 的链路是为 T>1 的分组 GEMM 设计的。T=1 时
 * 它要跑 topk_softmax -> route -> tile_alloc -> gather -> 三次分组 GEMM ->
 * swiglu -> combine 共 9 次内核启动，其中 route/tile_alloc/gather/combine
 * 四个只是在搬 8~256 个元素，而三次分组 GEMM 的 tile 里每专家只有 1 行有效。
 * MI50 实测一层 543 us（其中分组 GEMM 300 us，四个小前端内核 132 us）。
 *
 * T=1 的本质是"8 个不同权重矩阵、同一个激活向量"的 GEMV 链，因此这里把它
 * 拆成两个内核：
 *   ace_llm_moe_gu   K_top*I 行输出：每行取该 slot 专家的 gate/up 行做点积，
 *                    同一处算 SwiGLU（省掉中间 gate/up 缓冲与一次 swiglu 启动）；
 *   ace_llm_moe_down H 行输出：每行的 K_top 个专家 down 行点积后按路由权重
 *                    加权求和（combine 融进这个内核，不再单独启动）。
 * 两者都按"一工作项一行输出"给出可移植语义，GPU 后端注册同名内置内核
 * （块内 wave 并行 + shuffle 归约，见 src/builtin_rtc_src.h），CPU/OpenCL/
 * Vulkan 走这份源码。
 *
 * 权重布局与 ace_llm_moe_ffn_i8 的 Q8_PACKED 完全一致（Q8_PACKED 的字节
 * 布局就是行主序 int8），所以同一份权重两个接口通用。
 * ============================================================================ */

/* gate/up + SwiGLU。act[s*I + r] = silu(gate) * up（s 为 slot，r 为行）。 */
ACE_KERNEL(ace_llm_moe_gu,
    void ace_llm_moe_gu(int Ktop, int H, int I, T* x, int* idx,
                        signed char* gate_w, float* gate_sc,
                        signed char* up_w, float* up_sc, T* act) {
        int row = GID;
        int total = Ktop * I;
        if (row < total) {
            int slot = row / I;
            int r = row - slot * I;
            int e = idx ? idx[slot] : 0;
            if (e < 0) return;   /* 被抽掉的 slot：GPU 内置版本同样跳过 */
            int scw = (H + 31) / 32;
            int wrow = e * I + r;
            signed char* gw = gate_w + wrow * H;
            signed char* uw = up_w + wrow * H;
            float* gsc = gate_sc + wrow * scw;
            float* usc = up_sc + wrow * scw;
            float sg = 0.0f;
            float su = 0.0f;
            int kb = 0;
            for (int b = 0; b < scw; b++) {
                float fs = gsc[b];
                float fu = usc[b];
                int k1 = kb + 32;
                if (k1 > H) k1 = H;
                for (int k = kb; k < k1; k++) {
                    float xv = k_to_float(x[k]);
                    sg += xv * (float)gw[k] * fs;
                    su += xv * (float)uw[k] * fu;
                }
                kb = k1;
            }
            act[row] = k_from_float(sg / (1.0f + kexp(-sg)) * su);
        }
    }
)

/* down + combine：out[h] = sum_s wt[s] * dot(down 行(e=idx[s], h), act[s])。 */
ACE_KERNEL(ace_llm_moe_down,
    void ace_llm_moe_down(int Ktop, int H, int I, T* act, int* idx, float* wt,
                          signed char* down_w, float* down_sc, T* out) {
        int h = GID;
        if (h < H) {
            int scw = (I + 31) / 32;
            float acc = 0.0f;
            for (int s = 0; s < Ktop; s++) {
                int e = idx ? idx[s] : 0;
                if (e < 0) continue;   /* 被抽掉的 slot：GPU 内置版本同样跳过 */
                int wrow = e * H + h;
                signed char* dw = down_w + wrow * I;
                float* dsc = down_sc + wrow * scw;
                float d = 0.0f;
                int kb = 0;
                for (int b = 0; b < scw; b++) {
                    float fs = dsc[b];
                    int k1 = kb + 32;
                    if (k1 > I) k1 = I;
                    for (int k = kb; k < k1; k++) {
                        d += k_to_float(act[s * I + k]) * (float)dw[k] * fs;
                    }
                    kb = k1;
                }
                acc += (wt ? wt[s] : 1.0f) * d;
            }
            out[h] = k_from_float(acc);
        }
    }
)

/* 宿主封装：topk_softmax -> gu -> down。idx/wt/act 由调用方提供
 * （idx[K_top] int、wt[K_top] float、act[K_top*I] 与激活同类型）。 */
static inline ace_error_t ace_llm_moe_decode_i8(
    ace_device_t dev, ace_dtype_t dtype,
    int E, int K_top, int H, int I,
    ace_buffer_t x, ace_buffer_t logits,
    ace_buffer_t idx, ace_buffer_t wt, ace_buffer_t act,
    ace_buffer_t gate_w, ace_buffer_t gate_sc,
    ace_buffer_t up_w, ace_buffer_t up_sc,
    ace_buffer_t down_w, ace_buffer_t down_sc,
    ace_buffer_t out) {
    if (!dev || E <= 0 || K_top <= 0 || K_top > E || H <= 0 || I <= 0)
        return ACE_ERROR_INVALID;
    ace_error_t rc = ace_builtin_topk_softmax(dev, 1, E, K_top, 1, logits, idx, wt);
    if (rc != ACE_OK) return rc;
    {
        int ak = K_top, ah = H, ai = I;
        void* args[] = {&ak, &ah, &ai, x, idx, gate_w, gate_sc, up_w, up_sc, act};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
        rc = ace_kernel_invoke(dev, _ace_get_ace_llm_moe_gu(), dtype,
                               (size_t)K_top * (size_t)I, args, sizes, 10);
        if (rc != ACE_OK) return rc;
    }
    {
        int ak = K_top, ah = H, ai = I;
        void* args[] = {&ak, &ah, &ai, act, idx, wt, down_w, down_sc, out};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
        rc = ace_kernel_invoke(dev, _ace_get_ace_llm_moe_down(), dtype,
                               (size_t)H, args, sizes, 9);
    }
    return rc;
}

/* 宿主封装：单专家（共享专家）FFN，两次启动。
 * 与 ace_llm_ffn_i8（4 次 GEMV + 1 次 swiglu）等价，但去掉了 swiglu 的独立
 * 启动（gate/up 在同一个内核里算完直接做 SwiGLU），down 直接走 builtin_gemv
 * （单专家、无 combine 权重，就是普通单列 GEMV）。权重布局相同（E 维长度为 1）。 */
static inline ace_error_t ace_llm_ffn_dense_i8(ace_device_t dev, ace_dtype_t dtype,
                                               int H, int I, ace_buffer_t x,
                                               ace_buffer_t gate_w, ace_buffer_t gate_sc,
                                               ace_buffer_t up_w, ace_buffer_t up_sc,
                                               ace_buffer_t down_w, ace_buffer_t down_sc,
                                               ace_buffer_t act, ace_buffer_t out) {
    if (!dev || H <= 0 || I <= 0) return ACE_ERROR_INVALID;
    int ak = 1, ah = H, ai = I;
    void* args[] = {&ak, &ah, &ai, x, NULL, gate_w, gate_sc, up_w, up_sc, act};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
    ace_error_t rc = ace_kernel_invoke(dev, _ace_get_ace_llm_moe_gu(), dtype,
                                       (size_t)I, args, sizes, 10);
    if (rc != ACE_OK) return rc;
    /* down：只有一个专家、combine 权重恒为 1，所以它就是一次普通的
     * Q8_PACKED 单列 GEMV（权重布局一致：每行 I 个 int8 + 每 32 元素一个
     * float 缩放）。走 builtin_gemv 而不是 moe_down——后者一个 wave 只做一行、
     * 每 lane 每专家 8~16 个元素，Ktop=1 时独立访存太少，MI50 实测
     * I=512/H=2048 一次 8.4 us（196 GB/s），builtin_gemv 同形状 4.0 us。 */
    if (I >= 256 && (I % 4) == 0) {
        return ace_builtin_gemv(dev, dtype, ACE_DTYPE_Q8_PACKED, act, down_w, down_sc,
                                out, H, I);
    }
    void* dargs[] = {&ak, &ah, &ai, act, NULL, NULL, down_w, down_sc, out};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_moe_down(), dtype,
                             (size_t)H, dargs, sizes, 9);
}

/* ============================================================================
 * v1.40.0：K-quant（Q4_K/Q5_K/Q6_K）专家 FFN 的 T=1 快路径（decode）
 *
 * 与上面的 Q8_PACKED 版（ace_llm_moe_decode_i8）语义完全一致，只是权重换成
 * GGUF 原始 K-quant 块：真实 Qwen4-35B-A3B 的 UD-Q4_K_M 里专家就是 Q4_K /
 * Q5_K / Q6_K（每元素 0.56~0.82 字节，Q8_PACKED 是 1.156 字节），decode 纯
 * 权重带宽题，这一条路径的字节数直接决定 tok/s。
 *
 * 权重布局：gate_w/up_w 是 [E, I, (H/256)*块字节]，down_w 是
 * [E, H, (I/256)*块字节]，块字节 = 144/176/210（Q4_K/Q5_K/Q6_K）；没有缩放数组。
 * 形状要求：fmt 为 Q4_K/Q5_K/Q6_K 之一，H 与 I 都是 256 的倍数，
 * I/32 不超过设备的 wave（gfx906 wave64 时 I <= 2048）。
 * 目前 CPU/HIP/CUDA 后端提供实现，其余后端返回 ACE_ERROR_NOT_SUPPORTED。
 * ============================================================================ */
#define _ace_get_ace_llm_moe_gu_kq() ace_builtin_kernel("ace_llm_moe_gu_kq")
#define _ace_get_ace_llm_moe_down_kq() ace_builtin_kernel("ace_llm_moe_down_kq")

static inline int ace_llm_is_kquant(ace_dtype_t fmt) {
    return fmt == ACE_DTYPE_Q4_K || fmt == ACE_DTYPE_Q5_K || fmt == ACE_DTYPE_Q6_K;
}

/* gate/up + SwiGLU：act[s*I + r] = silu(gate) * up */
static inline ace_error_t ace_llm_moe_gu_kq(ace_device_t dev, ace_dtype_t dtype,
                                            ace_dtype_t fmt, int K_top, int H, int I,
                                            ace_buffer_t x, ace_buffer_t idx,
                                            ace_buffer_t gate_w, ace_buffer_t up_w,
                                            ace_buffer_t act) {
    if (!dev || !ace_llm_is_kquant(fmt) || K_top <= 0 || H <= 0 || I <= 0)
        return ACE_ERROR_INVALID;
    if ((H & 255) != 0 || (I & 255) != 0) return ACE_ERROR_INVALID;
    int af = (int)fmt, ak = K_top, ah = H, ai = I;
    void* args[] = {&af, &ak, &ah, &ai, x, idx, gate_w, up_w, act};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_moe_gu_kq(), dtype,
                             (size_t)K_top * (size_t)I, args, sizes, 9);
}

/* down + combine：out[h] = sum_s wt[s] * dot(down 行(e=idx[s], h), act[s]) */
static inline ace_error_t ace_llm_moe_down_kq(ace_device_t dev, ace_dtype_t dtype,
                                              ace_dtype_t fmt, int K_top, int H, int I,
                                              ace_buffer_t act, ace_buffer_t idx,
                                              ace_buffer_t wt, ace_buffer_t down_w,
                                              ace_buffer_t out) {
    if (!dev || !ace_llm_is_kquant(fmt) || K_top <= 0 || H <= 0 || I <= 0)
        return ACE_ERROR_INVALID;
    if ((H & 255) != 0 || (I & 255) != 0) return ACE_ERROR_INVALID;
    int af = (int)fmt, ak = K_top, ah = H, ai = I;
    void* args[] = {&af, &ak, &ah, &ai, act, idx, wt, down_w, out};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_ace_llm_moe_down_kq(), dtype,
                             (size_t)H, args, sizes, 9);
}

/* 一条链：topk_softmax -> gu(+SwiGLU) -> down(+combine)，三次启动。 */
static inline ace_error_t ace_llm_moe_ffn_kq(ace_device_t dev, ace_dtype_t dtype,
                                             ace_dtype_t fmt, int E, int K_top,
                                             int H, int I,
                                             ace_buffer_t x, ace_buffer_t logits,
                                             ace_buffer_t idx, ace_buffer_t wt,
                                             ace_buffer_t act,
                                             ace_buffer_t gate_w, ace_buffer_t up_w,
                                             ace_buffer_t down_w, ace_buffer_t out) {
    if (!dev || E <= 0 || K_top <= 0 || K_top > E) return ACE_ERROR_INVALID;
    ace_error_t rc = ace_builtin_topk_softmax(dev, 1, E, K_top, 1, logits, idx, wt);
    if (rc != ACE_OK) return rc;
    rc = ace_llm_moe_gu_kq(dev, dtype, fmt, K_top, H, I, x, idx, gate_w, up_w, act);
    if (rc != ACE_OK) return rc;
    return ace_llm_moe_down_kq(dev, dtype, fmt, K_top, H, I, act, idx, wt, down_w, out);
}

#endif /* __cplusplus */

#endif /* ACE_LLM_H */
