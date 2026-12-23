/**
 * @file hip_builtin_attention.cpp
 * @brief HIP 后端内置 GQA+int8-KV 注意力内核（构建期 hipcc 静态编译为 hsaco）
 *
 * 与 CUDA 版本共用 src/attention_device.h；wave 宽度自适应（gfx906 wave64
 * 时每 block 4 wave，wave32 时 8 wave），每个 lane 负责最多 4 个 D 维分量。
 */
#include "../attention_device.h"
#include "../attention_flash_device.h"

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_f32(int M, int N, int H, int Hkv, int D, float scale,
                      int causal, int winsz,
                      const float* Q, const signed char* Kq, const signed char* Vq,
                      const float* Ksc, const float* Vsc, float* O) {
    ace_attention_body<float>(M, N, H, Hkv, D, scale, causal, winsz,
                              Q, Kq, Vq, Ksc, Vsc, O);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_f16(int M, int N, int H, int Hkv, int D, float scale,
                      int causal, int winsz,
                      const __half* Q, const signed char* Kq, const signed char* Vq,
                      const float* Ksc, const float* Vsc, __half* O) {
    ace_attention_body<__half>(M, N, H, Hkv, D, scale, causal, winsz,
                               Q, Kq, Vq, Ksc, Vsc, O);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_bf16(int M, int N, int H, int Hkv, int D, float scale,
                       int causal, int winsz,
                       const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                       const float* Ksc, const float* Vsc, ace_bf16_t* O) {
    ace_attention_body<ace_bf16_t>(M, N, H, Hkv, D, scale, causal, winsz,
                                   Q, Kq, Vq, Ksc, Vsc, O);
}

/* ---- split-KV 路径入口（decode 低并行度场景） ---- */

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_split_f32(int M, int N, int H, int Hkv, int D, float scale,
                            int causal, int winsz,
                            const float* Q, const signed char* Kq, const signed char* Vq,
                            const float* Ksc, const float* Vsc,
                            float* scratch, int nsplit) {
    ace_attention_split_body<float>(M, N, H, Hkv, D, scale, causal, winsz,
                                    Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_split_f16(int M, int N, int H, int Hkv, int D, float scale,
                            int causal, int winsz,
                            const __half* Q, const signed char* Kq, const signed char* Vq,
                            const float* Ksc, const float* Vsc,
                            float* scratch, int nsplit) {
    ace_attention_split_body<__half>(M, N, H, Hkv, D, scale, causal, winsz,
                                     Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_split_bf16(int M, int N, int H, int Hkv, int D, float scale,
                             int causal, int winsz,
                             const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                             const float* Ksc, const float* Vsc,
                             float* scratch, int nsplit) {
    ace_attention_split_body<ace_bf16_t>(M, N, H, Hkv, D, scale, causal, winsz,
                                         Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

/* ---- decode GQA 合并路径入口（v1.11.0）：gq 个 q head 共享一份 KV ----
 * grid = (Hkv, nsplit)，一个 wave 一个 (m, h)，blockDim = M*gq*waveSize。
 * v1.14.0：gqa 系列覆盖 D<=128，gqa256 系列覆盖 D<=256（Qwen4 QSA head_dim），
 * 两套实例化的 LDS tile 行宽不同（128 / 256 字节）。 */

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa_f32(int M, int N, int H, int Hkv, int D, float scale,
                          int causal, int winsz,
                          const float* Q, const signed char* Kq, const signed char* Vq,
                          const float* Ksc, const float* Vsc,
                          float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<float, ACE_GQA_NC, 128>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa_f16(int M, int N, int H, int Hkv, int D, float scale,
                          int causal, int winsz,
                          const __half* Q, const signed char* Kq, const signed char* Vq,
                          const float* Ksc, const float* Vsc,
                          float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<__half, ACE_GQA_NC, 128>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa_bf16(int M, int N, int H, int Hkv, int D, float scale,
                           int causal, int winsz,
                           const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                           const float* Ksc, const float* Vsc,
                           float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<ace_bf16_t, ACE_GQA_NC, 128>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

/* v1.25.0：投机验证窗口（M>=2）的入口——m 在 grid.z，block 内只有 gq 个 wave，
 * blockDim 恒为 gq*waveSize（Qwen4 QSA = 8*64 = 512），与 M 无关。 */
extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqam_f32(int M, int N, int H, int Hkv, int D, float scale,
                           int causal, int winsz,
                           const float* Q, const signed char* Kq, const signed char* Vq,
                           const float* Ksc, const float* Vsc,
                           float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<float, ACE_GQA_NC, 128, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqam_f16(int M, int N, int H, int Hkv, int D, float scale,
                           int causal, int winsz,
                           const __half* Q, const signed char* Kq, const signed char* Vq,
                           const float* Ksc, const float* Vsc,
                           float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<__half, ACE_GQA_NC, 128, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqam_bf16(int M, int N, int H, int Hkv, int D, float scale,
                            int causal, int winsz,
                            const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                            const float* Ksc, const float* Vsc,
                            float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<ace_bf16_t, ACE_GQA_NC, 128, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqam256_f32(int M, int N, int H, int Hkv, int D, float scale,
                              int causal, int winsz,
                              const float* Q, const signed char* Kq, const signed char* Vq,
                              const float* Ksc, const float* Vsc,
                              float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<float, 2 * ACE_GQA_NC, 256, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqam256_f16(int M, int N, int H, int Hkv, int D, float scale,
                              int causal, int winsz,
                              const __half* Q, const signed char* Kq, const signed char* Vq,
                              const float* Ksc, const float* Vsc,
                              float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<__half, 2 * ACE_GQA_NC, 256, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqam256_bf16(int M, int N, int H, int Hkv, int D, float scale,
                               int causal, int winsz,
                               const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                               const float* Ksc, const float* Vsc,
                               float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<ace_bf16_t, 2 * ACE_GQA_NC, 256, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa256_f32(int M, int N, int H, int Hkv, int D, float scale,
                             int causal, int winsz,
                             const float* Q, const signed char* Kq, const signed char* Vq,
                             const float* Ksc, const float* Vsc,
                             float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<float, 2 * ACE_GQA_NC, 256>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa256_f16(int M, int N, int H, int Hkv, int D, float scale,
                             int causal, int winsz,
                             const __half* Q, const signed char* Kq, const signed char* Vq,
                             const float* Ksc, const float* Vsc,
                             float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<__half, 2 * ACE_GQA_NC, 256>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa256_bf16(int M, int N, int H, int Hkv, int D, float scale,
                              int causal, int winsz,
                              const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                              const float* Ksc, const float* Vsc,
                              float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<ace_bf16_t, 2 * ACE_GQA_NC, 256>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

/* ---- decode GQA 第二代（v1.15.0）：tile 内反量化 + tile 级 softmax ----
 * M=1，D == NC*waveSize（wave64 时 D=128 用 NC=2、D=256 用 NC=4）。 */

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa2_128_f32(int M, int N, int H, int Hkv, int D, float scale,
                               int causal, int winsz,
                               const float* Q, const signed char* Kq, const signed char* Vq,
                               const float* Ksc, const float* Vsc,
                               float* scratch, int nsplit) {
    ace_attention_gqa2_decode_body<float, 2, 128, 32>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa2_128_f16(int M, int N, int H, int Hkv, int D, float scale,
                               int causal, int winsz,
                               const __half* Q, const signed char* Kq, const signed char* Vq,
                               const float* Ksc, const float* Vsc,
                               float* scratch, int nsplit) {
    ace_attention_gqa2_decode_body<__half, 2, 128, 32>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa2_128_bf16(int M, int N, int H, int Hkv, int D, float scale,
                                int causal, int winsz,
                                const __hip_bfloat16* Q, const signed char* Kq, const signed char* Vq,
                                const float* Ksc, const float* Vsc,
                                float* scratch, int nsplit) {
    ace_attention_gqa2_decode_body<__hip_bfloat16, 2, 128, 32>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa2_256_f32(int M, int N, int H, int Hkv, int D, float scale,
                               int causal, int winsz,
                               const float* Q, const signed char* Kq, const signed char* Vq,
                               const float* Ksc, const float* Vsc,
                               float* scratch, int nsplit) {
    ace_attention_gqa2_decode_body<float, 4, 256, 16>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa2_256_f16(int M, int N, int H, int Hkv, int D, float scale,
                               int causal, int winsz,
                               const __half* Q, const signed char* Kq, const signed char* Vq,
                               const float* Ksc, const float* Vsc,
                               float* scratch, int nsplit) {
    ace_attention_gqa2_decode_body<__half, 4, 256, 16>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_gqa2_256_bf16(int M, int N, int H, int Hkv, int D, float scale,
                                int causal, int winsz,
                                const __hip_bfloat16* Q, const signed char* Kq, const signed char* Vq,
                                const float* Ksc, const float* Vsc,
                                float* scratch, int nsplit) {
    ace_attention_gqa2_decode_body<__hip_bfloat16, 4, 256, 16>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_attention_combine_f32(int M, int H, int D, int nsplit,
                              const float* scratch, float* O) {
    ace_attention_combine_body<float>(M, H, D, nsplit, scratch, O);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_attention_combine_f16(int M, int H, int D, int nsplit,
                              const float* scratch, __half* O) {
    ace_attention_combine_body<__half>(M, H, D, nsplit, scratch, O);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_attention_combine_bf16(int M, int H, int D, int nsplit,
                               const float* scratch, ace_bf16_t* O) {
    ace_attention_combine_body<ace_bf16_t>(M, H, D, nsplit, scratch, O);
}

/* ---- 融合式（flash）注意力路径入口（ACE_ATTN_FLASH=1）：只写部分状态 ---- */

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_flash_f32(int M, int N, int H, int Hkv, int D, float scale,
                            int causal, int winsz,
                            const float* Q, const signed char* Kq, const signed char* Vq,
                            const float* Ksc, const float* Vsc,
                            float* scratch, int nsplit) {
    ace_attention_flash_body<float>(M, N, H, Hkv, D, scale, causal, winsz,
                                    Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_flash_f16(int M, int N, int H, int Hkv, int D, float scale,
                            int causal, int winsz,
                            const __half* Q, const signed char* Kq, const signed char* Vq,
                            const float* Ksc, const float* Vsc,
                            float* scratch, int nsplit) {
    ace_attention_flash_body<__half>(M, N, H, Hkv, D, scale, causal, winsz,
                                     Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(512)
builtin_attention_flash_bf16(int M, int N, int H, int Hkv, int D, float scale,
                             int causal, int winsz,
                             const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                             const float* Ksc, const float* Vsc,
                             float* scratch, int nsplit) {
    ace_attention_flash_body<ace_bf16_t>(M, N, H, Hkv, D, scale, causal, winsz,
                                         Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

/* ============================================================================
 * prefill 的 GEMM 式路径：把注意力拆成两次稠密 GEMM（复用自研稠密 GEMM）
 *   1) S = Q[M,D] * K[N,D]^T           （复用 builtin_gemm_dense_f32）
 *   2) P = softmax(S*scale, causal)     （attn_softmax）
 *   3) O = P[M,N] * V[N,D]             （复用 builtin_gemm_dense_f16）
 * 好处：去掉逐 token 的 wave 内 shuffle 归约，8 个 q head 共享的 KV 只读一次，
 * 并且直接吃到稠密 GEMM 的 9~12 TFLOPS。下面 5 个小内核只在路径入口用。
 * ========================================================================== */

/* Q[m][h][d] (half) → Qf[h][m][d] (float) */
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_cvtq_f16(float* Qf, const __half* Q, int M, int H, int D) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = H * M * D;
    if (id >= total) return;
    int d = id % D;
    int r = id / D;
    int m = r % M;
    int h = r / M;
    Qf[id] = __half2float(Q[((size_t)m * H + h) * D + d]);
}

/* Kq/Ksc → Kf[hk][n][d] (float) */
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_deqk_f16(float* Kf, const signed char* Kq, const float* Ksc,
                      int N, int Hkv, int D) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = N * Hkv * D;
    if (id >= total) return;
    int d = id % D;
    int r = id / D;
    int n = r % N;
    int hk = r / N;
    Kf[id] = (float)Kq[((size_t)n * Hkv + hk) * D + d] * Ksc[(size_t)n * Hkv + hk];
}

/* Vq/Vsc → Vh[hk][n][d] (half)，给 PV 的 GEMM 用 */
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_deqv_f16(__half* Vh, const signed char* Vq, const float* Vsc,
                      int N, int Hkv, int D) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = N * Hkv * D;
    if (id >= total) return;
    int d = id % D;
    int r = id / D;
    int n = r % N;
    int hk = r / N;
    Vh[id] = __float2half((float)Vq[((size_t)n * Hkv + hk) * D + d] *
                          Vsc[(size_t)n * Hkv + hk]);
}

/* 行 softmax + causal/window 掩码：S[M,N] float → P[M,N] half
 * v1.16.0：新增 M0 参数（每个 q head 的 token 行数）。调用方把 gq 个 q head
 * 的行拼成一次 GEMM（总行数 R = gq*M0），行 r 的 token 下标是 r % M0；
 * 掩码的绝对位置 cur = N - M0 + (r % M0)。原先用总行数当 M0，只要 gq>1
 * 或 M0 != N，causal 掩码就算错（M0>N/gq 时整行被掩掉、输出全 0）。 */
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_softmax(__half* P, const float* S, int R, int N, int M0,
                     float scale, int causal, int winsz) {
    __shared__ float cache[4096];
    const int use_cache = (N <= 4096);
    __shared__ float red[256];
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int m = r % (M0 > 0 ? M0 : 1);
    int tid = (int)threadIdx.x;
    int cur = N - M0 + m;
    int hi = (causal != 0 && cur + 1 < N) ? (cur + 1) : N;
    int lo = 0;
    if (winsz > 0) {
        int wl = cur - winsz + 1;
        if (wl > lo) lo = wl;
    }
    if (lo < 0) lo = 0;
    const float* row = S + (size_t)r * N;
    float mx = -1e30f;
    for (int n = lo + tid; n < hi; n += 256) {
        float v = row[n] * scale;
        if (v > mx) mx = v;
    }
    red[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float o = red[tid + off];
            if (o > red[tid]) red[tid] = o;
        }
        __syncthreads();
    }
    mx = red[0];
    float sum = 0.0f;
    for (int n = lo + tid; n < hi; n += 256) {
        float e = __expf(row[n] * scale - mx);
        if (use_cache) cache[n] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float inv = (red[0] > 0.0f) ? (1.0f / red[0]) : 0.0f;
    __half* prow = P + (size_t)r * N;
    for (int n = tid; n < N; n += 256) {
        float p = (n >= lo && n < hi) ? __expf(row[n] * scale - mx) * inv : 0.0f;
        prow[n] = __float2half(p);
    }
}

/* Oh[h][m][d] (half) → O[m][h][d] */
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_unpack_f16(__half* O, const __half* Oh, int M, int H, int D) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = M * H * D;
    if (id >= total) return;
    int d = id % D;
    int r = id / D;
    int h = r % H;
    int m = r / H;
    O[id] = Oh[((size_t)h * M + m) * D + d];
}

/* ---- 宽精度变体（f32 / bf16）：P、V、O 全部用 float，PV 用 f32 GEMM ---- */
template <typename TIN>
__device__ __forceinline__ void attn_cvtq_tpl(float* Qf, const TIN* Q, int M, int H, int D) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = H * M * D;
    if (id >= total) return;
    int d = id % D;
    int r = id / D;
    int m = r % M;
    int h = r / M;
    Qf[id] = (float)Q[((size_t)m * H + h) * D + d];
}

template <typename TOUT>
__device__ __forceinline__ void attn_softmax_tpl(TOUT* P, const float* S, int R, int N, int M0,
                                                 float scale, int causal, int winsz) {
    __shared__ float red[256];
    __shared__ float cache[4096];
    const int use_cache = (N <= 4096);
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int m = r % (M0 > 0 ? M0 : 1);
    int tid = (int)threadIdx.x;
    int cur = N - M0 + m;
    int hi = (causal != 0 && cur + 1 < N) ? (cur + 1) : N;
    int lo = 0;
    if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
    if (lo < 0) lo = 0;
    const float* row = S + (size_t)r * N;
    float mx = -1e30f;
    for (int n = lo + tid; n < hi; n += 256) { float v = row[n] * scale; if (v > mx) mx = v; }
    red[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { float o = red[tid + off]; if (o > red[tid]) red[tid] = o; }
        __syncthreads();
    }
    mx = red[0];
    float sum = 0.0f;
    for (int n = lo + tid; n < hi; n += 256) {
        float e = __expf(row[n] * scale - mx);
        if (use_cache) cache[n] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid + off]; __syncthreads(); }
    float inv = (red[0] > 0.0f) ? (1.0f / red[0]) : 0.0f;
    TOUT* prow = P + (size_t)r * N;
    for (int n = tid; n < N; n += 256) {
        float p = 0.0f;
        if (n >= lo && n < hi) {
            float e = use_cache ? cache[n] : __expf(row[n] * scale - mx);
            p = e * inv;
        }
        prow[n] = (TOUT)p;
    }
}

template <typename TOUT>
__device__ __forceinline__ void attn_unpack_tpl(TOUT* O, const float* Oh, int M, int H, int D) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = M * H * D;
    if (id >= total) return;
    int d = id % D;
    int r = id / D;
    int h = r % H;
    int m = r / H;
    O[id] = (TOUT)Oh[((size_t)h * M + m) * D + d];
}

extern "C" __global__ void __launch_bounds__(256)
builtin_attn_cvtq_f32(float* Qf, const float* Q, int M, int H, int D) {
    attn_cvtq_tpl<float>(Qf, Q, M, H, D);
}
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_cvtq_bf16(float* Qf, const __hip_bfloat16* Q, int M, int H, int D) {
    attn_cvtq_tpl<__hip_bfloat16>(Qf, Q, M, H, D);
}
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_deqv_f32(float* Vf, const signed char* Vq, const float* Vsc,
                      int N, int Hkv, int D) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = N * Hkv * D;
    if (id >= total) return;
    int d = id % D;
    int r = id / D;
    int n = r % N;
    int hk = r / N;
    Vf[id] = (float)Vq[((size_t)n * Hkv + hk) * D + d] * Vsc[(size_t)n * Hkv + hk];
}
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_softmax_f32(float* P, const float* S, int R, int N, int M0,
                         float scale, int causal, int winsz) {
    attn_softmax_tpl<float>(P, S, R, N, M0, scale, causal, winsz);
}
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_unpack_f32(float* O, const float* Oh, int M, int H, int D) {
    attn_unpack_tpl<float>(O, Oh, M, H, D);
}
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_unpack_bf16(__hip_bfloat16* O, const float* Oh, int M, int H, int D) {
    attn_unpack_tpl<__hip_bfloat16>(O, Oh, M, H, D);
}

/* ---- fp16 分数 GEMM 变体（ACE_ATTN_S16=1）：A/B 用 half，fp32 累加 ---- */
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_cvtq_h(__half* Qh, const __half* Q, int M, int H, int D) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = H * M * D;
    if (id >= total) return;
    int d = id % D;
    int r = id / D;
    int m = r % M;
    int h = r / M;
    Qh[id] = Q[((size_t)m * H + h) * D + d];
}

extern "C" __global__ void __launch_bounds__(256)
builtin_attn_deqk_h(__half* Kh, const signed char* Kq, const float* Ksc,
                    int N, int Hkv, int D) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = N * Hkv * D;
    if (id >= total) return;
    int d = id % D;
    int r = id / D;
    int n = r % N;
    int hk = r / N;
    Kh[id] = __float2half((float)Kq[((size_t)n * Hkv + hk) * D + d] *
                          Ksc[(size_t)n * Hkv + hk]);
}

/* S(half) → P(half)：行 softmax + causal/window 掩码 */
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_softmax_h(__half* P, const __half* S, int R, int N, int M0,
                       float scale, int causal, int winsz) {
    __shared__ float red[256];
    /* N <= 4096 时把 exp 值缓存到 LDS，省掉第三遍的重复 expf（N 更大则重算）。 */
    __shared__ float cache[4096];
    const int use_cache = (N <= 4096);
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int m = r % (M0 > 0 ? M0 : 1);
    int tid = (int)threadIdx.x;
    int cur = N - M0 + m;
    int hi = (causal != 0 && cur + 1 < N) ? (cur + 1) : N;
    int lo = 0;
    if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; }
    if (lo < 0) lo = 0;
    const __half* row = S + (size_t)r * N;
    float mx = -1e30f;
    for (int n = lo + tid; n < hi; n += 256) {
        float v = __half2float(row[n]) * scale;
        if (v > mx) mx = v;
    }
    red[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { float o = red[tid + off]; if (o > red[tid]) red[tid] = o; }
        __syncthreads();
    }
    mx = red[0];
    float sum = 0.0f;
    for (int n = lo + tid; n < hi; n += 256) {
        float e = __expf(__half2float(row[n]) * scale - mx);
        if (use_cache) cache[n] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid + off]; __syncthreads(); }
    float inv = (red[0] > 0.0f) ? (1.0f / red[0]) : 0.0f;
    __half* prow = P + (size_t)r * N;
    for (int n = tid; n < N; n += 256) {
        float p = 0.0f;
        if (n >= lo && n < hi) {
            float e = use_cache ? cache[n]
                                : __expf(__half2float(row[n]) * scale - mx);
            p = e * inv;
        }
        prow[n] = __float2half(p);
    }
}

/* 三合一准备内核（f16 快速路径）：Q 重排 + K 反量化 + V 反量化，一次发射。
 * 三段用同一个线性下标区间拼接，省掉两次 kernel 启动。 */
extern "C" __global__ void __launch_bounds__(256)
builtin_attn_prep_h(__half* Qh, const __half* Q, int M, int H, int D,
                    __half* Kh, const signed char* Kq, const float* Ksc,
                    __half* Vh, const signed char* Vq, const float* Vsc,
                    int N, int Hkv) {
    int id = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int nq = H * M * D;
    const int nk = N * Hkv * D;
    if (id < nq) {
        int d = id % D, r = id / D, m = r % M, h = r / M;
        Qh[id] = Q[((size_t)m * H + h) * D + d];
        return;
    }
    id -= nq;
    if (id < nk) {
        int d = id % D, r = id / D, n = r % N, hk = r / N;
        Kh[id] = __float2half((float)Kq[((size_t)n * Hkv + hk) * D + d] *
                              Ksc[(size_t)n * Hkv + hk]);
        return;
    }
    id -= nk;
    if (id < nk) {
        int d = id % D, r = id / D, n = r % N, hk = r / N;
        Vh[id] = __float2half((float)Vq[((size_t)n * Hkv + hk) * D + d] *
                              Vsc[(size_t)n * Hkv + hk]);
    }
}

/* v1.28.0：prefill 用——同一位 block 内放 2 个 m（blockDim 1024），block 内
 * 2 个 m × 8 个 head 共读同一段 KV，KV 读放大从 8 倍摊到 16 倍。 */
extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_gqm2_f32(int M, int N, int H, int Hkv, int D, float scale,
                           int causal, int winsz,
                           const float* Q, const signed char* Kq, const signed char* Vq,
                           const float* Ksc, const float* Vsc,
                           float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<float, 2 * ACE_GQA_NC, 256, 1, 2>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_gqm2_f16(int M, int N, int H, int Hkv, int D, float scale,
                           int causal, int winsz,
                           const __half* Q, const signed char* Kq, const signed char* Vq,
                           const float* Ksc, const float* Vsc,
                           float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<__half, 2 * ACE_GQA_NC, 256, 1, 2>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_gqm2_bf16(int M, int N, int H, int Hkv, int D, float scale,
                            int causal, int winsz,
                            const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                            const float* Ksc, const float* Vsc,
                            float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<ace_bf16_t, 2 * ACE_GQA_NC, 256, 1, 2>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit);
}

/* ---- 稀疏选择路径（v1.30.0，Qwen4 QSA）：一个 block 一行（m 在 grid.z），
 * block 内 gq 个 wave 各管一个 q head，共用选择列表与 LDS tile。
 * 参数 ABI（18）：(int M, int N, int H, int Hkv, int D, float scale, int causal,
 * int winsz, Q, Kq, Vq, Ksc, Vsc, int* cells, int* ncells, int sel_stride,
 * float* scratch, int nsplit)。cells 形状 [M, sel_stride]、升序绝对位置；
 * ncells[m] < 0 表示该行走 dense 区间。 */

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_sel_f32(int M, int N, int H, int Hkv, int D, float scale,
                          int causal, int winsz,
                          const float* Q, const signed char* Kq, const signed char* Vq,
                          const float* Ksc, const float* Vsc,
                          const int* cells, const int* ncells, int sel_stride,
                          float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<float, 2 * ACE_GQA_NC, 256, 1, 1, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit,
        cells, ncells, sel_stride);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_sel_f16(int M, int N, int H, int Hkv, int D, float scale,
                          int causal, int winsz,
                          const __half* Q, const signed char* Kq, const signed char* Vq,
                          const float* Ksc, const float* Vsc,
                          const int* cells, const int* ncells, int sel_stride,
                          float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<__half, 2 * ACE_GQA_NC, 256, 1, 1, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit,
        cells, ncells, sel_stride);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_attention_sel_bf16(int M, int N, int H, int Hkv, int D, float scale,
                           int causal, int winsz,
                           const ace_bf16_t* Q, const signed char* Kq, const signed char* Vq,
                           const float* Ksc, const float* Vsc,
                           const int* cells, const int* ncells, int sel_stride,
                           float* scratch, int nsplit) {
    ace_attention_gqa_decode_body<ace_bf16_t, 2 * ACE_GQA_NC, 256, 1, 1, 1>(
        M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, scratch, nsplit,
        cells, ncells, sel_stride);
}

/* ---- 多 head 单 wave 版（v1.31.0）：一个 wave 持 NH 个 head 的 q，同一 token 的
 * K/V 只读一次、只转换一次，NH 个 head 共用。blockDim = ws*(gq/NH)，
 * grid = (Hkv, nsplit, M)。NH 由 host 选（必须整除 gq）。 */

#define ACE_SEL_MH_ENTRY(NAME, TYPE, NH, NW)                                   \
    extern "C" __global__ void __launch_bounds__(512)                         \
    builtin_attention_sel_mh##NH##w##NW##_##NAME(int M, int N, int H, int Hkv, \
                                                 int D, float scale,          \
                                                 int causal, int winsz,       \
                                                 const TYPE* Q,               \
                                                 const signed char* Kq,       \
                                                 const signed char* Vq,       \
                                                 const float* Ksc,            \
                                                 const float* Vsc,            \
                                                 const int* cells,            \
                                                 const int* ncells,           \
                                                 int sel_stride,              \
                                                 float* scratch, int nsplit) {\
        ace_attention_gqa_mh_tile_body<TYPE, 2 * ACE_GQA_NC, 256, NH, NW, 1>(  \
            M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc,        \
            scratch, nsplit, cells, ncells, sel_stride);                       \
    }

ACE_SEL_MH_ENTRY(f32, float, 4, 2)
ACE_SEL_MH_ENTRY(f16, __half, 4, 2)
ACE_SEL_MH_ENTRY(bf16, ace_bf16_t, 4, 2)
ACE_SEL_MH_ENTRY(f32, float, 4, 3)
ACE_SEL_MH_ENTRY(f16, __half, 4, 3)
ACE_SEL_MH_ENTRY(bf16, ace_bf16_t, 4, 3)

/* ---- 分组版（v1.33.0）：wave 内每 LG 个 lane 一组，NG = ws/LG 个 token 同时在飞。
 * 一个 block 有 NW=4 个 wave，blockDim = ws*4 = 256；每个 wave 管 NH 个 head，
 * grid = (ceil(H/(NW*NH)), nsplit, M)。NC 是每个 lane、每个 head 持的维度数
 * （D <= NC*LG）。grp: LG=16/NH=1（每组一个 token，D 大时 q/acc 寄存器多）；
 * NH>1（一个 wave 同时算多个 head，让 K/V 转换在 head 间复用）也实例化测过
 * （LG=32/NH=2）：prefill p32k16 18.2 ms、decode 0.115 ms，两档都不如现在
 * 的选择，因此没保留入口；数字见 docs/QWEN4_ROOFLINE_2026-12.md §3.5f。 */
#define ACE_SEL_GRP_ENTRY(TAG, NAME, TYPE, NC, LG, NH)                         \
    extern "C" __global__ void __launch_bounds__(256)                          \
    builtin_attention_sel_##TAG##NC##_##NAME(int M, int N, int H, int Hkv,       \
                                             int D, float scale, int causal,    \
                                             int winsz, const TYPE* Q,          \
                                             const signed char* Kq,             \
                                             const signed char* Vq,             \
                                             const float* Ksc, const float* Vsc, \
                                             const int* cells,                  \
                                             const int* ncells, int sel_stride, \
                                             float* scratch, int nsplit) {      \
        ace_attention_gqa_grp_tile_body<TYPE, NC, 256, LG, 4, NH, 1>(            \
            M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc,          \
            scratch, nsplit, cells, ncells, sel_stride);                        \
    }

ACE_SEL_GRP_ENTRY(grp, f32, float, 8, 16, 1)
ACE_SEL_GRP_ENTRY(grp, f16, __half, 8, 16, 1)
ACE_SEL_GRP_ENTRY(grp, bf16, ace_bf16_t, 8, 16, 1)
ACE_SEL_GRP_ENTRY(grp, f32, float, 16, 16, 1)
ACE_SEL_GRP_ENTRY(grp, f16, __half, 16, 16, 1)
ACE_SEL_GRP_ENTRY(grp, bf16, ace_bf16_t, 16, 16, 1)

