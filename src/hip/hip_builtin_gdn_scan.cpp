/**
 * @file hip_builtin_gdn_scan.cpp
 * @brief HIP 后端内置 GDN 多 token 扫描内核（构建期 hipcc 静态编译为 hsaco）
 *
 * 单独一个编译单元（TU）、单独一个 hsaco，和单步内核分开，便于各自独立演进。
 *
 * 语义等价于按 token 顺序调用 builtin_gdn_step T 次：
 *   q/k 形状 (T,h_k,S)，v/o 形状 (T,h_v,S)，gate/beta 形状 (T,h_v)，
 *   state 形状 (S,h_v,S) 跨 token 共享。
 *
 * 几何：block=64 线程=1 个 wave，独占 8 列 x 128 行，grid=(h_v,16)。
 *   lane = rg*2 + cx：cx 是 2 个列组（每组 4 个连续列，state 走 float4），
 *                     rg 是 32 个行组（每组 4 行）
 *   归约：同列组 lane 相距 2，__shfl_xor(2/4/8/16/32) 蝶形求和，无 barrier
 *   每线程状态 s[4]（16 个寄存器），只有 8 列宽，所以 block 数是列宽 16 时的
 *   两倍。
 *
 * MI50 gfx906 实测（bench_gdn_step，S=128 h_k=16 h_v=32，T=64）：
 *   列宽 16（grid 256 个 wave）2.49 us/token，列宽 8（512 个 wave）1.69，
 *   列宽 4（1024 个 wave）2.25。这个内核不是带宽受限而是占用率受限：60 个
 *   CU 上 256 个 wave 只够 4.3 个/CU，访存延迟无处隐藏；列宽减半后每线程
 *   只持 4 行状态、注册压力同时下降，两个方向一起受益。列宽 4 反而变慢，
 *   因为归约多一级、每 token 的 shuffle 与索引开销占比上升。
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

__device__ __forceinline__ float ace_scan_to_f32(float v) { return v; }
__device__ __forceinline__ float ace_scan_to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float ace_scan_to_f32(__hip_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ void ace_scan_store_f32(float* p, float v) { *p = v; }
__device__ __forceinline__ void ace_scan_store_f32(__half* p, float v) {
    *p = __float2half(v);
}
__device__ __forceinline__ void ace_scan_store_f32(__hip_bfloat16* p, float v) {
    *p = __float2bfloat16(v);
}

/* 单个 token 的推进。用宏展开而不是 __device__ 函数调用：数组经参数传递后
 * 编译器会把预取缓冲搬进栈/多出寄存器拷贝，实测慢 1.5 倍。 */
#define GDN_SCAN_TOKEN(KB, QB, VB, TT)                                             \
    {                                                                              \
        float g = expf(gate[(size_t)(TT) * h_v + head]);                           \
        float b = beta[(size_t)(TT) * h_v + head];                                 \
        float sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                    \
        _Pragma("unroll")                                                          \
        for (int r = 0; r < 4; r++) {                                              \
            float w = g * (KB)[r];                                                 \
            sk[0] += s[r].x * w;                                                   \
            sk[1] += s[r].y * w;                                                   \
            sk[2] += s[r].z * w;                                                   \
            sk[3] += s[r].w * w;                                                   \
        }                                                                          \
        _Pragma("unroll")                                                          \
        for (int off = 32; off >= 2; off >>= 1) {                                  \
            sk[0] += __shfl_xor(sk[0], off);                                       \
            sk[1] += __shfl_xor(sk[1], off);                                       \
            sk[2] += __shfl_xor(sk[2], off);                                       \
            sk[3] += __shfl_xor(sk[3], off);                                       \
        }                                                                          \
        float d[4];                                                                \
        _Pragma("unroll")                                                          \
        for (int c = 0; c < 4; c++) d[c] = ((VB)[c] - sk[c]) * b;                   \
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                    \
        _Pragma("unroll")                                                          \
        for (int r = 0; r < 4; r++) {                                              \
            s[r].x = s[r].x * g + (KB)[r] * d[0];                                   \
            s[r].y = s[r].y * g + (KB)[r] * d[1];                                   \
            s[r].z = s[r].z * g + (KB)[r] * d[2];                                   \
            s[r].w = s[r].w * g + (KB)[r] * d[3];                                   \
            ov[0] += s[r].x * (QB)[r];                                             \
            ov[1] += s[r].y * (QB)[r];                                             \
            ov[2] += s[r].z * (QB)[r];                                             \
            ov[3] += s[r].w * (QB)[r];                                             \
        }                                                                          \
        _Pragma("unroll")                                                          \
        for (int off = 32; off >= 2; off >>= 1) {                                  \
            ov[0] += __shfl_xor(ov[0], off);                                       \
            ov[1] += __shfl_xor(ov[1], off);                                       \
            ov[2] += __shfl_xor(ov[2], off);                                       \
            ov[3] += __shfl_xor(ov[3], off);                                       \
        }                                                                          \
        if (rg == 0) {                                                             \
            float rs = rsqrtf((float)S);                                           \
            T* ot = o + (size_t)(TT) * h_v * S + cls;                               \
            _Pragma("unroll")                                                      \
            for (int c = 0; c < 4; c++) ace_scan_store_f32(&ot[c], ov[c] * rs);     \
        }                                                                          \
    }

/* 预取 token TT 的 k/q/v 到给定缓冲；TT 越界时不动（尾 token）。
 * qs / vs 是每 token 在 q/k 与 v 张量里的跨度：qkv_stride > 0 时用调用方给的
 * 跨度（投影融合后 q/k/v 是同一个 [T, GDN_ROWS] 张量的三段，行跨度是总行数），
 * 否则就是本段长度（老行为）。o 的跨度恒为 h_v*S。 */
#define GDN_SCAN_PREFETCH(KB, QB, VB, TT)                                          \
    if ((TT) < n_tok) {                                                            \
        const T* kn = k + (size_t)(TT) * (size_t)qs;                                \
        const T* qn = q + (size_t)(TT) * (size_t)qs;                                \
        const T* vn = v + (size_t)(TT) * (size_t)vs;                                \
        _Pragma("unroll")                                                          \
        for (int r = 0; r < 4; r++) {                                              \
            (KB)[r] = ace_scan_to_f32(kn[row + r]);                                 \
            (QB)[r] = ace_scan_to_f32(qn[row + r]);                                 \
        }                                                                          \
        _Pragma("unroll")                                                          \
        for (int c = 0; c < 4; c++) (VB)[c] = ace_scan_to_f32(vn[cls + c]);          \
    }

template <typename T>
__device__ __forceinline__ void gdn_scan_s128_body(int h_k, int h_v, int pair_mode, int n_tok,
                                                   int qkv_stride,
                                                   const T* __restrict__ q,
                                                   const T* __restrict__ k,
                                                   const T* __restrict__ v,
                                                   const float* __restrict__ gate,
                                                   const float* __restrict__ beta,
                                                   float* __restrict__ state, T* __restrict__ o) {
    const int S = 128;
    int head = blockIdx.x;
    int lane = threadIdx.x;
    int qs = (qkv_stride > 0) ? qkv_stride : (h_k * S);
    int vs = (qkv_stride > 0) ? qkv_stride : (h_v * S);
    int cx = lane & 1;                    /* 列组：2 组 x 4 个连续列 */
    int rg = lane >> 1;                   /* 行组：32 组 x 4 行 */
    int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k);
    int col = blockIdx.y * 8 + cx * 4;
    int c4 = blockIdx.y * 2 + cx;
    int r0 = rg * 4;
    int row = qh * S + r0;                /* q/k 内的行偏移 */
    int cls = head * S + col;             /* v/o 内的列偏移 */
    float4* sp = (float4*)(state + head * S);
    int rstride = h_v * (S / 4);

    float4 s[4];
#pragma unroll
    for (int r = 0; r < 4; r++) s[r] = sp[(r0 + r) * rstride + c4];

    /* 乒乓双缓冲：a_* 与 b_* 交替，下一 token 的 k/q/v 直接写进另一组寄存器，
     * 不做寄存器拷贝。拷贝版（单缓冲 + 结尾搬移）实测慢 1.8 倍——多出的
     * v_mov 打断了预取调度，访存延迟重新暴露在依赖链上。 */
    float a_k[4], a_q[4], a_v[4], b_k[4], b_q[4], b_v[4];
    GDN_SCAN_PREFETCH(a_k, a_q, a_v, 0)
    int t = 0;
    while (t < n_tok) {
        GDN_SCAN_PREFETCH(b_k, b_q, b_v, t + 1)
        GDN_SCAN_TOKEN(a_k, a_q, a_v, t)
        t++;
        if (t >= n_tok) break;
        GDN_SCAN_PREFETCH(a_k, a_q, a_v, t + 1)
        GDN_SCAN_TOKEN(b_k, b_q, b_v, t)
        t++;
    }

#pragma unroll
    for (int r = 0; r < 4; r++) sp[(r0 + r) * rstride + c4] = s[r];
}

#undef GDN_SCAN_TOKEN
#undef GDN_SCAN_PREFETCH

/* ---------------- S == 128 多 token 扫描入口（block=64，grid=(h_v,16)） ---------------- */

extern "C" __global__ void __launch_bounds__(64)
builtin_gdn_scan_s128_f32(int S, int h_k, int h_v, int pair_mode, int T, int qkv_stride,
                          const float* __restrict__ q, const float* __restrict__ k,
                          const float* __restrict__ v,
                          const float* __restrict__ gate, const float* __restrict__ beta,
                          float* __restrict__ state, float* __restrict__ o) {
    (void)S;
    gdn_scan_s128_body<float>(h_k, h_v, pair_mode, T, qkv_stride, q, k, v, gate, beta,
                              state, o);
}

extern "C" __global__ void __launch_bounds__(64)
builtin_gdn_scan_s128_f16(int S, int h_k, int h_v, int pair_mode, int T, int qkv_stride,
                          const __half* __restrict__ q, const __half* __restrict__ k,
                          const __half* __restrict__ v,
                          const float* __restrict__ gate, const float* __restrict__ beta,
                          float* __restrict__ state, __half* __restrict__ o) {
    (void)S;
    gdn_scan_s128_body<__half>(h_k, h_v, pair_mode, T, qkv_stride, q, k, v, gate, beta,
                               state, o);
}

extern "C" __global__ void __launch_bounds__(64)
builtin_gdn_scan_s128_bf16(int S, int h_k, int h_v, int pair_mode, int T, int qkv_stride,
                           const __hip_bfloat16* __restrict__ q,
                           const __hip_bfloat16* __restrict__ k,
                           const __hip_bfloat16* __restrict__ v,
                           const float* __restrict__ gate, const float* __restrict__ beta,
                           float* __restrict__ state, __hip_bfloat16* __restrict__ o) {
    (void)S;
    gdn_scan_s128_body<__hip_bfloat16>(h_k, h_v, pair_mode, T, qkv_stride, q, k, v, gate,
                                       beta, state, o);
}
