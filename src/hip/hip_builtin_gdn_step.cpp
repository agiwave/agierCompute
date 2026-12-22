/**
 * @file hip_builtin_gdn_step.cpp
 * @brief HIP 后端内置 GDN step 内核（构建期 hipcc 静态编译为 hsaco）
 *
 * 两条几何：
 *  - S==128（Qwen4 形状）：block=(16,16)=256 线程，一 block 处理 1 个 head
 *    的 64 列 x 128 行。threadIdx.x 为 16 个列组（每组 4 个连续列，state 读写
 *    走 float4），threadIdx.y 为 16 个行组（每组 8 行）。wave 内先 __shfl_down
 *    归约 4 个行组，再经 LDS 合并 4 个 wave，全程只用 1KB 共享内存。
 *    state 每步要读两遍写一遍（共 6MB），float4 把访存指令数压到 1/4，
 *    三遍访存的用时因此接近纯拷贝带宽（MI50 实测 19.2 -> 11.1 us）。
 *  - 其他 S：block=(32,8)=256 线程，threadIdx.x 为 32 个连续列，threadIdx.y
 *    为 8 个行组，每线程持 S/8 行 state 寄存器。S<=128 寄存器快速路径，
 *    S>128 两遍扫描通用路径，任意 S 都有实现。
 * 构建期静态编译为多架构 hsaco 嵌入后端库，运行时不走 HIPRTC。每种 dtype
 * 两个 extern "C" 入口（通用 + S==128 快路径），host 按 S 选路。
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

__device__ __forceinline__ float ace_to_f32(float v) { return v; }
__device__ __forceinline__ float ace_to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float ace_to_f32(__hip_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ void ace_store_f32(float* p, float v) { *p = v; }
__device__ __forceinline__ void ace_store_f32(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void ace_store_f32(__hip_bfloat16* p, float v) {
    *p = __float2bfloat16(v);
}

/* ---------------------------------------------------------------------------
 * S == 128 快路径（Qwen4 形状）
 *
 * state 布局 [i][h_v][head 维内偏移]，第 i 行 128 列连续，行跨度 h_v*128。
 * block 覆盖 64 列 = 16 列组 x float4，覆盖 128 行 = 16 行组 x 8 行。
 * 归约：wave(=64 lane) 内同列组的 lane 相距 16，故偏移 32/16 的 shuffle
 * 恰好把 wave 内 4 个行组合起来；4 个 wave 的部分和经 LDS 合并。
 * ------------------------------------------------------------------------- */
template <typename T>
__device__ __forceinline__ void gdn_step_s128_body(int h_k, int h_v, int pair_mode,
                                                   const T* q, const T* k, const T* v,
                                                   const float* gate, const float* beta,
                                                   float* state, T* o, float* red) {
    const int S = 128;
    int head = blockIdx.x;
    int cx = threadIdx.x;                 /* 列组：4 个连续列 */
    int rg = threadIdx.y;                 /* 行组：8 行 */
    int wave = threadIdx.y / 4;
    int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k);
    int col = blockIdx.y * 64 + cx * 4;
    int c4 = blockIdx.y * 16 + cx;        /* state 的 float4 列偏移 */
    float g = expf(gate[head]);
    float b = beta[head];
    int r0 = rg * 8;
    float4* sp = (float4*)(state + head * S);
    int rstride = h_v * (S / 4);          /* 行间跨度（float4 个单位） */

    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; r++) s[r] = sp[(r0 + r) * rstride + c4];

    float kk[8], qq[8];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        kk[r] = ace_to_f32(k[qh * S + r0 + r]);
        qq[r] = ace_to_f32(q[qh * S + r0 + r]);
    }

    float sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 8; r++) {
        float w = g * kk[r];
        sk[0] += s[r].x * w;
        sk[1] += s[r].y * w;
        sk[2] += s[r].z * w;
        sk[3] += s[r].w * w;
    }
#pragma unroll
    for (int off = 32; off >= 16; off >>= 1) {
        sk[0] += __shfl_down(sk[0], off);
        sk[1] += __shfl_down(sk[1], off);
        sk[2] += __shfl_down(sk[2], off);
        sk[3] += __shfl_down(sk[3], off);
    }
    if (rg % 4 == 0) {
        int base = (wave * 16 + cx) * 4;
        red[base + 0] = sk[0];
        red[base + 1] = sk[1];
        red[base + 2] = sk[2];
        red[base + 3] = sk[3];
    }
    __syncthreads();
    float d[4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
        float tot = red[(0 * 16 + cx) * 4 + c] + red[(1 * 16 + cx) * 4 + c] +
                    red[(2 * 16 + cx) * 4 + c] + red[(3 * 16 + cx) * 4 + c];
        d[c] = (ace_to_f32(v[head * S + col + c]) - tot) * b;
    }

    float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 8; r++) {
        float4 ns;
        ns.x = s[r].x * g + kk[r] * d[0];
        ns.y = s[r].y * g + kk[r] * d[1];
        ns.z = s[r].z * g + kk[r] * d[2];
        ns.w = s[r].w * g + kk[r] * d[3];
        sp[(r0 + r) * rstride + c4] = ns;
        ov[0] += ns.x * qq[r];
        ov[1] += ns.y * qq[r];
        ov[2] += ns.z * qq[r];
        ov[3] += ns.w * qq[r];
    }
#pragma unroll
    for (int off = 32; off >= 16; off >>= 1) {
        ov[0] += __shfl_down(ov[0], off);
        ov[1] += __shfl_down(ov[1], off);
        ov[2] += __shfl_down(ov[2], off);
        ov[3] += __shfl_down(ov[3], off);
    }
    __syncthreads();
    if (rg % 4 == 0) {
        int base = (wave * 16 + cx) * 4;
        red[base + 0] = ov[0];
        red[base + 1] = ov[1];
        red[base + 2] = ov[2];
        red[base + 3] = ov[3];
    }
    __syncthreads();
    if (rg == 0) {
        float rs = rsqrtf((float)S);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            float tot = red[(0 * 16 + cx) * 4 + c] + red[(1 * 16 + cx) * 4 + c] +
                        red[(2 * 16 + cx) * 4 + c] + red[(3 * 16 + cx) * 4 + c];
            ace_store_f32(&o[head * S + col + c], tot * rs);
        }
    }
}

/* ---------------------------------------------------------------------------
 * 通用路径（任意 S）：block=(32,8)，threadIdx.x 为 32 个连续列
 * ------------------------------------------------------------------------- */
template <typename T>
__device__ __forceinline__ void gdn_step_body(int S, int h_k, int h_v, int pair_mode,
                                              const T* q, const T* k, const T* v,
                                              const float* gate, const float* beta,
                                              float* state, T* o, float* work) {
    int head = blockIdx.x;
    int col = blockIdx.y * 32 + threadIdx.x;
    int rg = threadIdx.y;
    int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k);
    float g = expf(gate[head]);
    float b = beta[head];
    bool valid = col < S;
    float ov = 0.0f;

    if (S <= 128) {
        int rpg = (S + 7) / 8;
        float s[16];
        #pragma unroll
        for (int r = 0; r < 16; r++) {
            int i = rg * rpg + r;
            s[r] = (r < rpg && valid && i < S)
                ? state[((i * h_v) + head) * S + col] : 0.0f;
        }
        float sk = 0.0f;
        for (int r = 0; r < rpg; r++) {
            int i = rg * rpg + r;
            if (valid && i < S) sk += (s[r] * g) * ace_to_f32(k[qh * S + i]);
        }
        work[rg * 32 + threadIdx.x] = sk;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int grp = 0; grp < 8; grp++) tot += work[grp * 32 + threadIdx.x];
        float d = valid ? (ace_to_f32(v[head * S + col]) - tot) * b : 0.0f;
        for (int r = 0; r < rpg; r++) {
            int i = rg * rpg + r;
            if (valid && i < S) {
                float kk = ace_to_f32(k[qh * S + i]);
                float si = s[r] * g + kk * d;
                state[((i * h_v) + head) * S + col] = si;
                ov += si * ace_to_f32(q[qh * S + i]);
            }
        }
        work[rg * 32 + threadIdx.x] = ov;
        __syncthreads();
        if (rg == 0 && valid) {
            float tot_o = 0.0f;
            #pragma unroll
            for (int grp = 0; grp < 8; grp++) tot_o += work[grp * 32 + threadIdx.x];
            ace_store_f32(&o[head * S + col], tot_o * rsqrtf((float)S));
        }
    } else {
        float sk = 0.0f;
        for (int i = rg; i < S; i += 8) {
            if (valid)
                sk += (state[((i * h_v) + head) * S + col] * g) * ace_to_f32(k[qh * S + i]);
        }
        work[rg * 32 + threadIdx.x] = sk;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int grp = 0; grp < 8; grp++) tot += work[grp * 32 + threadIdx.x];
        float d = valid ? (ace_to_f32(v[head * S + col]) - tot) * b : 0.0f;
        for (int i = rg; i < S; i += 8) {
            if (valid) {
                float kk = ace_to_f32(k[qh * S + i]);
                int off = ((i * h_v) + head) * S + col;
                float si = state[off] * g + kk * d;
                state[off] = si;
                ov += si * ace_to_f32(q[qh * S + i]);
            }
        }
        work[rg * 32 + threadIdx.x] = ov;
        __syncthreads();
        if (rg == 0 && valid) {
            float tot_o = 0.0f;
            #pragma unroll
            for (int grp = 0; grp < 8; grp++) tot_o += work[grp * 32 + threadIdx.x];
            ace_store_f32(&o[head * S + col], tot_o * rsqrtf((float)S));
        }
    }
}

/* ---------------- 通用入口 ---------------- */

extern "C" __global__ void __launch_bounds__(256)
builtin_gdn_step_f32(int S, int h_k, int h_v, int pair_mode,
                     const float* q, const float* k, const float* v,
                     const float* gate, const float* beta,
                     float* state, float* o) {
    __shared__ float work[256];
    gdn_step_body<float>(S, h_k, h_v, pair_mode, q, k, v, gate, beta, state, o, work);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gdn_step_f16(int S, int h_k, int h_v, int pair_mode,
                     const __half* q, const __half* k, const __half* v,
                     const float* gate, const float* beta,
                     float* state, __half* o) {
    __shared__ float work[256];
    gdn_step_body<__half>(S, h_k, h_v, pair_mode, q, k, v, gate, beta, state, o, work);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gdn_step_bf16(int S, int h_k, int h_v, int pair_mode,
                      const __hip_bfloat16* q, const __hip_bfloat16* k,
                      const __hip_bfloat16* v,
                      const float* gate, const float* beta,
                      float* state, __hip_bfloat16* o) {
    __shared__ float work[256];
    gdn_step_body<__hip_bfloat16>(S, h_k, h_v, pair_mode, q, k, v, gate, beta, state, o, work);
}

/* ---------------- S == 128 快路径入口 ---------------- */

extern "C" __global__ void __launch_bounds__(256)
builtin_gdn_step_s128_f32(int S, int h_k, int h_v, int pair_mode,
                          const float* q, const float* k, const float* v,
                          const float* gate, const float* beta,
                          float* state, float* o) {
    __shared__ float red[256];
    (void)S;
    gdn_step_s128_body<float>(h_k, h_v, pair_mode, q, k, v, gate, beta, state, o, red);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gdn_step_s128_f16(int S, int h_k, int h_v, int pair_mode,
                          const __half* q, const __half* k, const __half* v,
                          const float* gate, const float* beta,
                          float* state, __half* o) {
    __shared__ float red[256];
    (void)S;
    gdn_step_s128_body<__half>(h_k, h_v, pair_mode, q, k, v, gate, beta, state, o, red);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gdn_step_s128_bf16(int S, int h_k, int h_v, int pair_mode,
                           const __hip_bfloat16* q, const __hip_bfloat16* k,
                           const __hip_bfloat16* v,
                           const float* gate, const float* beta,
                           float* state, __hip_bfloat16* o) {
    __shared__ float red[256];
    (void)S;
    gdn_step_s128_body<__hip_bfloat16>(h_k, h_v, pair_mode, q, k, v, gate, beta, state, o, red);
}
