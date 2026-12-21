/**
 * @file hip_builtin_gdn_step.cpp
 * @brief HIP 后端内置 GDN step 内核（构建期 hipcc 静态编译为 hsaco）
 *
 * 几何与 k_gdn_step 原语一致：block=(32,8)=256 线程，threadIdx.x 为 32 列
 * 连续列（状态读写合并），threadIdx.y 为 8 个 row-group，每线程持 S/8 行
 * state 寄存器，经 LDS 做跨 row-group 归约。S<=128 寄存器快速路径；S>128
 * 两遍扫描通用路径。构建期静态编译为多架构 hsaco 嵌入后端库，运行时不走
 * HIPRTC。三个 extern "C" 入口对应 FLOAT32 / FLOAT16 / BFLOAT16。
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
