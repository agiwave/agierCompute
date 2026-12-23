/**
 * @file hip_builtin_gemv.cpp
 * @brief HIP 后端内置量化 GEMV 内核（构建期 hipcc 静态编译为 hsaco）
 *
 * 与 CUDA 版本共用 src/gemv_quant_device.h 的设备端模板实现：每 wave 处理
 * 4 行输出（batch 2 行），8 元素分块共享 x，wave 内 shuffle 归约（gfx906
 * wave64 自动多做一级 32 步归约）。batch 路径 v1.12.0 起把激活按 512 元素
 * 切片搬进 LDS（fp32），权重只从全局读一次，入口声明 16KB LDS 工作区。
 * 构建期编译为多架构 hsaco 嵌入后端库，运行时不经过 HIPRTC。
 */
#include "../gemv_quant_device.h"
#include "../moe_device.h"

/* v1.17.0：F32 入口额外声明整行激活的 LDS 暂存区（16KB），Q8_0/Q8_PACKED
 * 单列快路径把激活搬到 LDS 后再读（F16/BF16 入口不声明、传 NULL）。 */
extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_f32(const float* x, const unsigned int* w, const float* sc, float* y,
                 int N, int K, int fmt) {
    __shared__ __align__(16) float xs[ACE_GEMV_Q80_LDS_MAXK];
    ace_gemv_dispatch<float>(x, w, sc, y, N, K, fmt, xs);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_f16(const __half* x, const unsigned int* w, const float* sc, __half* y,
                 int N, int K, int fmt) {
    ace_gemv_dispatch<__half>(x, w, sc, y, N, K, fmt, NULL);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_bf16(const ace_bf16_t* x, const unsigned int* w, const float* sc, ace_bf16_t* y,
                  int N, int K, int fmt) {
    ace_gemv_dispatch<ace_bf16_t>(x, w, sc, y, N, K, fmt, NULL);
}


/* v1.15.0：Q5_K / Q6_K 单列专用入口（见 gemv_quant_device.h 的说明）。
 * 与主入口分开是为了不让多条 K 量化快路径的寄存器需求互相叠加。
 * v1.17.0：F32 入口声明整行激活 LDS 暂存区（16KB），F16/BF16 传 NULL。 */
extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q5k_f32(const float* x, const unsigned int* w, const float* sc, float* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    __shared__ __align__(16) float xs[ACE_GEMV_Q80_LDS_MAXK];
    ace_gemv_kfmt_entry<float, AceQ5KFastDec, AceFmtQ5K>(x, w, y, N, K, xs);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q5k_f16(const __half* x, const unsigned int* w, const float* sc, __half* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<__half, AceQ5KFastDec, AceFmtQ5K>(x, w, y, N, K, NULL);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q5k_bf16(const ace_bf16_t* x, const unsigned int* w, const float* sc, ace_bf16_t* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<ace_bf16_t, AceQ5KFastDec, AceFmtQ5K>(x, w, y, N, K, NULL);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q6k_f32(const float* x, const unsigned int* w, const float* sc, float* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    __shared__ __align__(16) float xs[ACE_GEMV_Q80_LDS_MAXK];
    ace_gemv_kfmt_entry<float, AceQ6KFastDec, AceFmtQ6K>(x, w, y, N, K, xs);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q6k_f16(const __half* x, const unsigned int* w, const float* sc, __half* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<__half, AceQ6KFastDec, AceFmtQ6K>(x, w, y, N, K, NULL);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q6k_bf16(const ace_bf16_t* x, const unsigned int* w, const float* sc, ace_bf16_t* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<ace_bf16_t, AceQ6KFastDec, AceFmtQ6K>(x, w, y, N, K, NULL);
}

/* v1.12.0：batch 入口额外声明 LDS 激活切片工作区（8 行 × 512 元素 fp32 = 16KB），
 * 由 dispatch 下传到 LDS 分块快路径；旧回退路径不使用。 */
extern "C" __global__ void __launch_bounds__(256, 4)
builtin_gemv_batch_f32(const float* x, const unsigned int* w, float* y,
                       int N, int K, int M, int fmt) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_batch_dispatch<float>(x, w, y, N, K, M, fmt, xs);
}

extern "C" __global__ void __launch_bounds__(256, 4)
builtin_gemv_batch_f16(const __half* x, const unsigned int* w, __half* y,
                       int N, int K, int M, int fmt) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_batch_dispatch<__half>(x, w, y, N, K, M, fmt, xs);
}

extern "C" __global__ void __launch_bounds__(256, 4)
builtin_gemv_batch_bf16(const ace_bf16_t* x, const unsigned int* w, ace_bf16_t* y,
                        int N, int K, int M, int fmt) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_batch_dispatch<ace_bf16_t>(x, w, y, N, K, M, fmt, xs);
}

/* v1.25.0：Q8_PACKED 的 small-M batch 入口（投机解码验证窗口）。单列
 * builtin_gemv 的 batch ABI 没有 sc，这里单独一个入口，参数里带上缩放。 */
extern "C" __global__ void __launch_bounds__(256, 4)
builtin_gemv_batch_q8_f32(const float* x, const unsigned int* w, const float* sc, float* y,
                          int N, int K, int M) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_batch_q8_dispatch<float>(x, w, sc, y, N, K, M, xs);
}

extern "C" __global__ void __launch_bounds__(256, 4)
builtin_gemv_batch_q8_f16(const __half* x, const unsigned int* w, const float* sc, __half* y,
                          int N, int K, int M) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_batch_q8_dispatch<__half>(x, w, sc, y, N, K, M, xs);
}

extern "C" __global__ void __launch_bounds__(256, 4)
builtin_gemv_batch_q8_bf16(const ace_bf16_t* x, const unsigned int* w, const float* sc,
                           ace_bf16_t* y, int N, int K, int M) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_batch_q8_dispatch<ace_bf16_t>(x, w, sc, y, N, K, M, xs);
}

/* v1.36.0：Q8_0 的 small-M batch 入口（lane 独占一行，见 gemv_quant_device.h）。
 * 单独一个入口，避免这条几何的寄存器需求叠加到主 batch 入口上。 */
extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_batch_q80_f32(const float* x, const unsigned int* w, const float* sc, float* y,
                           int N, int K, int M) {
    (void)sc;
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_q8_0_batch_lds_entry<float>(x, w, y, N, K, M, xs);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_batch_q80_f16(const __half* x, const unsigned int* w, const float* sc, __half* y,
                           int N, int K, int M) {
    (void)sc;
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_q8_0_batch_lds_entry<__half>(x, w, y, N, K, M, xs);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_batch_q80_bf16(const ace_bf16_t* x, const unsigned int* w, const float* sc,
                            ace_bf16_t* y, int N, int K, int M) {
    (void)sc;
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_q8_0_batch_lds_entry<ace_bf16_t>(x, w, y, N, K, M, xs);
}

/* v1.26.0：SLAB=1024 的变体（小 N 用：屏障次数减半）。 */
extern "C" __global__ void __launch_bounds__(256, 4)
builtin_gemv_batch_q8s_f32(const float* x, const unsigned int* w, const float* sc, float* y,
                            int N, int K, int M) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_Q8_SLAB];
    ace_gemv_batch_q8_dispatch_s1024<float>(x, w, sc, y, N, K, M, xs);
}

extern "C" __global__ void __launch_bounds__(256, 4)
builtin_gemv_batch_q8s_f16(const __half* x, const unsigned int* w, const float* sc, __half* y,
                            int N, int K, int M) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_Q8_SLAB];
    ace_gemv_batch_q8_dispatch_s1024<__half>(x, w, sc, y, N, K, M, xs);
}

extern "C" __global__ void __launch_bounds__(256, 4)
builtin_gemv_batch_q8s_bf16(const ace_bf16_t* x, const unsigned int* w, const float* sc,
                             ace_bf16_t* y, int N, int K, int M) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_Q8_SLAB];
    ace_gemv_batch_q8_dispatch_s1024<ace_bf16_t>(x, w, sc, y, N, K, M, xs);
}

/* v1.39.0：router GEMV + top-K softmax 融合（builtin_gemv_topk）
 *
 * 为什么值得融合：MoE 路由是"2048 -> 256 的 Q8_PACKED 单列 GEMV"紧跟
 * "256 个 logit 的 top-8 softmax"（每层一次，decode 时 48 层 = 48 次）。
 * 图内重放实测两者分别是 3.4 / 6.68 us，而空内核地板就已经是 1.3 / 2.5 us：
 * topk 真正的工作只有 ~4 us，剩下全是"再发一次内核"的代价（整条链路里
 * 每次发射 2.5~3 us）。这里让 GEMV 的最后一个块顺手做 topk，省掉那次发射。
 *
 * 收尾的同步：每个块在结束时 __threadfence() + atomicAdd 计数，抢到最后一个
 * 的块负责收尾，并把计数清零留给下一次（所以设备端计数器初值只需 0 一次，
 * 之后恒为 0）。因为只有一个块做收尾、其余块此时已返回，收尾段**不能用
 * __syncthreads**（topk 主体为此改成无屏障版本，见 moe_device.h）。
 *
 * logits 的 dtype 跟激活一致（F16 时 logits 也是 F16），topk 主体读入时转换，
 * 结果与"float logits + 独立 topk"逐位一致。 */
#define ACE_GEMV_TOPK_ENTRY(DT, SFX) \
extern "C" __global__ void __launch_bounds__(256) \
builtin_gemv_q8_topk_##SFX(const DT* x, const unsigned int* w, const float* sc, DT* y, \
                           int N, int K, int ktop, int normalize, int* ctr, \
                           int* tidx, float* twt) { \
    __shared__ int is_last; \
    const int tid = (int)threadIdx.x; \
    ace_gemv_q8_body<DT>(x, w, sc, y, N, K, NULL); \
    if (tid == 0) { \
        __threadfence(); \
        const int old = atomicAdd(ctr, 1); \
        is_last = (old == (int)gridDim.x - 1) ? 1 : 0; \
        if (is_last) *ctr = 0; \
    } \
    __syncthreads(); \
    if (!is_last) return; \
    const int ws = (int)warpSize; \
    if (tid >= ws) return; \
    const int per = (N + ws - 1) / ws; \
    if (per <= 4) \
        ace_topk_softmax_wave_lane<4, DT>(N, ktop, normalize, y, tid, ws, tidx, twt); \
    else if (per <= 8) \
        ace_topk_softmax_wave_lane<8, DT>(N, ktop, normalize, y, tid, ws, tidx, twt); \
    else \
        ace_topk_softmax_wave_lane<0, DT>(N, ktop, normalize, y, tid, ws, tidx, twt); \
}
ACE_GEMV_TOPK_ENTRY(float, f32)
ACE_GEMV_TOPK_ENTRY(__half, f16)
ACE_GEMV_TOPK_ENTRY(ace_bf16_t, bf16)
