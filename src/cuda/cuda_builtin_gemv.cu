/**
 * @file cuda_builtin_gemv.cu
 * @brief CUDA 后端内置量化 GEMV 内核（构建期 nvcc 静态编译为 fatbin）
 *
 * 覆盖 builtin_gemv（Q4_K/Q5_K/Q6_K/Q4_0/Q8_0/Q8_PACKED）与
 * builtin_gemv_batch（small-M 验证窗口）。三个 extern "C" 入口按激活/输出
 * dtype 特化（FLOAT32/FLOAT16/BFLOAT16），fmt 在设备端分发到编译期特化的
 * 格式策略。静态编译让循环展开与解码调度在构建期完成，运行时不经过 NVRTC。
 */
#include "../gemv_quant_device.h"

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_f32(const float* x, const unsigned int* w, const float* sc, float* y,
                 int N, int K, int fmt) {
    ace_gemv_dispatch<float>(x, w, sc, y, N, K, fmt);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_f16(const __half* x, const unsigned int* w, const float* sc, __half* y,
                 int N, int K, int fmt) {
    ace_gemv_dispatch<__half>(x, w, sc, y, N, K, fmt);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_bf16(const ace_bf16_t* x, const unsigned int* w, const float* sc, ace_bf16_t* y,
                  int N, int K, int fmt) {
    ace_gemv_dispatch<ace_bf16_t>(x, w, sc, y, N, K, fmt);
}


/* v1.15.0：Q5_K / Q6_K 单列专用入口（见 gemv_quant_device.h 的说明）。
 * 与主入口分开是为了不让多条 K 量化快路径的寄存器需求互相叠加。 */
extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q5k_f32(const float* x, const unsigned int* w, const float* sc, float* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<float, AceQ5KFastDec, AceFmtQ5K>(x, w, y, N, K);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q5k_f16(const __half* x, const unsigned int* w, const float* sc, __half* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<__half, AceQ5KFastDec, AceFmtQ5K>(x, w, y, N, K);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q5k_bf16(const ace_bf16_t* x, const unsigned int* w, const float* sc, ace_bf16_t* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<ace_bf16_t, AceQ5KFastDec, AceFmtQ5K>(x, w, y, N, K);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q6k_f32(const float* x, const unsigned int* w, const float* sc, float* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<float, AceQ6KFastDec, AceFmtQ6K>(x, w, y, N, K);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q6k_f16(const __half* x, const unsigned int* w, const float* sc, __half* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<__half, AceQ6KFastDec, AceFmtQ6K>(x, w, y, N, K);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_q6k_bf16(const ace_bf16_t* x, const unsigned int* w, const float* sc, ace_bf16_t* y,
                          int N, int K, int fmt) {
    (void)sc; (void)fmt;
    ace_gemv_kfmt_entry<ace_bf16_t, AceQ6KFastDec, AceFmtQ6K>(x, w, y, N, K);
}

/* v1.12.0：batch 入口额外声明 LDS 激活切片工作区（8 行 × 512 元素 fp32 = 16KB），
 * 由 dispatch 下传到 LDS 分块快路径；旧回退路径不使用。 */
extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_batch_f32(const float* x, const unsigned int* w, float* y,
                       int N, int K, int M, int fmt) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_batch_dispatch<float>(x, w, y, N, K, M, fmt, xs);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_batch_f16(const __half* x, const unsigned int* w, __half* y,
                       int N, int K, int M, int fmt) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_batch_dispatch<__half>(x, w, y, N, K, M, fmt, xs);
}

extern "C" __global__ void __launch_bounds__(256)
builtin_gemv_batch_bf16(const ace_bf16_t* x, const unsigned int* w, ace_bf16_t* y,
                        int N, int K, int M, int fmt) {
    __shared__ __align__(16) float xs[8 * ACE_GEMV_BATCH_SLAB];
    ace_gemv_batch_dispatch<ace_bf16_t>(x, w, y, N, K, M, fmt, xs);
}
