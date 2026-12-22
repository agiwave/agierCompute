/**
 * @file hip_builtin_blas.c
 * @brief HIP 后端外部 BLAS 互操作（可选加速内置内核 builtin_blas_gemm）
 *
 * 与 Strata 的 `STRATA_HIP_PROMPT_F16`（rocBLAS prompt 路径）对齐：大 M/N/K 的
 * 稠密 GEMM 交给 rocBLAS（厂商内核实测解表），小形状与量化权重仍走自研内核。
 *
 * 约定（与 include/ace.h 的 ace_blas_gemm 一致）：
 *   A[M, K] 行主序、C[M, N] 行主序，类型 T = FLOAT32 / FLOAT16 / BFLOAT16；
 *   trans_b = 0：B 为 [K, N]；trans_b = 1：B 为 [N, K]（均行主序）。
 *   C = A * B（alpha = 1, beta = 0）。
 *
 * 行主序调用列主序 BLAS 的标准做法：C(行主序 MxN) 视作 C^T 的列主序 NxM，
 * 于是 C^T = B^T * A^T，交换 A/B 角色即可，不需要额外转置拷贝：
 *   rocblas m = N, n = M, k = K,
 *   第一个操作数为 B（trans_b=0 时 op = none，ld = N；trans_b=1 时 op = transpose，ld = K）；
 *   第二个操作数为 A（op = none，ld = K）；C 的 ld = N。
 *
 * 构建期由 CMake 探测 rocBLAS；未探测到时本文件不注册该内核，
 * 调用方通过 ace_blas_gemm_available() 拿到 0 并回退到 k_gemm_tile。
 */
#include "hip_backend.h"

#include <string.h>

#ifdef HIP_AVAILABLE
#if defined(ACE_HIP_ROCBLAS) && ACE_HIP_ROCBLAS

#include <rocblas/rocblas.h>

#define ACE_MAX_HIP_BLAS_DEVS 16

typedef struct {
    void* dev;
    rocblas_handle handle;
} hip_blas_entry_t;

static hip_blas_entry_t g_hip_blas[ACE_MAX_HIP_BLAS_DEVS];
static int g_hip_blas_count = 0;

static rocblas_handle hip_blas_handle(void* dev, hip_device_t* d) {
    for (int i = 0; i < g_hip_blas_count; i++) {
        if (g_hip_blas[i].dev == dev) return g_hip_blas[i].handle;
    }
    if (g_hip_blas_count >= ACE_MAX_HIP_BLAS_DEVS) return NULL;
    hipSetDevice(d->device_id);
    rocblas_handle h = NULL;
    if (rocblas_create_handle(&h) != rocblas_status_success || !h) return NULL;
    rocblas_set_pointer_mode(h, rocblas_pointer_mode_host);
    g_hip_blas[g_hip_blas_count].dev = dev;
    g_hip_blas[g_hip_blas_count].handle = h;
    g_hip_blas_count++;
    return h;
}

static rocblas_datatype hip_blas_dtype(ace_dtype_t dt) {
    switch (dt) {
        case ACE_DTYPE_FLOAT16: return rocblas_datatype_f16_r;
        case ACE_DTYPE_BFLOAT16: return rocblas_datatype_bf16_r;
        default: return rocblas_datatype_f32_r;
    }
}

ace_error_t hip_builtin_blas_gemm_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)cfg;
    (void)sizes;
    if (!dev || !args || nargs != 7) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int N = *(const int*)args[1];
    int K = *(const int*)args[2];
    int trans_b = *(const int*)args[3];
    if (M <= 0 || N <= 0 || K <= 0) return ACE_ERROR_INVALID;
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
    rocblas_handle h = hip_blas_handle(dev, d);
    if (!h) return ACE_ERROR_BACKEND;
    if (rocblas_set_stream(h, stream ? (hipStream_t)stream : 0) !=
        rocblas_status_success) return ACE_ERROR_BACKEND;

    hip_buffer_t* ba = (hip_buffer_t*)args[4];
    hip_buffer_t* bb = (hip_buffer_t*)args[5];
    hip_buffer_t* bc = (hip_buffer_t*)args[6];
    if (!ba || !bb || !bc || !ba->ptr || !bb->ptr || !bc->ptr) return ACE_ERROR_INVALID;

    /* 列主序视图：C^T(N x M) = Bop(N x K) * A(K x M) */
    rocblas_operation op_b = trans_b ? rocblas_operation_transpose : rocblas_operation_none;
    int ld_b = trans_b ? K : N;
    rocblas_datatype ty = hip_blas_dtype(dtype);
    float alpha = 1.0f, beta = 0.0f;

    /* rocBLAS 3.x 起的 C/D 形式（C 为 beta 累加输入，D 为输出，这里两者同一块内存、
     * beta = 0，所以 C 的内容被忽略）。使用 rocBLAS 5.x 时这里是 24 个参数。 */
    rocblas_status st = rocblas_gemm_ex(
        h, op_b, rocblas_operation_none,
        (rocblas_int)N, (rocblas_int)M, (rocblas_int)K,
        &alpha,
        bb->ptr, ty, (rocblas_int)ld_b,
        ba->ptr, ty, (rocblas_int)K,
        &beta,
        bc->ptr, ty, (rocblas_int)N,
        bc->ptr, ty, (rocblas_int)N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) return ACE_ERROR_LAUNCH;
    return ACE_OK;
}

#else  /* !ACE_HIP_ROCBLAS */

ace_error_t hip_builtin_blas_gemm_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)dev; (void)dtype; (void)cfg; (void)args; (void)sizes; (void)nargs; (void)stream;
    return ACE_ERROR_BACKEND;
}

#endif /* ACE_HIP_ROCBLAS */
#endif /* HIP_AVAILABLE */
