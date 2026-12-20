/**
 * @file native_kernels.cu
 * @brief 预编译直通路径的参考内核（用 nvcc 离线编译为 fatbin）
 *
 * 编译：
 *   nvcc -fatbin -arch=native native_kernels.cu -o native_fatbin.fatbin
 *
 * 与 ace.h 中 ACE_KERNEL(saxpy_jit, ...) 的 JIT 内核同源，
 * 用于验证直通路径与 JIT 路径结果一致。
 */
extern "C" __global__ void saxpy_native(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}