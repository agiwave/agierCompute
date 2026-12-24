/**
 * @file test_native_interop.c
 * @brief 测试外部运行时零拷贝互操作：包装原生流/设备指针 + 自定义配置异步启动。
 *
 * 模拟 Strata 等宿主引擎复用自身 hipStream_t / hipDeviceptr 的场景：
 *   - ace_stream_wrap_native / ace_buffer_wrap_native 不拥有底层资源
 *   - ace_kernel_launch_async 使用自定义 grid/block/shared_mem 在外部流上执行
 *   - ace_stream_destroy / ace_buffer_free 不销毁底层原生资源
 *
 * 返回 77 表示当前构建或 machine 无 HIP 设备（CTest SKIP_RETURN_CODE）。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "ace.h"
#include "ace_runtime.h"

#define CHECK(call, what) do { \
    ace_error_t _e = (call); \
    if (_e != ACE_OK) { \
        fprintf(stderr, "[interop] %s failed: %d (%s)\n", what, (int)_e, ace_error_string(_e)); \
        return 1; \
    } \
} while (0)

#ifdef TEST_NATIVE_INTEROP_HIP
#include <hip/hip_runtime.h>

ACE_KERNEL(interop_vec_add,
    void interop_vec_add(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);

int main(void) {
    int count = 0;
    if (ace_device_count(ACE_DEVICE_HIP, &count) != ACE_OK || count < 1) {
        printf("[interop] no HIP device, skip\n");
        return 77;
    }
    ace_device_t dev = NULL;
    if (ace_device_get(ACE_DEVICE_HIP, 0, &dev) != ACE_OK) {
        fprintf(stderr, "[interop] ace_device_get failed\n");
        return 1;
    }

    const int N = 4096;
    const size_t bytes = (size_t)N * sizeof(float);
    float ha[4096], hb[4096], hc[4096];
    for (int i = 0; i < N; i++) {
        ha[i] = (float)(i % 17) * 0.25f;
        hb[i] = (float)(i % 7) * 0.5f;
        hc[i] = -1.0f;
    }

    void *da = NULL, *db = NULL, *dc = NULL;
    hipStream_t st = NULL;
    if (hipMalloc(&da, bytes) != hipSuccess || hipMalloc(&db, bytes) != hipSuccess ||
        hipMalloc(&dc, bytes) != hipSuccess || hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess) {
        fprintf(stderr, "[interop] hip allocation failed\n");
        return 1;
    }
    hipMemcpy(da, ha, bytes, hipMemcpyHostToDevice);
    hipMemcpy(db, hb, bytes, hipMemcpyHostToDevice);

    ace_stream_t ast = NULL;
    ace_buffer_t aba = NULL, abb = NULL, abc = NULL;
    CHECK(ace_stream_wrap_native(dev, st, &ast), "ace_stream_wrap_native");
    CHECK(ace_buffer_wrap_native(dev, da, bytes, &aba), "ace_buffer_wrap_native a");
    CHECK(ace_buffer_wrap_native(dev, db, bytes, &abb), "ace_buffer_wrap_native b");
    CHECK(ace_buffer_wrap_native(dev, dc, bytes, &abc), "ace_buffer_wrap_native c");

    void* native_check = NULL;
    CHECK(ace_buffer_native_ptr(aba, &native_check), "ace_buffer_native_ptr");
    if (native_check != da) {
        fprintf(stderr, "[interop] native ptr mismatch\n");
        return 1;
    }

    int n = N;
    void* args[] = {&n, aba, abb, abc};
    int sizes[] = {sizeof(int), 0, 0, 0};
    ace_launch_config_t cfg = ace_launch_1d(N, 128);
    CHECK(ace_kernel_launch_async(dev, _ace_get_interop_vec_add(), ACE_DTYPE_FLOAT32,
                                   &cfg, args, sizes, 4, ast), "ace_kernel_launch_async");
    /* 不调用 ace_device_sync / ace_stream_sync：直接等外部流，验证流确实是复用而非新建 */
    if (hipStreamSynchronize(st) != hipSuccess) {
        fprintf(stderr, "[interop] hipStreamSynchronize failed\n");
        return 1;
    }
    hipMemcpy(hc, dc, bytes, hipMemcpyDeviceToHost);
    for (int i = 0; i < N; i++) {
        if (fabsf(hc[i] - (ha[i] + hb[i])) > 1e-5f) {
            fprintf(stderr, "[interop] value mismatch at %d: %f vs %f\n", i, hc[i], ha[i] + hb[i]);
            return 1;
        }
    }

    /* 释放 ACE 包装对象后，底层 hip 资源仍须有效（未出现 double free / 销毁） */
    ace_buffer_free(aba);
    ace_buffer_free(abb);
    ace_buffer_free(abc);
    ace_stream_destroy(ast);
    if (hipMemcpy(hc, dc, bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        fabsf(hc[0] - (ha[0] + hb[0])) > 1e-5f) {
        fprintf(stderr, "[interop] external memory invalid after ACE free\n");
        return 1;
    }
    hipFree(da); hipFree(db); hipFree(dc);
    (void)hipStreamDestroy(st);
    ace_device_release(dev);
    printf("Native_Interop_Test: PASS\n");
    return 0;
}
#else
int main(void) {
    printf("Native_Interop_Test: HIP not available, skip (77)\n");
    return 77;
}
#endif
