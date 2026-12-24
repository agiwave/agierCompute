/**
 * @file test_gateway.c
 * @brief 统一启动网关（ace_gateway_launch）正确性与统计测试
 *
 * 模拟宿主引擎（如 Strata）通过链接层把所有 GPU 启动重定向到 ACE 网关：
 *   - 未登记算子经 native 回调转发，保证已调优 AOT 内核性能零回退；
 *   - 登记到 ACE_KERNEL 的热算子走 ace_kernel_launch_async；
 *   - 两条路径共享同一 ACE 设备/流上下文，网关统计准确。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"

#define CHECK(call, what) do {                                        \
    ace_error_t _e = (call);                                          \
    if (_e != ACE_OK) {                                               \
        fprintf(stderr, "FAIL %s: %s\n", (what), ace_error_string(_e));\
        return 1;                                                     \
    }                                                                 \
} while (0)

/* 热算子：向 out[0..n) 写入 val */
ACE_KERNEL(gw_fill,
    void gw_fill(T* out, int n, float val) {
        if (GID < n) out[GID] = k_from_float(val);
    }
)

static int g_native_calls = 0;

/* 模拟宿主原生启动回调：写 val + 100 以区分路径 */
static ace_error_t mock_native_launch(const void* func,
                                      const size_t grid[3], const size_t block[3],
                                      void** args, size_t shared_mem, void* stream) {
    (void)func; (void)grid; (void)block; (void)shared_mem; (void)stream;
    float** out = (float**)args[0];
    int n = *(int*)args[1];
    float val = *(float*)args[2];
    for (int i = 0; i < n; i++) (*out)[i] = val + 100.0f;
    g_native_calls++;
    return ACE_OK;
}

static ace_error_t do_launch(const void* tag, float* out, int n, float val) {
    size_t grid[3] = {1, 1, 1}, block[3] = {128, 1, 1};
    void* args[3] = {&out, &n, &val};
    return ace_gateway_launch(tag, grid, block, args, 0, NULL, mock_native_launch);
}

int main(void) {
    /* 在 CPU 后端上做确定性路径验证 */
    setenv("ACE_GATEWAY_DEVICE", "cpu", 1);
    setenv("ACE_BACKEND_DIR", ACE_TEST_BACKEND_DIR, 1);

    const int N = 128;
    float* out = (float*)calloc(N, sizeof(float));
    if (!out) return 1;

    ace_device_t dev = ace_gateway_device();
    if (!dev) { fprintf(stderr, "FAIL ace_gateway_device returned NULL\n"); return 1; }

    unsigned long long l0, a0, n0;
    ace_gateway_stats(&l0, &a0, &n0);

    /* 1. 未登记算子：必须走 native 回调 */
    const void* tag_native = (const void*)0x1001;
    g_native_calls = 0;
    CHECK(do_launch(tag_native, out, N, 3.0f), "native gateway launch");
    if (g_native_calls != 1 || fabsf(out[0] - 103.0f) > 1e-5f) {
        fprintf(stderr, "FAIL native path: calls=%d out0=%f\n", g_native_calls, out[0]);
        return 1;
    }

    /* 2. 登记热算子：必须改走 ACE_KERNEL，不再调用 native */
    const void* tag_ace = (const void*)0x1002;
    int arg_sizes[3] = {0, (int)sizeof(int), (int)sizeof(float)};
    CHECK(ace_gateway_register_kernel(tag_ace,
                                      _ace_get_gw_fill(),
                                      ACE_DTYPE_FLOAT32, arg_sizes, 3, NULL),
          "ace_gateway_register_kernel");
    g_native_calls = 0;
    CHECK(do_launch(tag_ace, out, N, 3.0f), "ace gateway launch");
    if (g_native_calls != 0 || fabsf(out[0] - 3.0f) > 1e-5f ||
        fabsf(out[N - 1] - 3.0f) > 1e-5f) {
        fprintf(stderr, "FAIL ace path: calls=%d out0=%f outN=%f\n",
                g_native_calls, out[0], out[N - 1]);
        return 1;
    }

    /* 3. 过滤回调拒绝时回退原生内核 */
    const void* tag_filter = (const void*)0x1003;
    CHECK(ace_gateway_register_kernel(tag_filter, _ace_get_gw_fill(),
                                      ACE_DTYPE_FLOAT32, arg_sizes, 3, NULL),
          "register filter kernel");
    CHECK(ace_gateway_register_kernel(tag_filter, _ace_get_gw_fill(),
                                      ACE_DTYPE_FLOAT32, arg_sizes, 3,
                                      [](const void*, const size_t[3], const size_t[3],
                                         void** a, size_t, void*) -> int {
                                          return *(float*)a[2] <= 10.0f ? 1 : 0;
                                      }),
          "register filter");
    g_native_calls = 0;
    CHECK(do_launch(tag_filter, out, N, 3.0f), "filter accept launch");
    CHECK(do_launch(tag_filter, out, N, 20.0f), "filter reject launch");
    if (g_native_calls != 1 || fabsf(out[0] - 120.0f) > 1e-5f) {
        fprintf(stderr, "FAIL filter path: calls=%d out0=%f\n", g_native_calls, out[0]);
        return 1;
    }

    unsigned long long l1, a1, n1;
    ace_gateway_stats(&l1, &a1, &n1);
    if (l1 - l0 != 4 || a1 - a0 != 2 || n1 - n0 != 2) {
        fprintf(stderr, "FAIL stats: launches=%llu ace=%llu native=%llu\n",
                l1 - l0, a1 - a0, n1 - n0);
        return 1;
    }

    free(out);
    printf("Gateway_Test: PASS (launches=%llu, ace=%llu, native=%llu)\n",
           l1, a1, n1);
    return 0;
}
