/**
 * @file test_mixed_dtype.c
 * @brief 双类型内核 ACE_KERNEL_MIXED 正确性测试（CPU/CUDA/OpenCL/HIP/Vulkan）
 *
 * 验证机制：
 *  - 一份内核源码同时使用 T（dtype）与 T2（cfg->dtype2）两种模板类型；
 *  - k_to_float/k_from_float（T）与 k_to_float2/k_from_float2（T2）转换辅助；
 *  - 同一内核在不同 (dtype, dtype2) 组合下缓存键隔离，不串编译结果；
 *  - 普通 ACE_KERNEL 不受影响（零组合实例化开销）。
 * 每个用例均与主机参考实现逐元素比对。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

/* 双类型内核 1：T 输入、T2 权重与输出，验证 T->float 与 float->T2 */
ACE_KERNEL_MIXED(mix_widen_mul,
    void mix_widen_mul(T* X, T2* W, T2* Y, int n) {
        if (GID < n) {
            float x = k_to_float(X[GID]);
            float w = k_to_float2(W[GID]);
            Y[GID] = k_from_float2(x * w + 1.0f);
        }
    }
)

/* 双类型内核 2：T2 输入、T 输入与输出，验证 T2->float 与 float->T */
ACE_KERNEL_MIXED(mix_narrow_add,
    void mix_narrow_add(T2* A, T* B, T* Y, int n) {
        if (GID < n) {
            float a = k_to_float2(A[GID]);
            float b = k_to_float(B[GID]);
            Y[GID] = k_from_float(a + b);
        }
    }
)

typedef struct {
    ace_dtype_t t;
    ace_dtype_t t2;
    const char* name;
    float tol_t;   /* T 输出的容差 */
    float tol_t2;  /* T2 输出的容差 */
} mix_pair_t;

static mix_pair_t g_pairs[] = {
    {ACE_DTYPE_FLOAT16,  ACE_DTYPE_FLOAT32,  "F16->F32",  3e-2f, 1e-4f},
    {ACE_DTYPE_BFLOAT16, ACE_DTYPE_FLOAT32,  "BF16->F32", 3e-1f, 1e-4f},
    {ACE_DTYPE_FLOAT32,  ACE_DTYPE_FLOAT16,  "F32->F16",  1e-4f, 3e-2f},
    {ACE_DTYPE_FLOAT16,  ACE_DTYPE_BFLOAT16, "F16->BF16", 3e-2f, 3e-1f},
    {ACE_DTYPE_FLOAT32,  ACE_DTYPE_FLOAT32,  "F32->F32",  1e-4f, 1e-4f},
};

static float host_read(const unsigned char* raw, int idx, ace_dtype_t dtype) {
    const unsigned char* p = raw + (size_t)idx * ace_dtype_size(dtype);
    if (dtype == ACE_DTYPE_FLOAT32) { float v; memcpy(&v, p, sizeof(v)); return v; }
    uint16_t h; memcpy(&h, p, sizeof(h));
    if (dtype == ACE_DTYPE_FLOAT16) return ace_float16_to_float(h);
    if (dtype == ACE_DTYPE_BFLOAT16) return ace_bfloat16_to_float(h);
    return 0.0f;
}

static void host_write(unsigned char* raw, int idx, ace_dtype_t dtype, float v) {
    unsigned char* p = raw + (size_t)idx * ace_dtype_size(dtype);
    if (dtype == ACE_DTYPE_FLOAT32) { memcpy(p, &v, sizeof(v)); return; }
    uint16_t h = (dtype == ACE_DTYPE_FLOAT16) ? ace_float_to_float16(v) : ace_float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

static int upload(ace_device_t dev, size_t bytes, const void* data, ace_buffer_t* out) {
    ace_buffer_t b = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &b) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(b, data, bytes) == ACE_OK);
    *out = b;
    return ACE_TEST_PASS;
}

static ace_launch_config_t mix_launch(size_t n, ace_dtype_t dtype2) {
    ace_launch_config_t cfg = ace_launch_1d(n, 64);
    cfg.dtype2 = dtype2;
    return cfg;
}

/* 验证 mix_widen_mul 与 mix_narrow_add 在同一 (t, t2) 组合下的正确性 */
static int run_pair(ace_device_t dev, const mix_pair_t* pair) {
    const int n = 64;
    const size_t bt = (size_t)n * ace_dtype_size(pair->t);
    const size_t bt2 = (size_t)n * ace_dtype_size(pair->t2);

    unsigned char* hx = (unsigned char*)calloc(1, bt);
    unsigned char* hw = (unsigned char*)calloc(1, bt2);
    unsigned char* hy = (unsigned char*)calloc(1, bt2);
    ACE_TEST_CHECK(hx && hw && hy);
    for (int i = 0; i < n; i++) {
        host_write(hx, i, pair->t, (float)((i * 3) % 9 - 4) * 0.25f);
        host_write(hw, i, pair->t2, (float)((i * 5) % 7 - 3) * 0.25f);
    }
    ace_buffer_t bx, bw, by;
    ACE_TEST_CHECK(upload(dev, bt, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, bt2, hw, &bw) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bt2, &by) == ACE_OK);

    int arg_n = n;
    void* args[] = {bx, bw, by, &arg_n};
    int sizes[] = {0, 0, 0, sizeof(int)};
    ace_launch_config_t lcfg = mix_launch((size_t)n, pair->t2);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_mix_widen_mul(), pair->t,
                                     &lcfg, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(by, hy, bt2) == ACE_OK);
    for (int i = 0; i < n; i++) {
        float x = host_read(hx, i, pair->t);
        float w = host_read(hw, i, pair->t2);
        float exp = x * w + 1.0f;
        float act = host_read(hy, i, pair->t2);
        ACE_TEST_CHECK_MSG(fabsf(act - exp) <= pair->tol_t2,
                           "%s mix_widen_mul[%d]: %g vs %g", pair->name, i, act, exp);
    }
    ace_buffer_free(bx); ace_buffer_free(bw); ace_buffer_free(by);
    free(hx); free(hw); free(hy);

    /* mix_narrow_add：A 为 T2，B/Y 为 T */
    unsigned char* ha = (unsigned char*)calloc(1, bt2);
    unsigned char* hb = (unsigned char*)calloc(1, bt);
    unsigned char* ho = (unsigned char*)calloc(1, bt);
    ACE_TEST_CHECK(ha && hb && ho);
    for (int i = 0; i < n; i++) {
        host_write(ha, i, pair->t2, (float)((i * 7) % 11 - 5) * 0.25f);
        host_write(hb, i, pair->t, (float)((i * 2) % 9 - 4) * 0.25f);
    }
    ace_buffer_t ba, bb, bo;
    ACE_TEST_CHECK(upload(dev, bt2, ha, &ba) == ACE_TEST_PASS);
    ACE_TEST_CHECK(upload(dev, bt, hb, &bb) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bt, &bo) == ACE_OK);
    void* args2[] = {ba, bb, bo, &arg_n};
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_mix_narrow_add(), pair->t,
                                     &lcfg, args2, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, bt) == ACE_OK);
    for (int i = 0; i < n; i++) {
        float a = host_read(ha, i, pair->t2);
        float b = host_read(hb, i, pair->t);
        float exp = a + b;
        float act = host_read(ho, i, pair->t);
        ACE_TEST_CHECK_MSG(fabsf(act - exp) <= pair->tol_t,
                           "%s mix_narrow_add[%d]: %g vs %g", pair->name, i, act, exp);
    }
    ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bo);
    free(ha); free(hb); free(ho);
    return ACE_TEST_PASS;
}

static int run_all_pairs(ace_device_t dev, void* user_data) {
    (void)user_data;
    /* 同一设备依次运行所有 (t, t2) 组合，验证 dtype2 进入缓存键、互不串编译结果 */
    for (size_t i = 0; i < sizeof(g_pairs) / sizeof(g_pairs[0]); i++) {
        int rc = run_pair(dev, &g_pairs[i]);
        if (rc != ACE_TEST_PASS) return rc;
    }
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"MIXED_DTYPE", run_all_pairs, NULL}
    };
    return ace_test_run_devices("Mixed Dtype Kernel Suite", cases, 1);
}
