/**
 * @file test_device_lib.c
 * @brief 全局设备函数库 ACE_DEVICE_LIB 正确性测试（CPU/OpenCL/CUDA/HIP/Vulkan）
 *
 * 验证机制：
 *  - 一份纯 C 风格设备 helper 源码注册一次，被多个不同 ACE_KERNEL 共享调用；
 *  - helper 与 T/T2 无关（dtype 无关），各内核通过 k_to_float/k_from_float
 *    接入，实现跨内核的设备侧公共函数复用；
 *  - CPU 侧在编译期以匿名命名空间展开，GPU 侧由翻译器注入生成的翻译单元；
 *  - dtype2 与设备库版本均纳入缓存键。
 * 每个用例均与主机参考实现逐元素比对。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

/* 定义一次，供下方所有内核共享；不带 static/inline/__device__ 限定符，
 * 仅用具体类型，不依赖 T/GID/k_*。 */
ACE_DEVICE_LIB(q4_shared,
    /* 顶层类型声明：设备库/内核源码可定义结构体类型，内核可按值接收结构体参数 */
    typedef struct { int n; float scale; float bias; } ace_lib_params_t;
    float ace_lib_silu(float x) { return x / (1.0f + exp(-x)); }
    float ace_lib_dequant_q8(int q, float scale) { return (float)q * scale; }
    unsigned int ace_lib_rotl(unsigned int x, int n) { return (x << n) | (x >> (32 - n)); }
)

/* 内核 1：调用 ace_lib_silu */
ACE_KERNEL(lib_act,
    void lib_act(int n, T* a, T* o, float scale) {
        if (GID < n) {
            float y = ace_lib_silu(k_to_float(a[GID])) * scale;
            o[GID] = k_from_float(y);
        }
    }
)

/* 内核 2：调用 ace_lib_dequant_q8 */
ACE_KERNEL(lib_dequant,
    void lib_dequant(int n, int* q, T* o, float scale) {
        if (GID < n) {
            float y = ace_lib_dequant_q8(q[GID], scale);
            o[GID] = k_from_float(y);
        }
    }
)

/* 内核 3：调用 ace_lib_rotl */
ACE_KERNEL(lib_rotl,
    void lib_rotl(int n, unsigned int* a, unsigned int* o, int k) {
        if (GID < n) {
            o[GID] = ace_lib_rotl(a[GID], k);
        }
    }
)

/* 内核 4：按值接收结构体参数（宿主按 sizeof(struct) 传值，与原生内核 ABI 一致） */
ACE_KERNEL(lib_struct,
    void lib_struct(ace_lib_params_t p, T* a, T* o) {
        if (GID < p.n) {
            o[GID] = k_from_float(k_to_float(a[GID]) * p.scale + p.bias);
        }
    }
)

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tol;
} dl_cfg_t;

static dl_cfg_t g_cfgs[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 2e-4f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 3e-2f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 2e-1f},
};

static float host_read(const unsigned char* raw, int idx, const dl_cfg_t* cfg) {
    const unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) { float v; memcpy(&v, p, sizeof(v)); return v; }
    uint16_t h; memcpy(&h, p, sizeof(h));
    return (cfg->dtype == ACE_DTYPE_FLOAT16) ? ace_float16_to_float(h) : ace_bfloat16_to_float(h);
}

static void host_write(unsigned char* raw, int idx, const dl_cfg_t* cfg, float v) {
    unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    if (cfg->dtype == ACE_DTYPE_FLOAT32) { memcpy(p, &v, sizeof(v)); return; }
    uint16_t h = (cfg->dtype == ACE_DTYPE_FLOAT16) ? ace_float_to_float16(v) : ace_float_to_bfloat16(v);
    memcpy(p, &h, sizeof(h));
}

static int upload(ace_device_t dev, size_t bytes, const void* data, ace_buffer_t* out) {
    ace_buffer_t b = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &b) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(b, data, bytes) == ACE_OK);
    *out = b;
    return ACE_TEST_PASS;
}

static int run_act(ace_device_t dev, const dl_cfg_t* cfg) {
    const int n = 64;
    const size_t bytes = (size_t)n * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, bytes);
    unsigned char* ho = (unsigned char*)calloc(1, bytes);
    ACE_TEST_CHECK(hx && ho);
    for (int i = 0; i < n; i++) host_write(hx, i, cfg, (float)((i * 3) % 11 - 5) * 0.25f);
    ace_buffer_t bx, bo;
    ACE_TEST_CHECK(upload(dev, bytes, hx, &bx) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bo) == ACE_OK);
    int arg_n = n; float scale = 1.5f;
    void* args[] = {&arg_n, bx, bo, &scale};
    int sizes[] = {sizeof(int), 0, 0, sizeof(float)};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_lib_act(), cfg->dtype,
                                     (size_t)n, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, bytes) == ACE_OK);
    for (int i = 0; i < n; i++) {
        float x = host_read(hx, i, cfg);
        float expected = (x / (1.0f + exp(-x))) * scale;
        float act = host_read(ho, i, cfg);
        ACE_TEST_CHECK_MSG(fabsf(act - expected) <= cfg->tol,
                           "%s lib_act[%d]: %g vs %g", cfg->name, i, act, expected);
    }
    ace_buffer_free(bx); ace_buffer_free(bo);
    free(hx); free(ho);
    return ACE_TEST_PASS;
}

static int run_dequant(ace_device_t dev, const dl_cfg_t* cfg) {
    const int n = 64;
    const size_t bytes = (size_t)n * cfg->elem_size;
    int* hq = (int*)calloc((size_t)n, sizeof(int));
    unsigned char* ho = (unsigned char*)calloc(1, bytes);
    ACE_TEST_CHECK(hq && ho);
    for (int i = 0; i < n; i++) hq[i] = (i * 7) % 31 - 15;
    ace_buffer_t bq, bo;
    ACE_TEST_CHECK(upload(dev, (size_t)n * sizeof(int), hq, &bq) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bo) == ACE_OK);
    int arg_n = n; float scale = 0.125f;
    void* args[] = {&arg_n, bq, bo, &scale};
    int sizes[] = {sizeof(int), 0, 0, sizeof(float)};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_lib_dequant(), cfg->dtype,
                                     (size_t)n, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, bytes) == ACE_OK);
    for (int i = 0; i < n; i++) {
        float exp = (float)hq[i] * scale;
        float act = host_read(ho, i, cfg);
        ACE_TEST_CHECK_MSG(fabsf(act - exp) <= cfg->tol,
                           "%s lib_dequant[%d]: %g vs %g", cfg->name, i, act, exp);
    }
    ace_buffer_free(bq); ace_buffer_free(bo);
    free(hq); free(ho);
    return ACE_TEST_PASS;
}

static int run_rotl(ace_device_t dev, const dl_cfg_t* cfg) {
    const int n = 64;
    unsigned int* ha = (unsigned int*)calloc((size_t)n, sizeof(unsigned int));
    unsigned int* ho = (unsigned int*)calloc((size_t)n, sizeof(unsigned int));
    ACE_TEST_CHECK(ha && ho);
    for (int i = 0; i < n; i++) ha[i] = (unsigned int)(i * 2654435761u + 17u);
    ace_buffer_t ba, bo;
    ACE_TEST_CHECK(upload(dev, (size_t)n * sizeof(unsigned int), ha, &ba) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(unsigned int), &bo) == ACE_OK);
    int arg_n = n, arg_k = 7;
    void* args[] = {&arg_n, ba, bo, &arg_k};
    int sizes[] = {sizeof(int), 0, 0, sizeof(int)};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_lib_rotl(), cfg->dtype,
                                     (size_t)n, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, (size_t)n * sizeof(unsigned int)) == ACE_OK);
    for (int i = 0; i < n; i++) {
        unsigned int exp = (ha[i] << 7) | (ha[i] >> (32 - 7));
        ACE_TEST_CHECK_MSG(ho[i] == exp,
                           "%s lib_rotl[%d]: %u vs %u", cfg->name, i, ho[i], exp);
    }
    ace_buffer_free(ba); ace_buffer_free(bo);
    free(ha); free(ho);
    return ACE_TEST_PASS;
}

static int run_struct(ace_device_t dev, const dl_cfg_t* cfg) {
    const int n = 64;
    const size_t bytes = (size_t)n * cfg->elem_size;
    unsigned char* hx = (unsigned char*)calloc(1, bytes);
    unsigned char* ho = (unsigned char*)calloc(1, bytes);
    ACE_TEST_CHECK(hx && ho);
    for (int i = 0; i < n; i++) host_write(hx, i, cfg, (float)(i % 9 - 4) * 0.5f);
    ace_buffer_t ba, bo;
    ACE_TEST_CHECK(upload(dev, bytes, hx, &ba) == ACE_TEST_PASS);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bo) == ACE_OK);
    ace_lib_params_t p; p.n = n; p.scale = 2.0f; p.bias = 0.25f;
    void* args[] = {&p, ba, bo};
    int sizes[] = {(int)sizeof(p), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_lib_struct(), cfg->dtype,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, ho, bytes) == ACE_OK);
    for (int i = 0; i < n; i++) {
        float x = host_read(hx, i, cfg);
        float expected = x * p.scale + p.bias;
        float act = host_read(ho, i, cfg);
        ACE_TEST_CHECK_MSG(fabsf(act - expected) <= cfg->tol,
                           "%s lib_struct[%d]: %g vs %g", cfg->name, i, act, expected);
    }
    ace_buffer_free(ba); ace_buffer_free(bo);
    free(hx); free(ho);
    return ACE_TEST_PASS;
}

static int run_all(ace_device_t dev, void* user_data) {
    const dl_cfg_t* cfg = (const dl_cfg_t*)user_data;
    int rc;
    if ((rc = run_act(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_dequant(dev, cfg)) != ACE_TEST_PASS) return rc;
    if ((rc = run_rotl(dev, cfg)) != ACE_TEST_PASS) return rc;
    return run_struct(dev, cfg);
}

int main(void) {
    /* 设备库应在首次内核发射前完成注册（静态初始化已注册） */
    ACE_TEST_CHECK(ace_device_lib_count() >= 1);
    ace_test_case_t cases[sizeof(g_cfgs) / sizeof(g_cfgs[0])];
    for (size_t i = 0; i < sizeof(g_cfgs) / sizeof(g_cfgs[0]); i++) {
        cases[i].name = g_cfgs[i].name;
        cases[i].run = run_all;
        cases[i].user_data = &g_cfgs[i];
    }
    return ace_test_run_devices("Device Lib Suite", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
