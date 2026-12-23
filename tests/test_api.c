/**
 * @file test_api.c
 * @brief API contract tests (compiled as C to verify C header compatibility)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

/* ============================================================================
 * Device API
 * ============================================================================ */

static int test_device_enumeration(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    int cpu_count = 0;
    ACE_TEST_CHECK(ace_device_count(ACE_DEVICE_CPU, &cpu_count) == ACE_OK);
    ACE_TEST_CHECK_MSG(cpu_count == 1, "CPU device count is %d, expected 1", cpu_count);

    int sum = 0;
    int all_count = 0;
    for (int t = 0; t < ACE_DEVICE_ALL; t++) {
        int count = 0;
        ACE_TEST_CHECK(ace_device_count((ace_device_type_t)t, &count) == ACE_OK);
        ACE_TEST_CHECK_MSG(count >= 0, "negative device count for type %d", t);
        sum += count;

        for (int i = 0; i < count; i++) {
            ace_device_t d = NULL;
            ACE_TEST_CHECK(ace_device_get((ace_device_type_t)t, i, &d) == ACE_OK);
            ACE_TEST_CHECK(d != NULL);

            ace_device_props_t props;
            memset(&props, 0, sizeof(props));
            ACE_TEST_CHECK(ace_device_props(d, &props) == ACE_OK);
            ACE_TEST_CHECK(props.type == (ace_device_type_t)t);
            ACE_TEST_CHECK(props.name[0] != '\0');
            ACE_TEST_CHECK(props.vendor[0] != '\0');
            ACE_TEST_CHECK(props.total_memory > 0);
            ACE_TEST_CHECK(props.max_threads > 0);
            ACE_TEST_CHECK(props.compute_units > 0);
            ace_device_release(d);
        }
    }

    ACE_TEST_CHECK(ace_device_count(ACE_DEVICE_ALL, &all_count) == ACE_OK);
    ACE_TEST_CHECK_MSG(all_count == sum, "ALL count %d != per-type sum %d", all_count, sum);

    for (int i = 0; i < all_count; i++) {
        ace_device_t d = NULL;
        ACE_TEST_CHECK(ace_device_get(ACE_DEVICE_ALL, i, &d) == ACE_OK);
        ACE_TEST_CHECK(d != NULL);
        ace_device_props_t props;
        ACE_TEST_CHECK(ace_device_props(d, &props) == ACE_OK);
        ACE_TEST_CHECK(props.name[0] != '\0');
        ace_device_release(d);
    }

    /* Invalid indices/types and NULL arguments. */
    ace_device_t invalid = (ace_device_t)(uintptr_t)0x1;
    ACE_TEST_CHECK(ace_device_get(ACE_DEVICE_CPU, 1, &invalid) != ACE_OK);
    ACE_TEST_CHECK(invalid == NULL);

    invalid = (ace_device_t)(uintptr_t)0x1;
    ACE_TEST_CHECK(ace_device_get(ACE_DEVICE_ALL, all_count, &invalid) != ACE_OK);
    ACE_TEST_CHECK(invalid == NULL);

    invalid = (ace_device_t)(uintptr_t)0x1;
    ACE_TEST_CHECK(ace_device_get((ace_device_type_t)999, 0, &invalid) != ACE_OK);
    ACE_TEST_CHECK(invalid == NULL);

    ACE_TEST_CHECK(ace_device_get(ACE_DEVICE_CPU, 0, NULL) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_device_count(ACE_DEVICE_CPU, NULL) == ACE_ERROR_INVALID);

    int invalid_count = -1;
    ACE_TEST_CHECK(ace_device_count((ace_device_type_t)999, &invalid_count) == ACE_OK);
    ACE_TEST_CHECK(invalid_count == 0);

    ace_device_t cpu = NULL;
    ACE_TEST_CHECK(ace_device_get(ACE_DEVICE_CPU, 0, &cpu) == ACE_OK);
    ACE_TEST_CHECK(cpu != NULL);

    ace_device_props_t props;
    ACE_TEST_CHECK(ace_device_props(NULL, &props) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_device_props(cpu, NULL) == ACE_ERROR_INVALID);
    ace_device_release(NULL);
    ace_device_release(cpu);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * Data type helpers
 * ============================================================================ */

static int test_dtype_metadata(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    struct {
        ace_dtype_t dtype;
        const char* name;
        size_t size;
    } cases[] = {
        {ACE_DTYPE_FLOAT32, "float32", 4},
        {ACE_DTYPE_FLOAT64, "float64", 8},
        {ACE_DTYPE_INT32, "int32", 4},
        {ACE_DTYPE_INT64, "int64", 8},
        {ACE_DTYPE_FLOAT16, "float16", 2},
        {ACE_DTYPE_BFLOAT16, "bfloat16", 2},
        {ACE_DTYPE_INT8, "int8", 1},
        {ACE_DTYPE_UINT8, "uint8", 1},
        {ACE_DTYPE_INT16, "int16", 2},
        {ACE_DTYPE_BOOL, "bool", 1},
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        ACE_TEST_CHECK_MSG(ace_dtype_size(cases[i].dtype) == cases[i].size,
                           "wrong size for dtype %d", (int)cases[i].dtype);
        ACE_TEST_CHECK_MSG(strcmp(ace_dtype_name(cases[i].dtype), cases[i].name) == 0,
                           "wrong name for dtype %d: %s",
                           (int)cases[i].dtype, ace_dtype_name(cases[i].dtype));
        ACE_TEST_CHECK_MSG(ace_dtype_packed_size(cases[i].dtype) == cases[i].size,
                           "wrong packed size for dtype %d", (int)cases[i].dtype);
        ACE_TEST_CHECK_MSG(ace_dtype_packed_count(cases[i].dtype) == 1,
                           "wrong packed count for scalar dtype %d", (int)cases[i].dtype);
    }
    ACE_TEST_CHECK_MSG(ace_dtype_packed_size(ACE_DTYPE_Q4_K) == 144, "Q4_K packed size");
    ACE_TEST_CHECK_MSG(ace_dtype_packed_count(ACE_DTYPE_Q4_K) == 256, "Q4_K packed count");
    ACE_TEST_CHECK_MSG(ace_dtype_packed_size(ACE_DTYPE_Q8_PACKED) == 36, "Q8 packed size");
    ACE_TEST_CHECK_MSG(ace_dtype_packed_count(ACE_DTYPE_Q8_PACKED) == 32, "Q8 packed count");

    /* 块基址对齐由块字节数派生（不另立一份数据）：内核取数宽度不得超过它。
     * 期望值来自 docs/WEIGHT_LAYOUT_SPEC.md §2.1 的"块步长只保证 N 字节"。 */
    {
        struct {
            ace_dtype_t dtype;
            size_t align;
        } aligns[] = {
            {ACE_DTYPE_FLOAT32, 4},
            {ACE_DTYPE_FLOAT64, 8},
            {ACE_DTYPE_FLOAT16, 2},
            {ACE_DTYPE_INT8, 1},
            {ACE_DTYPE_Q8_PACKED, 4},
            {ACE_DTYPE_Q4_K, 16},
            {ACE_DTYPE_Q4_0, 2},
            {ACE_DTYPE_Q8_0, 2},
            {ACE_DTYPE_Q5_K, 16},
            {ACE_DTYPE_Q6_K, 2},
            {ACE_DTYPE_IQ4_XS, 8},
        };
        for (size_t i = 0; i < sizeof(aligns) / sizeof(aligns[0]); i++) {
            size_t a = 0;
            ace_dtype_align(aligns[i].dtype, &a);
            ACE_TEST_CHECK_MSG(a == aligns[i].align,
                               "wrong align for dtype %d: got %zu expect %zu",
                               (int)aligns[i].dtype, a, aligns[i].align);
        }
        /* v1.48.0：公开表新增的 IQ4_XS 一行（136 字节 / 256 元素） */
        const ace_dtype_pack_t iq4xs = ace_dtype_pack_info(ACE_DTYPE_IQ4_XS);
        ACE_TEST_CHECK_MSG(iq4xs.bytes == 136 && iq4xs.elems == 256,
                           "iq4_xs pack: got %d/%d expect 136/256", iq4xs.bytes, iq4xs.elems);
    }

    /* ace_dtype_is_valid：0..16 全真，未知值全假。ace_dtype_pack_info 的 default
     * 会把未知 dtype 静默当成 FLOAT32（对齐 4），边界 API 靠这条挡住它。 */
    for (int d = (int)ACE_DTYPE_FLOAT32; d <= (int)ACE_DTYPE_IQ4_XS; d++) {
        ACE_TEST_CHECK_MSG(ace_dtype_is_valid((ace_dtype_t)d), "dtype %d should be valid", d);
    }
    ACE_TEST_CHECK_MSG(!ace_dtype_is_valid((ace_dtype_t)((int)ACE_DTYPE_IQ4_XS + 1)),
                       "dtype after the last defined value must be invalid");
    ACE_TEST_CHECK_MSG(!ace_dtype_is_valid((ace_dtype_t)-1), "dtype -1 must be invalid");
    return ACE_TEST_PASS;
}

/* 内置内核名的注册集合：名字只能表达形状或策略，不得表达数据格式
 * （docs/BACKEND_CONTRACT.md §4）。这里钉住被否决过的"按格式分名"，
 * 任何回归都会在这里失败；正向的"集合不变"由
 * tests/check_api_snapshot.py 的 registry 段守护。 */
static int test_builtin_kernel_names(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    const char* forbidden[] = {
        "builtin_moe_gu_kq",      /* v1.46.0 已并入 builtin_moe_gu_sw */
        "builtin_moe_gu_kq5",
        "builtin_moe_gu_kq6",
        "builtin_moe_gu_kqi",
        "builtin_moe_gu_kq_q4_k",
        "builtin_moe_gu_q4_k",
        "builtin_moe_gemm_q4_k",
    };
    for (size_t i = 0; i < sizeof(forbidden) / sizeof(forbidden[0]); i++) {
        ACE_TEST_CHECK_MSG(ace_builtin_kernel(forbidden[i]) == NULL,
                           "format-named builtin kernel must not exist: %s", forbidden[i]);
    }
    return ACE_TEST_PASS;
}

static int test_dtype_conversions(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    const float values[] = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 2.0f, 1.5f};
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
        float v = values[i];
        float h = float16_to_float(float_to_float16(v));
        ACE_TEST_CHECK_MSG(fabsf(h - v) < 1e-3f,
                           "FP16 roundtrip failed for %g: got %g", v, h);
        float b = bfloat16_to_float(float_to_bfloat16(v));
        ACE_TEST_CHECK_MSG(fabsf(b - v) < 1e-2f,
                           "BF16 roundtrip failed for %g: got %g", v, b);
    }
    return ACE_TEST_PASS;
}

/* ============================================================================
 * Error strings
 * ============================================================================ */

static int test_error_strings(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    const ace_error_t codes[] = {
        ACE_OK, ACE_ERROR, ACE_ERROR_MEM, ACE_ERROR_DEVICE, ACE_ERROR_COMPILE,
        ACE_ERROR_LAUNCH, ACE_ERROR_IO, ACE_ERROR_BACKEND, ACE_ERROR_NOT_FOUND,
        ACE_ERROR_INVALID
    };
    for (size_t i = 0; i < sizeof(codes) / sizeof(codes[0]); i++) {
        const char* s = ace_error_string(codes[i]);
        ACE_TEST_CHECK_MSG(s != NULL && s[0] != '\0', "empty error string for %d", codes[i]);
    }
    ACE_TEST_CHECK(ace_error_string((ace_error_t)12345)[0] != '\0');
    return ACE_TEST_PASS;
}

/* ============================================================================
 * Kernel registration / argument validation
 * ============================================================================ */

static int test_kernel_registration(ace_device_t dev, void* user_data) {
    (void)user_data;

    ACE_TEST_CHECK(ace_kernel_register(NULL, "void x() {}") == NULL);
    ACE_TEST_CHECK(ace_kernel_register("api_missing_src", NULL) == NULL);

    const char* src = "void api_dummy() {}";
    ace_kernel_t k1 = ace_kernel_register("api_dummy_kernel", src);
    ace_kernel_t k2 = ace_kernel_register("api_dummy_kernel", src);
    ace_kernel_t k3 = ace_kernel_register("api_dummy_kernel_2", src);
    ACE_TEST_CHECK(k1 != NULL);
    ACE_TEST_CHECK(k1 == k2);
    ACE_TEST_CHECK(k3 != NULL);
    ACE_TEST_CHECK(k3 != k1);

    int dummy = 0;
    void* args[] = {&dummy};
    int sizes[] = {0};

    ACE_TEST_CHECK(ace_kernel_invoke(NULL, k1, ACE_DTYPE_FLOAT32, 1, args, sizes, 1)
                   == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_kernel_invoke(dev, NULL, ACE_DTYPE_FLOAT32, 1, args, sizes, 1)
                   == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_kernel_invoke(dev, k1, ACE_DTYPE_FLOAT32, 1, NULL, sizes, 1)
                   == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_kernel_invoke(dev, k1, ACE_DTYPE_FLOAT32, 1, args, NULL, 1)
                   == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_kernel_invoke(dev, k1, ACE_DTYPE_FLOAT32, 1, args, sizes, -1)
                   == ACE_ERROR_INVALID);

    ACE_TEST_CHECK(ace_kernel_launch(NULL, k1, ACE_DTYPE_FLOAT32, NULL, args, sizes, 1)
                   == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_kernel_launch(dev, NULL, ACE_DTYPE_FLOAT32, NULL, args, sizes, 1)
                   == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_kernel_launch(dev, k1, ACE_DTYPE_FLOAT32, NULL, NULL, sizes, 1)
                   == ACE_ERROR_INVALID);

    ace_kernel_t bad_handle = (ace_kernel_t)(uintptr_t)99999;
    ACE_TEST_CHECK(ace_kernel_invoke(dev, bad_handle, ACE_DTYPE_FLOAT32, 1, args, sizes, 1)
                   != ACE_OK);
    ACE_TEST_CHECK(ace_kernel_launch(dev, bad_handle, ACE_DTYPE_FLOAT32, NULL, args, sizes, 1)
                   != ACE_OK);

    return ACE_TEST_PASS;
}

/* ============================================================================
 * Memory API invalid arguments
 * ============================================================================ */

static int test_memory_argument_validation(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    ace_device_t cpu = NULL;
    ACE_TEST_CHECK(ace_device_get(ACE_DEVICE_CPU, 0, &cpu) == ACE_OK);
    ACE_TEST_CHECK(cpu != NULL);

    ace_buffer_t buf = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(NULL, 64, &buf) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_alloc(cpu, 64, NULL) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_alloc(cpu, 64, &buf) == ACE_OK);
    ACE_TEST_CHECK(buf != NULL);

    const char data[] = "api memory validation";
    char out[sizeof(data)] = {0};

    ACE_TEST_CHECK(ace_buffer_write(NULL, data, sizeof(data)) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_write(buf, NULL, sizeof(data)) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_read(NULL, out, sizeof(out)) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_read(buf, NULL, sizeof(out)) == ACE_ERROR_INVALID);

    ACE_TEST_CHECK(ace_buffer_write(buf, data, sizeof(data)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(buf, out, sizeof(out)) == ACE_OK);
    ACE_TEST_CHECK(memcmp(data, out, sizeof(data)) == 0);

    ACE_TEST_CHECK(ace_finish(NULL) == ACE_ERROR_INVALID);
    ace_buffer_free(NULL);
    ace_buffer_free(buf);
    ace_device_release(cpu);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"device_enumeration", test_device_enumeration, NULL},
        {"dtype_metadata", test_dtype_metadata, NULL},
        {"builtin_kernel_names", test_builtin_kernel_names, NULL},
        {"dtype_conversions", test_dtype_conversions, NULL},
        {"error_strings", test_error_strings, NULL},
        {"kernel_registration", test_kernel_registration, NULL},
        {"memory_argument_validation", test_memory_argument_validation, NULL},
    };
    return ace_test_run_once("API Tests", cases, sizeof(cases) / sizeof(cases[0]));
}
