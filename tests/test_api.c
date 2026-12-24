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
    }
    return ACE_TEST_PASS;
}

static int test_quant_layout(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    /* 常见块布局：Q8_0（32 元素/34 B）、Q4_0（2 元素/字节） */
    const ace_quant_layout_t q8_0 = {32, 34, 1, 1};
    const ace_quant_layout_t q4_0 = {32, 18, 2, 1};
    ACE_TEST_CHECK(ace_quant_layout_valid(&q8_0));
    ACE_TEST_CHECK(ace_quant_layout_valid(&q4_0));
    ACE_TEST_CHECK(!ace_quant_layout_valid(NULL));

    /* 向上取整到完整块 */
    ACE_TEST_CHECK(ace_quant_block_count(&q8_0, 0) == 0);
    ACE_TEST_CHECK(ace_quant_block_count(&q8_0, 1) == 1);
    ACE_TEST_CHECK(ace_quant_block_count(&q8_0, 32) == 1);
    ACE_TEST_CHECK(ace_quant_block_count(&q8_0, 33) == 2);
    ACE_TEST_CHECK(ace_quant_byte_size(&q8_0, 32) == 34);
    ACE_TEST_CHECK(ace_quant_byte_size(&q4_0, 64) == 36);
    ACE_TEST_CHECK(ace_quant_byte_size(&q4_0, 65) == 54);

    /* 非法布局返回 0 */
    const ace_quant_layout_t zero_block = {0, 34, 1, 1};
    const ace_quant_layout_t bad_pack = {32, 34, 3, 1};
    const ace_quant_layout_t big_pack = {32, 34, 64, 1};
    ACE_TEST_CHECK(!ace_quant_layout_valid(&zero_block));
    ACE_TEST_CHECK(!ace_quant_layout_valid(&bad_pack));
    ACE_TEST_CHECK(!ace_quant_layout_valid(&big_pack));
    ACE_TEST_CHECK(ace_quant_byte_size(&bad_pack, 64) == 0);
    return ACE_TEST_PASS;
}

static int test_dtype_conversions(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    const float values[] = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 2.0f, 1.5f};
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
        float v = values[i];
        float h = ace_float16_to_float(ace_float_to_float16(v));
        ACE_TEST_CHECK_MSG(fabsf(h - v) < 1e-3f,
                           "FP16 roundtrip failed for %g: got %g", v, h);
        float b = ace_bfloat16_to_float(ace_float_to_bfloat16(v));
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

    ACE_TEST_CHECK(ace_device_sync(NULL) == ACE_ERROR_INVALID);
    ace_buffer_free(NULL);
    ace_buffer_free(buf);
    ace_device_release(cpu);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"device_enumeration", test_device_enumeration, NULL},
        {"dtype_metadata", test_dtype_metadata, NULL},
        {"quant_layout", test_quant_layout, NULL},
        {"dtype_conversions", test_dtype_conversions, NULL},
        {"error_strings", test_error_strings, NULL},
        {"kernel_registration", test_kernel_registration, NULL},
        {"memory_argument_validation", test_memory_argument_validation, NULL},
    };
    return ace_test_run_once("API Tests", cases, sizeof(cases) / sizeof(cases[0]));
}
