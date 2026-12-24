/**
 * @file test_dtype.c
 * @brief Complete data-type x operation matrix test (compiled as C++)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

#define MATRIX_N 64
#define DTYPE_GUARD 4
#define OUT_SENTINEL 0xAA

/* ============================================================================
 * One kernel covers all operations to reduce compile/cache cost:
 * the operation is selected by a scalar argument.
 * ============================================================================ */

ACE_KERNEL(dtype_ops,
    void dtype_ops(int n, int op, T alpha, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) {
            T x = a[i];
            T y = b[i];
            T r = x;
            if (op == 0) r = kadd(x, y);
            else if (op == 1) r = ksub(x, y);
            else if (op == 2) r = kmul(x, y);
            else if (op == 3) r = kdiv(x, y);
            else if (op == 4) r = kmul(x, x);
            else if (op == 5) r = klt(x, K_ZERO) ? ksub(K_ZERO, x) : x;
            else if (op == 6) r = kmul(alpha, x);
            else if (op == 7) r = kgt(x, y) ? x : y;
            else if (op == 8) r = klt(x, y) ? x : y;
            else if (op == 9) r = keq(x, y) ? K_ONE : K_ZERO;
            else if (op == 10) r = kne(x, y) ? K_ONE : K_ZERO;
            else if (op == 11) r = klt(x, y) ? K_ONE : K_ZERO;
            else if (op == 12) r = kle(x, y) ? K_ONE : K_ZERO;
            else if (op == 13) r = kgt(x, y) ? K_ONE : K_ZERO;
            else if (op == 14) r = kge(x, y) ? K_ONE : K_ZERO;
            c[i] = r;
        }
    }
)

/* ============================================================================
 * Data type configuration and generic helpers
 * ============================================================================ */

typedef enum {
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_SQUARE, OP_ABS, OP_SCALE,
    OP_MAX, OP_MIN, OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE, OP_COUNT
} dtype_op_t;

static const char* g_op_names[OP_COUNT] = {
    "ADD", "SUB", "MUL", "DIV", "SQUARE", "ABS", "SCALE",
    "MAX", "MIN", "EQ", "NE", "LT", "LE", "GT", "GE"
};

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    int is_float;
    int is_unsigned;
    double tolerance;
    double alpha;
} dtype_cfg_t;

static dtype_cfg_t g_dtypes[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1, 0, 1e-3, 2.0},
    {ACE_DTYPE_FLOAT64,  "FLOAT64",  8, 1, 0, 1e-6, 2.0},
    {ACE_DTYPE_INT32,    "INT32",    4, 0, 0, 0.0,  2.0},
    {ACE_DTYPE_INT64,    "INT64",    8, 0, 0, 0.0,  2.0},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 1, 0, 0.1,  2.0},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 1, 0, 0.1,  2.0},
    {ACE_DTYPE_INT8,     "INT8",     1, 0, 0, 0.0,  2.0},
    {ACE_DTYPE_UINT8,    "UINT8",    1, 0, 1, 0.0,  2.0},
    {ACE_DTYPE_INT16,    "INT16",    2, 0, 0, 0.0,  2.0},
};

static double read_value(const unsigned char* raw, int idx, const dtype_cfg_t* cfg) {
    const unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    switch (cfg->dtype) {
        case ACE_DTYPE_FLOAT32:  { float v; memcpy(&v, p, sizeof(v)); return v; }
        case ACE_DTYPE_FLOAT64:  { double v; memcpy(&v, p, sizeof(v)); return v; }
        case ACE_DTYPE_INT32:    { int32_t v; memcpy(&v, p, sizeof(v)); return (double)v; }
        case ACE_DTYPE_INT64:    { int64_t v; memcpy(&v, p, sizeof(v)); return (double)v; }
        case ACE_DTYPE_FLOAT16:  { uint16_t v; memcpy(&v, p, sizeof(v)); return (double)ace_float16_to_float(v); }
        case ACE_DTYPE_BFLOAT16: { uint16_t v; memcpy(&v, p, sizeof(v)); return (double)ace_bfloat16_to_float(v); }
        case ACE_DTYPE_INT8:     { int8_t v; memcpy(&v, p, sizeof(v)); return (double)v; }
        case ACE_DTYPE_UINT8:    { uint8_t v; memcpy(&v, p, sizeof(v)); return (double)v; }
        case ACE_DTYPE_INT16:    { int16_t v; memcpy(&v, p, sizeof(v)); return (double)v; }
        default: return 0.0;
    }
}

static void write_value(unsigned char* raw, int idx, const dtype_cfg_t* cfg, double value) {
    unsigned char* p = raw + (size_t)idx * cfg->elem_size;
    switch (cfg->dtype) {
        case ACE_DTYPE_FLOAT32:  { float v = (float)value; memcpy(p, &v, sizeof(v)); break; }
        case ACE_DTYPE_FLOAT64:  { double v = value; memcpy(p, &v, sizeof(v)); break; }
        case ACE_DTYPE_INT32:    { int32_t v = (int32_t)value; memcpy(p, &v, sizeof(v)); break; }
        case ACE_DTYPE_INT64:    { int64_t v = (int64_t)value; memcpy(p, &v, sizeof(v)); break; }
        case ACE_DTYPE_FLOAT16:  { uint16_t v = ace_float_to_float16((float)value); memcpy(p, &v, sizeof(v)); break; }
        case ACE_DTYPE_BFLOAT16: { uint16_t v = ace_float_to_bfloat16((float)value); memcpy(p, &v, sizeof(v)); break; }
        case ACE_DTYPE_INT8:     { int8_t v = (int8_t)value; memcpy(p, &v, sizeof(v)); break; }
        case ACE_DTYPE_UINT8:    { uint8_t v = (uint8_t)value; memcpy(p, &v, sizeof(v)); break; }
        case ACE_DTYPE_INT16:    { int16_t v = (int16_t)value; memcpy(p, &v, sizeof(v)); break; }
        default: break;
    }
}

static double normalize_value(const dtype_cfg_t* cfg, double value) {
    switch (cfg->dtype) {
        case ACE_DTYPE_FLOAT32:  return (double)(float)value;
        case ACE_DTYPE_FLOAT64:  return value;
        case ACE_DTYPE_INT32:    return (double)(int32_t)value;
        case ACE_DTYPE_INT64:    return (double)(int64_t)value;
        case ACE_DTYPE_FLOAT16:
            return (double)ace_float16_to_float(ace_float_to_float16((float)value));
        case ACE_DTYPE_BFLOAT16:
            return (double)ace_bfloat16_to_float(ace_float_to_bfloat16((float)value));
        case ACE_DTYPE_INT8:     return (double)(int8_t)value;
        case ACE_DTYPE_UINT8:    return (double)(uint8_t)value;
        case ACE_DTYPE_INT16:    return (double)(int16_t)value;
        default: return value;
    }
}

static void make_inputs(const dtype_cfg_t* cfg, unsigned char* raw_a, unsigned char* raw_b) {
    for (int i = 0; i < MATRIX_N; i++) {
        double a, b;
        if (cfg->is_unsigned) {
            a = (double)(i % 9);
            b = (double)((i % 4) + 1);
        } else if (cfg->is_float) {
            a = (double)((i % 9) - 4) * 0.25;
            b = (double)((i % 4) + 1) * 0.5;
        } else {
            a = (double)((i % 9) - 4);
            b = (double)((i % 4) + 1);
        }

        /* Include equal pairs so EQ/NE/LE/GE are exercised meaningfully. */
        if ((i % 4 == 0) && a != 0.0) b = a;
        if (b == 0.0) b = 1.0;

        write_value(raw_a, i, cfg, a);
        write_value(raw_b, i, cfg, b);
    }
}

static double expected_result(const dtype_cfg_t* cfg, dtype_op_t op, double x, double y, double alpha) {
    double v;
    switch (op) {
        case OP_ADD:    v = x + y; break;
        case OP_SUB:    v = x - y; break;
        case OP_MUL:    v = x * y; break;
        case OP_DIV:    v = cfg->is_float ? (x / y) : (double)((int64_t)(x / y)); break;
        case OP_SQUARE: v = x * x; break;
        case OP_ABS:    v = fabs(x); break;
        case OP_SCALE:  v = alpha * x; break;
        case OP_MAX:    v = x > y ? x : y; break;
        case OP_MIN:    v = x < y ? x : y; break;
        case OP_EQ:     v = x == y ? 1.0 : 0.0; break;
        case OP_NE:     v = x != y ? 1.0 : 0.0; break;
        case OP_LT:     v = x < y ? 1.0 : 0.0; break;
        case OP_LE:     v = x <= y ? 1.0 : 0.0; break;
        case OP_GT:     v = x > y ? 1.0 : 0.0; break;
        case OP_GE:     v = x >= y ? 1.0 : 0.0; break;
        default:        v = 0.0; break;
    }
    return normalize_value(cfg, v);
}

/* ============================================================================
 * Matrix test for one data type
 * ============================================================================ */

static int test_dtype_matrix(ace_device_t dev, void* user_data) {
    const dtype_cfg_t* cfg = (const dtype_cfg_t*)user_data;
    const size_t in_bytes = (size_t)MATRIX_N * cfg->elem_size;
    const size_t out_bytes = (size_t)(MATRIX_N + DTYPE_GUARD) * cfg->elem_size;

    unsigned char* h_a = (unsigned char*)calloc(1, in_bytes);
    unsigned char* h_b = (unsigned char*)calloc(1, in_bytes);
    unsigned char* h_c = (unsigned char*)malloc(out_bytes);
    if (!h_a || !h_b || !h_c) {
        free(h_a); free(h_b); free(h_c);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    make_inputs(cfg, h_a, h_b);

    unsigned char alpha_raw[8] = {0};
    write_value(alpha_raw, 0, cfg, cfg->alpha);

    ace_buffer_t ba = NULL, bb = NULL, bc = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &ba) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &bb) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(ba, h_a, in_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bb, h_b, in_bytes) == ACE_OK);

    for (int op = 0; op < OP_COUNT; op++) {
        memset(h_c, OUT_SENTINEL, out_bytes);
        ACE_TEST_CHECK(ace_buffer_write(bc, h_c, out_bytes) == ACE_OK);

        int n = MATRIX_N;
        int op_arg = op;
        void* args[] = {&n, &op_arg, alpha_raw, ba, bb, bc};
        int sizes[] = {
            (int)sizeof(int), (int)sizeof(int), (int)cfg->elem_size, 0, 0, 0
        };
        ace_error_t err = ace_kernel_invoke(dev, _ace_get_dtype_ops(), cfg->dtype,
                                            (size_t)MATRIX_N, args, sizes, 6);
        if (err != ACE_OK) {
            ace_test_failf(__FILE__, __LINE__, "%s %s: invoke failed: %s",
                           cfg->name, g_op_names[op], ace_error_string(err));
            ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bc);
            free(h_a); free(h_b); free(h_c);
            return ACE_TEST_FAIL;
        }
        ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
        memset(h_c, 0, out_bytes);
        ACE_TEST_CHECK(ace_buffer_read(bc, h_c, out_bytes) == ACE_OK);

        for (int i = 0; i < MATRIX_N; i++) {
            double x = read_value(h_a, i, cfg);
            double y = read_value(h_b, i, cfg);
            double expected = expected_result(cfg, (dtype_op_t)op, x, y, cfg->alpha);
            double actual = read_value(h_c, i, cfg);
            if (!(fabs(actual - expected) <= cfg->tolerance)) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s %s index %d: a=%g b=%g actual=%g expected=%g tol=%g",
                               cfg->name, g_op_names[op], i, x, y, actual, expected,
                               cfg->tolerance);
                ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bc);
                free(h_a); free(h_b); free(h_c);
                return ACE_TEST_FAIL;
            }
        }

        for (size_t i = MATRIX_N * cfg->elem_size; i < out_bytes; i++) {
            if (h_c[i] != (unsigned char)OUT_SENTINEL) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s %s: out-of-bounds write at byte %zu",
                               cfg->name, g_op_names[op], i);
                ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bc);
                free(h_a); free(h_b); free(h_c);
                return ACE_TEST_FAIL;
            }
        }
    }

    ace_buffer_free(ba);
    ace_buffer_free(bb);
    ace_buffer_free(bc);
    free(h_a);
    free(h_b);
    free(h_c);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[sizeof(g_dtypes) / sizeof(g_dtypes[0])];
    for (size_t i = 0; i < sizeof(g_dtypes) / sizeof(g_dtypes[0]); i++) {
        cases[i].name = g_dtypes[i].name;
        cases[i].run = test_dtype_matrix;
        cases[i].user_data = &g_dtypes[i];
    }
    return ace_test_run_devices("Data Type Matrix Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
