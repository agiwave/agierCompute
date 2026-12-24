/**
 * @file test_kernel.c
 * @brief User kernel execution tests (compiled as C++)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

#define GUARD_FLOATS 4
#define GUARD_SENTINEL (-12345.0f)

/* ============================================================================
 * Kernels
 * ============================================================================ */

ACE_KERNEL(vec_add,
    void vec_add(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
)

ACE_KERNEL(vec_sub,
    void vec_sub(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] - b[i];
    }
)

ACE_KERNEL(vec_mul,
    void vec_mul(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] * b[i];
    }
)

ACE_KERNEL(vec_div,
    void vec_div(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] / b[i];
    }
)

ACE_KERNEL(scale,
    void scale(int n, T alpha, T* in, T* out) {
        int i = GID;
        if (i < n) out[i] = in[i] * alpha;
    }
)

ACE_KERNEL(fill,
    void fill(int n, T val, T* out) {
        int i = GID;
        if (i < n) out[i] = val;
    }
)

ACE_KERNEL(copy,
    void copy(int n, T* in, T* out) {
        int i = GID;
        if (i < n) out[i] = in[i];
    }
)

ACE_KERNEL(relu,
    void relu(int n, T* in, T* out) {
        int i = GID;
        if (i < n) out[i] = in[i] > 0 ? in[i] : 0;
    }
)

ACE_KERNEL(sigmoid,
    void sigmoid(int n, T* in, T* out) {
        int i = GID;
        if (i < n) out[i] = 1.0 / (1.0 + exp(-in[i]));
    }
)

ACE_KERNEL(abs_val,
    void abs_val(int n, T* in, T* out) {
        int i = GID;
        if (i < n) out[i] = in[i] < 0 ? -in[i] : in[i];
    }
)

ACE_KERNEL(square,
    void square(int n, T* in, T* out) {
        int i = GID;
        if (i < n) out[i] = in[i] * in[i];
    }
)

ACE_KERNEL(math_builtins,
    void math_builtins(int n, T* in, T* out) {
        int i = GID;
        if (i < n) {
            T x = in[i];
            T ax = fabs(x);
            out[i] = sqrt(ax) + exp(x * 0.1f) + sin(x) + cos(x) + log(ax + 1.0f) + pow(ax + 1.0f, 0.5f);
        }
    }
)

ACE_KERNEL(index_probe,
    void index_probe(int n, T* out) {
        if (GID < n) {
            int base = GID * 17;
            out[base + 0] = GID;
            out[base + 1] = GID_X;
            out[base + 2] = GID_Y;
            out[base + 3] = GID_Z;
            out[base + 4] = LID;
            out[base + 5] = LID_X;
            out[base + 6] = LID_Y;
            out[base + 7] = LID_Z;
            out[base + 8] = BID;
            out[base + 9] = BID_X;
            out[base + 10] = BID_Y;
            out[base + 11] = BID_Z;
            out[base + 12] = BSIZE;
            out[base + 13] = NBLOCKS;
            out[base + 14] = GRID_X;
            out[base + 15] = GRID_Y;
            out[base + 16] = GRID_Z;
        }
    }
)

ACE_KERNEL(block_reduce_sum,
    void block_reduce_sum(int n, T* out) {
        ACE_SHARED(float, smem, 64);
        int tid = LID;
        int i = GID;
        smem[tid] = (i < n) ? (float)(i + 1) : 0.0f;
        BARRIER();
        for (int stride = 32; stride > 0; stride >>= 1) {
            if (tid < stride) smem[tid] += smem[tid + stride];
            BARRIER();
        }
        if (tid == 0) out[BID] = k_from_float(smem[0]);
    }
)

/* ============================================================================
 * Helpers
 * ============================================================================ */

static int check_guard(const float* out, int n) {
    for (int i = n; i < n + GUARD_FLOATS; i++) {
        if (out[i] != GUARD_SENTINEL) {
            ace_test_failf(__FILE__, __LINE__,
                           "out-of-bounds write at index %d: got %g", i, out[i]);
            return ACE_TEST_FAIL;
        }
    }
    return ACE_TEST_PASS;
}

static int check_values(const float* out, const float* expected, int n, float eps) {
    for (int i = 0; i < n; i++) {
        if (!(fabsf(out[i] - expected[i]) <= eps)) {
            ace_test_failf(__FILE__, __LINE__,
                           "index %d: actual=%g expected=%g eps=%g",
                           i, out[i], expected[i], eps);
            return ACE_TEST_FAIL;
        }
    }
    return ACE_TEST_PASS;
}

typedef enum {
    OP_ADD, OP_SUB, OP_MUL, OP_DIV
} binary_op_t;

static float apply_binary(float a, float b, binary_op_t op) {
    switch (op) {
        case OP_ADD: return a + b;
        case OP_SUB: return a - b;
        case OP_MUL: return a * b;
        case OP_DIV: return a / b;
    }
    return 0.0f;
}

static int run_binary(ace_device_t dev, ace_kernel_t kernel, binary_op_t op) {
    const int n = 37;
    const size_t in_bytes = (size_t)n * sizeof(float);
    const size_t out_bytes = (size_t)(n + GUARD_FLOATS) * sizeof(float);
    float a[37], b[37], expected[37];
    float out[37 + GUARD_FLOATS];

    for (int i = 0; i < n; i++) {
        a[i] = (float)((i % 11) - 5) * 0.5f;
        b[i] = (float)((i % 5) + 1) * 0.25f;
        expected[i] = apply_binary(a[i], b[i], op);
    }
    for (int i = 0; i < n + GUARD_FLOATS; i++) out[i] = GUARD_SENTINEL;

    ace_buffer_t ba = NULL, bb = NULL, bc = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &ba) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &bb) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(ba, a, in_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bb, b, in_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bc, out, out_bytes) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, ba, bb, bc};
    int sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, kernel, ACE_DTYPE_FLOAT32, (size_t)n,
                                     args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(bc, out, out_bytes) == ACE_OK);

    int rc = check_values(out, expected, n, 1e-4f);
    if (rc == ACE_TEST_PASS) rc = check_guard(out, n);

    ace_buffer_free(ba);
    ace_buffer_free(bb);
    ace_buffer_free(bc);
    return rc;
}

static int run_unary(ace_device_t dev, ace_kernel_t kernel,
                     const float* in, const float* expected, int n, float eps) {
    const size_t in_bytes = (size_t)n * sizeof(float);
    const size_t out_bytes = (size_t)(n + GUARD_FLOATS) * sizeof(float);
    float out[64 + GUARD_FLOATS];
    if (n + GUARD_FLOATS > (int)(sizeof(out) / sizeof(out[0]))) {
        ace_test_failf(__FILE__, __LINE__, "test input too large");
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < n + GUARD_FLOATS; i++) out[i] = GUARD_SENTINEL;

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, in_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bout, out, out_bytes) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    int sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, kernel, ACE_DTYPE_FLOAT32, (size_t)n,
                                     args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(bout, out, out_bytes) == ACE_OK);

    int rc = check_values(out, expected, n, eps);
    if (rc == ACE_TEST_PASS) rc = check_guard(out, n);

    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return rc;
}

static int copy_handle_check(ace_device_t dev) {
    (void)dev;
    ace_kernel_t k1 = _ace_get_vec_add();
    ace_kernel_t k2 = _ace_get_vec_add();
    ACE_TEST_CHECK(k1 != NULL);
    ACE_TEST_CHECK(k1 == k2);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * Device test cases
 * ============================================================================ */

static int test_binary_ops(ace_device_t dev, void* user_data) {
    (void)user_data;
    int rc;

    rc = run_binary(dev, _ace_get_vec_add(), OP_ADD);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_binary(dev, _ace_get_vec_sub(), OP_SUB);
    if (rc != ACE_TEST_PASS) return rc;
    rc = run_binary(dev, _ace_get_vec_mul(), OP_MUL);
    if (rc != ACE_TEST_PASS) return rc;
    return run_binary(dev, _ace_get_vec_div(), OP_DIV);
}

static int test_scalar_scale(ace_device_t dev, void* user_data) {
    (void)user_data;

    const int n = 31;
    const size_t in_bytes = (size_t)n * sizeof(float);
    const size_t out_bytes = (size_t)(n + GUARD_FLOATS) * sizeof(float);
    float in[31], out[31 + GUARD_FLOATS], expected[31];
    float alpha = -2.5f;

    for (int i = 0; i < n; i++) {
        in[i] = (float)(i - 10) * 0.5f;
        expected[i] = in[i] * alpha;
    }
    for (int i = 0; i < n + GUARD_FLOATS; i++) out[i] = GUARD_SENTINEL;

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, in_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bout, out, out_bytes) == ACE_OK);

    int arg_n = n;
    ACE_INVOKE(dev, scale, ACE_DTYPE_FLOAT32, (size_t)n, arg_n, alpha, bin, bout);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(bout, out, out_bytes) == ACE_OK);

    int rc = check_values(out, expected, n, 1e-4f);
    if (rc == ACE_TEST_PASS) rc = check_guard(out, n);
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return rc;
}

static int test_fill_and_copy(ace_device_t dev, void* user_data) {
    (void)user_data;

    const int n = 23;
    const size_t in_bytes = (size_t)n * sizeof(float);
    const size_t out_bytes = (size_t)(n + GUARD_FLOATS) * sizeof(float);
    float src[23], fill_out[23 + GUARD_FLOATS], copy_out[23 + GUARD_FLOATS];
    float expected_fill[23], expected_copy[23];
    float value = 3.25f;
    for (int i = 0; i < n; i++) {
        src[i] = (float)(i - 7) * 0.25f;
        expected_fill[i] = value;
        expected_copy[i] = src[i];
    }
    for (int i = 0; i < n + GUARD_FLOATS; i++) {
        fill_out[i] = GUARD_SENTINEL;
        copy_out[i] = GUARD_SENTINEL;
    }

    ace_buffer_t bin = NULL, bfill = NULL, bcopy = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bfill) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bcopy) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, src, in_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bfill, fill_out, out_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bcopy, copy_out, out_bytes) == ACE_OK);

    int arg_n = n;
    void* fill_args[] = {&arg_n, &value, bfill};
    int fill_sizes[] = {sizeof(int), sizeof(float), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_fill(), ACE_DTYPE_FLOAT32, (size_t)n,
                                     fill_args, fill_sizes, 3) == ACE_OK);

    void* copy_args[] = {&arg_n, bin, bcopy};
    int copy_sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_copy(), ACE_DTYPE_FLOAT32, (size_t)n,
                                     copy_args, copy_sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);

    memset(fill_out, 0, sizeof(fill_out));
    memset(copy_out, 0, sizeof(copy_out));
    ACE_TEST_CHECK(ace_buffer_read(bfill, fill_out, out_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bcopy, copy_out, out_bytes) == ACE_OK);

    int rc = check_values(fill_out, expected_fill, n, 0.0f);
    if (rc == ACE_TEST_PASS) rc = check_guard(fill_out, n);
    if (rc == ACE_TEST_PASS) rc = check_values(copy_out, expected_copy, n, 0.0f);
    if (rc == ACE_TEST_PASS) rc = check_guard(copy_out, n);

    ace_buffer_free(bin);
    ace_buffer_free(bfill);
    ace_buffer_free(bcopy);
    return rc;
}

static int test_activations(ace_device_t dev, void* user_data) {
    (void)user_data;

    const int n = 17;
    const float in[17] = {
        -4.0f, -2.5f, -1.25f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f,
        2.0f, 3.0f, 4.0f, -3.0f, 2.25f, -0.75f, 0.25f, 5.0f
    };
    float expected[17];

    for (int i = 0; i < n; i++) expected[i] = in[i] > 0 ? in[i] : 0.0f;
    int rc = run_unary(dev, _ace_get_relu(), in, expected, n, 0.0f);
    if (rc != ACE_TEST_PASS) return rc;

    for (int i = 0; i < n; i++) expected[i] = 1.0f / (1.0f + expf(-in[i]));
    rc = run_unary(dev, _ace_get_sigmoid(), in, expected, n, 1e-4f);
    if (rc != ACE_TEST_PASS) return rc;

    for (int i = 0; i < n; i++) expected[i] = fabsf(in[i]);
    rc = run_unary(dev, _ace_get_abs_val(), in, expected, n, 0.0f);
    if (rc != ACE_TEST_PASS) return rc;

    for (int i = 0; i < n; i++) expected[i] = in[i] * in[i];
    return run_unary(dev, _ace_get_square(), in, expected, n, 1e-4f);
}

static int test_math_builtins(ace_device_t dev, void* user_data) {
    (void)user_data;

    const int n = 17;
    float in[17], expected[17];
    for (int i = 0; i < n; i++) {
        in[i] = -1.5f + (float)i * 0.2f;
        float x = in[i];
        float ax = fabsf(x);
        expected[i] = sqrtf(ax) + expf(x * 0.1f) + sinf(x) + cosf(x) +
                      logf(ax + 1.0f) + powf(ax + 1.0f, 0.5f);
    }
    return run_unary(dev, _ace_get_math_builtins(), in, expected, n, 1e-3f);
}

static int test_launch_configs(ace_device_t dev, void* user_data) {
    (void)user_data;

    const int sizes[] = {1, 31, 64, 65, 257};
    const size_t blocks[] = {1, 32, 64};

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        int n = sizes[si];
        for (size_t bi = 0; bi < sizeof(blocks) / sizeof(blocks[0]); bi++) {
            if (n == 1 && bi > 0) continue;
            size_t block = blocks[bi];
            size_t in_bytes = (size_t)n * sizeof(float);
            size_t out_bytes = (size_t)(n + GUARD_FLOATS) * sizeof(float);
            float* a = (float*)malloc(in_bytes);
            float* b = (float*)malloc(in_bytes);
            float* expected = (float*)malloc(in_bytes);
            float* out = (float*)malloc(out_bytes);
            if (!a || !b || !expected || !out) {
                free(a); free(b); free(expected); free(out);
                ace_test_failf(__FILE__, __LINE__, "host allocation failed");
                return ACE_TEST_FAIL;
            }
            for (int i = 0; i < n; i++) {
                a[i] = (float)i * 0.5f;
                b[i] = (float)(i + 1) * 0.25f;
                expected[i] = a[i] + b[i];
            }
            for (int i = 0; i < n + GUARD_FLOATS; i++) out[i] = GUARD_SENTINEL;

            ace_buffer_t ba = NULL, bb = NULL, bc = NULL;
            ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &ba) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &bb) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bc) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_write(ba, a, in_bytes) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_write(bb, b, in_bytes) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_write(bc, out, out_bytes) == ACE_OK);

            int arg_n = n;
            void* args[] = {&arg_n, ba, bb, bc};
            int arg_sizes[] = {sizeof(int), 0, 0, 0};
            ace_launch_config_t cfg = ace_launch_1d((size_t)n, block);
            ace_error_t err = ace_kernel_launch(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32,
                                                &cfg, args, arg_sizes, 4);
            ACE_TEST_CHECK(err == ACE_OK);
            ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
            memset(out, 0, out_bytes);
            ACE_TEST_CHECK(ace_buffer_read(bc, out, out_bytes) == ACE_OK);

            int rc = check_values(out, expected, n, 1e-4f);
            if (rc == ACE_TEST_PASS) rc = check_guard(out, n);
            ace_buffer_free(ba);
            ace_buffer_free(bb);
            ace_buffer_free(bc);
            free(a); free(b); free(expected); free(out);
            if (rc != ACE_TEST_PASS) return rc;
        }
    }

    /* config == NULL uses default 1x1 launch configuration. */
    const int n = 1;
    float a[1] = {7.0f}, b[1] = {5.0f}, out[1] = {0.0f};
    ace_buffer_t ba = NULL, bb = NULL, bc = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(float), &ba) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(float), &bb) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(float), &bc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(ba, a, sizeof(a)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bb, b, sizeof(b)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, ba, bb, bc};
    int arg_sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32,
                                     NULL, args, arg_sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bc, out, sizeof(out)) == ACE_OK);
    ACE_TEST_NEAR(out[0], 12.0f, 1e-5);

    ace_buffer_free(ba);
    ace_buffer_free(bb);
    ace_buffer_free(bc);
    return ACE_TEST_PASS;
}

static int test_repeat_and_cache(ace_device_t dev, void* user_data) {
    (void)user_data;

    ACE_TEST_CHECK(copy_handle_check(dev) == ACE_TEST_PASS);

    const int n = 33;
    size_t bytes = (size_t)n * sizeof(float);
    float in[33], out[33];
    for (int i = 0; i < n; i++) in[i] = (float)i * 0.25f;

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, bytes, &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, bytes) == ACE_OK);

    int arg_n = n;
    float alpha1 = 2.0f, alpha2 = -3.0f;
    void* args1[] = {&arg_n, &alpha1, bin, bout};
    void* args2[] = {&arg_n, &alpha2, bin, bout};
    int sizes[] = {sizeof(int), sizeof(float), 0, 0};

    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_scale(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args1, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, bytes) == ACE_OK);
    for (int i = 0; i < n; i++) {
        ACE_TEST_NEAR(out[i], in[i] * alpha1, 1e-4f);
    }

    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_scale(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args2, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, bytes) == ACE_OK);
    for (int i = 0; i < n; i++) {
        ACE_TEST_NEAR(out[i], in[i] * alpha2, 1e-4f);
    }

    /* Update input and rerun the cached add kernel. */
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, bytes) == ACE_OK);
    void* args3[] = {&arg_n, bin, bin, bout};
    int add_sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args3, add_sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, bytes) == ACE_OK);
    for (int i = 0; i < n; i++) {
        ACE_TEST_NEAR(out[i], in[i] * 2.0f, 1e-4f);
    }

    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

static int run_index_probe(ace_device_t dev, ace_launch_config_t cfg) {
    const size_t nx = cfg.grid[0] * cfg.block[0];
    const size_t ny = cfg.grid[1] * cfg.block[1];
    const size_t nz = cfg.grid[2] * cfg.block[2];
    const size_t total = nx * ny * nz;
    const size_t out_bytes = total * 17 * sizeof(int);
    int* out = (int*)malloc(out_bytes);
    if (!out) {
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    for (size_t i = 0; i < total * 17; i++) out[i] = -1;

    ace_buffer_t bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bout, out, out_bytes) == ACE_OK);

    int arg_n = (int)total;
    void* args[] = {&arg_n, bout};
    int sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_index_probe(), ACE_DTYPE_INT32,
                                     &cfg, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    memset(out, 0, out_bytes);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, out_bytes) == ACE_OK);

    const size_t bsize = cfg.block[0] * cfg.block[1] * cfg.block[2];
    const size_t nblocks = cfg.grid[0] * cfg.grid[1] * cfg.grid[2];
    for (size_t idx = 0; idx < total; idx++) {
        size_t x = idx % nx;
        size_t rest = idx / nx;
        size_t y = rest % ny;
        size_t z = rest / ny;
        size_t lx = x % cfg.block[0], ly = y % cfg.block[1], lz = z % cfg.block[2];
        size_t bx = x / cfg.block[0], by = y / cfg.block[1], bz = z / cfg.block[2];
        int expected[17] = {
            (int)idx, (int)x, (int)y, (int)z,
            (int)(lx + cfg.block[0] * (ly + cfg.block[1] * lz)),
            (int)lx, (int)ly, (int)lz,
            (int)(bx + cfg.grid[0] * (by + cfg.grid[1] * bz)),
            (int)bx, (int)by, (int)bz,
            (int)bsize, (int)nblocks,
            (int)cfg.grid[0], (int)cfg.grid[1], (int)cfg.grid[2]
        };
        for (int k = 0; k < 17; k++) {
            int actual = out[idx * 17 + k];
            if (actual != expected[k]) {
                ace_test_failf(__FILE__, __LINE__,
                               "gid %zu field %d: actual=%d expected=%d",
                               idx, k, actual, expected[k]);
                ace_buffer_free(bout);
                free(out);
                return ACE_TEST_FAIL;
            }
        }
    }
    ace_buffer_free(bout);
    free(out);
    return ACE_TEST_PASS;
}

static int test_multi_dim_indexing(ace_device_t dev, void* user_data) {
    (void)user_data;
    int rc = run_index_probe(dev, ace_launch_2d(6, 4, 3, 2));
    if (rc != ACE_TEST_PASS) return rc;
    return run_index_probe(dev, ace_launch_3d(4, 2, 2, 2, 1, 2));
}

static int test_shared_memory_barrier(ace_device_t dev, void* user_data) {
    (void)user_data;
    const int n = 100;
    const int out_count = (n + 63) / 64;
    size_t out_bytes = (size_t)out_count * sizeof(float);
    float out[2] = {-1.0f, -1.0f};

    ace_buffer_t bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bout, out, out_bytes) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bout};
    int sizes[] = {sizeof(int), 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, 64);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_block_reduce_sum(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, out_bytes) == ACE_OK);

    ACE_TEST_NEAR(out[0], 2080.0f, 1e-3f);
    ACE_TEST_NEAR(out[1], 2970.0f, 1e-3f);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

static int test_large_dispatch(ace_device_t dev, void* user_data) {
    (void)user_data;

    const int n = 10000;
    const size_t in_bytes = (size_t)n * sizeof(float);
    const size_t out_bytes = (size_t)(n + GUARD_FLOATS) * sizeof(float);
    float* a = (float*)malloc(in_bytes);
    float* b = (float*)malloc(in_bytes);
    float* expected = (float*)malloc(in_bytes);
    float* out = (float*)malloc(out_bytes);
    if (!a || !b || !expected || !out) {
        free(a); free(b); free(expected); free(out);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    for (int i = 0; i < n; i++) {
        a[i] = (float)(i % 97) * 0.125f;
        b[i] = (float)(i % 31) + 1.0f;
        expected[i] = a[i] + b[i];
    }
    for (int i = 0; i < n + GUARD_FLOATS; i++) out[i] = GUARD_SENTINEL;

    ace_buffer_t ba = NULL, bb = NULL, bc = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &ba) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_bytes, &bb) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_bytes, &bc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(ba, a, in_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bb, b, in_bytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bc, out, out_bytes) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, ba, bb, bc};
    int arg_sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, arg_sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    memset(out, 0, out_bytes);
    ACE_TEST_CHECK(ace_buffer_read(bc, out, out_bytes) == ACE_OK);

    int rc = check_values(out, expected, n, 1e-4f);
    if (rc == ACE_TEST_PASS) rc = check_guard(out, n);
    ace_buffer_free(ba);
    ace_buffer_free(bb);
    ace_buffer_free(bc);
    free(a); free(b); free(expected); free(out);
    return rc;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"binary_ops", test_binary_ops, NULL},
        {"scalar_scale", test_scalar_scale, NULL},
        {"fill_and_copy", test_fill_and_copy, NULL},
        {"activations", test_activations, NULL},
        {"math_builtins", test_math_builtins, NULL},
        {"launch_configs", test_launch_configs, NULL},
        {"repeat_and_cache", test_repeat_and_cache, NULL},
        {"large_dispatch", test_large_dispatch, NULL},
        {"multi_dim_indexing", test_multi_dim_indexing, NULL},
        {"shared_memory_barrier", test_shared_memory_barrier, NULL},
    };
    return ace_test_run_devices("Kernel Tests", cases, sizeof(cases) / sizeof(cases[0]));
}
