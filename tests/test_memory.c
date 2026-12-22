/**
 * @file test_memory.c
 * @brief Device memory API tests
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

static int roundtrip_size(ace_device_t dev, size_t size) {
    unsigned char* src = (unsigned char*)malloc(size);
    unsigned char* dst = (unsigned char*)calloc(1, size);
    if (!src || !dst) {
        free(src);
        free(dst);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed for %zu bytes", size);
        return ACE_TEST_FAIL;
    }

    for (size_t i = 0; i < size; i++) {
        src[i] = (unsigned char)((i * 37u + 11u) & 0xffu);
    }

    ace_buffer_t buf = NULL;
    ace_error_t err = ace_buffer_alloc(dev, size, &buf);
    if (err != ACE_OK || !buf) {
        free(src);
        free(dst);
        ace_test_failf(__FILE__, __LINE__, "alloc(%zu) failed: %s",
                       size, ace_error_string(err));
        return ACE_TEST_FAIL;
    }

    err = ace_buffer_write(buf, src, size);
    if (err != ACE_OK) {
        free(src);
        free(dst);
        ace_buffer_free(buf);
        ace_test_failf(__FILE__, __LINE__, "write(%zu) failed: %s",
                       size, ace_error_string(err));
        return ACE_TEST_FAIL;
    }

    err = ace_buffer_read(buf, dst, size);
    ace_buffer_free(buf);
    if (err != ACE_OK) {
        free(src);
        free(dst);
        ace_test_failf(__FILE__, __LINE__, "read(%zu) failed: %s",
                       size, ace_error_string(err));
        return ACE_TEST_FAIL;
    }

    int ok = memcmp(src, dst, size) == 0;
    free(src);
    free(dst);
    if (!ok) {
        ace_test_failf(__FILE__, __LINE__, "data mismatch for %zu bytes", size);
        return ACE_TEST_FAIL;
    }
    return ACE_TEST_PASS;
}

static int test_roundtrip_sizes(ace_device_t dev, void* user_data) {
    (void)user_data;

    const size_t sizes[] = {1, 7, 64, 4096, 1024 * 1024};
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        int rc = roundtrip_size(dev, sizes[i]);
        if (rc != ACE_TEST_PASS) return rc;
    }
    return ACE_TEST_PASS;
}

static int test_partial_read_write(ace_device_t dev, void* user_data) {
    (void)user_data;

    const size_t buf_size = 256;
    const size_t used = 128;
    unsigned char src[128];
    unsigned char dst[128];
    for (size_t i = 0; i < used; i++) {
        src[i] = (unsigned char)(255u - i);
        dst[i] = 0;
    }

    ace_buffer_t buf = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, buf_size, &buf) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(buf, src, used) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(buf, dst, used) == ACE_OK);
    ACE_TEST_CHECK(memcmp(src, dst, used) == 0);
    ace_buffer_free(buf);
    return ACE_TEST_PASS;
}

static int test_multiple_buffers(ace_device_t dev, void* user_data) {
    (void)user_data;

    const size_t size = 256;
    unsigned char p0[256], p1[256], p2[256], out[256];
    for (size_t i = 0; i < size; i++) {
        p0[i] = 0xA1;
        p1[i] = 0xB2;
        p2[i] = 0xC3;
    }

    ace_buffer_t b0 = NULL, b1 = NULL, b2 = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, size, &b0) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, size, &b1) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, size, &b2) == ACE_OK);

    ACE_TEST_CHECK(ace_buffer_write(b0, p0, size) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(b1, p1, size) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(b2, p2, size) == ACE_OK);

    /* Overwriting one buffer must not affect the other buffers. */
    ACE_TEST_CHECK(ace_buffer_write(b0, p2, size) == ACE_OK);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(b1, out, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, p1, size) == 0);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(b2, out, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, p2, size) == 0);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(b0, out, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, p2, size) == 0);

    ace_buffer_free(b0);
    ace_buffer_free(b1);
    ace_buffer_free(b2);
    return ACE_TEST_PASS;
}

static int test_allocator_reuse(ace_device_t dev, void* user_data) {
    (void)user_data;

    const size_t size = 4096;
    unsigned char src[4096];
    unsigned char dst[4096];
    for (size_t i = 0; i < size; i++) src[i] = (unsigned char)(i & 0xffu);

    for (int n = 0; n < 16; n++) {
        ace_buffer_t buf = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, size, &buf) == ACE_OK);
        src[0] = (unsigned char)n;
        ACE_TEST_CHECK(ace_buffer_write(buf, src, size) == ACE_OK);
        memset(dst, 0, sizeof(dst));
        ACE_TEST_CHECK(ace_buffer_read(buf, dst, size) == ACE_OK);
        ACE_TEST_CHECK(memcmp(src, dst, size) == 0);
        ace_buffer_free(buf);
    }
    return ACE_TEST_PASS;
}

static int test_copy_and_bounds(ace_device_t dev, void* user_data) {
    (void)user_data;

    const size_t size = 1024;
    const size_t copy_size = 256;
    unsigned char src[1024], dst_init[1024], out[1024];
    for (size_t i = 0; i < size; i++) {
        src[i] = (unsigned char)((i * 7u + 3u) & 0xffu);
        dst_init[i] = 0x5Au;
    }

    ace_buffer_t bsrc = NULL, bdst = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, size, &bsrc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, size, &bdst) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsrc, src, size) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bdst, dst_init, size) == ACE_OK);

    /* Full copy. */
    ACE_TEST_CHECK(ace_buffer_copy(bdst, bsrc, size) == ACE_OK);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(bdst, out, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, src, size) == 0);

    /* Prefix copy keeps the untouched suffix. */
    ACE_TEST_CHECK(ace_buffer_write(bdst, dst_init, size) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_copy(bdst, bsrc, copy_size) == ACE_OK);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(bdst, out, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, src, copy_size) == 0);
    ACE_TEST_CHECK(memcmp(out + copy_size, dst_init + copy_size, size - copy_size) == 0);

    /* Out-of-bounds operations must fail without corrupting data. */
    ACE_TEST_CHECK(ace_buffer_copy(bdst, bsrc, size + 1) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_read(bsrc, out, size + 1) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_write(bsrc, src, size + 1) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_copy(NULL, bsrc, size) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_copy(bdst, NULL, size) == ACE_ERROR_INVALID);

    ace_buffer_free(bsrc);
    ace_buffer_free(bdst);
    return ACE_TEST_PASS;
}

/* 切片：共享底层分配，读写落在 base 的对应区间，释放切片不动 base */
static int test_slice_view(ace_device_t dev, void* user_data) {
    (void)user_data;
    unsigned char src[256], out[256];
    for (int i = 0; i < 256; i++) src[i] = (unsigned char)(i * 7 + 1);
    memset(out, 0, sizeof(out));

    ace_buffer_t base = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(src), &base) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(base, src, sizeof(src)) == ACE_OK);

    ace_buffer_t a = NULL, b = NULL, a2 = NULL;
    ace_error_t rc = ace_buffer_slice(base, 32, 64, &a);
    if (rc == ACE_ERROR_NOT_SUPPORTED) {
        /* OpenCL/Vulkan 的缓冲区是不透明对象句柄，不支持切片 */
        ace_buffer_free(base);
        return ACE_TEST_PASS;
    }
    ACE_TEST_CHECK(rc == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_slice(base, 128, 64, &b) == ACE_OK);
    /* 切片再切片 */
    ACE_TEST_CHECK(ace_buffer_slice(a, 16, 32, &a2) == ACE_OK);

    /* 通过切片读到的是 base 上的对应段 */
    ACE_TEST_CHECK(ace_buffer_read(a, out, 64) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, src + 32, 64) == 0);
    ACE_TEST_CHECK(ace_buffer_read(a2, out, 32) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, src + 48, 32) == 0);

    /* 通过切片写，base 上的对应段跟着变 */
    unsigned char pat[64];
    memset(pat, 0xAB, sizeof(pat));
    ACE_TEST_CHECK(ace_buffer_write(b, pat, 64) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(base, out, sizeof(src)) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, src, 128) == 0);
    ACE_TEST_CHECK(memcmp(out + 128, pat, 64) == 0);
    ACE_TEST_CHECK(memcmp(out + 192, src + 192, 64) == 0);

    /* 越界必须报错 */
    ACE_TEST_CHECK(ace_buffer_slice(base, 200, 100, &a) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_slice(base, 256, 1, &a) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_slice(NULL, 0, 1, &a) == ACE_ERROR_INVALID);

    /* 先释放切片不影响 base */
    ace_buffer_free(a2);
    ace_buffer_free(a);
    ace_buffer_free(b);
    ACE_TEST_CHECK(ace_buffer_read(base, out, sizeof(src)) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out + 192, src + 192, 64) == 0);
    ace_buffer_free(base);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"roundtrip_sizes", test_roundtrip_sizes, NULL},
        {"partial_read_write", test_partial_read_write, NULL},
        {"multiple_buffers", test_multiple_buffers, NULL},
        {"allocator_reuse", test_allocator_reuse, NULL},
        {"copy_and_bounds", test_copy_and_bounds, NULL},
        {"slice_view", test_slice_view, NULL},
    };
    return ace_test_run_devices("Memory Tests", cases, sizeof(cases) / sizeof(cases[0]));
}
