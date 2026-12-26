/**
 * @file test_memory.c
 * @brief Device memory API tests
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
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

static int test_device_meta_and_memory_info(ace_device_t dev, void* user_data) {
    (void)user_data;

    ace_device_props_t p;
    memset(&p, 0, sizeof(p));
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    if (p.arch[0] != '\0') {
        ACE_TEST_CHECK_MSG(strchr(p.arch, ':') == NULL,
                           "arch should be canonical without feature suffix: %s", p.arch);
    }
    ACE_TEST_CHECK(p.integrated == 0 || p.integrated == 1);
    ACE_TEST_CHECK(p.compute_major >= 0 && p.compute_minor >= 0);
    if (p.max_shared_memory > 0) {
        ACE_TEST_CHECK(p.max_shared_memory_optin >= p.max_shared_memory);
    }

    size_t free_b = 0, total_b = 0;
    ace_error_t err = ace_device_memory_info(dev, &free_b, &total_b);
    if (err == ACE_OK) {
        ACE_TEST_CHECK(total_b > 0);
        ACE_TEST_CHECK(free_b <= total_b);
        ACE_TEST_CHECK(ace_device_memory_info(dev, NULL, NULL) == ACE_OK);
    } else {
        ACE_TEST_CHECK(err == ACE_ERROR_NOT_SUPPORTED);
    }
    ACE_TEST_CHECK(ace_device_memory_info(NULL, &free_b, &total_b) == ACE_ERROR_INVALID);
    return ACE_TEST_PASS;
}

static int test_memset(ace_device_t dev, void* user_data) {
    (void)user_data;

    enum { N = 512, OFF = 37, LEN = 300 };
    unsigned char src[N], out[N];
    memset(src, 0x11, sizeof(src));

    ace_buffer_t buf = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, N, &buf) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(buf, src, N) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_memset(buf, OFF, 0xAB, LEN) == ACE_OK);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(buf, out, N) == ACE_OK);
    for (int i = 0; i < N; i++) {
        unsigned char expect = (i >= OFF && i < OFF + LEN) ? 0xAB : 0x11;
        ACE_TEST_CHECK_MSG(out[i] == expect, "memset mismatch at %d: %02x != %02x",
                           i, out[i], expect);
    }

    ACE_TEST_CHECK(ace_buffer_memset(buf, N, 1, 1) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_memset(buf, 0, 1, N + 1) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_memset(buf, N - 1, 1, (size_t)-1) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_memset(buf, N, 1, 0) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_memset(NULL, 0, 0, 4) == ACE_ERROR_INVALID);

    ace_stream_t stream = NULL;
    if (ace_stream_create(dev, &stream) == ACE_OK && stream) {
        ACE_TEST_CHECK(ace_buffer_memset(buf, 0, 0x22, N) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_memset_async(buf, OFF, 0xCD, LEN, stream) == ACE_OK);
        ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
        memset(out, 0, sizeof(out));
        ACE_TEST_CHECK(ace_buffer_read(buf, out, N) == ACE_OK);
        for (int i = 0; i < N; i++) {
            unsigned char expect = (i >= OFF && i < OFF + LEN) ? 0xCD : 0x22;
            ACE_TEST_CHECK_MSG(out[i] == expect, "async memset mismatch at %d", i);
        }
        ACE_TEST_CHECK(ace_buffer_memset_async(buf, 0, 1, N, NULL) == ACE_ERROR_INVALID);
        ace_stream_destroy(stream);
    }

    ace_buffer_free(buf);
    return ACE_TEST_PASS;
}

static int test_copy_2d(ace_device_t dev, void* user_data) {
    (void)user_data;

    enum { SRC_OFF = 16, DST_OFF = 8, SRC_PITCH = 64, DST_PITCH = 80,
           W = 48, H = 4, SRC_N = SRC_OFF + SRC_PITCH * H, DST_N = DST_OFF + DST_PITCH * H };
    unsigned char src[SRC_N], dst_init[DST_N], out[DST_N];
    for (int i = 0; i < SRC_N; i++) src[i] = (unsigned char)(i * 7 + 3);
    memset(dst_init, 0xEE, sizeof(dst_init));

    ace_buffer_t bsrc = NULL, bdst = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, SRC_N, &bsrc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, DST_N, &bdst) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsrc, src, SRC_N) == ACE_OK);

    ACE_TEST_CHECK(ace_buffer_write(bdst, dst_init, DST_N) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_copy_2d(bdst, DST_OFF, DST_PITCH,
                                      bsrc, SRC_OFF, SRC_PITCH, W, H) == ACE_OK);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(bdst, out, DST_N) == ACE_OK);
    for (int r = 0; r < H; r++) {
        for (int c = 0; c < DST_PITCH; c++) {
            int di = DST_OFF + r * DST_PITCH + c;
            unsigned char expect = (c < W) ? src[SRC_OFF + r * SRC_PITCH + c] : 0xEE;
            ACE_TEST_CHECK_MSG(out[di] == expect, "copy_2d mismatch at row %d col %d", r, c);
        }
    }

    /* 非法参数 */
    ACE_TEST_CHECK(ace_buffer_copy_2d(bdst, DST_OFF, W - 1, bsrc, SRC_OFF, SRC_PITCH, W, H)
                   == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_copy_2d(bdst, DST_N, DST_PITCH, bsrc, SRC_OFF, SRC_PITCH, W, H)
                   == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_copy_2d(NULL, DST_OFF, DST_PITCH, bsrc, SRC_OFF, SRC_PITCH, W, H)
                   == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_copy_2d(bdst, DST_OFF, DST_PITCH, bsrc, SRC_OFF, SRC_PITCH, 0, H)
                   == ACE_OK);

    ace_stream_t stream = NULL;
    if (ace_stream_create(dev, &stream) == ACE_OK && stream) {
        ACE_TEST_CHECK(ace_buffer_write(bdst, dst_init, DST_N) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_copy_2d_async(bdst, DST_OFF, DST_PITCH,
                                                bsrc, SRC_OFF, SRC_PITCH, W, H, stream) == ACE_OK);
        ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
        memset(out, 0, sizeof(out));
        ACE_TEST_CHECK(ace_buffer_read(bdst, out, DST_N) == ACE_OK);
        for (int r = 0; r < H; r++) {
            for (int c = 0; c < W; c++) {
                int di = DST_OFF + r * DST_PITCH + c;
                ACE_TEST_CHECK_MSG(out[di] == src[SRC_OFF + r * SRC_PITCH + c],
                                   "async copy_2d mismatch at row %d col %d", r, c);
            }
        }
        ACE_TEST_CHECK(ace_buffer_copy_2d_async(bdst, DST_OFF, DST_PITCH,
                                                bsrc, SRC_OFF, SRC_PITCH, W, H, NULL)
                       == ACE_ERROR_INVALID);
        ace_stream_destroy(stream);
    }

    ace_buffer_free(bsrc);
    ace_buffer_free(bdst);
    return ACE_TEST_PASS;
}

static int test_host_alloc_and_register(ace_device_t dev, void* user_data) {
    (void)user_data;

    /* host_alloc: dev_ptr 仅在 MAPPED 时非 NULL */
    void* hp = NULL;
    void* hdp = (void*)(uintptr_t)1;
    ace_error_t err = ace_host_alloc(dev, 4096, ACE_HOST_ALLOC_MAPPED | ACE_HOST_ALLOC_PORTABLE,
                                     &hp, &hdp);
    if (err == ACE_OK) {
        ACE_TEST_CHECK(hp != NULL);
        ACE_TEST_CHECK(hdp != NULL);
        if (hp && hdp) memset(hdp, 0x3C, 64);
        ace_host_free(dev, hp);
    } else {
        ACE_TEST_CHECK(err == ACE_ERROR_NOT_SUPPORTED);
    }
    hp = NULL;
    hdp = (void*)(uintptr_t)1;
    err = ace_host_alloc(dev, 4096, ACE_HOST_ALLOC_PORTABLE, &hp, &hdp);
    if (err == ACE_OK) {
        ACE_TEST_CHECK(hp != NULL);
        ACE_TEST_CHECK(hdp == NULL);
        ace_host_free(dev, hp);
    } else {
        ACE_TEST_CHECK(err == ACE_ERROR_NOT_SUPPORTED);
    }

    /* host_register: 注册已有主机内存 */
    void* raw = malloc(8192);
    ACE_TEST_CHECK(raw != NULL);
    uintptr_t base = ((uintptr_t)raw + 4095u) & ~(uintptr_t)4095u;
    void* aligned = (void*)base;
    const size_t rsize = 4096;
    memset(aligned, 0x5C, rsize);

    void* dp = NULL;
    err = ace_host_register(dev, aligned, rsize,
                            ACE_HOST_ALLOC_PORTABLE | ACE_HOST_ALLOC_MAPPED, &dp);
    if (err == ACE_ERROR_NOT_SUPPORTED) {
        free(raw);
        return ACE_TEST_PASS;
    }
    ACE_TEST_CHECK(err == ACE_OK);
    ACE_TEST_CHECK(dp != NULL);
    ACE_TEST_CHECK(ace_host_unregister(dev, aligned) == ACE_OK);
    ACE_TEST_CHECK(((unsigned char*)aligned)[0] == 0x5C);
    ACE_TEST_CHECK(((unsigned char*)aligned)[rsize - 1] == 0x5C);

    dp = (void*)(uintptr_t)1;
    ACE_TEST_CHECK(ace_host_register(dev, aligned, rsize, 0, &dp) == ACE_OK);
    ACE_TEST_CHECK(dp == NULL);
    ACE_TEST_CHECK(ace_host_unregister(dev, aligned) == ACE_OK);

    ACE_TEST_CHECK(ace_host_register(NULL, aligned, rsize, 0, NULL) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_host_register(dev, NULL, rsize, 0, NULL) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_host_register(dev, aligned, 0, 0, NULL) == ACE_ERROR_INVALID);
    free(raw);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"roundtrip_sizes", test_roundtrip_sizes, NULL},
        {"partial_read_write", test_partial_read_write, NULL},
        {"multiple_buffers", test_multiple_buffers, NULL},
        {"allocator_reuse", test_allocator_reuse, NULL},
        {"copy_and_bounds", test_copy_and_bounds, NULL},
        {"device_meta_mem_info", test_device_meta_and_memory_info, NULL},
        {"buffer_memset", test_memset, NULL},
        {"buffer_copy_2d", test_copy_2d, NULL},
        {"host_alloc_register", test_host_alloc_and_register, NULL},
    };
    return ace_test_run_devices("Memory Tests", cases, sizeof(cases) / sizeof(cases[0]));
}
