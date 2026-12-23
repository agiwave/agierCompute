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

/* ============================================================================
 * 零拷贝导入外部内存（ace_buffer_wrap）
 *
 * 每个用例按设备各跑一遍：CPU 走主机地址，HIP/CUDA 走设备地址（从 ace 的分配里
 * 取裸地址，相当于调用方自己的分配器给的地址），OpenCL/Vulkan 的 caps 为 0，
 * 只能验证"caps = 0 + 返回 NOT_SUPPORTED"。
 * ============================================================================ */

#define WRAP_SENTINEL ((ace_buffer_t)(uintptr_t)0x1)

typedef struct {
    void* ptr;              /* 交给 ace_buffer_wrap 的地址（base + offset） */
    unsigned char* host;    /* HOST 形式：malloc 的分配起点 */
    ace_buffer_t owner;     /* DEVICE 形式：承载这段内存的 ace buffer */
    size_t size;            /* wrap 的长度（不含 offset） */
} raw_region_t;

static unsigned char* pattern_fill(size_t n, unsigned seed) {
    unsigned char* p = (unsigned char*)malloc(n ? n : 1);
    if (!p) return NULL;
    for (size_t i = 0; i < n; i++) p[i] = (unsigned char)((i * 37u + (size_t)seed * 11u + 5u) & 0xffu);
    return p;
}

/* 造一段"调用方自己的"内存：caps 有 HOST 就是 malloc 的主机内存；否则用
 * ace_buffer_alloc 拿到设备地址（wrap 不做任何复制，地址由调用方持有）。
 * offset 用来故意制造错位；只有 offset == 0 时内容会被写成 seed。 */
static int raw_region_prepare(ace_device_t dev, unsigned int caps, size_t size,
                              size_t offset, const unsigned char* seed,
                              raw_region_t* r) {
    memset(r, 0, sizeof(*r));
    r->size = size;
    const size_t total = size + offset;

    if (caps & ACE_CAPF_WRAP_HOST) {
        unsigned char* base = (unsigned char*)calloc(1, total ? total : 1);
        if (!base) {
            ace_test_failf(__FILE__, __LINE__, "host allocation failed");
            return ACE_TEST_FAIL;
        }
        if (seed && offset == 0) memcpy(base, seed, size);
        r->host = base;
        r->ptr = base + offset;
        return ACE_TEST_PASS;
    }

    ace_buffer_t b = NULL;
    if (ace_buffer_alloc(dev, total ? total : 1, &b) != ACE_OK || !b) {
        ace_test_failf(__FILE__, __LINE__, "device staging allocation failed");
        return ACE_TEST_FAIL;
    }
    if (seed && offset == 0 && ace_buffer_write(b, seed, size) != ACE_OK) {
        ace_buffer_free(b);
        ace_test_failf(__FILE__, __LINE__, "staging write failed");
        return ACE_TEST_FAIL;
    }
    void* native = NULL;
    if (ace_buffer_native_ptr(b, &native) != ACE_OK || !native) {
        ace_buffer_free(b);
        ace_test_failf(__FILE__, __LINE__, "native pointer unavailable");
        return ACE_TEST_FAIL;
    }
    r->owner = b;
    r->ptr = (unsigned char*)native + offset;
    return ACE_TEST_PASS;
}

static unsigned int raw_region_flags(const raw_region_t* r) {
    return r->host ? 0u : (unsigned int)ACE_BUF_F_DEVICE;
}

/* 内容是否是 expect（offset 必须为 0）。HOST 直接读调用方的内存，DEVICE 经承载
 * buffer 读回。用来证明"通过句柄写到的就是调用方那块内存"。 */
static int raw_region_matches(const raw_region_t* r, const unsigned char* expect) {
    if (r->host) return memcmp(r->host, expect, r->size) == 0;
    unsigned char* tmp = (unsigned char*)malloc(r->size);
    if (!tmp) return 0;
    int ok = ace_buffer_read(r->owner, tmp, r->size) == ACE_OK &&
             memcmp(tmp, expect, r->size) == 0;
    free(tmp);
    return ok;
}

static void raw_region_release(raw_region_t* r) {
    ace_buffer_free(r->owner);
    free(r->host);
    memset(r, 0, sizeof(*r));
}

/* ① 主机/设备内存包进来就能读写，读写落在调用方那块内存上（不复制）；
 *    OWN_NONE 下 ace_buffer_free 之后底层内存还在、内容不变。 */
static int test_wrap_roundtrip(ace_device_t dev, void* user_data) {
    (void)user_data;
    unsigned int caps = 0;
    ACE_TEST_CHECK(ace_buffer_wrap_caps(dev, &caps) == ACE_OK);
    if (!(caps & (ACE_CAPF_WRAP_HOST | ACE_CAPF_WRAP_DEVICE))) return ACE_TEST_PASS;

    const size_t size = 4096;
    unsigned char* seed = pattern_fill(size, 1);
    unsigned char* pat = pattern_fill(size, 2);
    unsigned char* out = (unsigned char*)calloc(1, size);
    if (!seed || !pat || !out) {
        free(seed); free(pat); free(out);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }

    raw_region_t raw;
    if (raw_region_prepare(dev, caps, size, 0, seed, &raw) != ACE_TEST_PASS) {
        free(seed); free(pat); free(out);
        return ACE_TEST_FAIL;
    }

    ace_buffer_t w = WRAP_SENTINEL;
    ace_error_t rc = ace_buffer_wrap(dev, raw.ptr, size, ACE_DTYPE_FLOAT32,
                                     ACE_BUF_OWN_NONE, raw_region_flags(&raw), &w);
    if (rc != ACE_OK) {
        raw_region_release(&raw);
        free(seed); free(pat); free(out);
        ace_test_failf(__FILE__, __LINE__, "wrap failed: %s", ace_error_string(rc));
        return ACE_TEST_FAIL;
    }

    ACE_TEST_CHECK(ace_buffer_read(w, out, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, seed, size) == 0);

    /* 通过句柄写，调用方那块内存跟着变 —— 零拷贝的直接证据 */
    ACE_TEST_CHECK(ace_buffer_write(w, pat, size) == ACE_OK);
    ACE_TEST_CHECK_MSG(raw_region_matches(&raw, pat), "wrapped write did not reach the caller's memory");

    ace_buffer_free(w);
    /* OWN_NONE：句柄没了，内存还在，内容仍是写进去的那份 */
    ACE_TEST_CHECK_MSG(raw_region_matches(&raw, pat), "free() touched the caller's memory");

    raw_region_release(&raw);
    free(seed); free(pat); free(out);
    return ACE_TEST_PASS;
}

/* ② 导入 → 跑一个既有算子（builtin_gemv 的 Q8_PACKED 权重）→ 与复制路径逐字节
 *    相同（同一算子、同一份权重字节，所以按字节比较就等价于逐位比较）。
 *    权重是只读视图：权重映射的典型形态。 */
static int test_wrap_gemv_matches_copy(ace_device_t dev, void* user_data) {
    (void)user_data;
    unsigned int caps = 0;
    ACE_TEST_CHECK(ace_buffer_wrap_caps(dev, &caps) == ACE_OK);
    if (!(caps & (ACE_CAPF_WRAP_HOST | ACE_CAPF_WRAP_DEVICE))) return ACE_TEST_PASS;

    const int N = 8, K = 128;
    const int kw = (K + 3) / 4, scw = (K + 31) / 32;
    const size_t wbytes = (size_t)N * (size_t)kw * sizeof(unsigned int);
    const size_t sbytes = (size_t)N * (size_t)scw * sizeof(float);
    const size_t abytes = (size_t)K * sizeof(float);
    const size_t ybytes = (size_t)N * sizeof(float);

    unsigned int* hw = (unsigned int*)calloc(1, wbytes);
    float* hs = (float*)calloc(1, sbytes);
    float* hx = (float*)calloc(1, abytes);
    float* hy_copy = (float*)calloc(1, ybytes);
    float* hy_wrap = (float*)calloc(1, ybytes);
    if (!hw || !hs || !hx || !hy_copy || !hy_wrap) {
        free(hw); free(hs); free(hx); free(hy_copy); free(hy_wrap);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    for (int k = 0; k < K; k++) hx[k] = (float)(((k * 5) % 9) - 4) * 0.125f;
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < scw; b++)
            hs[n * scw + b] = 0.25f + (float)((n + b * 3) % 4) * 0.0625f;
        for (int k = 0; k < K; k++) {
            int q = ((n * 7 + k * 3) % 17) - 8;
            hw[n * kw + (k >> 2)] |= ((unsigned int)(q & 0xFF)) << ((k & 3) * 8);
        }
    }

    /* 复制路径：既有用法（alloc + write） */
    ace_buffer_t wc = NULL, scc = NULL, xc = NULL, yc = NULL, yw = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, wbytes, &wc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sbytes, &scc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, abytes, &xc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &yc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, ybytes, &yw) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(wc, hw, wbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(scc, hs, sbytes) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(xc, hx, abytes) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_gemv(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_PACKED,
                                    xc, wc, scc, yc, N, K) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(yc, hy_copy, ybytes) == ACE_OK);

    /* 零拷贝路径：权重留在调用方手里，只包一个只读视图 */
    raw_region_t raww;
    if (raw_region_prepare(dev, caps, wbytes, 0, (const unsigned char*)hw, &raww) != ACE_TEST_PASS) {
        ace_buffer_free(wc); ace_buffer_free(scc); ace_buffer_free(xc);
        ace_buffer_free(yc); ace_buffer_free(yw);
        free(hw); free(hs); free(hx); free(hy_copy); free(hy_wrap);
        return ACE_TEST_FAIL;
    }
    ace_buffer_t ww = NULL;
    ACE_TEST_CHECK(ace_buffer_wrap(dev, raww.ptr, wbytes, ACE_DTYPE_Q8_PACKED,
                                   ACE_BUF_OWN_NONE,
                                   raw_region_flags(&raww) | ACE_BUF_F_READONLY,
                                   &ww) == ACE_OK);
    ACE_TEST_CHECK(ace_builtin_gemv(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_PACKED,
                                    xc, ww, scc, yw, N, K) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(yw, hy_wrap, ybytes) == ACE_OK);

    size_t diff = (size_t)-1;
    for (size_t i = 0; i < ybytes; i++) {
        if (((unsigned char*)hy_copy)[i] != ((unsigned char*)hy_wrap)[i]) { diff = i; break; }
    }

    ace_buffer_free(ww);
    raw_region_release(&raww);
    ace_buffer_free(wc); ace_buffer_free(scc); ace_buffer_free(xc);
    ace_buffer_free(yc); ace_buffer_free(yw);
    free(hw); free(hs); free(hx); free(hy_copy); free(hy_wrap);

    if (diff != (size_t)-1) {
        ace_test_failf(__FILE__, __LINE__,
                       "wrapped GEMV output differs from the copy path at byte %zu", diff);
        return ACE_TEST_FAIL;
    }
    return ACE_TEST_PASS;
}

/* ③ 只读视图走写入口：write / write_async / copy(dst) / copy_async(dst) 返回
 *    INVALID；读不受限；内存内容不变；切片继承只读。 */
static int test_wrap_readonly_rejects_writes(ace_device_t dev, void* user_data) {
    (void)user_data;
    unsigned int caps = 0;
    ACE_TEST_CHECK(ace_buffer_wrap_caps(dev, &caps) == ACE_OK);
    if (!(caps & (ACE_CAPF_WRAP_HOST | ACE_CAPF_WRAP_DEVICE))) return ACE_TEST_PASS;

    const size_t size = 1024;
    unsigned char* seed = pattern_fill(size, 3);
    unsigned char* pat = pattern_fill(size, 4);
    unsigned char* out = (unsigned char*)calloc(1, size);
    if (!seed || !pat || !out) {
        free(seed); free(pat); free(out);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }

    raw_region_t raw;
    if (raw_region_prepare(dev, caps, size, 0, seed, &raw) != ACE_TEST_PASS) {
        free(seed); free(pat); free(out);
        return ACE_TEST_FAIL;
    }
    ace_buffer_t w = NULL;
    ACE_TEST_CHECK(ace_buffer_wrap(dev, raw.ptr, size, ACE_DTYPE_FLOAT32,
                                   ACE_BUF_OWN_NONE,
                                   raw_region_flags(&raw) | ACE_BUF_F_READONLY,
                                   &w) == ACE_OK);

    /* 读不受限 */
    ACE_TEST_CHECK(ace_buffer_read(w, out, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, seed, size) == 0);

    ace_buffer_t src = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, size, &src) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(src, pat, size) == ACE_OK);

    ACE_TEST_CHECK(ace_buffer_write(w, pat, size) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_copy(w, src, size) == ACE_ERROR_INVALID);

    ace_stream_t stream = NULL;
    ACE_TEST_CHECK(ace_stream_create(dev, &stream) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write_async(w, pat, size, stream) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_buffer_copy_async(w, 0, src, 0, size, stream) == ACE_ERROR_INVALID);
    ace_stream_sync(stream);
    ace_stream_destroy(stream);

    /* 一个字节都没被改 */
    memset(out, 0, size);
    ACE_TEST_CHECK(ace_buffer_read(w, out, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, seed, size) == 0);
    ACE_TEST_CHECK_MSG(raw_region_matches(&raw, seed), "read-only view was written");

    /* 切片不能把只读变可写 */
    ace_buffer_t sl = NULL;
    ace_error_t rc = ace_buffer_slice(w, 64, 128, &sl);
    if (rc == ACE_OK) {
        ACE_TEST_CHECK(ace_buffer_write(sl, pat, 128) == ACE_ERROR_INVALID);
        ace_buffer_free(sl);
    } else {
        ACE_TEST_CHECK(rc == ACE_ERROR_NOT_SUPPORTED);
    }

    ace_buffer_free(src);
    ace_buffer_free(w);
    raw_region_release(&raw);
    free(seed); free(pat); free(out);
    return ACE_TEST_PASS;
}

/* ④ 对齐不满足返回 INVALID（不回退），且不写 *out：Q6_K 的 210 B 块只保证
 *    2 字节（ptr+1），Q4_K 的 144 B 块要求 16 字节（ptr+8）。 */
static int test_wrap_rejects_misaligned(ace_device_t dev, void* user_data) {
    (void)user_data;
    unsigned int caps = 0;
    ACE_TEST_CHECK(ace_buffer_wrap_caps(dev, &caps) == ACE_OK);
    if (!(caps & (ACE_CAPF_WRAP_HOST | ACE_CAPF_WRAP_DEVICE))) return ACE_TEST_PASS;

    const size_t size = 4080;

    /* Q6_K（align 2）：ptr + 1 必然错位 */
    raw_region_t odd;
    if (raw_region_prepare(dev, caps, size, 1, NULL, &odd) != ACE_TEST_PASS) return ACE_TEST_FAIL;
    ace_buffer_t w = WRAP_SENTINEL;
    ACE_TEST_CHECK_MSG(ace_buffer_wrap(dev, odd.ptr, size, ACE_DTYPE_Q6_K,
                                       ACE_BUF_OWN_NONE, raw_region_flags(&odd), &w)
                           == ACE_ERROR_INVALID,
                       "Q6_K at ptr+1 must be INVALID");
    ACE_TEST_CHECK_MSG(w == WRAP_SENTINEL, "failed wrap wrote *out");
    /* 同一个地址对对齐 1 的格式是合法的，说明判的是对齐而不是别的 */
    ACE_TEST_CHECK(ace_buffer_wrap(dev, odd.ptr, size, ACE_DTYPE_INT8,
                                   ACE_BUF_OWN_NONE, raw_region_flags(&odd), &w) == ACE_OK);
    ace_buffer_free(w);
    raw_region_release(&odd);

    /* Q4_K/Q5_K（align 16）：ptr + 8 错位 */
    raw_region_t mis;
    if (raw_region_prepare(dev, caps, size, 8, NULL, &mis) != ACE_TEST_PASS) return ACE_TEST_FAIL;
    w = WRAP_SENTINEL;
    ACE_TEST_CHECK_MSG(ace_buffer_wrap(dev, mis.ptr, size, ACE_DTYPE_Q4_K,
                                       ACE_BUF_OWN_NONE, raw_region_flags(&mis), &w)
                           == ACE_ERROR_INVALID,
                       "Q4_K at ptr+8 must be INVALID");
    ACE_TEST_CHECK_MSG(w == WRAP_SENTINEL, "failed wrap wrote *out");
    ACE_TEST_CHECK(ace_buffer_wrap(dev, mis.ptr, size, ACE_DTYPE_Q5_K,
                                   ACE_BUF_OWN_NONE, raw_region_flags(&mis), &w)
                       == ACE_ERROR_INVALID);
    /* 对齐 4 的格式在 ptr+8 上是合法的 */
    ACE_TEST_CHECK(ace_buffer_wrap(dev, mis.ptr, size, ACE_DTYPE_FLOAT32,
                                   ACE_BUF_OWN_NONE, raw_region_flags(&mis), &w) == ACE_OK);
    ace_buffer_free(w);
    raw_region_release(&mis);
    return ACE_TEST_PASS;
}

/* ⑤ caps 是承诺：caps & X 成立时对应形式不会以能力理由返回 NOT_SUPPORTED，
 *    不成立时一定返回；caps 与 dtype 无关（17 个 dtype 完全相同）。
 *    OpenCL/Vulkan 的 caps = 0，这一条就是它们的全部验证。 */
static int test_wrap_caps_promise(ace_device_t dev, void* user_data) {
    (void)user_data;
    unsigned int caps = 0;
    ACE_TEST_CHECK(ace_buffer_wrap_caps(dev, &caps) == ACE_OK);
    ACE_TEST_CHECK_MSG((caps & ~(unsigned int)(ACE_CAPF_WRAP_HOST | ACE_CAPF_WRAP_DEVICE |
                                              ACE_CAPF_WRAP_FREE)) == 0,
                       "unknown capability bits in caps=0x%x", caps);
    /* 查询不成立不是能力结论，但成立时 caps == 0 合法 */
    ACE_TEST_CHECK(ace_buffer_wrap_caps(NULL, &caps) == ACE_ERROR_INVALID);

    const size_t size = 4096;
    ace_buffer_t w = WRAP_SENTINEL;

    if (!(caps & ACE_CAPF_WRAP_HOST)) {
        /* 主机地址交给只认设备地址的后端（HIP/CUDA），以及 OpenCL/Vulkan */
        unsigned char* host = (unsigned char*)calloc(1, size);
        ACE_TEST_CHECK(host != NULL);
        ACE_TEST_CHECK_MSG(ace_buffer_wrap(dev, host, size, ACE_DTYPE_FLOAT32,
                                           ACE_BUF_OWN_NONE, 0, &w)
                               == ACE_ERROR_NOT_SUPPORTED,
                           "host address without ACE_CAPF_WRAP_HOST must be NOT_SUPPORTED");
        ACE_TEST_CHECK(w == WRAP_SENTINEL);
        free(host);
    }
    if (!(caps & ACE_CAPF_WRAP_DEVICE)) {
        /* 设备地址交给 CPU（OpenCL/Vulkan 更早一步就拒）：可回退的 NOT_SUPPORTED */
        unsigned char* host = (unsigned char*)calloc(1, size);
        ACE_TEST_CHECK(host != NULL);
        ACE_TEST_CHECK_MSG(ace_buffer_wrap(dev, host, size, ACE_DTYPE_FLOAT32,
                                           ACE_BUF_OWN_NONE, ACE_BUF_F_DEVICE, &w)
                               == ACE_ERROR_NOT_SUPPORTED,
                           "device address without ACE_CAPF_WRAP_DEVICE must be NOT_SUPPORTED");
        ACE_TEST_CHECK(w == WRAP_SENTINEL);
        free(host);
    }
    if (!(caps & ACE_CAPF_WRAP_FREE)) {
        /* OWN_FREE 只放开 CPU host 内存 */
        raw_region_t raw;
        if (raw_region_prepare(dev, caps, size, 0, NULL, &raw) != ACE_TEST_PASS)
            return ACE_TEST_FAIL;
        ACE_TEST_CHECK_MSG(ace_buffer_wrap(dev, raw.ptr, size, ACE_DTYPE_FLOAT32,
                                           ACE_BUF_OWN_FREE, raw_region_flags(&raw), &w)
                               == ACE_ERROR_NOT_SUPPORTED,
                           "OWN_FREE without ACE_CAPF_WRAP_FREE must be NOT_SUPPORTED");
        ACE_TEST_CHECK(w == WRAP_SENTINEL);
        raw_region_release(&raw);
    }

    if (caps & (ACE_CAPF_WRAP_HOST | ACE_CAPF_WRAP_DEVICE)) {
        unsigned char* seed = pattern_fill(size, 5);
        unsigned char* out = (unsigned char*)calloc(1, size);
        if (!seed || !out) {
            free(seed); free(out);
            ace_test_failf(__FILE__, __LINE__, "host allocation failed");
            return ACE_TEST_FAIL;
        }
        raw_region_t raw;
        if (raw_region_prepare(dev, caps, size, 0, seed, &raw) != ACE_TEST_PASS) {
            free(seed); free(out);
            return ACE_TEST_FAIL;
        }

        /* 17 个 dtype 的 caps 必须完全相同：每个都能包、都能读 */
        for (int d = (int)ACE_DTYPE_FLOAT32; d <= (int)ACE_DTYPE_IQ4_XS; d++) {
            w = NULL;
            ace_error_t rc = ace_buffer_wrap(dev, raw.ptr, size, (ace_dtype_t)d,
                                             ACE_BUF_OWN_NONE, raw_region_flags(&raw), &w);
            if (rc != ACE_OK) {
                raw_region_release(&raw);
                free(seed); free(out);
                ace_test_failf(__FILE__, __LINE__,
                               "dtype %d must wrap like every other dtype: %s",
                               d, ace_error_string(rc));
                return ACE_TEST_FAIL;
            }
            if (ace_buffer_read(w, out, size) != ACE_OK || memcmp(out, seed, size) != 0) {
                ace_buffer_free(w);
                raw_region_release(&raw);
                free(seed); free(out);
                ace_test_failf(__FILE__, __LINE__, "dtype %d wrapped view reads back wrong", d);
                return ACE_TEST_FAIL;
            }
            ace_buffer_free(w);
        }

        /* 未定义的 dtype：INVALID（ace_dtype_pack_info 会把它静默当成 FLOAT32） */
        w = WRAP_SENTINEL;
        ACE_TEST_CHECK(ace_buffer_wrap(dev, raw.ptr, size,
                                       (ace_dtype_t)((int)ACE_DTYPE_IQ4_XS + 1),
                                       ACE_BUF_OWN_NONE, raw_region_flags(&raw), &w)
                           == ACE_ERROR_INVALID);
        ACE_TEST_CHECK(w == WRAP_SENTINEL);

        raw_region_release(&raw);
        free(seed); free(out);
    }

    if (caps & ACE_CAPF_WRAP_FREE) {
        /* 成立的一端：OWN_FREE 包进去照常读，最后由 ace 释放（这里不再 free） */
        unsigned char* own = pattern_fill(size, 6);
        unsigned char* out = (unsigned char*)calloc(1, size);
        if (!own || !out) {
            free(own); free(out);
            ace_test_failf(__FILE__, __LINE__, "host allocation failed");
            return ACE_TEST_FAIL;
        }
        ace_buffer_t wo = NULL;
        ACE_TEST_CHECK(ace_buffer_wrap(dev, own, size, ACE_DTYPE_FLOAT32,
                                       ACE_BUF_OWN_FREE, 0, &wo) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_read(wo, out, size) == ACE_OK);
        ACE_TEST_CHECK(memcmp(out, own, size) == 0);
        ace_buffer_free(wo);   /* 所有权已转移：own 由 ace 释放，之后不再碰它 */
        free(out);
    }
    return ACE_TEST_PASS;
}

/* ⑥ wrap → slice → free 的顺序：切片是独立句柄，先释放切片、再释放根句柄，
 *    之后底层内存仍归调用方且内容不变。 */
static int test_wrap_slice_and_free_order(ace_device_t dev, void* user_data) {
    (void)user_data;
    unsigned int caps = 0;
    ACE_TEST_CHECK(ace_buffer_wrap_caps(dev, &caps) == ACE_OK);
    if (!(caps & (ACE_CAPF_WRAP_HOST | ACE_CAPF_WRAP_DEVICE))) return ACE_TEST_PASS;

    const size_t size = 1024;
    unsigned char* seed = pattern_fill(size, 7);
    unsigned char* out = (unsigned char*)calloc(1, size);
    if (!seed || !out) {
        free(seed); free(out);
        ace_test_failf(__FILE__, __LINE__, "host allocation failed");
        return ACE_TEST_FAIL;
    }
    raw_region_t raw;
    if (raw_region_prepare(dev, caps, size, 0, seed, &raw) != ACE_TEST_PASS) {
        free(seed); free(out);
        return ACE_TEST_FAIL;
    }

    ace_buffer_t w = NULL;
    ACE_TEST_CHECK(ace_buffer_wrap(dev, raw.ptr, size, ACE_DTYPE_FLOAT32,
                                   ACE_BUF_OWN_NONE, raw_region_flags(&raw), &w) == ACE_OK);

    ace_buffer_t sl = NULL;
    ACE_TEST_CHECK(ace_buffer_slice(w, 64, 128, &sl) == ACE_OK);
    memset(out, 0, size);
    ACE_TEST_CHECK(ace_buffer_read(sl, out, 128) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, seed + 64, 128) == 0);

    ace_buffer_free(sl);          /* 先切片 */
    ACE_TEST_CHECK(ace_buffer_read(w, out, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(out, seed, size) == 0);
    ace_buffer_free(w);           /* 再根句柄 */
    ACE_TEST_CHECK_MSG(raw_region_matches(&raw, seed), "free() touched the caller's memory");

    raw_region_release(&raw);
    free(seed); free(out);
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
        {"wrap_roundtrip", test_wrap_roundtrip, NULL},
        {"wrap_gemv_matches_copy", test_wrap_gemv_matches_copy, NULL},
        {"wrap_readonly_rejects_writes", test_wrap_readonly_rejects_writes, NULL},
        {"wrap_rejects_misaligned", test_wrap_rejects_misaligned, NULL},
        {"wrap_caps_promise", test_wrap_caps_promise, NULL},
        {"wrap_slice_and_free_order", test_wrap_slice_and_free_order, NULL},
    };
    return ace_test_run_devices("Memory Tests", cases, sizeof(cases) / sizeof(cases[0]));
}
