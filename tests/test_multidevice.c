/**
 * @file test_multidevice.c
 * @brief Multi-device buffer copy / launch tests (compiled as C++)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(md_scale,
    void md_scale(int n, float alpha, T* in, T* out) {
        int i = GID;
        if (i < n) out[i] = in[i] * alpha;
    }
)

static const char* device_type_name(ace_device_type_t type) {
    switch (type) {
        case ACE_DEVICE_CPU: return "CPU";
        case ACE_DEVICE_CUDA: return "CUDA";
        case ACE_DEVICE_OPENCL: return "OPENCL";
        case ACE_DEVICE_VULKAN: return "VULKAN";
        case ACE_DEVICE_HIP: return "HIP";
        default: return "UNKNOWN";
    }
}

static int test_same_and_cross_device(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    int total = 0;
    ACE_TEST_CHECK(ace_device_count(ACE_DEVICE_ALL, &total) == ACE_OK);
    if (total < 2) {
        printf("  SKIP: need at least 2 devices, found %d\n", total);
        return ACE_TEST_SKIP;
    }

    enum { MAX_DEVICES = 16 };
    if (total > MAX_DEVICES) total = MAX_DEVICES;
    ace_device_t devs[MAX_DEVICES] = {0};
    ace_device_props_t props[MAX_DEVICES];
    int found = 0;
    for (int i = 0; i < total; i++) {
        if (ace_device_get(ACE_DEVICE_ALL, i, &devs[found]) != ACE_OK || !devs[found]) {
            continue;
        }
        if (ace_device_props(devs[found], &props[found]) != ACE_OK) {
            ace_device_release(devs[found]);
            devs[found] = NULL;
            continue;
        }
        found++;
    }
    if (found < 2) {
        for (int i = 0; i < found; i++) ace_device_release(devs[i]);
        printf("  SKIP: fewer than 2 usable devices\n");
        return ACE_TEST_SKIP;
    }

    const int n = 128;
    const size_t bytes = (size_t)n * sizeof(float);
    float host_src[128], host_out[128];

    /* Per-device same-device copy and kernel launch. */
    for (int d = 0; d < found; d++) {
        for (int i = 0; i < n; i++) host_src[i] = (float)((i % 23) - 11) * 0.25f;
        ace_buffer_t bsrc = NULL, bdst = NULL, bout = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(devs[d], bytes, &bsrc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(devs[d], bytes, &bdst) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(devs[d], bytes, &bout) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bsrc, host_src, bytes) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_copy(bdst, bsrc, bytes) == ACE_OK);
        memset(host_out, 0, sizeof(host_out));
        ACE_TEST_CHECK(ace_buffer_read(bdst, host_out, bytes) == ACE_OK);
        ACE_TEST_CHECK(memcmp(host_out, host_src, bytes) == 0);

        int arg_n = n;
        float alpha = 2.5f;
        void* args[] = {&arg_n, &alpha, bsrc, bout};
        int sizes[] = {sizeof(int), sizeof(float), 0, 0, 0};
        ACE_TEST_CHECK(ace_kernel_invoke(devs[d], _ace_get_md_scale(), ACE_DTYPE_FLOAT32,
                                         (size_t)n, args, sizes, 4) == ACE_OK);
        ACE_TEST_CHECK(ace_device_sync(devs[d]) == ACE_OK);
        memset(host_out, 0, sizeof(host_out));
        ACE_TEST_CHECK(ace_buffer_read(bout, host_out, bytes) == ACE_OK);
        for (int i = 0; i < n; i++) {
            if (fabsf(host_out[i] - host_src[i] * alpha) > 1e-4f) {
                ace_test_failf(__FILE__, __LINE__,
                               "[%s] kernel mismatch at %d: got %g expected %g",
                               device_type_name(props[d].type), i, host_out[i],
                               host_src[i] * alpha);
                ace_buffer_free(bsrc);
                ace_buffer_free(bdst);
                ace_buffer_free(bout);
                for (int k = 0; k < found; k++) ace_device_release(devs[k]);
                return ACE_TEST_FAIL;
            }
        }
        ace_buffer_free(bsrc);
        ace_buffer_free(bdst);
        ace_buffer_free(bout);
    }

    /* Cross-device copies in every direction. */
    for (int s = 0; s < found; s++) {
        for (int d = 0; d < found; d++) {
            if (s == d) continue;
            for (int i = 0; i < n; i++) {
                host_src[i] = (float)((s * 17 + d * 5 + i * 3) % 97) * 0.125f;
            }
            ace_buffer_t bsrc = NULL, bdst = NULL;
            ACE_TEST_CHECK(ace_buffer_alloc(devs[s], bytes, &bsrc) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_alloc(devs[d], bytes, &bdst) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_write(bsrc, host_src, bytes) == ACE_OK);
            ace_error_t err = ace_buffer_copy(bdst, bsrc, bytes);
            if (err != ACE_OK) {
                ace_test_failf(__FILE__, __LINE__, "copy %s -> %s failed: %s",
                               device_type_name(props[s].type),
                               device_type_name(props[d].type),
                               ace_error_string(err));
                ace_buffer_free(bsrc);
                ace_buffer_free(bdst);
                for (int k = 0; k < found; k++) ace_device_release(devs[k]);
                return ACE_TEST_FAIL;
            }
            memset(host_out, 0, sizeof(host_out));
            ACE_TEST_CHECK(ace_buffer_read(bdst, host_out, bytes) == ACE_OK);
            if (memcmp(host_out, host_src, bytes) != 0) {
                ace_test_failf(__FILE__, __LINE__, "cross-device data mismatch %s -> %s",
                               device_type_name(props[s].type),
                               device_type_name(props[d].type));
                ace_buffer_free(bsrc);
                ace_buffer_free(bdst);
                for (int k = 0; k < found; k++) ace_device_release(devs[k]);
                return ACE_TEST_FAIL;
            }
            ace_buffer_free(bsrc);
            ace_buffer_free(bdst);
        }
    }

    for (int k = 0; k < found; k++) ace_device_release(devs[k]);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"copy_and_launch", test_same_and_cross_device, NULL},
    };
    return ace_test_run_once("Multi-Device Tests", cases,
                             sizeof(cases) / sizeof(cases[0]));
}
