/**
 * @file ace_test.c
 * @brief AgierCompute lightweight test harness implementation
 */
#include "ace_test.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char g_failure[1024];

void ace_test_failf(const char* file, int line, const char* fmt, ...) {
    char detail[768];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(detail, sizeof(detail), fmt, ap);
    va_end(ap);

    const char* base = strrchr(file, '/');
    if (!base) base = strrchr(file, '\\');
    base = base ? base + 1 : file;

    snprintf(g_failure, sizeof(g_failure), "%s:%d: %s", base, line, detail);
}

const char* ace_test_last_failure(void) {
    return g_failure;
}

const char* ace_test_type_name(ace_device_type_t type) {
    switch (type) {
        case ACE_DEVICE_CPU:    return "CPU";
        case ACE_DEVICE_CUDA:   return "CUDA";
        case ACE_DEVICE_OPENCL: return "OPENCL";
        case ACE_DEVICE_VULKAN: return "VULKAN";
        case ACE_DEVICE_HIP:    return "HIP";
        default:                return "UNKNOWN";
    }
}

typedef struct {
    ace_device_t dev;
    ace_device_props_t props;
    ace_device_type_t type;
    int valid;
} discovered_device_t;

int ace_test_run_devices(const char* suite, ace_test_case_t* cases, size_t count) {
    printf("\n=== %s ===\n", suite);

    int total = 0;
    if (ace_device_count(ACE_DEVICE_ALL, &total) != ACE_OK || total <= 0) {
        printf("  FAIL device discovery: no devices available\n");
        return 1;
    }

    discovered_device_t* devices = (discovered_device_t*)calloc((size_t)total, sizeof(*devices));
    if (!devices) {
        printf("  FAIL device discovery: out of memory\n");
        return 1;
    }

    int discovered = 0;
    printf("  Devices:");
    for (int i = 0; i < total; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) {
            printf(" [get failed]");
            continue;
        }
        ace_device_props_t props;
        if (ace_device_props(dev, &props) != ACE_OK) {
            ace_device_release(dev);
            printf(" [props failed]");
            continue;
        }
        devices[discovered].dev = dev;
        devices[discovered].props = props;
        devices[discovered].type = props.type;
        devices[discovered].valid = 1;
        discovered++;
        printf(" [%s: %s]", ace_test_type_name(props.type), props.name);
    }
    printf("\n");

    int passed = 0, failed = 0, skipped = 0;

    for (size_t c = 0; c < count; c++) {
        ace_test_case_t* tc = &cases[c];
        for (int d = 0; d < discovered; d++) {
            discovered_device_t* dd = &devices[d];
            const char* type_name = ace_test_type_name(dd->type);
            g_failure[0] = '\0';
            int rc = tc->run(dd->dev, tc->user_data);
            if (rc == ACE_TEST_PASS) {
                passed++;
                printf("  PASS %-22s [%s]\n", tc->name, type_name);
            } else if (rc == ACE_TEST_SKIP) {
                skipped++;
                printf("  SKIP %-22s [%s]\n", tc->name, type_name);
            } else {
                failed++;
                printf("  FAIL %-22s [%s]\n", tc->name, type_name);
                if (g_failure[0]) {
                    printf("       %s\n", g_failure);
                }
            }
        }
    }

    for (int i = 0; i < discovered; i++) {
        ace_device_release(devices[i].dev);
    }
    free(devices);

    printf("  Results: %d passed, %d failed, %d skipped\n", passed, failed, skipped);
    return failed > 0 || discovered == 0 ? 1 : 0;
}

int ace_test_run_once(const char* suite, ace_test_case_t* cases, size_t count) {
    printf("\n=== %s ===\n", suite);

    int passed = 0, failed = 0, skipped = 0;
    for (size_t c = 0; c < count; c++) {
        ace_test_case_t* tc = &cases[c];
        g_failure[0] = '\0';
        int rc = tc->run(NULL, tc->user_data);
        if (rc == ACE_TEST_PASS) {
            passed++;
            printf("  PASS %s\n", tc->name);
        } else if (rc == ACE_TEST_SKIP) {
            skipped++;
            printf("  SKIP %s\n", tc->name);
        } else {
            failed++;
            printf("  FAIL %s\n", tc->name);
            if (g_failure[0]) {
                printf("       %s\n", g_failure);
            }
        }
    }

    printf("  Results: %d passed, %d failed, %d skipped\n", passed, failed, skipped);
    return failed > 0 ? 1 : 0;
}
