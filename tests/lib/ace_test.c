/**
 * @file ace_test.c
 * @brief AgierCompute lightweight test harness implementation
 */
#include "ace_test.h"
#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char g_failure[1024];

/* 设备矩阵的收敛规则（否则 llvmpipe 这类软件实现会把每套测试拖到分钟级）：
 *   1) 跳过软件实现（llvmpipe / SwiftShader / softpipe / "software" 等）——
 *      跑数值正确性没有意义，比真卡慢两个数量级；
 *   2) 同一 (后端类型, 设备名) 只跑一次（Vulkan 常把同一张卡枚举多遍）；
 *   3) ACE_TEST_DEVICES 可按后端类型名再收窄，例如 ACE_TEST_DEVICES=HIP
 *      或 ACE_TEST_DEVICES=HIP,VULKAN（大小写不敏感，逗号分隔）。 */
static void ace_test_lower(const char* in, char* out, size_t cap) {
    size_t i = 0;
    for (; in && in[i] && i + 1 < cap; i++) out[i] = (char)tolower((unsigned char)in[i]);
    out[i] = '\0';
}

static int ace_test_is_software(const char* name) {
    static const char* sw[] = {"llvmpipe", "swiftshader", "softpipe", "software",
                               "basic render", "lavapipe"};
    char low[256];
    ace_test_lower(name, low, sizeof(low));
    for (size_t k = 0; k < sizeof(sw) / sizeof(sw[0]); k++)
        if (strstr(low, sw[k])) return 1;
    return 0;
}

static int ace_test_type_enabled(const char* type_name) {
    char cur[16];
    ace_test_lower(type_name, cur, sizeof(cur));
    const char* only = getenv("ACE_TEST_DEVICES");
    if (!only || !only[0]) {
        /* 默认只跑 HIP 与 CPU：CUDA / Vulkan / OpenCL 是运行期编译后端（NVRTC、
         * GLSL→SPIR-V），每个用例都要现场编译内核。同样 50 个用例实测（本机
         * MI50 + RTX A3000 + RADV + llvmpipe）：HIP 0.7 s、CPU 0.6 s、CUDA 25 s
         * 以上、全套 90 s 以上跑不完。需要覆盖它们时给 ACE_TEST_DEVICES=ALL
         * 或指定后端名（如 ACE_TEST_DEVICES=CUDA,VULKAN）。 */
        return strcmp(cur, "hip") == 0 || strcmp(cur, "cpu") == 0;
    }
    char want[256];
    ace_test_lower(only, want, sizeof(want));
    if (strstr(want, "all")) return 1;
    const char* p = want;
    while (*p) {
        while (*p == ',' || *p == ' ') p++;
        const char* q = p;
        while (*q && *q != ',' && *q != ' ') q++;
        if (q > p) {
            size_t n = (size_t)(q - p);
            if (strlen(cur) == n && strncmp(cur, p, n) == 0) return 1;
        }
        p = q;
    }
    return 0;
}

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

    /* 按上面的规则收敛设备矩阵（软件实现 / 重复枚举 / ACE_TEST_DEVICES） */
    int kept = 0;
    for (int i = 0; i < discovered; i++) {
        const char* tn = ace_test_type_name(devices[i].type);
        if (ace_test_is_software(devices[i].props.name)) {
            printf("  skip [%s: %s] 软件实现\n", tn, devices[i].props.name);
            ace_device_release(devices[i].dev);
            continue;
        }
        if (!ace_test_type_enabled(tn)) {
            printf("  skip [%s: %s] 不在 ACE_TEST_DEVICES\n", tn, devices[i].props.name);
            ace_device_release(devices[i].dev);
            continue;
        }
        int dup = 0;
        for (int k = 0; k < kept; k++) {
            if (devices[k].type == devices[i].type &&
                strcmp(devices[k].props.name, devices[i].props.name) == 0) {
                dup = 1;
                break;
            }
        }
        if (dup) {
            printf("  skip [%s: %s] 同一设备重复枚举\n", tn, devices[i].props.name);
            ace_device_release(devices[i].dev);
            continue;
        }
        devices[kept++] = devices[i];
    }
    discovered = kept;
    if (discovered == 0) {
        printf("  FAIL device discovery: 过滤后没有可用设备"
               "（ACE_TEST_DEVICES 未设置或写错？）\n");
        free(devices);
        return 1;
    }
    if (!getenv("ACE_TEST_DEVICES")) {
        printf("  （默认只跑 HIP 与 CPU；CUDA/Vulkan/OpenCL 是运行期编译后端，"
               "需要 ACE_TEST_DEVICES=ALL 或指定后端名）\n");
    }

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
