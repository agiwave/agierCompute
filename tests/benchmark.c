/**
 * @file benchmark.c
 * @brief AgierCompute bandwidth benchmark (not part of CTest)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ace.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/time.h>
#endif

static double get_time_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int freq_set = 0;
    if (!freq_set) {
        QueryPerformanceFrequency(&freq);
        freq_set = 1;
    }
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
#endif
}

ACE_KERNEL(bench_vec_add,
    void bench_vec_add(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
)

ACE_KERNEL(bench_vec_mul,
    void bench_vec_mul(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] * b[i];
    }
)

typedef struct {
    const char* name;
    ace_kernel_t kernel;
    float a_value;
    float b_value;
    float expected;
} bench_case_t;

static int run_benchmark(ace_device_t dev, size_t n, int iterations, const bench_case_t* tc) {
    size_t bytes = n * sizeof(float);
    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_c = (float*)malloc(bytes);
    if (!h_a || !h_b || !h_c) {
        free(h_a); free(h_b); free(h_c);
        printf("  %-8s ALLOC_FAIL\n", tc->name);
        return 1;
    }
    for (size_t i = 0; i < n; i++) {
        h_a[i] = tc->a_value;
        h_b[i] = tc->b_value;
    }

    ace_buffer_t ba = NULL, bb = NULL, bc = NULL;
    if (ace_buffer_alloc(dev, bytes, &ba) != ACE_OK ||
        ace_buffer_alloc(dev, bytes, &bb) != ACE_OK ||
        ace_buffer_alloc(dev, bytes, &bc) != ACE_OK) {
        printf("  %-8s BUFFER_FAIL\n", tc->name);
        if (ba) ace_buffer_free(ba);
        if (bb) ace_buffer_free(bb);
        if (bc) ace_buffer_free(bc);
        free(h_a); free(h_b); free(h_c);
        return 1;
    }

    ace_buffer_write(ba, h_a, bytes);
    ace_buffer_write(bb, h_b, bytes);

    int arg_n = (int)n;
    void* args[] = {&arg_n, ba, bb, bc};
    int sizes[] = {sizeof(int), 0, 0, 0};

    /* Warm-up (also triggers kernel compilation). */
    ace_kernel_invoke(dev, tc->kernel, ACE_DTYPE_FLOAT32, n, args, sizes, 4);
    ace_device_sync(dev);

    double start = get_time_ms();
    for (int i = 0; i < iterations; i++) {
        ace_kernel_invoke(dev, tc->kernel, ACE_DTYPE_FLOAT32, n, args, sizes, 4);
    }
    ace_device_sync(dev);
    double elapsed = (get_time_ms() - start) / iterations;

    ace_buffer_read(bc, h_c, bytes);
    int ok = 1;
    for (size_t i = 0; i < n && ok; i++) {
        if (fabsf(h_c[i] - tc->expected) > 1e-5f) ok = 0;
    }
    double bandwidth = (3.0 * (double)bytes / 1e9) / (elapsed / 1000.0);

    printf("  %-8s %8.2f GB/s  %s\n", tc->name, bandwidth, ok ? "OK" : "FAIL");

    ace_buffer_free(ba);
    ace_buffer_free(bb);
    ace_buffer_free(bc);
    free(h_a); free(h_b); free(h_c);
    return ok ? 0 : 1;
}

int main(void) {
    printf("========================================\n  AgierCompute Benchmark\n========================================\n\n");

    const size_t n = 1024 * 1024;
    const int iterations = 10;
    printf("Config: %zu elements (%.1f MB output), %d iterations\n\n",
           n, n * sizeof(float) / 1e6, iterations);

    bench_case_t cases[] = {
        {"vec_add", _ace_get_bench_vec_add(), 1.0f, 2.0f, 3.0f},
        {"vec_mul", _ace_get_bench_vec_mul(), 2.0f, 3.0f, 6.0f},
    };

    int failures = 0;
    int all_count = 0;
    if (ace_device_count(ACE_DEVICE_ALL, &all_count) != ACE_OK) {
        printf("Device discovery failed\n");
        return 1;
    }
    for (int i = 0; i < all_count; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        ace_device_props_t props;
        ace_device_props(dev, &props);

        const char* type_name = "GPU";
        switch (props.type) {
            case ACE_DEVICE_CPU:    type_name = "CPU"; break;
            case ACE_DEVICE_CUDA:   type_name = "CUDA"; break;
            case ACE_DEVICE_OPENCL: type_name = "OPENCL"; break;
            case ACE_DEVICE_VULKAN: type_name = "VULKAN"; break;
            case ACE_DEVICE_HIP:    type_name = "HIP"; break;
            default: break;
        }
        printf("[%s] %s\n", type_name, props.name);
        for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
            failures += run_benchmark(dev, n, iterations, &cases[c]);
        }
        ace_device_release(dev);
    }

    return failures > 0 ? 1 : 0;
}
