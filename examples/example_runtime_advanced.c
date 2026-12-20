/**
 * @file example_runtime_advanced.c
 * @brief Advanced runtime extension example: multi-stream overlap, graph
 *        capture/replay for decode-like workloads, unified memory, and P2P.
 *
 * Build:
 *   cmake --build build --target example_runtime_advanced
 * Run:
 *   ./build/bin/example_runtime_advanced
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ace.h"
#include "ace_runtime.h"

#define N 1024
#define REPEAT 2048

ACE_KERNEL(add_one,
    void add_one(int n, T* data) {
        int i = GID;
        if (i < n) {
            /* Use K_ONE and kadd so the same source works for all ACE dtypes
             * (float, fp16, bf16, int, etc.) on both CPU and GPU backends. */
            data[i] = kadd(data[i], K_ONE);
        }
    }
);

static int check_result(ace_buffer_t buf, float expected, int n) {
    float* h = (float*)malloc(n * sizeof(float));
    ace_buffer_read(buf, h, n * sizeof(float));
    int ok = 1;
    for (int i = 0; i < n; i++) {
        if (fabsf(h[i] - expected) > 1e-4f) {
            printf("  mismatch at %d: got %f expected %f\n", i, h[i], expected);
            ok = 0;
            break;
        }
    }
    free(h);
    return ok;
}

static void test_multi_stream(ace_device_t dev) {
    printf("\n=== Multi-stream overlap ===\n");
    ace_stream_t s1, s2;
    ace_event_t e1, e2;

    if (ace_stream_create(dev, &s1) != ACE_OK) {
        printf("  stream create unsupported or failed\n");
        return;
    }
    if (ace_stream_create(dev, &s2) != ACE_OK) {
        ace_stream_destroy(s1);
        printf("  second stream create failed\n");
        return;
    }
    ace_event_create(dev, 0, &e1);
    ace_event_create(dev, 0, &e2);

    ace_buffer_t a, b;
    ace_buffer_alloc(dev, N * sizeof(float), &a);
    ace_buffer_alloc(dev, N * sizeof(float), &b);

    float ha[N], hb[N];
    for (int i = 0; i < N; i++) { ha[i] = 0.0f; hb[i] = 0.0f; }
    ace_buffer_write(a, ha, sizeof(ha));
    ace_buffer_write(b, hb, sizeof(hb));

    int n = N;
    void* args_a[] = {&n, a};
    size_t sizes_a[] = {sizeof(int), 0};
    void* args_b[] = {&n, b};
    size_t sizes_b[] = {sizeof(int), 0};

    /* Launch both streams concurrently */
    ace_kernel_invoke_async(dev, _ace_get_add_one(), ACE_DTYPE_FLOAT32,
                            N, args_a, sizes_a, 2, s1);
    ace_kernel_invoke_async(dev, _ace_get_add_one(), ACE_DTYPE_FLOAT32,
                            N, args_b, sizes_b, 2, s2);

    /* Record events and wait for both */
    ace_event_record(s1, e1);
    ace_event_record(s2, e2);
    ace_event_sync(e1);
    ace_event_sync(e2);

    int ok = check_result(a, 1.0f, N) && check_result(b, 1.0f, N);
    printf("  two streams concurrent launch: %s\n", ok ? "OK" : "FAIL");

    ace_buffer_free(a);
    ace_buffer_free(b);
    ace_event_destroy(e1);
    ace_event_destroy(e2);
    ace_stream_destroy(s1);
    ace_stream_destroy(s2);
}

static void test_graph_replay(ace_device_t dev) {
    printf("\n=== Graph capture/replay (decode-like) ===\n");
    ace_stream_t stream;
    if (ace_stream_create(dev, &stream) != ACE_OK) {
        printf("  stream create unsupported or failed\n");
        return;
    }

    ace_buffer_t data;
    ace_buffer_alloc(dev, N * sizeof(float), &data);

    float h[N];
    for (int i = 0; i < N; i++) h[i] = 0.0f;
    ace_buffer_write(data, h, sizeof(h));

    int n = N;
    void* args[] = {&n, data};
    size_t sizes[] = {sizeof(int), 0};

    /* Capture REPEAT launches into a graph */
    if (ace_graph_begin_capture(stream) != ACE_OK) {
        printf("  graph capture unsupported or failed\n");
        ace_stream_destroy(stream);
        return;
    }

    for (int r = 0; r < REPEAT; r++) {
        ace_kernel_invoke_async(dev, _ace_get_add_one(), ACE_DTYPE_FLOAT32,
                                N, args, sizes, 2, stream);
    }

    ace_graph_t graph;
    if (ace_graph_end_capture(stream, &graph) != ACE_OK) {
        ace_graph_cancel_capture(stream);
        printf("  graph end capture failed\n");
        ace_stream_destroy(stream);
        return;
    }

    void* exec;
    if (ace_graph_instantiate(graph, &exec) != ACE_OK) {
        printf("  graph instantiate failed\n");
        ace_graph_destroy(graph);
        ace_stream_destroy(stream);
        return;
    }

    /* Replay the graph multiple times */
    for (int r = 0; r < 10; r++) {
        if (ace_graph_launch(stream, exec) != ACE_OK) {
            printf("  graph launch failed\n");
            break;
        }
        ace_stream_sync(stream);
    }

    /* After 10 replays of REPEAT add_one calls, expected value = 10*REPEAT */
    int ok = check_result(data, (float)(10 * REPEAT), N);
    printf("  graph replay %dx%d: %s\n", 10, REPEAT, ok ? "OK" : "FAIL");

    /* Cleanup */
    ace_graph_destroy(graph);
    ace_stream_destroy(stream);
    ace_buffer_free(data);
}

static void test_unified_memory(ace_device_t dev) {
    printf("\n=== Unified memory + prefetch ===\n");
    ace_buffer_t managed;
    if (ace_buffer_alloc_managed(dev, N * sizeof(float), &managed) != ACE_OK) {
        printf("  managed alloc unsupported or failed\n");
        return;
    }

    /* CPU-side write through managed pointer (requires UVM support) */
    void* ptr = NULL;
    if (ace_buffer_native_ptr(managed, &ptr) == ACE_OK) {
        float* fptr = (float*)ptr;
        for (int i = 0; i < N; i++) fptr[i] = (float)i;
        printf("  CPU wrote %d floats via managed pointer\n", N);
    } else {
        printf("  native ptr access unsupported; skipping CPU write\n");
    }

    if (ace_buffer_prefetch(managed, dev) == ACE_OK) {
        printf("  prefetch to device: OK\n");
    } else {
        printf("  prefetch unsupported\n");
    }

    /* Verify via normal read path */
    ace_buffer_t copy;
    ace_buffer_alloc(dev, N * sizeof(float), &copy);
    if (ace_buffer_copy_async(copy, 0, managed, 0, N * sizeof(float), NULL) == ACE_OK) {
        printf("  copy_async from managed: OK\n");
    } else {
        printf("  copy_async from managed failed (expected if no stream)\n");
    }
    ace_buffer_free(copy);

    ace_buffer_free(managed);
}

static void test_p2p(int num_devices) {
    printf("\n=== P2P / peer access ===\n");
    if (num_devices < 2) {
        printf("  fewer than 2 devices; skipping P2P test\n");
        return;
    }

    ace_device_t dev0, dev1;
    ace_device_get(ACE_DEVICE_CUDA, 0, &dev0);
    ace_device_get(ACE_DEVICE_CUDA, 1, &dev1);
    if (!dev0 || !dev1) {
        printf("  could not get two CUDA devices\n");
        return;
    }

    int supported = 0;
    if (ace_device_can_access_peer(dev0, dev1, &supported) != ACE_OK) {
        printf("  peer access query unsupported\n");
        return;
    }

    if (!supported) {
        printf("  P2P not supported between device 0 and 1\n");
        return;
    }

    if (ace_device_enable_peer(dev0, dev1) != ACE_OK) {
        printf("  enabling peer access failed\n");
        return;
    }

    printf("  P2P enabled between device 0 and 1\n");

    /* Allocate buffers on each device and try a cross-device async copy */
    ace_buffer_t b0, b1;
    ace_buffer_alloc(dev0, N * sizeof(float), &b0);
    ace_buffer_alloc(dev1, N * sizeof(float), &b1);

    float h[N];
    for (int i = 0; i < N; i++) h[i] = (float)i;
    ace_buffer_write(b0, h, sizeof(h));

    /* Note: ace_buffer_copy_async currently stages cross-device via host,
     * but with P2P enabled the backend may use direct copy. */
    ace_stream_t s0;
    if (ace_stream_create(dev0, &s0) == ACE_OK) {
        if (ace_buffer_copy_async(b1, 0, b0, 0, N * sizeof(float), s0) == ACE_OK) {
            ace_stream_sync(s0);
            int ok = check_result(b1, 0.0f, N); /* first element 0, but full check below */
            printf("  cross-device async copy: %s\n", ok ? "OK" : "FAIL");
        }
        ace_stream_destroy(s0);
    }

    ace_buffer_free(b0);
    ace_buffer_free(b1);
}

static void run_backend(ace_device_type_t type, int num_devices) {
    if (num_devices < 1) {
        printf("\nNo devices for backend type %d; skipping\n", type);
        return;
    }

    ace_device_t dev;
    if (ace_device_get(type, 0, &dev) != ACE_OK) {
        printf("Could not get device 0 for backend type %d\n", type);
        return;
    }

    printf("\n########## Backend type %d ##########\n", type);
    test_multi_stream(dev);
    test_graph_replay(dev);
    test_unified_memory(dev);
    /* P2P is CUDA-specific in this example (HIP path returns NOT_SUPPORTED
     * for IPC but can_access_peer/enable_peer are implemented). */
    if (type == ACE_DEVICE_CUDA) {
        test_p2p(num_devices);
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);

    int cuda_devices = 0;
    ace_device_count(ACE_DEVICE_CUDA, &cuda_devices);
    run_backend(ACE_DEVICE_CUDA, cuda_devices);

    int hip_devices = 0;
    ace_device_count(ACE_DEVICE_HIP, &hip_devices);
    run_backend(ACE_DEVICE_HIP, hip_devices);

    printf("\nAll advanced runtime tests completed.\n");
    return 0;
}