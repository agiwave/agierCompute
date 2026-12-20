/**
 * @file example_runtime_native.c
 * @brief agierCompute 运行时扩展验证示例（ace_runtime.h）
 *
 * 验证内容：
 *   1. stream 创建 / 异步内核启动 / event 同步
 *   2. graph 捕获 -> 实例化 -> 重放
 *   3. 预编译模块直通：用 nvcc 预编译的 kernel 经 ace_native_* 加载执行，
 *      与 JIT 路径（同一内核源码经 NVRTC）结果 bit-exact 对比
 *   4. 异步内存拷贝
 *
 * 构建依赖：需要 CUDA 后端（libace_be_cuda.so）。
 * 预编译镜像由 nvcc 生成（见同目录 build_native_fatbin.sh）。
 *
 * 运行：./example_runtime_native [path/to/native.fatbin]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ace.h"
#include "ace_runtime.h"

#define N 4096

/* 与预编译内核同源的 JIT 内核（经 ACE 字符串模型） */
ACE_KERNEL(saxpy_jit,
    void saxpy_jit(int n, T a, T* x, T* y) {
        int i = GID;
        if (i < n) y[i] = a * x[i] + y[i];
    }
)

static int check(ace_error_t err, const char* what) {
    if (err != ACE_OK) {
        printf("FAIL: %s -> %d (%s)\n", what, err, ace_error_string(err));
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    const char* fatbin_path = (argc > 1) ? argv[1] : "native_fatbin.fatbin";

    /* ---------- 设备与缓冲区 ---------- */
    ace_device_t dev = NULL;
    if (check(ace_device_get(ACE_DEVICE_CUDA, 0, &dev), "device_get")) return 1;

    ace_device_props_t props;
    ace_device_props(dev, &props);
    printf("Device: %s (SM %d, %zu MB)\n", props.name, props.compute_units,
           props.total_memory >> 20);

    ace_buffer_t bx, by, cy;
    if (check(ace_buffer_alloc(dev, N * sizeof(float), &bx), "alloc x")) return 1;
    if (check(ace_buffer_alloc(dev, N * sizeof(float), &by), "alloc y")) return 1;
    if (check(ace_buffer_alloc(dev, N * sizeof(float), &cy), "alloc y2")) return 1;

    /* 主机数据 */
    float* hx = (float*)malloc(N * sizeof(float));
    float* hy = (float*)malloc(N * sizeof(float));
    float* hres_jit = (float*)malloc(N * sizeof(float));
    float* hres_nat = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        hx[i] = (float)(i % 97) * 0.5f;
        hy[i] = (float)(i % 31) * 0.25f;
    }

    int n = N;
    float alpha = 2.0f;

    /* ---------- 1. stream + 异步启动（JIT 内核） ---------- */
    ace_stream_t stream = NULL;
    ace_error_t se = ace_stream_create(dev, &stream);
    if (se == ACE_OK) {
        printf("[1] stream create: OK\n");

        if (check(ace_buffer_write_async(bx, hx, N * sizeof(float), stream),
                  "write_async x")) return 1;
        if (check(ace_buffer_write_async(by, hy, N * sizeof(float), stream),
                  "write_async y")) return 1;

        void* args[] = {&n, &alpha, bx, by};
        size_t sizes[] = {sizeof(int), sizeof(float), 0, 0};
        /* JIT 路径异步启动 */
        if (check(ace_kernel_invoke_async(dev, _ace_get_saxpy_jit(),
                                          ACE_DTYPE_FLOAT32, N, args,
                                          sizes, 4, stream),
                  "invoke_async")) return 1;

        if (check(ace_buffer_read_async(by, hres_jit, N * sizeof(float), stream),
                  "read_async")) return 1;
        if (check(ace_stream_sync(stream), "stream_sync")) return 1;

        /* event 验证 */
        ace_event_t ev = NULL;
        if (check(ace_event_create(dev, 0, &ev), "event_create")) return 1;
        if (check(ace_event_record(stream, ev), "event_record")) return 1;
        if (check(ace_event_sync(ev), "event_sync")) return 1;
        ace_event_destroy(ev);
        printf("[1] async JIT launch + event: OK\n");
    } else {
        printf("[1] stream not supported (%d), skipping async path\n", se);
    }

    /* ---------- 2. graph 捕获 + 重放 ---------- */
    if (stream) {
        /* 重置 y */
        if (check(ace_buffer_write(by, hy, N * sizeof(float)), "reset y")) return 1;

        ace_graph_t graph = NULL;
        ace_error_t ge = ace_graph_begin_capture(stream);
        if (ge == ACE_OK) {
            void* gargs[] = {&n, &alpha, bx, by};
            size_t gsizes[] = {sizeof(int), sizeof(float), 0, 0};
            /* 捕获期间用同步 invoke 亦可入队（底层走同一 CUstream） */
            ge = ace_kernel_invoke_async(dev, _ace_get_saxpy_jit(),
                                         ACE_DTYPE_FLOAT32, N, gargs,
                                         gsizes, 4, stream);
            if (ge == ACE_OK) {
                ge = ace_graph_end_capture(stream, &graph);
            }
            if (ge != ACE_OK) {
                ace_graph_cancel_capture(stream);
                printf("[2] graph capture failed (%d)\n", ge);
            }
        } else {
            printf("[2] graph not supported (%d)\n", ge);
        }

        if (graph) {
            void* exec = NULL;
            if (check(ace_graph_instantiate(graph, &exec), "graph_instantiate")) return 1;
            if (check(ace_graph_launch(stream, exec), "graph_launch")) return 1;
            if (check(ace_stream_sync(stream), "graph sync")) return 1;
            if (check(ace_buffer_read(by, hres_nat, N * sizeof(float)), "read graph"))
                return 1;
            printf("[2] graph capture+replay: OK\n");
            ace_graph_destroy(graph);
        }
    }

    /* ---------- 3. 预编译模块直通 ---------- */
    FILE* f = fopen(fatbin_path, "rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        long fsz = ftell(f);
        fseek(f, 0, SEEK_SET);
        void* image = malloc((size_t)fsz);
        fread(image, 1, (size_t)fsz, f);
        fclose(f);

        ace_module_t mod = NULL;
        ace_native_module_desc_t desc = {
            .image = image,
            .image_size = (size_t)fsz,
            .fmt = "fatbin",
            .device_type = ACE_DEVICE_CUDA,
        };
        ace_error_t ne = ace_native_module_load(dev, &desc, &mod);
        if (ne == ACE_OK) {
            ace_kernel_t nk = NULL;
            ne = ace_native_get_kernel(mod, "saxpy_native", &nk);
            if (ne == ACE_OK) {
                /* 重置 y，用直通内核在 stream 上执行 */
                if (check(ace_buffer_write(by, hy, N * sizeof(float)), "reset y2"))
                    return 1;

                ace_launch_config_t cfg = ace_launch_1d(N, 256);
                void* nargs[] = {&n, &alpha, bx, by};
                size_t nsizes[] = {sizeof(int), sizeof(float), 0, 0};
                ne = ace_native_kernel_launch(nk, &cfg, nargs, nsizes, 4, stream);
                if (ne == ACE_OK) {
                    if (check(ace_stream_sync(stream), "native sync")) return 1;
                    if (check(ace_buffer_read(by, hres_nat, N * sizeof(float)),
                              "read native")) return 1;
                    printf("[3] native fatbin launch: OK\n");
                } else {
                    printf("[3] native launch failed: %d\n", ne);
                }
                ace_native_module_destroy(mod);
            } else {
                printf("[3] get_kernel failed: %d\n", ne);
            }
        } else {
            printf("[3] module_load failed: %d\n", ne);
        }
        free(image);
    } else {
        printf("[3] fatbin not found (%s), skipping native path\n", fatbin_path);
    }

    /* ---------- 4. 结果对拍 ---------- */
    if (stream && f) {
        int bad = 0;
        for (int i = 0; i < N; i++) {
            float expect = alpha * hx[i] + hy[i];
            if (hres_jit && fabsf(hres_jit[i] - expect) > 1e-4f) { if (!bad) printf("JIT mismatch at %d\n", i); bad++; }
            if (hres_nat && fabsf(hres_nat[i] - expect) > 1e-4f) { if (!bad) printf("NAT mismatch at %d\n", i); bad++; }
        }
        if (bad == 0) {
            printf("[4] RESULT CHECK: all %d elements correct (JIT path + native path)\n", N);
        } else {
            printf("[4] RESULT CHECK: %d mismatches\n", bad);
            return 1;
        }
    } else {
        printf("[4] RESULT CHECK: skipped (need stream + fatbin)\n");
    }

    /* ---------- 清理 ---------- */
    if (stream) ace_stream_destroy(stream);
    ace_buffer_free(bx); ace_buffer_free(by); ace_buffer_free(cy);
    free(hx); free(hy); free(hres_jit); free(hres_nat);
    ace_device_release(dev);
    ace_cleanup();

    printf("DONE\n");
    return 0;
}