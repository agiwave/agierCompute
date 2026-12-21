/**
 * @file ace_runtime.h
 * @brief AgierCompute 运行时扩展 API v0.2
 *
 * 在 ace.h 基础内核模型之上，提供生产级运行时能力：
 *
 *   1. 异步执行：stream / event / graph（透传后端原生机制）
 *   2. 异步与跨设备内存：async 拷贝、跨设备分块/P2P、统一内存
 *   3. 预编译内核直通：加载 nvcc/hipcc/xcrun 等工具链产出的二进制，
 *      绕过 JIT，作为性能无损的生产路径（JIT 路径保留给通用/长尾设备）
 *   4. 后端原生扩展入口：后端未覆盖的能力可直接触达原生句柄
 *
 * 设计原则：
 *   - 所有新 API 均为可选能力：后端未实现时返回 ACE_ERROR_NOT_SUPPORTED，
 *     调用方应回退到 ace.h 中的同步基础 API。
 *   - 不透明句柄（ace_stream_t / ace_event_t / ace_graph_t / ace_module_t）
 *     由核心层分配，内部携带后端句柄，跨后端行为一致。
 *   - 与现有 ace_kernel_t 体系兼容：预编译模块经 ace_native_launch 启动，
 *     参数模型（buffer + 标量）与 ace_kernel_invoke 相同。
 */
#ifndef ACE_RUNTIME_H
#define ACE_RUNTIME_H

#include "ace.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 扩展错误码
 * ============================================================================ */

#define ACE_ERROR_NOT_SUPPORTED -10  /* 后端未实现该扩展能力 */
#define ACE_ERROR_NO_PEER       -11  /* 设备间不支持 P2P 访问 */

/* ============================================================================
 * Stream - 异步执行队列
 * ============================================================================ */

/* ace_stream_t 与 ace_kernel_invoke_async 在 ace.h 中声明（基础内核 API 需要）。 */

/* 创建设备上的异步流 */
ACE_API ace_error_t ace_stream_create(ace_device_t dev, ace_stream_t* stream);

/* 销毁流（流上未完成任务行为由后端决定，建议先同步） */
ACE_API void ace_stream_destroy(ace_stream_t stream);

/* 等待流上所有已入队任务完成 */
ACE_API ace_error_t ace_stream_sync(ace_stream_t stream);


/* ============================================================================
 * Event - 流间同步点
 * ============================================================================ */

typedef struct ace_event_* ace_event_t;

/* 创建事件（可选带标志位，保留为 0） */
ACE_API ace_error_t ace_event_create(ace_device_t dev, int flags, ace_event_t* event);

/* 销毁事件 */
ACE_API void ace_event_destroy(ace_event_t event);

/* 在流上记录事件 */
ACE_API ace_error_t ace_event_record(ace_stream_t stream, ace_event_t event);

/* 阻塞等待事件完成 */
ACE_API ace_error_t ace_event_sync(ace_event_t event);

/* ============================================================================
 * Graph - 内核序列捕获与重放（decode 阶段性能关键）
 * ============================================================================ */

typedef struct ace_graph_* ace_graph_t;

/* 在流上开始捕获（捕获期间该流上的 launch/copy 入队为图节点而非执行） */
ACE_API ace_error_t ace_graph_begin_capture(ace_stream_t stream);

/* 结束捕获，生成可实例化的图 */
ACE_API ace_error_t ace_graph_end_capture(ace_stream_t stream, ace_graph_t* graph);

/* 取消捕获（出错路径） */
ACE_API ace_error_t ace_graph_cancel_capture(ace_stream_t stream);

/* 实例化图（生成可重放的执行体） */
ACE_API ace_error_t ace_graph_instantiate(ace_graph_t graph, void** exec);

/* 在流上重放已实例化的图 */
ACE_API ace_error_t ace_graph_launch(ace_stream_t stream, void* exec);

/* 销毁实例 */
ACE_API void ace_graph_exec_destroy(void* exec);

/* 销毁图对象 */
ACE_API void ace_graph_destroy(ace_graph_t graph);

/* ============================================================================
 * 异步与跨设备内存
 * ============================================================================ */

/* 主机到设备异步拷贝（在指定流上执行） */
ACE_API ace_error_t ace_buffer_write_async(ace_buffer_t buf, const void* data,
                                           size_t size, ace_stream_t stream);

/* 设备到主机异步拷贝（在指定流上执行） */
ACE_API ace_error_t ace_buffer_read_async(ace_buffer_t buf, void* data,
                                          size_t size, ace_stream_t stream);

/* 设备内异步拷贝（dst/src 为两个 ace_buffer_t，可带偏移） */
ACE_API ace_error_t ace_buffer_copy_async(ace_buffer_t dst, size_t dst_offset,
                                          ace_buffer_t src, size_t src_offset,
                                          size_t size, ace_stream_t stream);

/* 查询两设备间是否支持 P2P 直接访问 */
ACE_API ace_error_t ace_device_can_access_peer(ace_device_t dev, ace_device_t peer,
                                               int* supported);

/* 启用对 peer 设备的 P2P 访问（单向） */
ACE_API ace_error_t ace_device_enable_peer(ace_device_t dev, ace_device_t peer);

/* 获取 buffer 的跨进程共享内存句柄（opaque，大小由 ace_mem_handle_size 给出） */
ACE_API ace_error_t ace_buffer_export_mem_handle(ace_buffer_t buf, void** handle_out);

/* 打开另一进程导出的句柄，得到本进程可用的设备指针 */
ACE_API ace_error_t ace_buffer_import_mem_handle(ace_device_t dev, const void* handle,
                                                 void** ptr_out, size_t* size_out);

/* 释放导入的句柄映射 */
ACE_API void ace_buffer_release_mapped_ptr(void* ptr);

/* 统一内存分配（CPU/GPU 共享指针；不支持的后端返回 NOT_SUPPORTED） */
ACE_API ace_error_t ace_buffer_alloc_managed(ace_device_t dev, size_t size,
                                             ace_buffer_t* buf);

/* 提示运行时将 buffer 数据预取到指定设备（UVM 场景） */
ACE_API ace_error_t ace_buffer_prefetch(ace_buffer_t buf, ace_device_t target);

/* ============================================================================
 * 预编译内核直通（性能无损路径）
 * ============================================================================ */

/* 预编译模块描述：
 *   image    - 工具链产出的二进制镜像（CUDA fatbin / HIP hsaco / Metal lib 等）
 *   image_size
 *   fmt      - 镜像格式提示："fatbin" | "hsaco" | "metallib" | "auto"
 *              "auto" 时后端按魔数/扩展名自行判断
 *   device_type - 镜像对应的设备类型（ACE_DEVICE_CUDA 等）
 */
typedef struct {
    const void* image;
    size_t image_size;
    const char* fmt;
    ace_device_type_t device_type;
} ace_native_module_desc_t;

/* 预编译内核入口描述 */
typedef struct {
    const char* name;   /* 镜像内的内核符号名 */
} ace_native_kernel_desc_t;

typedef struct ace_module_* ace_module_t;

/* 从内存镜像加载预编译模块（绑定到设备） */
ACE_API ace_error_t ace_native_module_load(ace_device_t dev,
                                           const ace_native_module_desc_t* desc,
                                           ace_module_t* module);

/* 从文件加载预编译模块 */
ACE_API ace_error_t ace_native_module_load_file(ace_device_t dev, const char* path,
                                                ace_device_type_t device_type,
                                                ace_module_t* module);

/* 销毁模块 */
ACE_API void ace_native_module_destroy(ace_module_t module);

/* 查询模块中的内核（按符号名） */
ACE_API ace_error_t ace_native_get_kernel(ace_module_t module, const char* name,
                                          ace_kernel_t* kernel);

/* 在指定流上启动预编译内核（异步）；stream 可为 NULL（默认流）。
 * sizes 为每参数大小数组（字节数，<=0 表示 buffer），与 ace_kernel_invoke 相同。 */
ACE_API ace_error_t ace_native_kernel_launch(ace_kernel_t kernel,
                                             ace_launch_config_t* cfg,
                                             void** args, size_t* sizes, int nargs,
                                             ace_stream_t stream);

/* ============================================================================
 * 后端原生扩展入口
 * ============================================================================ */

/* 返回后端类型与版本信息（用于能力探测与日志） */
ACE_API ace_error_t ace_backend_native_info(ace_device_t dev,
                                            ace_device_type_t* type,
                                            const char** backend_name,
                                            void** native_handle);

/* 触达后端原生句柄：
 *   CUDA  - native_handle 为 CUdevice
 *   HIP   - 为 hipDevice_t
 *   其他后端暂未定义，返回 NOT_SUPPORTED
 * 供特化代码（PDL、green context、厂商专有 API）直接调用驱动。
 */
ACE_API ace_error_t ace_device_native_handle(ace_device_t dev, void** native_handle);

/* 触达 buffer 的原生设备指针（CUdeviceptr / hipDevicePtrmem_t 等） */
ACE_API ace_error_t ace_buffer_native_ptr(ace_buffer_t buf, void** native_ptr);

/* ============================================================================
 * 内置内核的异步封装（等价于 ACE_INVOKE_ASYNC，stream 由调用方同步）
 * ============================================================================ */

static inline ace_error_t ace_builtin_gdn_step_async(ace_device_t dev, ace_dtype_t dtype,
                                                     int S, int h_k, int h_v, int pair_mode,
                                                     ace_buffer_t q, ace_buffer_t k,
                                                     ace_buffer_t v, ace_buffer_t gate,
                                                     ace_buffer_t beta, ace_buffer_t state,
                                                     ace_buffer_t o, ace_stream_t stream) {
    int aS = S, aHK = h_k, aHV = h_v, aPair = pair_mode;
    void* args[] = {&aS, &aHK, &aHV, &aPair, q, k, v, gate, beta, state, o};
    size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                      0, 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_gdn_step(), dtype,
                                   (size_t)h_v * (size_t)S, args, sizes, 11, stream);
}

static inline ace_error_t ace_builtin_gemv_async(ace_device_t dev, ace_dtype_t dtype,
                                                 ace_dtype_t fmt,
                                                 ace_buffer_t x, ace_buffer_t w,
                                                 ace_buffer_t sc, ace_buffer_t y,
                                                 int N, int K, ace_stream_t stream) {
    int aN = N, aK = K, aFmt = (int)fmt;
    void* args[] = {x, w, sc, y, &aN, &aK, &aFmt};
    size_t sizes[] = {0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int)};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_gemv(), dtype,
                                   (size_t)N, args, sizes, 7, stream);
}

static inline ace_error_t ace_builtin_gemv_batch_async(ace_device_t dev, ace_dtype_t dtype,
                                                       ace_dtype_t fmt,
                                                       ace_buffer_t x, ace_buffer_t w,
                                                       ace_buffer_t y,
                                                       int N, int K, int M,
                                                       ace_stream_t stream) {
    int aN = N, aK = K, aM = M, aFmt = (int)fmt;
    void* args[] = {x, w, y, &aN, &aK, &aM, &aFmt};
    size_t sizes[] = {0, 0, 0, sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_gemv_batch(), dtype,
                                   (size_t)N * (size_t)M, args, sizes, 7, stream);
}

static inline ace_error_t ace_builtin_attention_async(ace_device_t dev, ace_dtype_t dtype,
                                                      int M, int N, int H, int Hkv, int D,
                                                      float scale, int causal, int winsz,
                                                      ace_buffer_t Q, ace_buffer_t Kq,
                                                      ace_buffer_t Vq, ace_buffer_t Ksc,
                                                      ace_buffer_t Vsc, ace_buffer_t O,
                                                      ace_stream_t stream) {
    int aM = M, aN = N, aH = H, aHkv = Hkv, aD = D, aCausal = causal, aWin = winsz;
    void* args[] = {&aM, &aN, &aH, &aHkv, &aD, &scale, &aCausal, &aWin,
                    Q, Kq, Vq, Ksc, Vsc, O};
    size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                      sizeof(float), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_attention(), dtype,
                                   (size_t)M * (size_t)H, args, sizes, 14, stream);
}

static inline ace_error_t ace_builtin_topk_softmax_async(ace_device_t dev,
                                                         int T, int E, int K, int normalize,
                                                         ace_buffer_t logits, ace_buffer_t idx,
                                                         ace_buffer_t weights,
                                                         ace_stream_t stream) {
    int aT = T, aE = E, aK = K, aN = normalize;
    void* args[] = {&aT, &aE, &aK, &aN, logits, idx, weights};
    size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_topk_softmax(), ACE_DTYPE_FLOAT32,
                                   (size_t)T, args, sizes, 7, stream);
}

static inline ace_error_t ace_builtin_moe_route_async(ace_device_t dev, int T, int K, int E,
                                                      ace_buffer_t idx, ace_buffer_t offsets,
                                                      ace_buffer_t slot_map,
                                                      ace_stream_t stream) {
    int aT = T, aK = K, aE = E;
    void* args[] = {&aT, &aK, &aE, idx, offsets, slot_map};
    size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_moe_route(), ACE_DTYPE_FLOAT32,
                                   (size_t)T * (size_t)K, args, sizes, 6, stream);
}

static inline ace_error_t ace_builtin_moe_tile_alloc_async(ace_device_t dev, int E, int TM,
                                                           ace_buffer_t offsets,
                                                           ace_buffer_t tile_expert,
                                                           ace_buffer_t tile_row0,
                                                           ace_buffer_t num_tiles,
                                                           ace_stream_t stream) {
    int aE = E, aTM = TM;
    void* args[] = {&aE, &aTM, offsets, tile_expert, tile_row0, num_tiles};
    size_t sizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_moe_tile_alloc(), ACE_DTYPE_FLOAT32,
                                   (size_t)E, args, sizes, 6, stream);
}

static inline ace_error_t ace_builtin_moe_gather_async(ace_device_t dev, ace_dtype_t dtype,
                                                       int T, int K, int D,
                                                       ace_buffer_t x, ace_buffer_t slot_map,
                                                       ace_buffer_t weights,
                                                       ace_buffer_t sorted_x,
                                                       ace_buffer_t sorted_weights,
                                                       ace_stream_t stream) {
    int aT = T, aK = K, aD = D;
    void* args[] = {&aT, &aK, &aD, x, slot_map, weights, sorted_x, sorted_weights};
    size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_moe_gather(), dtype,
                                   (size_t)T * (size_t)K, args, sizes, 8, stream);
}

static inline ace_error_t ace_builtin_moe_combine_async(ace_device_t dev, ace_dtype_t dtype,
                                                        int T, int K, int D,
                                                        ace_buffer_t sorted_y,
                                                        ace_buffer_t slot_map,
                                                        ace_buffer_t weights,
                                                        ace_buffer_t out,
                                                        ace_stream_t stream) {
    int aT = T, aK = K, aD = D;
    void* args[] = {&aT, &aK, &aD, sorted_y, slot_map, weights, out};
    size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_moe_combine(), dtype,
                                   (size_t)T * (size_t)D, args, sizes, 7, stream);
}

static inline ace_error_t ace_builtin_gemm_i8_async(ace_device_t dev, ace_dtype_t dtype,
                                                    int M, int N, int K,
                                                    ace_buffer_t x, ace_buffer_t w,
                                                    ace_buffer_t sc, ace_buffer_t y,
                                                    ace_stream_t stream) {
    int aM = M, aN = N, aK = K;
    void* args[] = {&aM, &aN, &aK, x, w, sc, y};
    size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_gemm_i8(), dtype,
                                   (size_t)M * (size_t)N, args, sizes, 7, stream);
}

static inline ace_error_t ace_builtin_moe_gemm_i8_async(ace_device_t dev, ace_dtype_t dtype,
                                                        int E, int N, int K, int TM, int cap,
                                                        ace_buffer_t tile_expert,
                                                        ace_buffer_t tile_row0,
                                                        ace_buffer_t offsets,
                                                        ace_buffer_t num_tiles,
                                                        ace_buffer_t sorted_x,
                                                        ace_buffer_t w, ace_buffer_t sc,
                                                        ace_buffer_t sorted_y,
                                                        ace_stream_t stream) {
    int aE = E, aN = N, aK = K, aTM = TM, aCap = cap;
    void* args[] = {&aE, &aN, &aK, &aTM, &aCap,
                    tile_expert, tile_row0, offsets, num_tiles,
                    sorted_x, w, sc, sorted_y};
    size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                      0, 0, 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_moe_gemm_i8(), dtype,
                                   (size_t)cap * (size_t)N, args, sizes, 13, stream);
}

static inline ace_error_t ace_builtin_gemm_i8_a8_async(ace_device_t dev, ace_dtype_t dtype,
                                                       int M, int N, int K,
                                                       ace_buffer_t xq, ace_buffer_t xsc,
                                                       ace_buffer_t w, ace_buffer_t sc,
                                                       ace_buffer_t y,
                                                       ace_stream_t stream) {
    int aM = M, aN = N, aK = K;
    void* args[] = {&aM, &aN, &aK, xq, xsc, w, sc, y};
    size_t sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
    return ace_kernel_invoke_async(dev, _ace_get_builtin_gemm_i8_a8(), dtype,
                                   (size_t)M * (size_t)N, args, sizes, 8, stream);
}

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_H */