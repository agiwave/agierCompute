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

typedef struct ace_stream_* ace_stream_t;
typedef struct ace_event_* ace_event_t;

/* 创建设备上的异步流 */
ACE_API ace_error_t ace_stream_create(ace_device_t dev, ace_stream_t* stream);

/* 创建带优先级的异步流：priority 数值越小优先级越高；后端不支持优先级时回退为普通流。
 * 具体取值范围由后端决定，超出范围时后端应裁剪到合法区间。 */
ACE_API ace_error_t ace_stream_create_with_priority(ace_device_t dev, int priority,
                                                    ace_stream_t* stream);

/* 流序等待内存值（addr 为设备可见的映射主机地址或设备地址）：
 * ACE_STREAM_WAIT_VALUE_GEQ 表示等待 *addr >= value；不占用计算单元自旋，
 * 期间同一上下文的其它流仍可正常提交工作。不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
#define ACE_STREAM_WAIT_VALUE_GEQ 0x1u
ACE_API ace_error_t ace_stream_wait_value32(ace_stream_t stream, const void* addr,
                                            uint32_t value, unsigned int flags);

/* 销毁流（流上未完成任务行为由后端决定，建议先同步） */
ACE_API void ace_stream_destroy(ace_stream_t stream);

/* 等待流上所有已入队任务完成 */
ACE_API ace_error_t ace_stream_sync(ace_stream_t stream);

/* 在流上异步等待事件完成（不阻塞宿主；图捕获期间作为依赖边记录） */
ACE_API ace_error_t ace_stream_wait_event(ace_stream_t stream, ace_event_t event, unsigned int flags);

/* 非阻塞查询流是否已完成：完成返回 ACE_OK，未完成返回 ACE_ERROR_NOT_READY */
ACE_API ace_error_t ace_stream_query(ace_stream_t stream);

/* 查询流是否处于图捕获状态：*capturing 写入 1（捕获中）或 0（未捕获） */
ACE_API ace_error_t ace_stream_is_capturing(ace_stream_t stream, int* capturing);

/* 在流上此前工作完成后调用 fn(user_data)；捕获期间记录为图节点 */
ACE_API ace_error_t ace_stream_launch_host_func(ace_stream_t stream, void (*fn)(void*), void* user_data);

/* 在流上执行内核（异步；与 ace_kernel_invoke 相同的参数模型）。
 * 后端不支持时返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_kernel_invoke_async(ace_device_t dev, ace_kernel_t kernel,
                                            ace_dtype_t dtype, size_t n,
                                            void** args, size_t* sizes, int nargs,
                                            ace_stream_t stream);

/* 与 ace_kernel_launch 相同的参数模型，但在指定流上异步执行；支持自定义
 * 3D grid/block 与共享内存配置。stream->dev 须与 dev 一致（或由首个 buffer 决定）。 */
ACE_API ace_error_t ace_kernel_launch_async(ace_device_t dev, ace_kernel_t kernel,
                                            ace_dtype_t dtype, ace_launch_config_t* config,
                                            void** args, int* sizes, int nargs,
                                            ace_stream_t stream);

/* 包装外部运行时创建的原生流（hipStream_t / CUstream），零拷贝、不拥有句柄：
 * ace_stream_destroy 不会销毁底层原生流，生命周期仍由调用方管理。 */
ACE_API ace_error_t ace_stream_wrap_native(ace_device_t dev, void* native_stream,
                                           ace_stream_t* stream);

/* 包装外部运行时分配的原生设备指针（hipDevicePtr / CUdeviceptr），零拷贝、
 * 不拥有内存：ace_buffer_free 不会释放底层设备内存。 */
ACE_API ace_error_t ace_buffer_wrap_native(ace_device_t dev, void* native_ptr,
                                           size_t size, ace_buffer_t* buf);

/* ============================================================================
 * 统一启动网关（供宿主引擎完整接管计算后端）
 * ============================================================================
 * 宿主引擎在链接期把其原生内核启动入口（如 hipLaunchKernel / cudaLaunchKernel）
 * 重定向到 ACE 网关；网关统一持有 ACE 设备与流上下文、统计所有计算启动，
 * 并把尚未迁移到 ACE_KERNEL 的已编译内核经回调转发到原生实现（性能零回退）。
 * 已迁移算子直接走 ace_kernel_launch_async，两条路径共享 ACE 的设备/流管理。 */
typedef ace_error_t (*ace_gateway_native_fn)(const void* func,
                                             const size_t grid[3], const size_t block[3],
                                             void** args, size_t shared_mem, void* stream);

ACE_API ace_error_t ace_gateway_launch(const void* func,
                                       const size_t grid[3], const size_t block[3],
                                       void** args, size_t shared_mem, void* native_stream,
                                       ace_gateway_native_fn native);
/* 与 ace_gateway_launch 相同，但在调用方已持有的 ACE 流上执行（不再包装原生流）。
 * 供只依赖 ACE 运行时的宿主引擎使用；stream 须非空且已绑定设备。 */
ACE_API ace_error_t ace_gateway_launch_on_stream(const void* func,
                                                 const size_t grid[3], const size_t block[3],
                                                 void** args, size_t shared_mem,
                                                 ace_stream_t stream,
                                                 ace_gateway_native_fn native);
/* 热算子路由兼容性判定回调：返回非 0 表示可用 ACE_KERNEL 执行，
 * 返回 0 表示该次启动参数不满足 ABI/形状约束，交回原生内核。 */
typedef int (*ace_gateway_filter_fn)(const void* func,
                                     const size_t grid[3], const size_t block[3],
                                     void** args, size_t shared_mem, void* native_stream);

/* 把一个已迁移到 ACE_KERNEL 的热算子登记到网关。
 * native_func : 宿主原生启动入口收到的 func（与 <<<...>>> 一致）
 * kernel      : 对应的 ACE_KERNEL 句柄
 * arg_sizes   : 与宿主内核参数一一对应；>0 表示该参数的字节数（值传递），
 *               <=0 表示该参数为设备指针（args[i] 为指向指针的指针）
 * filter      : 可选的形状/ABI 兼容判定，NULL 表示始终路由
 * 重复登记同一个 native_func 会更新映射。 */
ACE_API ace_error_t ace_gateway_register_kernel(const void* native_func,
                                                ace_kernel_t kernel,
                                                ace_dtype_t dtype,
                                                const int* arg_sizes, int nargs,
                                                ace_gateway_filter_fn filter);
/* 网关当前绑定的 ACE 设备（未初始化时按默认 GPU 后端自动绑定） */
ACE_API ace_device_t ace_gateway_device(void);
/* 累计经网关的启动次数（launches = ace_kernels + native_kernels） */
ACE_API void ace_gateway_stats(unsigned long long* launches,
                               unsigned long long* ace_kernels,
                               unsigned long long* native_kernels);

/* ============================================================================
 * Event - 流间同步点
 * ============================================================================ */


/* 事件创建标志：禁用计时（位 0，与后端 CUDA/HIP 事件标志约定一致） */
#define ACE_EVENT_DISABLE_TIMING 0x1

/* 创建事件（flags 可取 ACE_EVENT_DISABLE_TIMING 或 0） */
ACE_API ace_error_t ace_event_create(ace_device_t dev, int flags, ace_event_t* event);

/* 销毁事件 */
ACE_API void ace_event_destroy(ace_event_t event);

/* 在流上记录事件 */
ACE_API ace_error_t ace_event_record(ace_stream_t stream, ace_event_t event);

/* 阻塞等待事件完成 */
ACE_API ace_error_t ace_event_sync(ace_event_t event);

/* 非阻塞查询事件是否完成：完成返回 ACE_OK，未完成返回 ACE_ERROR_NOT_READY */
ACE_API ace_error_t ace_event_query(ace_event_t event);

/* 计算两事件间耗时（毫秒）；要求两事件均已记录且未禁用计时 */
ACE_API ace_error_t ace_event_elapsed_time(ace_event_t start, ace_event_t end, float* ms);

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

/* 预上传图到设备（性能提示；exec 由 ace_graph_instantiate 生成）。
 * 不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_graph_upload(ace_stream_t stream, void* exec);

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

/* 设备内异步拷贝（dst/src 为两个 ace_buffer_t，可带偏移）。
 * 同设备走后端直接拷贝；跨设备在后端支持 P2P 时走 peer 拷贝，否则经主机暂存。 */
ACE_API ace_error_t ace_buffer_copy_async(ace_buffer_t dst, size_t dst_offset,
                                          ace_buffer_t src, size_t src_offset,
                                          size_t size, ace_stream_t stream);

/* 缓冲区异步按字节填充（语义同 ace_buffer_memset） */
ACE_API ace_error_t ace_buffer_memset_async(ace_buffer_t buf, size_t offset, int value,
                                            size_t size, ace_stream_t stream);

/* 2D 异步拷贝（语义同 ace_buffer_copy_2d）；同设备优先使用后端的 2D 拷贝 */
ACE_API ace_error_t ace_buffer_copy_2d_async(ace_buffer_t dst, size_t dst_offset,
                                             size_t dst_pitch, ace_buffer_t src,
                                             size_t src_offset, size_t src_pitch,
                                             size_t width, size_t height,
                                             ace_stream_t stream);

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

/* 流序异步设备内存分配/释放：与指定 stream 上的工作保持顺序，不阻塞宿主线程，
 * 图已启动或图捕获期间也可安全调用。分配出的 buffer 应使用 ace_buffer_free_async 释放。
 * 不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_buffer_alloc_async(ace_device_t dev, size_t size,
                                           ace_buffer_t* buf, ace_stream_t stream);
ACE_API ace_error_t ace_buffer_free_async(ace_buffer_t buf, ace_stream_t stream);

/* 页锁定主机内存（host-pinned），用于高效异步传输与主机-设备共享。
 * flags 可取 ACE_HOST_ALLOC_PORTABLE / ACE_HOST_ALLOC_MAPPED 组合；请求
 * MAPPED 时内存对设备可见且保持一致（可安全用于主机-设备自旋通信）。
 * dev_ptr 可为 NULL；非 NULL 时仅当请求 MAPPED 写入设备侧可访问别名，
 * 否则写入 NULL。不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
#define ACE_HOST_ALLOC_PORTABLE 0x1u
#define ACE_HOST_ALLOC_MAPPED   0x2u
ACE_API ace_error_t ace_host_alloc(ace_device_t dev, size_t size, unsigned int flags,
                                   void** host_ptr, void** dev_ptr);
ACE_API void ace_host_free(ace_device_t dev, void* host_ptr);

/* 将已存在的主机内存注册为设备可访问（零拷贝）。flags 与 dev_ptr 语义同
 * ace_host_alloc；不再需要时成对调用 ace_host_unregister。
 * 不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_host_register(ace_device_t dev, void* host_ptr, size_t size,
                                      unsigned int flags, void** dev_ptr);
ACE_API ace_error_t ace_host_unregister(ace_device_t dev, void* host_ptr);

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

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_H */