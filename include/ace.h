/**
 * @file ace.h
 * @brief AgierCompute - 跨平台GPU计算框架
 * 
 * 简洁的API设计，类似SYCL风格
 * 
 * 示例：
 *   // 1. 定义内核
 *   ACE_KERNEL(vec_add,
 *       void vec_add(int n, T* a, T* b, T* c) {
 *           int i = GID;
 *           if (i < n) c[i] = a[i] + b[i];
 *       }
 *   );
 *   
 *   // 2. 获取设备
 *   ace_device_t dev;
 *   ace_device_get(ACE_DEVICE_CPU, 0, &dev);
 *   
 *   // 3. 分配内存
 *   ace_buffer_t a, b, c;
 *   ace_buffer_alloc(dev, N * sizeof(float), &a);
 *   ace_buffer_alloc(dev, N * sizeof(float), &b);
 *   ace_buffer_alloc(dev, N * sizeof(float), &c);
 *   
 *   // 4. 写入数据
 *   ace_buffer_write(a, h_a, N * sizeof(float));
 *   ace_buffer_write(b, h_b, N * sizeof(float));
 *   
 *   // 5. 执行内核（自动异步）
 *   int n = N;
 *   void* args[] = {&n, a, b, c};
 *   int sizes[] = {sizeof(int), ACE_ARG_BUFFER, ACE_ARG_BUFFER, ACE_ARG_BUFFER};
 *   ace_kernel_invoke(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32, N, args, sizes, 4);
 *   
 *   // 6. 读取结果（自动同步）
 *   ace_buffer_read(c, h_c, N * sizeof(float));
 *   
 *   // 7. 清理
 *   ace_buffer_free(a); ace_buffer_free(b); ace_buffer_free(c);
 *   ace_device_release(dev);
 */
#ifndef ACE_H
#define ACE_H

#ifdef __cplusplus
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

extern "C" {
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

/* ============================================================================
 * 版本信息
 * ============================================================================ */

#define ACE_VERSION_MAJOR 1
#define ACE_VERSION_MINOR 0
#define ACE_VERSION_PATCH 0
#define ACE_VERSION "1.0.0"

/* ============================================================================
 * 命名规范（所有对外输出符号统一遵守）
 * ============================================================================
 * 函数：ace_<模块>_<动作>[_<类型后缀>]，全小写下划线，模块前缀必填：
 *   ace_device_*   设备管理（count / get / props / release / sync）
 *   ace_buffer_*   缓冲区管理（alloc / free / write / read / copy / ...）
 *   ace_kernel_*   内核注册与执行（register / register_cpu / invoke / launch）
 *   ace_dtype_*    数据类型辅助（size / name）
 *   ace_quant_*    量化/打包布局辅助（layout_valid / block_count / byte_size）
 *   ace_launch_*   调度配置辅助（1d / 2d / 3d）
 *   ace_error_*    错误辅助（string）
 *   ace_stream_* / ace_event_* / ace_graph_* / ace_native_* / ace_backend_*
 *                  运行时能力（见 ace_runtime.h）
 *   ace_cpu_*      CPU 后端内部原语（由 ace_core 导出，供头文件薄转发；
 *                  含 dispatch / barrier / shared_* / block_* / atomic_* /
 *                  精度转换与点积等，用户不直接调用）
 * 主机侧 16 位浮点转换辅助：ace_float_to_float16 / ace_float16_to_float /
 *   ace_float_to_bfloat16 / ace_bfloat16_to_float（与 ace_float16_t /
 *   ace_bfloat16_t 类型名一致；内核内原语为 k_f16_to_f32 等 k_* 形式）
 * 双类型内核：ACE_KERNEL_MIXED 声明 T 与 T2 两种模板类型，分别由 dtype 与
 *   ace_launch_config_t.dtype2 指定；k_from_float2/k_to_float2 为 T2 的转换辅助
 * 类型：ace_<名称>_t；回调类型：ace_<名称>_fn；不透明句柄：ace_<名称>_t
 * 宏/枚举常量：ACE_<模块>_<名称>，全大写下划线
 * 内核内可移植原语：k_*（见「内核原语」一节，五端统一）
 * ============================================================================ */

/* ============================================================================
 * 平台导出宏
 * ============================================================================ */

#ifdef _WIN32
    #ifdef ACE_CORE_EXPORTS
        #define ACE_API __declspec(dllexport)
    #else
        #define ACE_API __declspec(dllimport)
    #endif
#else
    #define ACE_API __attribute__((visibility("default")))
#endif

/* ============================================================================
 * 错误码
 * ============================================================================ */

typedef int ace_error_t;

#define ACE_OK              0
#define ACE_ERROR          -1
#define ACE_ERROR_MEM      -2
#define ACE_ERROR_DEVICE   -3
#define ACE_ERROR_COMPILE  -4
#define ACE_ERROR_LAUNCH   -5
#define ACE_ERROR_IO       -6
#define ACE_ERROR_BACKEND  -7
#define ACE_ERROR_NOT_FOUND -8
#define ACE_ERROR_INVALID   -9
#ifndef ACE_ERROR_NOT_READY
#define ACE_ERROR_NOT_READY -12  /* 流/事件查询时尚未完成（非错误） */
#endif

/* ============================================================================
 * 设备类型
 * ============================================================================ */

typedef enum {
    ACE_DEVICE_CPU    = 0,
    ACE_DEVICE_CUDA   = 1,
    ACE_DEVICE_OPENCL = 2,
    ACE_DEVICE_VULKAN = 3,
    ACE_DEVICE_METAL  = 4,
    ACE_DEVICE_HIP    = 5,
    ACE_DEVICE_ALL    = 6,  /* 遍历所有类型设备 */
    ACE_DEVICE_COUNT  = 7,
} ace_device_type_t;

/* ============================================================================
 * 数据类型
 * ============================================================================ */

typedef enum {
    ACE_DTYPE_FLOAT32 = 0,
    ACE_DTYPE_FLOAT64 = 1,
    ACE_DTYPE_INT32   = 2,
    ACE_DTYPE_INT64   = 3,
    /* AI 重要数据类型 */
    ACE_DTYPE_FLOAT16 = 4,  /* FP16 - 半精度浮点 */
    ACE_DTYPE_BFLOAT16 = 5, /* BF16 - Brain 浮点 */
    ACE_DTYPE_INT8    = 6,  /* INT8 - 8 位整数 */
    ACE_DTYPE_UINT8   = 7,  /* UINT8 - 8 位无符号整数 */
    ACE_DTYPE_INT16   = 8,  /* INT16 - 16 位整数 */
    ACE_DTYPE_BOOL    = 9,  /* BOOL - 布尔值 */
    ACE_DTYPE_AUTO    = -1, /* 仅用于 dtype2：第二类型跟随主 dtype */
} ace_dtype_t;

/* 数据类型大小辅助函数 */
static inline size_t ace_dtype_size(ace_dtype_t dtype) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32:  return 4;
        case ACE_DTYPE_FLOAT64:  return 8;
        case ACE_DTYPE_INT32:    return 4;
        case ACE_DTYPE_INT64:    return 8;
        case ACE_DTYPE_FLOAT16:  return 2;
        case ACE_DTYPE_BFLOAT16: return 2;
        case ACE_DTYPE_INT8:     return 1;
        case ACE_DTYPE_UINT8:    return 1;
        case ACE_DTYPE_INT16:    return 2;
        case ACE_DTYPE_BOOL:     return 1;
        default:                 return 4;
    }
}

/* 获取数据类型名称 */
static inline const char* ace_dtype_name(ace_dtype_t dtype) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32:  return "float32";
        case ACE_DTYPE_FLOAT64:  return "float64";
        case ACE_DTYPE_INT32:    return "int32";
        case ACE_DTYPE_INT64:    return "int64";
        case ACE_DTYPE_FLOAT16:  return "float16";
        case ACE_DTYPE_BFLOAT16: return "bfloat16";
        case ACE_DTYPE_INT8:     return "int8";
        case ACE_DTYPE_UINT8:    return "uint8";
        case ACE_DTYPE_INT16:    return "int16";
        case ACE_DTYPE_BOOL:     return "bool";
        default:                 return "float32";
    }
}

/* ============================================================================
 * 量化/打包数据布局（主机侧元数据）
 *
 * 量化格式是块布局（block layout），不是标量类型：它不参与 ACE_KERNEL 的
 * 标量模板 T 实例化。内核中仍用显式指针类型（unsigned char* / unsigned int*
 * 等）描述权重缓冲区，并由用户代码或 ACE_DEVICE_LIB 解码。本结构只描述
 * “逻辑元素 <-> 存储字节”的换算，格式与后端无关。
 * ============================================================================ */

typedef struct {
    uint32_t block_elems;  /* 每块逻辑元素数量，> 0 */
    uint32_t block_bytes;  /* 每块存储字节数（含缩放等元数据），> 0 */
    uint32_t pack_elems;   /* 每个最小打包单元包含的元素数量，> 0 */
    uint32_t pack_bytes;   /* 每个最小打包单元占用的字节数，> 0 */
} ace_quant_layout_t;

/* 布局是否有效：各字段非零，且块元素数能被打包元素数整除 */
static inline int ace_quant_layout_valid(const ace_quant_layout_t* layout) {
    if (!layout) return 0;
    if (layout->block_elems == 0 || layout->block_bytes == 0) return 0;
    if (layout->pack_elems == 0 || layout->pack_bytes == 0) return 0;
    if (layout->pack_elems > layout->block_elems) return 0;
    if (layout->block_elems % layout->pack_elems != 0) return 0;
    return 1;
}

/* 覆盖 n_elems 个逻辑元素所需的块数（向上取整；无效布局返回 0） */
static inline size_t ace_quant_block_count(const ace_quant_layout_t* layout, size_t n_elems) {
    if (!ace_quant_layout_valid(layout)) return 0;
    return (n_elems + (size_t)layout->block_elems - 1) / (size_t)layout->block_elems;
}

/* 覆盖 n_elems 个逻辑元素所需的存储字节数（向上取整到块；无效布局返回 0） */
static inline size_t ace_quant_byte_size(const ace_quant_layout_t* layout, size_t n_elems) {
    if (!ace_quant_layout_valid(layout)) return 0;
    return ace_quant_block_count(layout, n_elems) * (size_t)layout->block_bytes;
}

/* ============================================================================
 * AI 数据类型转换辅助函数
 * ============================================================================ */

/* FP16 (float16) 转换辅助函数 */
typedef uint16_t ace_float16_t;

static inline ace_float16_t ace_float_to_float16(float f) {
    union { float f; uint32_t u; } u = {f};
    uint32_t sign = (u.u >> 16) & 0x8000;
    int32_t exp = ((u.u >> 23) & 0xff) - 127 + 15;
    uint32_t frac = (u.u >> 13) & 0x3ff;

    if (exp <= 0) return (ace_float16_t)sign;
    if (exp >= 31) return (ace_float16_t)(sign | 0x7c00);
    return (ace_float16_t)(sign | (exp << 10) | frac);
}

static inline float ace_float16_to_float(ace_float16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = ((h & 0x7c00) >> 10);
    uint32_t frac = (h & 0x03ff) << 13;

    if (exp == 0) exp = 0;
    else if (exp == 31) exp = 255;
    else exp += 127 - 15;

    union { float f; uint32_t u; } u;
    u.u = sign | (exp << 23) | frac;
    return u.f;
}

/* BF16 (bfloat16) 转换辅助函数 */
typedef uint16_t ace_bfloat16_t;

static inline ace_bfloat16_t ace_float_to_bfloat16(float f) {
    union { float f; uint32_t u; } u = {f};
    return (ace_bfloat16_t)(u.u >> 16);
}

static inline float ace_bfloat16_to_float(ace_bfloat16_t h) {
    union { float f; uint32_t u; } u;
    u.u = (uint32_t)h << 16;
    return u.f;
}

/* ============================================================================
 * 设备属性
 * ============================================================================ */

/* 通用设备元信息（跨后端统一命名）。新增字段一律追加在末尾；
 * 数值字段未知时为 0，字符串未知时为空串。 */
typedef struct {
    ace_device_type_t type;
    char name[256];
    char vendor[128];
    size_t total_memory;
    size_t max_threads;              /* 每工作组最大线程数 */
    int compute_units;               /* 计算单元数（SM / CU / 等） */
    size_t max_shared_memory;        /* 每工作组默认共享内存上限（字节）；0=未知 */
    size_t warp_size;                /* 子组/wave 宽度；0=未知，1=无跨线程 shuffle */
    /* ---- 追加的通用设备元信息 ---- */
    char arch[64];                   /* 规范架构标识（如 "gfx906"/"sm_89"/"cpu"），不含厂商特性后缀 */
    int integrated;                  /* 1=与主机共享物理内存（核显/CPU），0=独立设备 */
    int compute_major;               /* 计算能力主版本；0=未定义 */
    int compute_minor;               /* 计算能力次版本；0=未定义 */
    size_t max_shared_memory_optin;  /* 每工作组可扩展（opt-in）共享内存上限；0=同 max_shared_memory */
    size_t max_shared_memory_per_cu; /* 每个计算单元共享内存总量；0=未知 */
    int max_threads_per_cu;          /* 每个计算单元可驻留线程上限；0=未知 */
    size_t l2_cache_size;            /* 末级缓存大小（字节）；0=未知 */
    size_t memory_bus_width;         /* 显存总线位宽（bit）；0=未知 */
    int clock_rate_khz;              /* 计算单元最高时钟（kHz）；0=未知 */
    int pci_domain;                  /* PCI 域号；0=未知 */
    int pci_bus;                     /* PCI 总线号；0=未知 */
    int pci_device;                  /* PCI 设备号；0=未知 */
} ace_device_props_t;

/* ============================================================================
 * 不透明句柄
 * ============================================================================ */

typedef struct ace_device_* ace_device_t;
typedef struct ace_buffer_* ace_buffer_t;
typedef void* ace_kernel_t;

/* ============================================================================
 * 参数传递设计 - 使用 sizeof() 表示参数大小
 * ============================================================================ */

/* 参数大小规则：
 * - 正数 (>0)：表示标量参数的字节数，如 sizeof(int)、sizeof(float) 等
 * - 0 或负数：表示缓冲区 (ace_buffer_t)
 */
#define ACE_ARG_BUFFER  0   /* 缓冲区 */

/* ============================================================================
 * 3D调度配置
 * ============================================================================ */

struct ace_launch_config_ {
    size_t grid[3];     /* 工作组数量 */
    size_t block[3];    /* 每个工作组的线程数 */
    size_t shared_mem;  /* 动态共享内存大小（高级功能，默认0） */
    ace_dtype_t dtype2; /* 第二类型（ACE_KERNEL_MIXED 用；ACE_DTYPE_AUTO 表示跟随 dtype） */
};

typedef struct ace_launch_config_ ace_launch_config_t;

/* 调度配置辅助函数 */
static inline ace_launch_config_t ace_launch_1d(size_t n, size_t block) {
    ace_launch_config_t cfg = { 
        .grid = {(n + block - 1) / block, 1, 1}, 
        .block = {block, 1, 1},
        .shared_mem = 0,
        .dtype2 = ACE_DTYPE_AUTO
    };
    return cfg;
}

static inline ace_launch_config_t ace_launch_2d(size_t nx, size_t ny, size_t bx, size_t by) {
    ace_launch_config_t cfg = { 
        .grid = {(nx + bx - 1) / bx, (ny + by - 1) / by, 1},
        .block = {bx, by, 1},
        .shared_mem = 0,
        .dtype2 = ACE_DTYPE_AUTO
    };
    return cfg;
}

static inline ace_launch_config_t ace_launch_3d(size_t nx, size_t ny, size_t nz,
                                                  size_t bx, size_t by, size_t bz) {
    ace_launch_config_t cfg = { 
        .grid = {(nx + bx - 1) / bx, (ny + by - 1) / by, (nz + bz - 1) / bz},
        .block = {bx, by, bz},
        .shared_mem = 0,
        .dtype2 = ACE_DTYPE_AUTO
    };
    return cfg;
}

/* 简化宏 */
#define ACE_1D(n) ace_launch_1d(n, 256)
#define ACE_1D_BLOCK(n, b) ace_launch_1d(n, b)

/* 设备能力编译宏规范：GPU 后端按设备实际值注入并参与 JIT 编译，
 * 内核可用 #if ACE_DEVICE_MAX_SHARED_MEMORY >= ... 选择 tile/缓冲形态。
 * CPU 后端为静态编译，这里给出其运行时实际共享内存池大小。 */
#ifndef ACE_DEVICE_MAX_SHARED_MEMORY
#define ACE_DEVICE_MAX_SHARED_MEMORY 262144
#endif
#ifndef ACE_DEVICE_MAX_THREADS
#define ACE_DEVICE_MAX_THREADS 256
#endif
#ifndef ACE_DEVICE_COMPUTE_UNITS
#define ACE_DEVICE_COMPUTE_UNITS 1
#endif
#ifndef ACE_DEVICE_WARP_SIZE
#define ACE_DEVICE_WARP_SIZE 1
#endif

/* ============================================================================
 * 可移植循环展开注解
 * ============================================================================
 * ACE_LOOP_UNROLL / ACE_LOOP_UNROLL_N(n) 放在 for/while 语句之前，提示后端
 * 展开紧随其后的循环；只影响优化，不改变语义，也不改变程序可观察结果。
 * 写法：
 *     ACE_LOOP_UNROLL
 *     for (int k = 0; k < 8; ++k) { ... }
 *     ACE_LOOP_UNROLL_N(4)
 *     for (int k = 0; k < 8; ++k) { ... }
 * 各后端：CPU（Clang/GCC pragma）、HIP/CUDA（unroll pragma）、OpenCL（Clang
 * 编译器展开，其余编译器忽略）、Vulkan（GLSL 无对应指令，翻译时删除，
 * 交由着色器编译器自动优化）。n 须为编译期非负整数常量；1 表示不展开。
 */
#ifndef ACE_LOOP_UNROLL
#if defined(__clang__) || defined(__CUDACC__)
#define _ACE_LOOP_PRAGMA_IMPL(x) _Pragma(#x)
#define ACE_LOOP_UNROLL _ACE_LOOP_PRAGMA_IMPL(unroll)
#define ACE_LOOP_UNROLL_N(n) _ACE_LOOP_PRAGMA_IMPL(unroll n)
#elif defined(_MSC_VER)
#define ACE_LOOP_UNROLL
#define ACE_LOOP_UNROLL_N(n)
#elif defined(__GNUC__) && (__GNUC__ >= 8)
#define _ACE_LOOP_PRAGMA_IMPL(x) _Pragma(#x)
/* GCC 的 loop pragma 必须带次数；完整展开提示退化为 16 次上限 */
#define ACE_LOOP_UNROLL _ACE_LOOP_PRAGMA_IMPL(GCC unroll 16)
#define ACE_LOOP_UNROLL_N(n) _ACE_LOOP_PRAGMA_IMPL(GCC unroll n)
#else
#define ACE_LOOP_UNROLL
#define ACE_LOOP_UNROLL_N(n)
#endif
#endif

/* ============================================================================
 * 内核定义宏
 * ============================================================================ */

#ifdef __cplusplus

/* CPU 内核类模板内的内核符号定义 */
#define _ACE_CPU_KERNEL_MEMBERS \
    inline static thread_local int GID = 0, GID_X = 0, GID_Y = 0, GID_Z = 0; \
    inline static thread_local int LID = 0, LID_X = 0, LID_Y = 0, LID_Z = 0; \
    inline static thread_local int BID = 0, BID_X = 0, BID_Y = 0, BID_Z = 0; \
    inline static thread_local int BSIZE = 1, BSIZE_X = 1, BSIZE_Y = 1, BSIZE_Z = 1; \
    inline static thread_local int NBLOCKS = 1, GRID_X = 1, GRID_Y = 1, GRID_Z = 1; \
    void BARRIER() { ace_cpu_barrier(); } \
    T K_ZERO = T(0), K_ONE = T(1), K_NEG_ONE = T(-1); \
    template<typename A, typename B> \
    static auto kadd(A a, B b) -> decltype(a + b) { return a + b; } \
    template<typename A, typename B> \
    static auto ksub(A a, B b) -> decltype(a - b) { return a - b; } \
    template<typename A, typename B> \
    static auto kmul(A a, B b) -> decltype(a * b) { return a * b; } \
    template<typename A, typename B> \
    static auto kdiv(A a, B b) -> decltype(a / b) { return a / b; } \
    template<typename A, typename B> \
    static bool klt(A a, B b) { return a < b; } \
    template<typename A, typename B> \
    static bool kle(A a, B b) { return a <= b; } \
    template<typename A, typename B> \
    static bool kgt(A a, B b) { return a > b; } \
    template<typename A, typename B> \
    static bool kge(A a, B b) { return a >= b; } \
    template<typename A, typename B> \
    static bool keq(A a, B b) { return a == b; } \
    template<typename A, typename B> \
    static bool kne(A a, B b) { return a != b; } \
    template<typename X> static double exp(X x) { return std::exp((double)x); } \
    template<typename X> static double sqrt(X x) { return std::sqrt((double)x); } \
    template<typename X> static double fabs(X x) { return std::fabs((double)x); } \
    template<typename X> static double sin(X x) { return std::sin((double)x); } \
    template<typename X> static double cos(X x) { return std::cos((double)x); } \
    template<typename X> static double tanh(X x) { return std::tanh((double)x); } \
    template<typename X> static double log(X x) { return std::log((double)x); } \
    template<typename X, typename Y> static double pow(X x, Y y) { return std::pow((double)x, (double)y); } \
    template<typename X> static float k_to_float(X x) { return (float)x; } \
    template<typename X> static T k_from_float(X x) { return T((float)x); } \
    /* T2 为双类型内核的第二类型别名（单类型内核恒等于 T）；转换辅助供混合精度内核使用 */ \
    template<typename X> static float k_to_float2(X x) { return (float)x; } \
    template<typename X> static T2 k_from_float2(X x) { return T2((float)x); } \
    static float kexp(float x) { return std::exp(x); } \
    static float ksqrt(float x) { return std::sqrt(x); } \
    static float krsqrt(float x) { return 1.0f / std::sqrt(x); } \
    static float ktanh(float x) { return std::tanh(x); } \
    static float klog(float x) { return std::log(x); } \
    static float kpow(float x, float y) { return std::pow(x, y); } \
    static float kabs(float x) { return std::fabs(x); } \
    static float kmax(float a, float b) { return a > b ? a : b; } \
    static float kmin(float a, float b) { return a < b ? a : b; } \
    /* ---- 原子操作（CPU 真并发语义：由 ace_core 内置实现，头文件仅薄转发） ---- */ \
    static int atomic_add(int* p, int v) { return ace_cpu_atomic_add_i32(p, v); } \
    static long long atomic_add(long long* p, long long v) { return ace_cpu_atomic_add_i64(p, v); } \
    static float atomic_add(float* p, float v) { return ace_cpu_atomic_add_f32(p, v); } \
    static double atomic_add(double* p, double v) { return ace_cpu_atomic_add_f64(p, v); } \
    static int atomic_max(int* p, int v) { return ace_cpu_atomic_max_i32(p, v); } \
    static int atomic_min(int* p, int v) { return ace_cpu_atomic_min_i32(p, v); } \
    static int atomic_cas(int* p, int expected, int val) { return ace_cpu_atomic_cas_i32(p, expected, val); } \
    static int atomic_xchg(int* p, int v) { return ace_cpu_atomic_xchg_i32(p, v); } \
    static int atomic_inc(int* p) { return ace_cpu_atomic_inc_i32(p); } \
    static int atomic_dec(int* p) { return ace_cpu_atomic_dec_i32(p); } \
    static int atomic_or(int* p, int v) { return ace_cpu_atomic_or_i32(p, v); } \
    static int atomic_and(int* p, int v) { return ace_cpu_atomic_and_i32(p, v); } \
    static int atomic_xor(int* p, int v) { return ace_cpu_atomic_xor_i32(p, v); } \
    /* ---- warp/subgroup 原语（CPU 语义：单线程模拟，shuffle 返回自身，ballot 仅本 lane 位） ---- */ \
    static int k_wave_size() { return 1; } \
    static int k_wave_active_mask() { return 1; } \
    template<typename X> static X k_shuffle(X v, int lane) { (void)lane; return v; } \
    template<typename X> static X k_shuffle_up(X v, int delta) { (void)delta; return v; } \
    template<typename X> static X k_shuffle_down(X v, int delta) { (void)delta; return v; } \
    template<typename X> static X k_shuffle_xor(X v, int mask) { (void)mask; return v; } \
    /* 固定宽度 subgroup 原语：CPU 参考语义为单 lane（width=1），shuffle 恒等 */ \
    template<typename X> static X k_shuffle_w(X v, int lane, int width) { (void)lane; (void)width; return v; } \
    template<typename X> static X k_shuffle_up_w(X v, int delta, int width) { (void)delta; (void)width; return v; } \
    template<typename X> static X k_shuffle_down_w(X v, int delta, int width) { (void)delta; (void)width; return v; } \
    template<typename X> static X k_shuffle_xor_w(X v, int mask, int width) { (void)mask; (void)width; return v; } \
    template<typename X> static X k_subgroup_reduce_sum(X v, int width) { (void)width; return v; } \
    template<typename X> static X k_subgroup_reduce_max(X v, int width) { (void)width; return v; } \
    template<typename X> static X k_subgroup_reduce_min(X v, int width) { (void)width; return v; } \
    static unsigned int k_ballot(bool pred) { return pred ? 1u : 0u; } \
    /* ---- 向量访存辅助（CPU 参考语义：连续 4 分量块访问） ---- */ \
    template<typename X> static X k_vsum4(X* p, int i) { \
        int b = i * 4; return p[b] + p[b+1] + p[b+2] + p[b+3]; } \
    template<typename X> static X k_vdot4(X* p, int i, X a, X b, X c, X d) { \
        int o = i * 4; return p[o]*a + p[o+1]*b + p[o+2]*c + p[o+3]*d; } \
    template<typename X> static void k_vfill4(X* p, int i, X v) { \
        int o = i * 4; p[o] = v; p[o+1] = v; p[o+2] = v; p[o+3] = v; } \
    /* ---- 128-bit 向量访存与打包运算（五端统一调用形式；CPU 参考语义） ---- */ \
    template<typename X> static void k_vload4f(const X* p, int i, float& a, float& b, float& c, float& d) { \
        const float* q = (const float*)(p) + i * 4; a = q[0]; b = q[1]; c = q[2]; d = q[3]; } \
    template<typename X> static void k_vstore4f(X* p, int i, float a, float b, float c, float d) { \
        float* q = (float*)(p) + i * 4; q[0] = a; q[1] = b; q[2] = c; q[3] = d; } \
    template<typename X> static void k_vload4u(const X* p, int i, unsigned int& a, unsigned int& b, unsigned int& c, unsigned int& d) { \
        const unsigned int* q = (const unsigned int*)(p) + i * 4; a = q[0]; b = q[1]; c = q[2]; d = q[3]; } \
    template<typename X> static void k_vstore4u(X* p, int i, unsigned int a, unsigned int b, unsigned int c, unsigned int d) { \
        unsigned int* q = (unsigned int*)(p) + i * 4; q[0] = a; q[1] = b; q[2] = c; q[3] = d; } \
    /* 调用方保证 16 字节对齐的向量访存（GPU 端直接 128-bit 访存，无对齐分支） */ \
    template<typename X> static void k_vload4f_a(const X* p, int i, float& a, float& b, float& c, float& d) { \
        k_vload4f(p, i, a, b, c, d); } \
    template<typename X> static void k_vstore4f_a(X* p, int i, float a, float b, float c, float d) { \
        k_vstore4f(p, i, a, b, c, d); } \
    template<typename X> static void k_vload4u_a(const X* p, int i, unsigned int& a, unsigned int& b, unsigned int& c, unsigned int& d) { \
        k_vload4u(p, i, a, b, c, d); } \
    template<typename X> static void k_vstore4u_a(X* p, int i, unsigned int a, unsigned int b, unsigned int c, unsigned int d) { \
        k_vstore4u(p, i, a, b, c, d); } \
    static int k_vdot4_i8(unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3, \
                          unsigned int b0, unsigned int b1, unsigned int b2, unsigned int b3) { \
        return ace_cpu_dot4_i8((int)a0, (int)b0, \
               ace_cpu_dot4_i8((int)a1, (int)b1, \
               ace_cpu_dot4_i8((int)a2, (int)b2, ace_cpu_dot4_i8((int)a3, (int)b3, 0)))); } \
    static void k_f16x2_to_f32(unsigned int h2, float& a, float& b) { \
        a = ace_cpu_f16_to_f32((unsigned short)(h2 & 0xFFFFu)); \
        b = ace_cpu_f16_to_f32((unsigned short)((h2 >> 16) & 0xFFFFu)); } \
    static float k_f16x2_dot(unsigned int h2a, unsigned int h2b, float c) { \
        float a0, a1, b0, b1; \
        k_f16x2_to_f32(h2a, a0, a1); \
        k_f16x2_to_f32(h2b, b0, b1); \
        return c + a0 * b0 + a1 * b1; } \
    static void k_bf16x2_to_f32(unsigned int h2, float& a, float& b) { \
        a = ace_cpu_bf16_to_f32((unsigned short)(h2 & 0xFFFFu)); \
        b = ace_cpu_bf16_to_f32((unsigned short)((h2 >> 16) & 0xFFFFu)); } \
    /* ---- int8x4 点积累加 / 混合精度转换（后端 API 薄转发，实现见 engine_primitives.c） ---- \
     * 与 GPU 后端 JIT 注入的同名原语语义一致；16 位以 unsigned short 位模式存取。 */ \
    static int k_dot4_i8(int a, int b, int c) { return ace_cpu_dot4_i8(a, b, c); } \
    static float k_f16_to_f32(unsigned short h) { return ace_cpu_f16_to_f32(h); } \
    static unsigned short k_f32_to_f16(float f) { return ace_cpu_f32_to_f16(f); } \
    static float k_bf16_to_f32(unsigned short h) { return ace_cpu_bf16_to_f32(h); } \
    static unsigned short k_f32_to_bf16(float f) { return ace_cpu_f32_to_bf16(f); } \
    /* ---- 融合乘加 / 只读缓存加载 / warp 级归约 / warp 同步 ---- */ \
    static float k_fma(float a, float b, float c) { return ace_cpu_fma(a, b, c); } \
    template<typename X> static X k_ldg(const X* p, int i) { return p[i]; } \
    template<typename X> static X k_warp_reduce_sum(X v) { return v; } \
    template<typename X> static X k_warp_reduce_max(X v) { return v; } \
    template<typename X> static X k_warp_reduce_min(X v) { return v; } \
    static void k_syncwarp() {} \
    static void k_threadfence() { ace_cpu_threadfence(); } \
    static void k_threadfence_system() { ace_cpu_threadfence(); } \
    /* ---- 块级语义化归约/扫描（五端统一；由 ace_core 内置实现，头文件仅薄转发） ---- \
     * 使用端只需 ACE_SHARED(T, work, N) 声明工作区（N >= BSIZE）后调用本函数； \
     * 结果写入 work[0]（归约）或 work[LID]（扫描），对所有线程可见。 \
     * 元素运算通过 combine 回调复用 X 自带运算符，后端只负责屏障与归约/扫描骨架， \
     * 与 GPU 后端 JIT 注入前缀对称，使用端不接触 shuffle/barrier 机制。 */ \
    template<typename X> void k_reduce_sum(X v, X* work) { \
        ace_cpu_block_reduce((const void*)&v, (void*)work, LID, BSIZE, sizeof(X), \
            [](void* a, const void* b) { *(X*)a = *(X*)a + *(const X*)b; }); \
    } \
    template<typename X> void k_reduce_max(X v, X* work) { \
        ace_cpu_block_reduce((const void*)&v, (void*)work, LID, BSIZE, sizeof(X), \
            [](void* a, const void* b) { if (*(X*)a < *(const X*)b) *(X*)a = *(const X*)b; }); \
    } \
    template<typename X> void k_reduce_min(X v, X* work) { \
        ace_cpu_block_reduce((const void*)&v, (void*)work, LID, BSIZE, sizeof(X), \
            [](void* a, const void* b) { if (*(const X*)b < *(X*)a) *(X*)a = *(const X*)b; }); \
    } \
    template<typename X> void k_prefix_scan(X v, X* work) { \
        ace_cpu_block_scan((const void*)&v, (void*)work, LID, BSIZE, sizeof(X), \
            [](void* a, const void* b) { *(X*)a = *(X*)a + *(const X*)b; }); \
    }

#define ACE_SHARED(type, name, count) \
    type* name = static_cast<type*>(ace_cpu_shared_alloc(sizeof(type) * (size_t)(count)))

/* 辅助：按第二类型 dtype2 分派到 _ace_cpu_dispatch_##name<T, T2>。
 * 仅 ACE_KERNEL_MIXED 展开，避免所有内核都实例化 (dtype, dtype2) 组合。 */
#define _ACE_CPU_DISPATCH_T2(T, name, dtype2, cfg, args) \
    switch (dtype2) { \
        case ACE_DTYPE_FLOAT32:  return _ace_cpu_dispatch_##name<T, float>(cfg, args); \
        case ACE_DTYPE_FLOAT64:  return _ace_cpu_dispatch_##name<T, double>(cfg, args); \
        case ACE_DTYPE_INT32:    return _ace_cpu_dispatch_##name<T, int32_t>(cfg, args); \
        case ACE_DTYPE_INT64:    return _ace_cpu_dispatch_##name<T, int64_t>(cfg, args); \
        case ACE_DTYPE_FLOAT16:  return _ace_cpu_dispatch_##name<T, ace::fp16>(cfg, args); \
        case ACE_DTYPE_BFLOAT16: return _ace_cpu_dispatch_##name<T, ace::bf16>(cfg, args); \
        case ACE_DTYPE_INT8:     return _ace_cpu_dispatch_##name<T, int8_t>(cfg, args); \
        case ACE_DTYPE_UINT8:    return _ace_cpu_dispatch_##name<T, uint8_t>(cfg, args); \
        case ACE_DTYPE_INT16:    return _ace_cpu_dispatch_##name<T, int16_t>(cfg, args); \
        case ACE_DTYPE_BOOL:     return _ace_cpu_dispatch_##name<T, uint8_t>(cfg, args); \
        default:                 return ACE_ERROR_INVALID; \
    }

/* 辅助：线程入口与 T2 分派器（模板实参由两个入口宏传入：单类型 T 或双类型 T, T2） */
#define _ACE_CPU_THREAD_BODY(name, ...) \
    _AceKernel_##name<__VA_ARGS__>* obj = static_cast<_AceKernel_##name<__VA_ARGS__>*>(ctx); \
    obj->GID = info->gid; obj->GID_X = info->gid_x; obj->GID_Y = info->gid_y; obj->GID_Z = info->gid_z; \
    obj->LID = info->lid; obj->LID_X = info->lid_x; obj->LID_Y = info->lid_y; obj->LID_Z = info->lid_z; \
    obj->BID = info->bid; obj->BID_X = info->bid_x; obj->BID_Y = info->bid_y; obj->BID_Z = info->bid_z; \
    obj->BSIZE = info->bsize; obj->BSIZE_X = info->bsize_x; obj->BSIZE_Y = info->bsize_y; obj->BSIZE_Z = info->bsize_z; \
    obj->NBLOCKS = info->nblocks; obj->GRID_X = info->grid_x; obj->GRID_Y = info->grid_y; obj->GRID_Z = info->grid_z; \
    ace_cpu_shared_begin(info->shared_mem, info->shared_mem_size); \
    ace::cpu_call_member(obj, &_AceKernel_##name<__VA_ARGS__>::name, args);

#define ACE_KERNEL(name, code) \
    static ace_kernel_t k_##name = NULL; \
    static const char* _ace_src_##name = #code; \
    template <typename T> \
    struct _AceKernel_##name { \
        using T2 = T; \
        _ACE_CPU_KERNEL_MEMBERS \
        code \
    }; \
    template <typename T> \
    static void _ace_cpu_thread_##name(void* ctx, void** args, const ace_cpu_thread_info_t* info) { \
        _ACE_CPU_THREAD_BODY(name, T) \
    } \
    static ace_error_t _ace_cpu_launch_##name(ace_dtype_t dtype, const ace_launch_config_t* cfg, \
                                              void** args, size_t* sizes, int nargs) { \
        (void)sizes; \
        (void)nargs; \
        switch (dtype) { \
            case ACE_DTYPE_FLOAT32: { \
                _AceKernel_##name<float> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<float>); \
            } \
            case ACE_DTYPE_FLOAT64: { \
                _AceKernel_##name<double> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<double>); \
            } \
            case ACE_DTYPE_INT32: { \
                _AceKernel_##name<int32_t> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<int32_t>); \
            } \
            case ACE_DTYPE_INT64: { \
                _AceKernel_##name<int64_t> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<int64_t>); \
            } \
            case ACE_DTYPE_FLOAT16: { \
                _AceKernel_##name<ace::fp16> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<ace::fp16>); \
            } \
            case ACE_DTYPE_BFLOAT16: { \
                _AceKernel_##name<ace::bf16> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<ace::bf16>); \
            } \
            case ACE_DTYPE_INT8: { \
                _AceKernel_##name<int8_t> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<int8_t>); \
            } \
            case ACE_DTYPE_UINT8: { \
                _AceKernel_##name<uint8_t> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<uint8_t>); \
            } \
            case ACE_DTYPE_INT16: { \
                _AceKernel_##name<int16_t> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<int16_t>); \
            } \
            case ACE_DTYPE_BOOL: { \
                _AceKernel_##name<uint8_t> obj; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<uint8_t>); \
            } \
            default: \
                return ACE_ERROR_INVALID; \
        } \
    } \
    static ace_kernel_t _ace_get_##name(void) { \
        if (!k_##name) k_##name = ace_kernel_register_cpu(#name, _ace_src_##name, _ace_cpu_launch_##name); \
        return k_##name; \
    }

/* 双类型内核：源码内可用 T（主 dtype）与 T2（cfg->dtype2 指定）两种模板类型，
 * 以及 k_to_float/k_from_float（T）与 k_to_float2/k_from_float2（T2）转换辅助。
 * 仅本宏实例化 (dtype, dtype2) 组合，普通 ACE_KERNEL 不受影响。
 * 第二类型在 GPU 侧通过 #define T2 <type2> 注入，五端语义一致。 */
#define ACE_KERNEL_MIXED(name, code) \
    static ace_kernel_t k_##name = NULL; \
    static const char* _ace_src_##name = #code; \
    template <typename T, typename T2> \
    struct _AceKernel_##name { \
        _ACE_CPU_KERNEL_MEMBERS \
        code \
    }; \
    template <typename T, typename T2> \
    static void _ace_cpu_thread_##name(void* ctx, void** args, const ace_cpu_thread_info_t* info) { \
        _ACE_CPU_THREAD_BODY(name, T, T2) \
    } \
    template <typename T, typename T2> \
    static ace_error_t _ace_cpu_dispatch_##name(const ace_launch_config_t* cfg, void** args) { \
        _AceKernel_##name<T, T2> obj; \
        return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<T, T2>); \
    } \
    static ace_error_t _ace_cpu_launch_##name(ace_dtype_t dtype, const ace_launch_config_t* cfg, \
                                              void** args, size_t* sizes, int nargs) { \
        (void)sizes; \
        (void)nargs; \
        ace_dtype_t dtype2 = (cfg && cfg->dtype2 >= ACE_DTYPE_FLOAT32 && cfg->dtype2 <= ACE_DTYPE_BOOL) \
                             ? cfg->dtype2 : dtype; \
        switch (dtype) { \
            case ACE_DTYPE_FLOAT32:  _ACE_CPU_DISPATCH_T2(float,    name, dtype2, cfg, args) \
            case ACE_DTYPE_FLOAT64:  _ACE_CPU_DISPATCH_T2(double,   name, dtype2, cfg, args) \
            case ACE_DTYPE_INT32:    _ACE_CPU_DISPATCH_T2(int32_t,  name, dtype2, cfg, args) \
            case ACE_DTYPE_INT64:    _ACE_CPU_DISPATCH_T2(int64_t,  name, dtype2, cfg, args) \
            case ACE_DTYPE_FLOAT16:  _ACE_CPU_DISPATCH_T2(ace::fp16, name, dtype2, cfg, args) \
            case ACE_DTYPE_BFLOAT16: _ACE_CPU_DISPATCH_T2(ace::bf16, name, dtype2, cfg, args) \
            case ACE_DTYPE_INT8:     _ACE_CPU_DISPATCH_T2(int8_t,   name, dtype2, cfg, args) \
            case ACE_DTYPE_UINT8:    _ACE_CPU_DISPATCH_T2(uint8_t,  name, dtype2, cfg, args) \
            case ACE_DTYPE_INT16:    _ACE_CPU_DISPATCH_T2(int16_t,  name, dtype2, cfg, args) \
            case ACE_DTYPE_BOOL:     _ACE_CPU_DISPATCH_T2(uint8_t,  name, dtype2, cfg, args) \
            default: return ACE_ERROR_INVALID; \
        } \
    } \
    static ace_kernel_t _ace_get_##name(void) { \
        if (!k_##name) k_##name = ace_kernel_register_cpu(#name, _ace_src_##name, _ace_cpu_launch_##name); \
        return k_##name; \
    }

#else

#define ACE_KERNEL(name, code) \
    static ace_kernel_t k_##name = NULL; \
    static const char* _ace_src_##name = #code; \
    static ace_kernel_t _ace_get_##name(void) { \
        if (!k_##name) k_##name = ace_kernel_register(#name, _ace_src_##name); \
        return k_##name; \
    }

/* C 侧无模板，双类型内核的源码字符串注册与 ACE_KERNEL 等价 */
#define ACE_KERNEL_MIXED(name, code) ACE_KERNEL(name, code)

#endif

/* ============================================================================
 * 全局设备函数库：跨 ACE_KERNEL 共享设备侧 helper 函数
 *
 * ACE_DEVICE_LIB(name, code) 注册一段纯 C 风格设备函数（不带 static/inline/
 * __device__ 限定符、dtype 无关、函数名程序内唯一），供所有后续 ACE_KERNEL 调用：
 *  - GPU 后端：翻译任意内核时把这些 helper 注入生成代码（CUDA/HIP 为
 *    __device__ inline，OpenCL 为 inline，Vulkan 为普通函数）；
 *  - CPU 后端：宏在编译期以 static inline 展开为全局函数，内核成员函数直接调用。
 * 这样复杂内核的公共子程序只需定义一次，一份源码五端一致。
 * ============================================================================ */
#ifdef __cplusplus
    /* CPU 侧：匿名命名空间给 helper 内部链接，内核成员函数可直接无名调用；
     * GPU 侧：忽略此定义，用注册的字符串由后端注入生成代码。
     * C++ 动态初始化保证 main() 前完成注册。 */
    #define ACE_DEVICE_LIB(name, code) \
        [[maybe_unused]] static const int _ace_devlib_init_##name = \
            (ace_device_lib_register(#code), 0); \
        namespace { code }
#elif defined(__GNUC__) || defined(__clang__)
    /* C 侧无 CPU 模板内核，仅注册源码字符串供 GPU 后端注入；
     * 用 constructor 属性在 main() 前完成注册。 */
    #define ACE_DEVICE_LIB(name, code) \
        __attribute__((constructor)) static void _ace_devlib_init_##name(void) { \
            ace_device_lib_register(#code); \
        }
#else
    /* MSVC C：需显式调用 ace_device_lib_register */
    #define ACE_DEVICE_LIB(name, code)
#endif

/* ============================================================================
 * 简化宏 - 推荐使用
 * ============================================================================ */

/* 错误检查宏 - 用于返回 ace_error_t 的函数 */
#define ACE_CHECK(call) do { \
    ace_error_t _err = (call); \
    if (_err != ACE_OK) { \
        fprintf(stderr, "ACE error at %s:%d: %s\n", __FILE__, __LINE__, ace_error_string(_err)); \
        return _err; \
    } \
} while(0)

/* 错误检查宏 - 用于 void 函数 */
#define ACE_CHECK_VOID(call) do { \
    ace_error_t _err = (call); \
    if (_err != ACE_OK) { \
        fprintf(stderr, "ACE error at %s:%d: %s\n", __FILE__, __LINE__, ace_error_string(_err)); \
        return; \
    } \
} while(0)

/* ============================================================================
 * 核心 API
 * ============================================================================ */

/* ----------------------------------------------------------------------------
 * 设备管理
 * ---------------------------------------------------------------------------- */

/* 获取指定类型的设备数量（type=ACE_DEVICE_ALL 表示所有类型） */
ACE_API ace_error_t ace_device_count(ace_device_type_t type, int* count);

/* 获取设备 */
ACE_API ace_error_t ace_device_get(ace_device_type_t type, int idx, ace_device_t* dev);

/* 释放设备 */
ACE_API void ace_device_release(ace_device_t dev);

/* 获取设备属性 */
ACE_API ace_error_t ace_device_props(ace_device_t dev, ace_device_props_t* props);

/* 查询设备可用/总内存（字节）；free_bytes/total_bytes 可为 NULL。
 * 后端不支持时返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_device_memory_info(ace_device_t dev, size_t* free_bytes,
                                           size_t* total_bytes);

/* ----------------------------------------------------------------------------
 * 内存管理（框架自动池化）
 * ---------------------------------------------------------------------------- */

/* 分配设备内存 */
ACE_API ace_error_t ace_buffer_alloc(ace_device_t dev, size_t size, ace_buffer_t* buf);

/* 释放设备内存 */
ACE_API void ace_buffer_free(ace_buffer_t buf);

/* 写入数据到设备（异步） */
ACE_API ace_error_t ace_buffer_write(ace_buffer_t buf, const void* data, size_t size);

/* 从设备读取数据（自动同步） */
ACE_API ace_error_t ace_buffer_read(ace_buffer_t buf, void* data, size_t size);

/* 复制缓冲区内容；同一设备优先使用后端拷贝，跨设备自动经主机暂存 */
ACE_API ace_error_t ace_buffer_copy(ace_buffer_t dst, ace_buffer_t src, size_t size);

/* 将缓冲区 [offset, offset+size) 区间按字节填充为 value 的低 8 位 */
ACE_API ace_error_t ace_buffer_memset(ace_buffer_t buf, size_t offset, int value, size_t size);

/* 2D 设备内拷贝：dst/src 为缓冲区内起始偏移与行跨度（pitch，字节），
 * 拷贝 width 字节 x height 行；pitch < width 或越界返回 ACE_ERROR_INVALID。 */
ACE_API ace_error_t ace_buffer_copy_2d(ace_buffer_t dst, size_t dst_offset, size_t dst_pitch,
                                       ace_buffer_t src, size_t src_offset, size_t src_pitch,
                                       size_t width, size_t height);

/* ----------------------------------------------------------------------------
 * 内核管理
 * ---------------------------------------------------------------------------- */

/* CPU 内核启动入口（由 ACE_KERNEL 宏自动生成） */
typedef ace_error_t (*ace_cpu_launch_fn_t)(ace_dtype_t dtype, const ace_launch_config_t* cfg,
                                           void** args, size_t* sizes, int nargs);

/* CPU 单线程执行上下文（坐标信息由 CPU 后端填充） */
typedef struct {
    int gid, gid_x, gid_y, gid_z;
    int lid, lid_x, lid_y, lid_z;
    int bid, bid_x, bid_y, bid_z;
    int bsize, nblocks;
    int bsize_x, bsize_y, bsize_z;
    int grid_x, grid_y, grid_z;
    void* shared_mem;
    size_t shared_mem_size;
} ace_cpu_thread_info_t;

/* CPU 单线程执行回调，由 ACE_KERNEL 宏生成；调度与优化由 CPU 后端实现 */
typedef void (*ace_cpu_thread_fn_t)(void* kernel_ctx, void** args,
                                    const ace_cpu_thread_info_t* info);

/* 内核分发入口（内部使用；真正实现在 CPU 后端） */
ACE_API ace_error_t ace_cpu_dispatch(const ace_launch_config_t* cfg, void* kernel_ctx,
                                     void** args, ace_cpu_thread_fn_t thread_fn);

/* CPU 块内屏障（由 CPU 后端的块级调度实现；用户代码通过 BARRIER() 调用） */
ACE_API void ace_cpu_barrier(void);

/* CPU 块内共享内存分配器（由 ace_core 内置实现，每线程独立状态；
 * ACE_SHARED 宏通过 ace_cpu_shared_alloc 分配，屏障后由后端重置偏移）。 */
ACE_API void ace_cpu_shared_begin(void* base, size_t capacity);
ACE_API void* ace_cpu_shared_alloc(size_t bytes);

/* CPU 块级集合原语（由 ace_core 内置实现，头文件仅薄转发；
 * 与 GPU 后端 JIT 注入的 k_reduce_xxx / k_prefix_scan 语义一致，五端统一。
 * combine 为元素二元运算回调，复用 X 自带运算符，避免fp16/bf16仿真语义双份真源）。 */
typedef void (*ace_cpu_combine_fn)(void* dst, const void* src);
ACE_API void ace_cpu_block_reduce(const void* val, void* work, int lid, int bsize,
                                  size_t elem_size, ace_cpu_combine_fn combine);
ACE_API void ace_cpu_block_scan(const void* val, void* work, int lid, int bsize,
                                size_t elem_size, ace_cpu_combine_fn combine);

/* 全局设备函数库注册与查询（ACE_DEVICE_LIB 宏内部使用；后端注入公共 helper） */
ACE_API void ace_device_lib_register(const char* src);
ACE_API int ace_device_lib_count(void);
ACE_API const char* ace_device_lib_get(int idx);
ACE_API int ace_device_lib_version(void);

/* 注册内核 */
ACE_API ace_kernel_t ace_kernel_register(const char* name, const char* src);

/* 注册内核（源码 + CPU 静态入口） */
ACE_API ace_kernel_t ace_kernel_register_cpu(const char* name, const char* src,
                                             ace_cpu_launch_fn_t cpu_launch);

/* 简化的内核调用 - 1D调度，自动异步 */
ACE_API ace_error_t ace_kernel_invoke(ace_device_t dev, ace_kernel_t kernel,
                                       ace_dtype_t dtype, size_t n,
                                       void** args, int* types, int nargs);

/* 高级内核调用 - 支持自定义3D调度 */
ACE_API ace_error_t ace_kernel_launch(ace_device_t dev, ace_kernel_t kernel,
                                       ace_dtype_t dtype, ace_launch_config_t* config,
                                       void** args, int* types, int nargs);

/* ----------------------------------------------------------------------------
 * CPU 复杂原语（由 ace_core 后端内置实现，头文件仅薄转发）
 * 与 GPU 后端 JIT 注入的同名 k_* 原语语义一致，保证一份源码五端统一。
 * ---------------------------------------------------------------------------- */
ACE_API float ace_cpu_f16_to_f32(unsigned short h);
ACE_API unsigned short ace_cpu_f32_to_f16(float f);
ACE_API float ace_cpu_bf16_to_f32(unsigned short h);
ACE_API unsigned short ace_cpu_f32_to_bf16(float f);
ACE_API int ace_cpu_dot4_i8(int a, int b, int c);
ACE_API float ace_cpu_fma(float a, float b, float c);
ACE_API void ace_cpu_threadfence(void);

/* CPU 原子原语（由 ace_core 内置实现，头文件仅薄转发；CPU 后端 OpenMP 并行路径下真并发安全）。
 * 命名带位宽后缀以避免 C 链接重载；与 GPU 后端 JIT 注入的 atomic_* 语义一致。 */
ACE_API int ace_cpu_atomic_add_i32(int* p, int v);
ACE_API long long ace_cpu_atomic_add_i64(long long* p, long long v);
ACE_API float ace_cpu_atomic_add_f32(float* p, float v);
ACE_API double ace_cpu_atomic_add_f64(double* p, double v);
ACE_API int ace_cpu_atomic_max_i32(int* p, int v);
ACE_API int ace_cpu_atomic_min_i32(int* p, int v);
ACE_API int ace_cpu_atomic_cas_i32(int* p, int expected, int val);
ACE_API int ace_cpu_atomic_xchg_i32(int* p, int v);
ACE_API int ace_cpu_atomic_inc_i32(int* p);
ACE_API int ace_cpu_atomic_dec_i32(int* p);
ACE_API int ace_cpu_atomic_or_i32(int* p, int v);
ACE_API int ace_cpu_atomic_and_i32(int* p, int v);
ACE_API int ace_cpu_atomic_xor_i32(int* p, int v);

/* ----------------------------------------------------------------------------
 * 同步（可选，buffer_read会自动同步）
 * ---------------------------------------------------------------------------- */

/* 等待设备上所有操作完成 */
ACE_API ace_error_t ace_device_sync(ace_device_t dev);

/* ----------------------------------------------------------------------------
 * 资源清理
 * ---------------------------------------------------------------------------- */

/* 释放所有内核模板和引擎资源（程序退出前调用） */
ACE_API void ace_cleanup(void);

/* ============================================================================
 * 辅助函数
 * ============================================================================ */

/* 获取错误描述 */
static inline const char* ace_error_string(ace_error_t err) {
    switch (err) {
        case ACE_OK:              return "OK";
        case ACE_ERROR:           return "General error";
        case ACE_ERROR_MEM:       return "Memory error";
        case ACE_ERROR_DEVICE:    return "Device error";
        case ACE_ERROR_COMPILE:   return "Compile error";
        case ACE_ERROR_LAUNCH:    return "Launch error";
        case ACE_ERROR_IO:        return "I/O error";
        case ACE_ERROR_BACKEND:   return "Backend error";
        case ACE_ERROR_NOT_FOUND: return "Not found";
        case ACE_ERROR_INVALID:   return "Invalid argument";
        case ACE_ERROR_NOT_READY: return "Not ready";
        default:                  return "Unknown error";
    }
}

#ifdef __cplusplus
} /* end extern "C" */
#endif

#ifdef __cplusplus
    #include <cassert>

namespace ace {

struct fp16 {
    uint16_t bits;
    fp16() : bits(0) {}
    fp16(float f) : bits(ace_float_to_float16(f)) {}
    explicit operator float() const { return ace_float16_to_float(bits); }
    explicit operator double() const { return (double)ace_float16_to_float(bits); }
    fp16 operator+(fp16 o) const { return fp16(ace_float16_to_float(bits) + ace_float16_to_float(o.bits)); }
    fp16 operator-(fp16 o) const { return fp16(ace_float16_to_float(bits) - ace_float16_to_float(o.bits)); }
    fp16 operator*(fp16 o) const { return fp16(ace_float16_to_float(bits) * ace_float16_to_float(o.bits)); }
    fp16 operator/(fp16 o) const { return fp16(ace_float16_to_float(bits) / ace_float16_to_float(o.bits)); }
    fp16 operator-() const { return fp16(-ace_float16_to_float(bits)); }
    bool operator<(fp16 o) const { return ace_float16_to_float(bits) < ace_float16_to_float(o.bits); }
    bool operator<=(fp16 o) const { return ace_float16_to_float(bits) <= ace_float16_to_float(o.bits); }
    bool operator>(fp16 o) const { return ace_float16_to_float(bits) > ace_float16_to_float(o.bits); }
    bool operator>=(fp16 o) const { return ace_float16_to_float(bits) >= ace_float16_to_float(o.bits); }
    bool operator==(fp16 o) const { return bits == o.bits; }
    bool operator!=(fp16 o) const { return bits != o.bits; }
};

struct bf16 {
    uint16_t bits;
    bf16() : bits(0) {}
    bf16(float f) : bits(ace_float_to_bfloat16(f)) {}
    explicit operator float() const { return ace_bfloat16_to_float(bits); }
    explicit operator double() const { return (double)ace_bfloat16_to_float(bits); }
    bf16 operator+(bf16 o) const { return bf16(ace_bfloat16_to_float(bits) + ace_bfloat16_to_float(o.bits)); }
    bf16 operator-(bf16 o) const { return bf16(ace_bfloat16_to_float(bits) - ace_bfloat16_to_float(o.bits)); }
    bf16 operator*(bf16 o) const { return bf16(ace_bfloat16_to_float(bits) * ace_bfloat16_to_float(o.bits)); }
    bf16 operator/(bf16 o) const { return bf16(ace_bfloat16_to_float(bits) / ace_bfloat16_to_float(o.bits)); }
    bf16 operator-() const { return bf16(-ace_bfloat16_to_float(bits)); }
    bool operator<(bf16 o) const { return ace_bfloat16_to_float(bits) < ace_bfloat16_to_float(o.bits); }
    bool operator<=(bf16 o) const { return ace_bfloat16_to_float(bits) <= ace_bfloat16_to_float(o.bits); }
    bool operator>(bf16 o) const { return ace_bfloat16_to_float(bits) > ace_bfloat16_to_float(o.bits); }
    bool operator>=(bf16 o) const { return ace_bfloat16_to_float(bits) >= ace_bfloat16_to_float(o.bits); }
    bool operator==(bf16 o) const { return bits == o.bits; }
    bool operator!=(bf16 o) const { return bits != o.bits; }
};

static_assert(sizeof(fp16) == 2, "fp16 must be 2 bytes");
static_assert(sizeof(bf16) == 2, "bf16 must be 2 bytes");

template <typename P>
struct cpu_arg_getter {
    static P get(void* raw) {
        using U = typename std::remove_cv<typename std::remove_reference<P>::type>::type;
        if constexpr (std::is_pointer<U>::value) {
            return reinterpret_cast<P>(raw);
        } else {
            return *reinterpret_cast<U*>(raw);
        }
    }
};

template <typename C, typename R, typename... Args, size_t... Is>
inline void cpu_call_member(C* obj, R (C::*fn)(Args...), void** args, std::index_sequence<Is...>) {
    (obj->*fn)(cpu_arg_getter<Args>::get(args[Is])...);
}

template <typename C, typename R, typename... Args>
inline void cpu_call_member(C* obj, R (C::*fn)(Args...), void** args) {
    cpu_call_member(obj, fn, args, std::index_sequence_for<Args...>{});
}

namespace detail {

/* C++ 类型安全参数收集器（ACE_INVOKE 内部实现，用户不直接调用） */
struct Invoker {
    static const int MAX_INVOKE_ARGS = 32;
    enum EInvokeArgType {
        EBuffer,
        EDataPointer,
        EData
    };
    int nArgs;
    int pArgSizes[MAX_INVOKE_ARGS];
    EInvokeArgType pArgType[MAX_INVOKE_ARGS];
    union {
        void* ptr;
        uint8_t data[8];
    } pArgs[MAX_INVOKE_ARGS];

    template<typename T, typename... Args>
    Invoker(const T& first, Args... rest) : Invoker(rest...) {
        assert(nArgs < MAX_INVOKE_ARGS);
        assert(!(std::is_pointer_v<T>));
        if (sizeof(T) <= 8) {
            pArgType[nArgs] = EData;
            *(T*)pArgs[nArgs].data = first;
        } else {
            pArgType[nArgs] = EDataPointer;
            pArgs[nArgs].ptr = (void*)&first;
        }
        pArgSizes[nArgs++] = sizeof(T);
    }

    template<typename... Args>
    Invoker(ace_buffer_t first, Args... rest) : Invoker(rest...) {
        assert(nArgs < MAX_INVOKE_ARGS);
        pArgSizes[nArgs] = 0;
        pArgType[nArgs] = EBuffer;
        pArgs[nArgs++].ptr = first;
    }

    Invoker() : nArgs(0) {}

    ace_error_t invoke(ace_device_t device, ace_kernel_t kernel, ace_dtype_t dtype, size_t n) {
        /* 递归构造会逆序收集参数，这里恢复为调用时的顺序 */
        for (int i = 0; i < nArgs / 2; i++) {
            int j = nArgs - 1 - i;
            int ts = pArgSizes[i]; pArgSizes[i] = pArgSizes[j]; pArgSizes[j] = ts;
            EInvokeArgType tt = pArgType[i]; pArgType[i] = pArgType[j]; pArgType[j] = tt;
            auto tmp = pArgs[i]; pArgs[i] = pArgs[j]; pArgs[j] = tmp;
        }
        void* _args[MAX_INVOKE_ARGS];
        for (int i = 0; i < nArgs; i++) {
            switch(pArgType[i]) {
                case EBuffer:
                    _args[i] = pArgs[i].ptr;
                    break;
                case EData:
                    _args[i] = (void*)pArgs[i].data;
                    break;
                case EDataPointer:
                    _args[i] = pArgs[i].ptr;
                    break;
                default:
                    assert(false && "Invalid argument type");
                    _args[i] = nullptr;
                    break;
            }
        }
        return ace_kernel_invoke(device, kernel, dtype, n, _args, pArgSizes, nArgs);
    }
};

} /* namespace detail */

} /* namespace ace */

    /* ACE_INVOKE: C++ 类型安全宏 */
    #define ACE_INVOKE(dev, kernel_name, dtype, n, ...) \
        ace::detail::Invoker(__VA_ARGS__).invoke(dev, _ace_get_##kernel_name(), dtype, n)

#else
    /* ============================================================================
     * C 语言版本的 ACE_INVOKE - 使用复合字面量简化实现
     * 支持最多 16 个参数，支持 buffer 和标量
     * ============================================================================ */

    /* 参数计数（支持 1-16 个参数） */
    #define _ACE_NARGS(...) _ACE_NARGS_(__VA_ARGS__,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0)
    #define _ACE_NARGS_(_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,_11,_12,_13,_14,_15,_16,N,...) N

    /* 参数类型识别：buffer 传指针，标量传地址 */
    #define _ACE_AP(a) _Generic((a), struct ace_buffer_*: (void*)(a), default: (void*)&(a))
    #define _ACE_AS(a) _Generic((a), struct ace_buffer_*: 0, default: sizeof(a))

    /* 参数指针展开（A 系列） */
    #define _ACE_A1(a1) _ACE_AP(a1)
    #define _ACE_A2(a1,a2) _ACE_A1(a1),_ACE_AP(a2)
    #define _ACE_A3(a1,a2,a3) _ACE_A2(a1,a2),_ACE_AP(a3)
    #define _ACE_A4(a1,a2,a3,a4) _ACE_A3(a1,a2,a3),_ACE_AP(a4)
    #define _ACE_A5(a1,a2,a3,a4,a5) _ACE_A4(a1,a2,a3,a4),_ACE_AP(a5)
    #define _ACE_A6(a1,a2,a3,a4,a5,a6) _ACE_A5(a1,a2,a3,a4,a5),_ACE_AP(a6)
    #define _ACE_A7(a1,a2,a3,a4,a5,a6,a7) _ACE_A6(a1,a2,a3,a4,a5,a6),_ACE_AP(a7)
    #define _ACE_A8(a1,a2,a3,a4,a5,a6,a7,a8) _ACE_A7(a1,a2,a3,a4,a5,a6,a7),_ACE_AP(a8)
    #define _ACE_A9(a1,a2,a3,a4,a5,a6,a7,a8,a9) _ACE_A8(a1,a2,a3,a4,a5,a6,a7,a8),_ACE_AP(a9)
    #define _ACE_A10(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10) _ACE_A9(a1,a2,a3,a4,a5,a6,a7,a8,a9),_ACE_AP(a10)
    #define _ACE_A11(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11) _ACE_A10(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10),_ACE_AP(a11)
    #define _ACE_A12(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12) _ACE_A11(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11),_ACE_AP(a12)
    #define _ACE_A13(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13) _ACE_A12(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12),_ACE_AP(a13)
    #define _ACE_A14(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14) _ACE_A13(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13),_ACE_AP(a14)
    #define _ACE_A15(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) _ACE_A14(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14),_ACE_AP(a15)
    #define _ACE_A16(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16) _ACE_A15(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15),_ACE_AP(a16)

    /* 参数大小展开（Z 系列） */
    #define _ACE_Z1(a1) _ACE_AS(a1)
    #define _ACE_Z2(a1,a2) _ACE_Z1(a1),_ACE_AS(a2)
    #define _ACE_Z3(a1,a2,a3) _ACE_Z2(a1,a2),_ACE_AS(a3)
    #define _ACE_Z4(a1,a2,a3,a4) _ACE_Z3(a1,a2,a3),_ACE_AS(a4)
    #define _ACE_Z5(a1,a2,a3,a4,a5) _ACE_Z4(a1,a2,a3,a4),_ACE_AS(a5)
    #define _ACE_Z6(a1,a2,a3,a4,a5,a6) _ACE_Z5(a1,a2,a3,a4,a5),_ACE_AS(a6)
    #define _ACE_Z7(a1,a2,a3,a4,a5,a6,a7) _ACE_Z6(a1,a2,a3,a4,a5,a6),_ACE_AS(a7)
    #define _ACE_Z8(a1,a2,a3,a4,a5,a6,a7,a8) _ACE_Z7(a1,a2,a3,a4,a5,a6,a7),_ACE_AS(a8)
    #define _ACE_Z9(a1,a2,a3,a4,a5,a6,a7,a8,a9) _ACE_Z8(a1,a2,a3,a4,a5,a6,a7,a8),_ACE_AS(a9)
    #define _ACE_Z10(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10) _ACE_Z9(a1,a2,a3,a4,a5,a6,a7,a8,a9),_ACE_AS(a10)
    #define _ACE_Z11(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11) _ACE_Z10(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10),_ACE_AS(a11)
    #define _ACE_Z12(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12) _ACE_Z11(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11),_ACE_AS(a12)
    #define _ACE_Z13(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13) _ACE_Z12(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12),_ACE_AS(a13)
    #define _ACE_Z14(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14) _ACE_Z13(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13),_ACE_AS(a14)
    #define _ACE_Z15(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) _ACE_Z14(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14),_ACE_AS(a15)
    #define _ACE_Z16(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16) _ACE_Z15(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15),_ACE_AS(a16)

    /* 选择器：根据参数数量选择对应的展开宏 */
    #define _ACE_SEL(_16,_15,_14,_13,_12,_11,_10,_9,_8,_7,_6,_5,_4,_3,_2,_1,NAME,...) NAME
    #define _ACE_ARGS(...) _ACE_SEL(__VA_ARGS__,_ACE_A16,_ACE_A15,_ACE_A14,_ACE_A13,_ACE_A12,_ACE_A11,_ACE_A10,_ACE_A9,_ACE_A8,_ACE_A7,_ACE_A6,_ACE_A5,_ACE_A4,_ACE_A3,_ACE_A2,_ACE_A1)(__VA_ARGS__)
    #define _ACE_SIZES(...) _ACE_SEL(__VA_ARGS__,_ACE_Z16,_ACE_Z15,_ACE_Z14,_ACE_Z13,_ACE_Z12,_ACE_Z11,_ACE_Z10,_ACE_Z9,_ACE_Z8,_ACE_Z7,_ACE_Z6,_ACE_Z5,_ACE_Z4,_ACE_Z3,_ACE_Z2,_ACE_Z1)(__VA_ARGS__)

    /* ACE_INVOKE: 使用复合字面量，简洁高效
     * 注意：标量参数必须是左值（变量），不能是字面量或表达式
     */
    #define ACE_INVOKE(dev, kernel_name, dtype, n, ...) \
        ace_kernel_invoke(dev, _ace_get_##kernel_name(), dtype, n, \
            (void*[]){ _ACE_ARGS(__VA_ARGS__) }, \
            (int[]){ _ACE_SIZES(__VA_ARGS__) }, \
            _ACE_NARGS(__VA_ARGS__))
#endif

#endif /* ACE_H */
