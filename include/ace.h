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
 *   int types[] = {ACE_VAL, ACE_BUF, ACE_BUF, ACE_BUF};
 *   ace_kernel_invoke(dev, k_vec_add, ACE_DTYPE_FLOAT32, N, args, types, 4);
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

/* ============================================================================
 * CPU 原子原语的底层实现（内部使用，不属于公共 API）
 *
 * 重要：CPU 后端在 OpenMP 并行路径下会有多个线程同时执行同一内核，因此
 * _ACE_CPU_KERNEL_MEMBERS 中的原子操作必须是真正的原子操作，否则会产生
 * 数据竞争（丢失更新）。这里使用编译器内建实现：
 *   - GCC/Clang：__atomic 内建；浮点通过整数位模式别名 + CAS 循环实现
 *     （__atomic 内建不接受浮点指针）。
 *   - MSVC：Interlocked 内建；浮点通过位模式 CAS 循环实现。
 * ============================================================================ */
#if defined(_MSC_VER)
  #include <intrin.h>
#endif

namespace ace_cpu_atomic {

#if defined(_MSC_VER)
  static inline int add(int* p, int v) {
      return (int)_InterlockedExchangeAdd((volatile long*)p, (long)v);
  }
  static inline long long add(long long* p, long long v) {
      return _InterlockedExchangeAdd64(p, v);
  }
  static inline float add(float* p, float v) {
      volatile long* ip = (volatile long*)p;
      long old = _InterlockedCompareExchange(ip, 0, 0), desired;
      float fo, fn;
      for (;;) {
          std::memcpy(&fo, &old, sizeof(float));
          fn = fo + v;
          std::memcpy(&desired, &fn, sizeof(float));
          long prev = _InterlockedCompareExchange(ip, desired, old);
          if (prev == old) return fo;
          old = prev;
      }
  }
  static inline double add(double* p, double v) {
      volatile __int64* ip = (volatile __int64*)p;
      __int64 old = _InterlockedCompareExchange64(ip, 0, 0), desired;
      double fo, fn;
      for (;;) {
          std::memcpy(&fo, &old, sizeof(double));
          fn = fo + v;
          std::memcpy(&desired, &fn, sizeof(double));
          __int64 prev = _InterlockedCompareExchange64(ip, desired, old);
          if (prev == old) return fo;
          old = prev;
      }
  }
  static inline int cas(int* p, int expected, int val) {
      return (int)_InterlockedCompareExchange((volatile long*)p, (long)val, (long)expected);
  }
  static inline int xchg(int* p, int v) {
      return (int)_InterlockedExchange((volatile long*)p, (long)v);
  }
  static inline int band(int* p, int v) {
      return (int)_InterlockedAnd((volatile long*)p, (long)v);
  }
  static inline int bor(int* p, int v) {
      return (int)_InterlockedOr((volatile long*)p, (long)v);
  }
  static inline int bxor(int* p, int v) {
      return (int)_InterlockedXor((volatile long*)p, (long)v);
  }
  static inline int maximum(int* p, int v) {
      int old = _InterlockedCompareExchange((volatile long*)p, 0, 0);
      while (v > old) {
          int prev = _InterlockedCompareExchange((volatile long*)p, (long)v, (long)old);
          if (prev == old) break;
          old = prev;
      }
      return old;
  }
  static inline int minimum(int* p, int v) {
      int old = _InterlockedCompareExchange((volatile long*)p, 0, 0);
      while (v < old) {
          int prev = _InterlockedCompareExchange((volatile long*)p, (long)v, (long)old);
          if (prev == old) break;
          old = prev;
      }
      return old;
  }

#else /* GCC / Clang */

  static inline int add(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
  static inline long long add(long long* p, long long v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
  static inline float add(float* p, float v) {
      uint32_t* ip = reinterpret_cast<uint32_t*>(p);
      uint32_t old = __atomic_load_n(ip, __ATOMIC_SEQ_CST), desired;
      float fo, fn;
      do {
          std::memcpy(&fo, &old, sizeof(float));
          fn = fo + v;
          std::memcpy(&desired, &fn, sizeof(float));
      } while (!__atomic_compare_exchange_n(ip, &old, desired, false,
                                            __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
      return fo;
  }
  static inline double add(double* p, double v) {
      uint64_t* ip = reinterpret_cast<uint64_t*>(p);
      uint64_t old = __atomic_load_n(ip, __ATOMIC_SEQ_CST), desired;
      double fo, fn;
      do {
          std::memcpy(&fo, &old, sizeof(double));
          fn = fo + v;
          std::memcpy(&desired, &fn, sizeof(double));
      } while (!__atomic_compare_exchange_n(ip, &old, desired, false,
                                            __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
      return fo;
  }
  static inline int maximum(int* p, int v) {
      int old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
      while (v > old) {
          if (__atomic_compare_exchange_n(p, &old, v, false,
                                          __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) break;
      }
      return old;
  }
  static inline int minimum(int* p, int v) {
      int old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
      while (v < old) {
          if (__atomic_compare_exchange_n(p, &old, v, false,
                                          __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) break;
      }
      return old;
  }
  static inline int cas(int* p, int expected, int val) {
      int old = expected;
      __atomic_compare_exchange_n(p, &old, val, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
      return old; /* 成功时等于 expected，失败时为当前值 —— 均为“旧值”，符合 atomicCAS 语义 */
  }
  static inline int xchg(int* p, int v) { return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST); }
  static inline int band(int* p, int v) { return __atomic_fetch_and(p, v, __ATOMIC_SEQ_CST); }
  static inline int bor(int* p, int v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
  static inline int bxor(int* p, int v) { return __atomic_fetch_xor(p, v, __ATOMIC_SEQ_CST); }

#endif

static inline int inc(int* p) { return add(p, 1); }
static inline int dec(int* p) { return add(p, -1); }

} /* namespace ace_cpu_atomic */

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
 * AI 数据类型转换辅助函数
 * ============================================================================ */

/* FP16 (float16) 转换辅助函数 */
typedef uint16_t ace_float16_t;

static inline ace_float16_t float_to_float16(float f) {
    union { float f; uint32_t u; } u = {f};
    uint32_t sign = (u.u >> 16) & 0x8000;
    int32_t exp = ((u.u >> 23) & 0xff) - 127 + 15;
    uint32_t frac = (u.u >> 13) & 0x3ff;

    if (exp <= 0) return (ace_float16_t)sign;
    if (exp >= 31) return (ace_float16_t)(sign | 0x7c00);
    return (ace_float16_t)(sign | (exp << 10) | frac);
}

static inline float float16_to_float(ace_float16_t h) {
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

static inline ace_bfloat16_t float_to_bfloat16(float f) {
    union { float f; uint32_t u; } u = {f};
    return (ace_bfloat16_t)(u.u >> 16);
}

static inline float bfloat16_to_float(ace_bfloat16_t h) {
    union { float f; uint32_t u; } u;
    u.u = (uint32_t)h << 16;
    return u.f;
}

/* ============================================================================
 * 设备属性
 * ============================================================================ */

typedef struct {
    ace_device_type_t type;
    char name[256];
    char vendor[128];
    size_t total_memory;
    size_t max_threads;
    int compute_units;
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
};

typedef struct ace_launch_config_ ace_launch_config_t;

/* ============================================================================
 * 每内核编译配置（JIT 特化 + 缓存键）
 * ============================================================================ */

/**
 * 编译配置：影响 JIT 编译的内核特化参数。
 * 不同配置生成不同编译产物，缓存键包含全部字段（见后端 kernel cache）。
 * 默认全部为 0/false，等价于基线编译行为。
 */
typedef struct ace_compile_config_ {
    int tile_size;    /* 分块大小（tile 特化；0=默认） */
    int unroll;       /* 循环展开因子（0=编译器默认） */
    int fast_math;    /* 1=启用 fast-math（快速倒数/FTZ 等） */
    unsigned flags;   /* 后端扩展位（预留：Tensor Core/rocWMMA 等） */
} ace_compile_config_t;

/* 编译配置辅助：返回全默认配置 */
static inline ace_compile_config_t ace_compile_default(void) {
    ace_compile_config_t c = {0, 0, 0, 0u};
    return c;
}

/* 调度配置辅助函数 */
static inline ace_launch_config_t ace_launch_1d(size_t n, size_t block) {
    ace_launch_config_t cfg = { 
        .grid = {(n + block - 1) / block, 1, 1}, 
        .block = {block, 1, 1},
        .shared_mem = 0
    };
    return cfg;
}

static inline ace_launch_config_t ace_launch_2d(size_t nx, size_t ny, size_t bx, size_t by) {
    ace_launch_config_t cfg = { 
        .grid = {(nx + bx - 1) / bx, (ny + by - 1) / by, 1},
        .block = {bx, by, 1},
        .shared_mem = 0
    };
    return cfg;
}

static inline ace_launch_config_t ace_launch_3d(size_t nx, size_t ny, size_t nz,
                                                  size_t bx, size_t by, size_t bz) {
    ace_launch_config_t cfg = { 
        .grid = {(nx + bx - 1) / bx, (ny + by - 1) / by, (nz + bz - 1) / bz},
        .block = {bx, by, bz},
        .shared_mem = 0
    };
    return cfg;
}

/* Tiled GEMM 语义原语 k_gemm_tile 的块几何参数（五端一致）：
 * 输出块 64x64，K 分块 16，工作组 16x16=256 线程（每线程 4x4 寄存器块）。 */
#define ACE_GEMM_TILE_M 64
#define ACE_GEMM_TILE_N 64
#define ACE_GEMM_TILE_K 16

/* 计算 k_gemm_tile 内核的启动配置：C[M,N] 按 64x64 块切分。 */
static inline ace_launch_config_t ace_launch_gemm(int M, int N) {
    ace_launch_config_t cfg = {
        .grid = {(size_t)((N + ACE_GEMM_TILE_N - 1) / ACE_GEMM_TILE_N),
                 (size_t)((M + ACE_GEMM_TILE_M - 1) / ACE_GEMM_TILE_M), 1},
        .block = {16, 16, 1},
        .shared_mem = 0
    };
    return cfg;
}

/* 量化 GEMV 语义原语 k_gemv_q8 的块大小与启动配置：每个 block 计算一行输出。 */
#define ACE_GEMV_Q8_BLOCK 256
static inline ace_launch_config_t ace_launch_gemv_q8(int N) {
    ace_launch_config_t cfg = {
        .grid = {(size_t)N, 1, 1},
        .block = {ACE_GEMV_Q8_BLOCK, 1, 1},
        .shared_mem = 0
    };
    return cfg;
}

/* 量化 GEMV 语义原语 k_gemv_q4k 的块大小与启动配置：每个 block 计算一行输出。
 * Q4_K 每个 256 元素块占 144 字节（36 个 unsigned int），布局与 GGUF Q4_K 一致。 */
typedef enum {
    ACE_QUANT_Q8_PACKED = 0,  /* 打包 int8 权重 + 每 32 元素 float 缩放（k_gemv_q8 布局） */
    ACE_QUANT_Q4_K = 1        /* GGUF Q4_K 原始块（144 字节 / 256 元素） */
} ace_quant_format_t;

#define ACE_GEMV_Q4K_BLOCK 256
static inline ace_launch_config_t ace_launch_gemv_q4k(int N) {
    ace_launch_config_t cfg = {
        .grid = {(size_t)N, 1, 1},
        .block = {ACE_GEMV_Q4K_BLOCK, 1, 1},
        .shared_mem = 0
    };
    return cfg;
}

/* 简化宏 */
#define ACE_1D(n) ace_launch_1d(n, 256)
#define ACE_1D_BLOCK(n, b) ace_launch_1d(n, b)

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
    inline static thread_local void* _ace_shared_base = nullptr; \
    inline static thread_local size_t _ace_shared_offset = 0; \
    inline static thread_local size_t _ace_shared_capacity = 0; \
    static void* _ace_shared_alloc(size_t bytes) { \
        size_t aligned = (_ace_shared_offset + 15u) & ~(size_t)15u; \
        if (!_ace_shared_base || aligned > _ace_shared_capacity || \
            bytes > _ace_shared_capacity - aligned) return nullptr; \
        void* p = static_cast<unsigned char*>(_ace_shared_base) + aligned; \
        _ace_shared_offset = aligned + bytes; \
        return p; \
    } \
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
    static float kexp(float x) { return std::exp(x); } \
    static float ksqrt(float x) { return std::sqrt(x); } \
    static float krsqrt(float x) { return 1.0f / std::sqrt(x); } \
    static float ktanh(float x) { return std::tanh(x); } \
    static float klog(float x) { return std::log(x); } \
    static float kpow(float x, float y) { return std::pow(x, y); } \
    static float kabs(float x) { return std::fabs(x); } \
    static float kmax(float a, float b) { return a > b ? a : b; } \
    static float kmin(float a, float b) { return a < b ? a : b; } \
    /* ---- 原子操作（CPU 真并发语义：OpenMP 并行路径下线程安全） ---- */ \
    static int atomic_add(int* p, int v) { return ace_cpu_atomic::add(p, v); } \
    static long long atomic_add(long long* p, long long v) { return ace_cpu_atomic::add(p, v); } \
    static float atomic_add(float* p, float v) { return ace_cpu_atomic::add(p, v); } \
    static double atomic_add(double* p, double v) { return ace_cpu_atomic::add(p, v); } \
    static int atomic_max(int* p, int v) { return ace_cpu_atomic::maximum(p, v); } \
    static int atomic_min(int* p, int v) { return ace_cpu_atomic::minimum(p, v); } \
    static int atomic_cas(int* p, int expected, int val) { return ace_cpu_atomic::cas(p, expected, val); } \
    static int atomic_xchg(int* p, int v) { return ace_cpu_atomic::xchg(p, v); } \
    static int atomic_inc(int* p) { return ace_cpu_atomic::inc(p); } \
    static int atomic_dec(int* p) { return ace_cpu_atomic::dec(p); } \
    static int atomic_or(int* p, int v) { return ace_cpu_atomic::bor(p, v); } \
    static int atomic_and(int* p, int v) { return ace_cpu_atomic::band(p, v); } \
    static int atomic_xor(int* p, int v) { return ace_cpu_atomic::bxor(p, v); } \
    /* ---- warp/subgroup 原语（CPU 语义：单线程模拟，shuffle 返回自身，ballot 仅本 lane 位） ---- */ \
    static int k_wave_size() { return 1; } \
    static int k_wave_active_mask() { return 1; } \
    template<typename X> static X k_shuffle(X v, int lane) { (void)lane; return v; } \
    template<typename X> static X k_shuffle_up(X v, int delta) { (void)delta; return v; } \
    template<typename X> static X k_shuffle_down(X v, int delta) { (void)delta; return v; } \
    template<typename X> static X k_shuffle_xor(X v, int mask) { (void)mask; return v; } \
    static unsigned int k_ballot(bool pred) { return pred ? 1u : 0u; } \
    /* ---- 向量访存辅助（CPU 参考语义：连续 4 分量块访问） ---- */ \
    template<typename X> static X k_vsum4(X* p, int i) { \
        int b = i * 4; return p[b] + p[b+1] + p[b+2] + p[b+3]; } \
    template<typename X> static X k_vdot4(X* p, int i, X a, X b, X c, X d) { \
        int o = i * 4; return p[o]*a + p[o+1]*b + p[o+2]*c + p[o+3]*d; } \
    template<typename X> static void k_vfill4(X* p, int i, X v) { \
        int o = i * 4; p[o] = v; p[o+1] = v; p[o+2] = v; p[o+3] = v; } \
    /* ---- 块级语义化归约（五端统一；结果写入 work[0]，对所有线程可见） ---- \
     * 使用端只需 ACE_SHARED(T, work, N) 声明工作区（N >= BSIZE）后调用本函数。 \
     * 内部用共享内存 + 屏障完成树形归约，使用端不接触 shuffle/barrier 机制。 */ \
    template<typename X> void k_reduce_sum(X v, X* work) { \
        work[LID] = v; BARRIER(); \
        for (int _n = BSIZE; _n > 1; ) { int _h = (_n + 1) >> 1; \
            if (LID < _h && LID + _h < _n) work[LID] = work[LID] + work[LID + _h]; \
            BARRIER(); _n = _h; \
        } \
    } \
    template<typename X> void k_reduce_max(X v, X* work) { \
        work[LID] = v; BARRIER(); \
        for (int _n = BSIZE; _n > 1; ) { int _h = (_n + 1) >> 1; \
            if (LID < _h && LID + _h < _n && work[LID] < work[LID + _h]) work[LID] = work[LID + _h]; \
            BARRIER(); _n = _h; \
        } \
    } \
    template<typename X> void k_reduce_min(X v, X* work) { \
        work[LID] = v; BARRIER(); \
        for (int _n = BSIZE; _n > 1; ) { int _h = (_n + 1) >> 1; \
            if (LID < _h && LID + _h < _n && work[LID + _h] < work[LID]) work[LID] = work[LID + _h]; \
            BARRIER(); _n = _h; \
        } \
    } \
    /* ---- 块级语义化前缀扫描（inclusive scan，五端统一） ---- \
     * k_prefix_scan(v, work)：结束后 work[LID] = v[0] op v[1] op ... op v[LID]。 \
     * 使用端需 ACE_SHARED(T, work, BSIZE) 提供工作区（N >= BSIZE）。 \
     * Hillis-Steele 并行扫描，对任意 block size 正确；使用端不接触 barrier 机制。 \
     * 每步 in-place：work[LID] += work[LID-offset]，步后一个屏障分隔。 */ \
    template<typename X> void k_prefix_scan(X v, X* work) { \
        work[LID] = v; BARRIER(); \
        for (int _o = 1; _o < BSIZE; _o <<= 1) { \
            X _t = (LID >= _o) ? work[LID - _o] : X(0); \
            BARRIER(); \
            if (LID >= _o) work[LID] = work[LID] + _t; \
            BARRIER(); \
        } \
    } \
    /* ---- 可移植 tiled GEMM 语义原语（五端统一） ---- \
     * k_gemm_tile(A, B, C, M, N, K, lda, ldb, ldc, tb)： \
     * 工作组整体计算一个 64x64 输出块（grid.x 为 N 块、grid.y 为 M 块）。 \
     * 块内 256 线程（16x16），每线程 4x4 寄存器块，K 方向 16 宽共享内存分块； \
     * 线程块内坐标交错布局以降低共享内存 bank 冲突。 \
     * 内部 FP32 累加，写回时转成 T。tb!=0 时 B 为 [N,K]（即 B^T）。 \
     * 使用端无需区分后端。 */ \
    void k_gemm_tile(const T* _acegA, const T* _acegB, T* _acegC, \
                     int _acegM, int _acegN, int _acegK, \
                     int _acegLda, int _acegLdb, int _acegLdc, int _acegTb) { \
        T* _acegAs = static_cast<T*>(_ace_shared_alloc(sizeof(T) * (size_t)(64 * 17))); \
        T* _acegBs = static_cast<T*>(_ace_shared_alloc(sizeof(T) * (size_t)(16 * 65))); \
        if (!_acegAs || !_acegBs) return; \
        int _acegTx = LID & 15, _acegTy = LID >> 4; \
        int _acegBm = BID_Y * 64, _acegBn = BID_X * 64; \
        float _acegAcc[4][4]; \
        for (int _acegi = 0; _acegi < 4; _acegi++) \
            for (int _acegj = 0; _acegj < 4; _acegj++) _acegAcc[_acegi][_acegj] = 0.0f; \
        for (int _acegk0 = 0; _acegk0 < _acegK; _acegk0 += 16) { \
            for (int _acege = 0; _acege < 4; _acege++) { \
                int _acegix = LID + _acege * 256; \
                int _acegr = _acegix >> 4, _acegc = _acegix & 15; \
                int _aceggm = _acegBm + _acegr, _aceggk = _acegk0 + _acegc; \
                _acegAs[_acegr * 17 + _acegc] = \
                    (_aceggm < _acegM && _aceggk < _acegK) \
                        ? _acegA[_aceggm * _acegLda + _aceggk] : K_ZERO; \
            } \
            if (_acegTb) { \
                for (int _acege = 0; _acege < 4; _acege++) { \
                    int _acegix = LID + _acege * 256; \
                    int _acegcn = _acegix >> 4, _acegrk = _acegix & 15; \
                    int _aceggk = _acegk0 + _acegrk, _aceggn = _acegBn + _acegcn; \
                    T _acegv = K_ZERO; \
                    if (_aceggk < _acegK && _aceggn < _acegN) \
                        _acegv = _acegB[_aceggn * _acegLdb + _aceggk]; \
                    _acegBs[_acegrk * 65 + _acegcn] = _acegv; \
                } \
            } else { \
                for (int _acege = 0; _acege < 4; _acege++) { \
                    int _acegix = LID + _acege * 256; \
                    int _acegrk = _acegix >> 6, _acegcn = _acegix & 63; \
                    int _aceggk = _acegk0 + _acegrk, _aceggn = _acegBn + _acegcn; \
                    T _acegv = K_ZERO; \
                    if (_aceggk < _acegK && _aceggn < _acegN) \
                        _acegv = _acegB[_aceggk * _acegLdb + _aceggn]; \
                    _acegBs[_acegrk * 65 + _acegcn] = _acegv; \
                } \
            } \
            BARRIER(); \
            for (int _acegkk = 0; _acegkk < 16; _acegkk++) { \
                float _acega[4], _acegb[4]; \
                for (int _acegi = 0; _acegi < 4; _acegi++) \
                    _acega[_acegi] = k_to_float(_acegAs[(_acegTy * 4 + _acegi) * 17 + _acegkk]); \
                for (int _acegj = 0; _acegj < 4; _acegj++) \
                    _acegb[_acegj] = k_to_float(_acegBs[_acegkk * 65 + (_acegTx * 4 + _acegj)]); \
                for (int _acegi = 0; _acegi < 4; _acegi++) \
                    for (int _acegj = 0; _acegj < 4; _acegj++) \
                        _acegAcc[_acegi][_acegj] += _acega[_acegi] * _acegb[_acegj]; \
            } \
            BARRIER(); \
        } \
        for (int _acegi = 0; _acegi < 4; _acegi++) \
            for (int _acegj = 0; _acegj < 4; _acegj++) { \
                int _aceggm = _acegBm + _acegTy * 4 + _acegi; \
                int _aceggn = _acegBn + _acegTx * 4 + _acegj; \
                if (_aceggm < _acegM && _aceggn < _acegN) \
                    _acegC[_aceggm * _acegLdc + _aceggn] = k_from_float(_acegAcc[_acegi][_acegj]); \
            } \
    } \
    /* ---- 量化 Q8 GEMV 语义原语（五端统一） ---- \
     * k_gemv_q8(x, wq, sc, y, N, K, work)： \
     * 每 block 计算一行输出；wq 为按 uint 打包的 4 个有符号 int8（低字节在前）， \
     * 行步长 kw=(K+3)/4；sc 为每 32 个 K 元素一个 float 缩放，行步长 scw=(K+31)/32； \
     * work 为至少 256 个 float 的块内归约工作区。 */ \
    void k_gemv_q8(const T* _acegX, const unsigned int* _acegWq, const float* _acegSc, \
                   T* _acegY, int _acegN, int _acegK, float* _acegWork) { \
        int _acegRow = BID_X; \
        if (_acegRow >= _acegN) return; \
        int _acegKw = (_acegK + 3) >> 2; \
        int _acegScw = (_acegK + 31) >> 5; \
        float _acegSum = 0.0f; \
        for (int _acegk = LID; _acegk < _acegK; _acegk += BSIZE) { \
            unsigned int _acegw = _acegWq[_acegRow * _acegKw + (_acegk >> 2)]; \
            int _acegq = (int)((_acegw >> ((_acegk & 3) * 8)) & 0xFFu); \
            if (_acegq >= 128) _acegq -= 256; \
            float _acegsc = _acegSc[_acegRow * _acegScw + (_acegk >> 5)]; \
            _acegSum += k_to_float(_acegX[_acegk]) * (float)_acegq * _acegsc; \
        } \
        k_reduce_sum(_acegSum, _acegWork); \
        if (LID == 0) _acegY[_acegRow] = k_from_float(_acegWork[0]); \
    } \
    /* ---- 量化 Q4_K GEMV 语义原语（五端统一） ---- \
     * k_gemv_q4k(x, wq, y, N, K, work)： \
     * wq 为 GGUF Q4_K 原始权重块（每 256 元素 144 字节 = 36 个 unsigned int， \
     * 小端），行块数 nb=(K+255)/256；K 非 256 倍数时末尾元素忽略。 \
     * work 为至少 256 个 float 的块内归约工作区。 */ \
    void k_gemv_q4k(const T* _acegX, const unsigned int* _acegWq, \
                    T* _acegY, int _acegN, int _acegK, float* _acegWork) { \
        int _acegRow = BID_X; \
        if (_acegRow >= _acegN) return; \
        int _acegNb = (_acegK + 255) >> 8; \
        float _acegSum = 0.0f; \
        for (int _acegk = LID; _acegk < _acegK; _acegk += BSIZE) { \
            int _acegB = _acegk >> 8; \
            int _acegKk = _acegk & 255; \
            int _acegBase = (_acegRow * _acegNb + _acegB) * 36; \
            auto _acegByte = [&](int _off) -> int { \
                return (int)((_acegWq[_acegBase + (_off >> 2)] >> ((_off & 3) * 8)) & 255u); \
            }; \
            int _acegJ = _acegKk >> 5; \
            int _acegSc, _acegMn; \
            if (_acegJ < 4) { \
                _acegSc = _acegByte(4 + _acegJ) & 63; \
                _acegMn = _acegByte(8 + _acegJ) & 63; \
            } else { \
                _acegSc = (_acegByte(8 + _acegJ) & 15) | ((_acegByte(_acegJ) >> 6) << 4); \
                _acegMn = (_acegByte(8 + _acegJ) >> 4) | ((_acegByte(4 + _acegJ) >> 6) << 4); \
            } \
            int _acegG = _acegKk >> 6; \
            int _acegL = _acegKk & 31; \
            int _acegQ = _acegByte(16 + 32 * _acegG + _acegL); \
            _acegQ = (_acegJ & 1) ? (_acegQ >> 4) : (_acegQ & 15); \
            unsigned int _acegDb = (unsigned int)(_acegByte(0) | (_acegByte(1) << 8)); \
            unsigned int _acegMb = (unsigned int)(_acegByte(2) | (_acegByte(3) << 8)); \
            float _acegD = float16_to_float((ace_float16_t)_acegDb); \
            float _acegDm = float16_to_float((ace_float16_t)_acegMb); \
            float _acegWgt = _acegD * (float)_acegSc * (float)_acegQ - _acegDm * (float)_acegMn; \
            _acegSum += k_to_float(_acegX[_acegk]) * _acegWgt; \
        } \
        k_reduce_sum(_acegSum, _acegWork); \
        if (LID == 0) _acegY[_acegRow] = k_from_float(_acegWork[0]); \
    } \
    /* ---- 统一量化 GEMV 入口：k_gemv_quant(x, w, fmt, y, N, K, work) ---- */ \
    void k_gemv_quant(const T* _acegX, const unsigned int* _acegW, int _acegFmt, \
                      T* _acegY, int _acegN, int _acegK, float* _acegWork) { \
        if (_acegFmt == ACE_QUANT_Q4_K) { \
            k_gemv_q4k(_acegX, _acegW, _acegY, _acegN, _acegK, _acegWork); \
        } \
    }

#define ACE_SHARED(type, name, count) \
    type* name = static_cast<type*>(_ace_shared_alloc(sizeof(type) * (size_t)(count)))

#define ACE_KERNEL(name, code) \
    static ace_kernel_t k_##name = NULL; \
    static const char* _ace_src_##name = #code; \
    template <typename T> \
    struct _AceKernel_##name { \
        _ACE_CPU_KERNEL_MEMBERS \
        code \
    }; \
    template <typename T> \
    static void _ace_cpu_thread_##name(void* ctx, void** args, const ace_cpu_thread_info_t* info) { \
        _AceKernel_##name<T>* obj = static_cast<_AceKernel_##name<T>*>(ctx); \
        obj->GID = info->gid; obj->GID_X = info->gid_x; obj->GID_Y = info->gid_y; obj->GID_Z = info->gid_z; \
        obj->LID = info->lid; obj->LID_X = info->lid_x; obj->LID_Y = info->lid_y; obj->LID_Z = info->lid_z; \
        obj->BID = info->bid; obj->BID_X = info->bid_x; obj->BID_Y = info->bid_y; obj->BID_Z = info->bid_z; \
        obj->BSIZE = info->bsize; obj->BSIZE_X = info->bsize_x; obj->BSIZE_Y = info->bsize_y; obj->BSIZE_Z = info->bsize_z; \
        obj->NBLOCKS = info->nblocks; obj->GRID_X = info->grid_x; obj->GRID_Y = info->grid_y; obj->GRID_Z = info->grid_z; \
        obj->_ace_shared_base = info->shared_mem; obj->_ace_shared_offset = 0; \
        obj->_ace_shared_capacity = info->shared_mem_size; \
        ace::cpu_call_member(obj, &_AceKernel_##name<T>::name, args); \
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

#else

#define ACE_KERNEL(name, code) \
    static ace_kernel_t k_##name = NULL; \
    static const char* _ace_src_##name = #code; \
    static ace_kernel_t _ace_get_##name(void) { \
        if (!k_##name) k_##name = ace_kernel_register(#name, _ace_src_##name); \
        return k_##name; \
    }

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

/* 注册内核 */
ACE_API ace_kernel_t ace_kernel_register(const char* name, const char* src);

/* 注册内核（源码 + CPU 静态入口） */
ACE_API ace_kernel_t ace_kernel_register_cpu(const char* name, const char* src,
                                             ace_cpu_launch_fn_t cpu_launch);

/* 设置内核的 JIT 编译配置（影响各后端编译选项与缓存键）。
 * config 为 NULL 时恢复默认配置。返回 ACE_OK/ACE_ERROR_INVALID。 */
ACE_API ace_error_t ace_kernel_set_config(ace_kernel_t kernel,
                                          const ace_compile_config_t* config);

/* 查询内核当前的编译配置 */
ACE_API ace_error_t ace_kernel_get_config(ace_kernel_t kernel,
                                          ace_compile_config_t* out);

/* 简化的内核调用 - 1D调度，自动异步 */
ACE_API ace_error_t ace_kernel_invoke(ace_device_t dev, ace_kernel_t kernel,
                                       ace_dtype_t dtype, size_t n,
                                       void** args, int* types, int nargs);

/* 高级内核调用 - 支持自定义3D调度 */
ACE_API ace_error_t ace_kernel_launch(ace_device_t dev, ace_kernel_t kernel,
                                       ace_dtype_t dtype, ace_launch_config_t* config,
                                       void** args, int* types, int nargs);

/* ----------------------------------------------------------------------------
 * 同步（可选，buffer_read会自动同步）
 * ---------------------------------------------------------------------------- */

/* 等待设备上所有操作完成 */
ACE_API ace_error_t ace_finish(ace_device_t dev);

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
    fp16(float f) : bits(float_to_float16(f)) {}
    explicit operator float() const { return float16_to_float(bits); }
    explicit operator double() const { return (double)float16_to_float(bits); }
    fp16 operator+(fp16 o) const { return fp16(float16_to_float(bits) + float16_to_float(o.bits)); }
    fp16 operator-(fp16 o) const { return fp16(float16_to_float(bits) - float16_to_float(o.bits)); }
    fp16 operator*(fp16 o) const { return fp16(float16_to_float(bits) * float16_to_float(o.bits)); }
    fp16 operator/(fp16 o) const { return fp16(float16_to_float(bits) / float16_to_float(o.bits)); }
    fp16 operator-() const { return fp16(-float16_to_float(bits)); }
    bool operator<(fp16 o) const { return float16_to_float(bits) < float16_to_float(o.bits); }
    bool operator<=(fp16 o) const { return float16_to_float(bits) <= float16_to_float(o.bits); }
    bool operator>(fp16 o) const { return float16_to_float(bits) > float16_to_float(o.bits); }
    bool operator>=(fp16 o) const { return float16_to_float(bits) >= float16_to_float(o.bits); }
    bool operator==(fp16 o) const { return bits == o.bits; }
    bool operator!=(fp16 o) const { return bits != o.bits; }
};

struct bf16 {
    uint16_t bits;
    bf16() : bits(0) {}
    bf16(float f) : bits(float_to_bfloat16(f)) {}
    explicit operator float() const { return bfloat16_to_float(bits); }
    explicit operator double() const { return (double)bfloat16_to_float(bits); }
    bf16 operator+(bf16 o) const { return bf16(bfloat16_to_float(bits) + bfloat16_to_float(o.bits)); }
    bf16 operator-(bf16 o) const { return bf16(bfloat16_to_float(bits) - bfloat16_to_float(o.bits)); }
    bf16 operator*(bf16 o) const { return bf16(bfloat16_to_float(bits) * bfloat16_to_float(o.bits)); }
    bf16 operator/(bf16 o) const { return bf16(bfloat16_to_float(bits) / bfloat16_to_float(o.bits)); }
    bf16 operator-() const { return bf16(-bfloat16_to_float(bits)); }
    bool operator<(bf16 o) const { return bfloat16_to_float(bits) < bfloat16_to_float(o.bits); }
    bool operator<=(bf16 o) const { return bfloat16_to_float(bits) <= bfloat16_to_float(o.bits); }
    bool operator>(bf16 o) const { return bfloat16_to_float(bits) > bfloat16_to_float(o.bits); }
    bool operator>=(bf16 o) const { return bfloat16_to_float(bits) >= bfloat16_to_float(o.bits); }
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

} /* namespace ace */

    struct KInvoker {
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
        KInvoker(const T& first, Args... rest) : KInvoker(rest...) {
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
        KInvoker(ace_buffer_t first, Args... rest) : KInvoker(rest...) {
            assert(nArgs < MAX_INVOKE_ARGS);
            pArgSizes[nArgs] = 0;
            pArgType[nArgs] = EBuffer;
            pArgs[nArgs++].ptr = first;
        }

        KInvoker() : nArgs(0) {}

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

    /* ACE_INVOKE: C++ 类型安全宏 */
    #define ACE_INVOKE(dev, kernel_name, dtype, n, ...) \
        KInvoker(__VA_ARGS__).invoke(dev, _ace_get_##kernel_name(), dtype, n)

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
