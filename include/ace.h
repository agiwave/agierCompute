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
/* 该后端不提供这项能力（例如 OpenCL/Vulkan 的缓冲区不能做切片、
 * 后端没有异步发射）。与后端内部头里的同名宏取值一致。 */
#define ACE_ERROR_NOT_SUPPORTED -10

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
    /* 量化块格式（权重存储类型；元素大小按块计算，后续可扩展为分子/分母描述） */
    ACE_DTYPE_Q8_PACKED = 10, /* 打包 int8 权重 + 每 32 元素 float 缩放（builtin_gemv 布局） */
    ACE_DTYPE_Q4_K      = 11, /* GGUF Q4_K 原始块（144 字节 / 256 元素） */
    ACE_DTYPE_Q4_0      = 12, /* GGUF Q4_0 块（18 字节 / 32 元素：fp16 d + 4 位） */
    ACE_DTYPE_Q8_0      = 13, /* GGUF Q8_0 块（34 字节 / 32 元素：fp16 d + int8） */
    ACE_DTYPE_Q5_K      = 14, /* GGUF Q5_K 原始块（176 字节 / 256 元素） */
    ACE_DTYPE_Q6_K      = 15, /* GGUF Q6_K 原始块（210 字节 / 256 元素） */
    ACE_DTYPE_IQ4_XS    = 16, /* GGUF IQ4_XS 原始块（136 字节 / 256 元素：fp16 d + 6 位缩放 + 16 项码本的下标） */
} ace_dtype_t;

/* GEMM 激活格式（builtin_gemm / builtin_moe_gemm 的 afmt 参数）。
 * 权重格式由 fmt（ace_dtype_t）描述，激活格式由 afmt 描述，两者正交，
 * 避免为每种组合再新增一个内置内核名。 */
typedef enum {
    ACE_ACT_FMT_T    = 0, /* 激活类型与 dtype 相同（F32/F16/BF16）；xsc 忽略 */
    ACE_ACT_FMT_INT8 = 1, /* int8 量化激活（每 32 K 元素一个 float 缩放，xsc） */
} ace_act_fmt_t;

/* 数据类型打包布局：一个打包块由 bytes 字节表示 elems 个逻辑元素。
 * 普通标量类型 bytes=sizeof(T), elems=1；量化块类型如 Q4_K 为 144 字节 / 256 元素。
 * 总字节数 = ceil(num_elems / elems) * bytes（行/张量步长由调用方另行给出）。 */
typedef struct {
    size_t bytes; /* 每个打包块的字节数 */
    size_t elems; /* 每个打包块包含的逻辑元素数 */
} ace_dtype_pack_t;

static inline ace_dtype_pack_t ace_dtype_pack_info(ace_dtype_t dtype) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32:    return (ace_dtype_pack_t){4, 1};
        case ACE_DTYPE_FLOAT64:    return (ace_dtype_pack_t){8, 1};
        case ACE_DTYPE_INT32:      return (ace_dtype_pack_t){4, 1};
        case ACE_DTYPE_INT64:      return (ace_dtype_pack_t){8, 1};
        case ACE_DTYPE_FLOAT16:    return (ace_dtype_pack_t){2, 1};
        case ACE_DTYPE_BFLOAT16:   return (ace_dtype_pack_t){2, 1};
        case ACE_DTYPE_INT8:       return (ace_dtype_pack_t){1, 1};
        case ACE_DTYPE_UINT8:      return (ace_dtype_pack_t){1, 1};
        case ACE_DTYPE_INT16:      return (ace_dtype_pack_t){2, 1};
        case ACE_DTYPE_BOOL:       return (ace_dtype_pack_t){1, 1};
        /* 打包 int8 权重（32 字节）+ 每 32 元素一个 float 缩放（4 字节） */
        case ACE_DTYPE_Q8_PACKED:  return (ace_dtype_pack_t){36, 32};
        /* GGUF Q4_K 块：144 字节 / 256 元素（4 位量化 + d/dmin/子块 scale） */
        case ACE_DTYPE_Q4_K:       return (ace_dtype_pack_t){144, 256};
        case ACE_DTYPE_Q4_0:       return (ace_dtype_pack_t){18, 32};
        case ACE_DTYPE_Q8_0:       return (ace_dtype_pack_t){34, 32};
        /* GGUF Q5_K：d/dmin(4) + scales(12) + qh(32) + qs(128) = 176 字节 / 256 元素 */
        case ACE_DTYPE_Q5_K:       return (ace_dtype_pack_t){176, 256};
        /* GGUF Q6_K：ql(128) + qh(64) + scales(16) + d(2) = 210 字节 / 256 元素，
         * 按 GGUF 原样（d 在块尾 @208） */
        case ACE_DTYPE_Q6_K:       return (ace_dtype_pack_t){210, 256};
        /* GGUF IQ4_XS：d(2) + scales_h(2) + scales_l(4) + qs(128) = 136 字节 / 256 元素
         * （码是 16 项非线性码本的下标，与线性格点无关） */
        case ACE_DTYPE_IQ4_XS:     return (ace_dtype_pack_t){136, 256};
        default:                   return (ace_dtype_pack_t){4, 1};
    }
}

/* 打包字节数（每块） */
static inline size_t ace_dtype_packed_size(ace_dtype_t dtype) {
    return ace_dtype_pack_info(dtype).bytes;
}

/* 打包元素数量（每块） */
static inline size_t ace_dtype_packed_count(ace_dtype_t dtype) {
    return ace_dtype_pack_info(dtype).elems;
}

/* 兼容旧接口：普通标量返回字节数；量化类型返回每个打包块的字节数。 */
static inline size_t ace_dtype_size(ace_dtype_t dtype) {
    return ace_dtype_packed_size(dtype);
}

/* 打包块基址的最小对齐（字节）：块字节数里"不超过 16 的最大 2 的幂因子"。
 * 由上面的块字节数派生，不另立一份数据：Q4_K/Q5_K 144/176 → 16、Q6_K 210 → 2、
 * IQ4_XS 136 → 8、Q8_PACKED 36 → 4、Q4_0/Q8_0 18/34 → 2、标量 = 元素字节数。
 * 语义是"内核取数宽度不得超过它"：对齐 2 的格式（Q6_K）只能按 16 位拼字读，
 * 不许 16 字节整取；对齐 8 的格式（IQ4_XS）可以 32 位读，也不许 16 字节整取。
 * 行内偏移由块字节数累加得到，所以"行基址对齐"与块对齐是同一个数。 */
static inline void ace_dtype_align(ace_dtype_t dtype, size_t* align) {
    const size_t bytes = ace_dtype_pack_info(dtype).bytes;
    size_t a = 1;
    while (a < 16 && (bytes & (2 * a - 1)) == 0) a <<= 1;
    if (align) *align = a;
}

/* dtype 是否在已定义范围内。ace_dtype_pack_info 的 default 分支把未知值静默当成
 * {4, 1}（FLOAT32、对齐 4），边界 API（ace_buffer_wrap）不能接受这种静默，所以先用
 * 它挡一次。用范围检查而不是新增 ACE_DTYPE_COUNT：后者会让格式表多出一行，
 * 属于格式表变动。 */
static inline int ace_dtype_is_valid(ace_dtype_t dtype) {
    return (int)dtype >= (int)ACE_DTYPE_FLOAT32 && (int)dtype <= (int)ACE_DTYPE_IQ4_XS;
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
        case ACE_DTYPE_BOOL:       return "bool";
        case ACE_DTYPE_Q8_PACKED:  return "q8_packed";
        case ACE_DTYPE_Q4_K:       return "q4_k";
        case ACE_DTYPE_Q4_0:       return "q4_0";
        case ACE_DTYPE_Q8_0:       return "q8_0";
        case ACE_DTYPE_Q5_K:       return "q5_k";
        case ACE_DTYPE_Q6_K:       return "q6_k";
        case ACE_DTYPE_IQ4_XS:     return "iq4_xs";
        default:                   return "float32";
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

/* MoE 分组 GEMM 的启动配置：M_padded 为按 ACE_GEMM_TILE_M 对齐后的总行数。
 * 网格与稠密 GEMM 一致，使 BID_Y 恰好是全局 M tile 索引。 */
static inline ace_launch_config_t ace_launch_gemm_grouped(int M_padded, int N) {
    return ace_launch_gemm(M_padded, N);
}

/* 由每专家实际 token 数生成按 tile 对齐的 group_start/group_size。
 * 返回对齐后的总行数（用于启动配置与缓冲区分配）。 */
static inline int ace_group_layout(const int* counts, int E, int* starts, int* sizes) {
    int acc = 0;
    for (int e = 0; e < E; e++) {
        starts[e] = acc;
        int c = counts[e] > 0 ? counts[e] : 0;
        int aligned = ((c + ACE_GEMM_TILE_M - 1) / ACE_GEMM_TILE_M) * ACE_GEMM_TILE_M;
        sizes[e] = aligned;
        acc += aligned;
    }
    return acc;
}

/* 简化宏 */
#define ACE_1D(n) ace_launch_1d(n, 256)
#define ACE_1D_BLOCK(n, b) ace_launch_1d(n, b)

/* ============================================================================
 * 内核定义宏
 * ============================================================================ */

#ifdef __cplusplus

/* CPU 块级原语实现（位于 src/core/engine_cpu_ops.c；头文件只保留转发层） */
ACE_API void ace_cpu_reduce(ace_dtype_t dtype, void* work, int op, int bsize, int lid);
ACE_API void ace_cpu_prefix_scan(ace_dtype_t dtype, void* work, int bsize, int lid);
ACE_API void ace_cpu_gemm_tile(ace_dtype_t out_dtype, int in_dtype, const void* A, const void* B, void* C,
                               int M, int N, int K, int lda, int ldb, int ldc, int tb,
                               int bid_x, int bid_y, int lid, int bsize,
                               void* shared_a, void* shared_b);
/* CPU 内核类模板内的内核符号定义 */
#define _ACE_CPU_KERNEL_MEMBERS \
    inline static thread_local int GID = 0, GID_X = 0, GID_Y = 0, GID_Z = 0; \
    inline static thread_local int LID = 0, LID_X = 0, LID_Y = 0, LID_Z = 0; \
    inline static thread_local int BID = 0, BID_X = 0, BID_Y = 0, BID_Z = 0; \
    inline static thread_local int BSIZE = 1, BSIZE_X = 1, BSIZE_Y = 1, BSIZE_Z = 1; \
    inline static thread_local int NBLOCKS = 1, GRID_X = 1, GRID_Y = 1, GRID_Z = 1; \
    ace_dtype_t _ace_dtype = ACE_DTYPE_FLOAT32; \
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
     * 具体算法位于 src/core/engine_cpu_ops.c，头文件只保留转发层。 */ \
    template<typename X> void k_reduce_sum(X v, X* work) { \
        work[LID] = v; ace_cpu_reduce(_ace_dtype, work, 0, BSIZE, LID); \
    } \
    template<typename X> void k_reduce_max(X v, X* work) { \
        work[LID] = v; ace_cpu_reduce(_ace_dtype, work, 1, BSIZE, LID); \
    } \
    template<typename X> void k_reduce_min(X v, X* work) { \
        work[LID] = v; ace_cpu_reduce(_ace_dtype, work, 2, BSIZE, LID); \
    } \
    /* ---- 块级语义化前缀扫描（inclusive scan，五端统一）；实现位于 engine_cpu_ops.c ---- */ \
    template<typename X> void k_prefix_scan(X v, X* work) { \
        work[LID] = v; ace_cpu_prefix_scan(_ace_dtype, work, BSIZE, LID); \
    } \
    /* ---- 可移植 tiled GEMM 语义原语（五端统一）；实现位于 engine_cpu_ops.c ---- */ \
    void k_gemm_tile(const void* _acegA, const void* _acegB, T* _acegC, \
                     int _acegM, int _acegN, int _acegK, \
                     int _acegLda, int _acegLdb, int _acegLdc, int _acegTb, \
                     int _acegInDtype) { \
        float* _acegAs = static_cast<float*>(_ace_shared_alloc(sizeof(float) * (size_t)(64 * 17))); \
        float* _acegBs = static_cast<float*>(_ace_shared_alloc(sizeof(float) * (size_t)(16 * 65))); \
        if (!_acegAs || !_acegBs) return; \
        ace_cpu_gemm_tile(_ace_dtype, _acegInDtype, _acegA, _acegB, _acegC, _acegM, _acegN, _acegK, \
                          _acegLda, _acegLdb, _acegLdc, _acegTb, \
                          BID_X, BID_Y, LID, BSIZE, _acegAs, _acegBs); \
    } \
    /* ---- MoE 分组 GEMM：复用 k_gemm_tile，按 BID_Y 查专家并给 B 加偏移 ---- */ \
    void k_gemm_grouped(const void* _acegA, const void* _acegB, T* _acegC, \
                        int _acegN, int _acegK, int _acegE, \
                        const int* _acegG, const int* _acegGS, \
                        int _acegLda, int _acegLdb, int _acegLdc, \
                        int _acegTb, int _acegInDtype) { \
        int _t = BID_Y * ACE_GEMM_TILE_M; \
        int _e = 0; \
        for (int _i = 0; _i < _acegE; _i++) { \
            if (_t >= _acegG[_i] && _t < _acegG[_i] + _acegGS[_i]) { _e = _i; break; } \
        } \
        int _me = _acegG[_e] + _acegGS[_e]; \
        int _lim = _t + ACE_GEMM_TILE_M; if (_lim > _me) _lim = _me; \
        if (_lim <= _t) return; \
        size_t _es = _acegInDtype ? 1u : sizeof(T); \
        const char* _bp = (const char*)_acegB + (size_t)_e * (size_t)_acegK * (size_t)_acegN * _es; \
        k_gemm_tile(_acegA, _bp, _acegC, _lim, _acegN, _acegK, \
                    _acegLda, _acegLdb, _acegLdc, _acegTb, _acegInDtype); \
    } \
    /* ---- 量化 GEMV 已迁移为后端内置内核（builtin_gemv / builtin_gemv_batch），
     * 使用端改用 ace_builtin_gemv / ace_builtin_gemv_batch inline 封装或
     * ACE_INVOKE(dev, builtin_gemv, ...) / ACE_INVOKE(dev, builtin_gemv_batch, ...)。 ---- */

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
                obj._ace_dtype = dtype; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<float>); \
            } \
            case ACE_DTYPE_FLOAT64: { \
                _AceKernel_##name<double> obj; \
                obj._ace_dtype = dtype; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<double>); \
            } \
            case ACE_DTYPE_INT32: { \
                _AceKernel_##name<int32_t> obj; \
                obj._ace_dtype = dtype; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<int32_t>); \
            } \
            case ACE_DTYPE_INT64: { \
                _AceKernel_##name<int64_t> obj; \
                obj._ace_dtype = dtype; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<int64_t>); \
            } \
            case ACE_DTYPE_FLOAT16: { \
                _AceKernel_##name<ace::fp16> obj; \
                obj._ace_dtype = dtype; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<ace::fp16>); \
            } \
            case ACE_DTYPE_BFLOAT16: { \
                _AceKernel_##name<ace::bf16> obj; \
                obj._ace_dtype = dtype; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<ace::bf16>); \
            } \
            case ACE_DTYPE_INT8: { \
                _AceKernel_##name<int8_t> obj; \
                obj._ace_dtype = dtype; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<int8_t>); \
            } \
            case ACE_DTYPE_UINT8: { \
                _AceKernel_##name<uint8_t> obj; \
                obj._ace_dtype = dtype; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<uint8_t>); \
            } \
            case ACE_DTYPE_INT16: { \
                _AceKernel_##name<int16_t> obj; \
                obj._ace_dtype = dtype; \
                return ace_cpu_dispatch(cfg, &obj, args, &_ace_cpu_thread_##name<int16_t>); \
            } \
            case ACE_DTYPE_BOOL: { \
                _AceKernel_##name<uint8_t> obj; \
                obj._ace_dtype = dtype; \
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

/* 释放设备内存（切片只是句柄，不释放底层分配） */
ACE_API void ace_buffer_free(ace_buffer_t buf);

/* 取缓冲区的一段作为新句柄（不拷贝、不分配设备内存）。
 * 用途是真实模型的融合权重：checkpoint 里 wqkv 往往是一个 [3H, K] 张量，
 * 而 op 需要按 q/k/v 分别调用（或反过来，把 q/k/v 拼成一次 GEMV 少发几次
 * 内核）。offset/size 以字节计，必须落在 base 范围内；切片可以再切片（共享
 * 同一份底层分配），底层分配由 base 负责释放。
 * 只有 CPU/CUDA/HIP 支持（设备指针可直接加偏移）；OpenCL/Vulkan 的缓冲区
 * 是不透明对象句柄，返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_buffer_slice(ace_buffer_t base, size_t offset, size_t size,
                                     ace_buffer_t* out);

/* 写入数据到设备（异步） */
ACE_API ace_error_t ace_buffer_write(ace_buffer_t buf, const void* data, size_t size);

/* 从设备读取数据（自动同步） */
ACE_API ace_error_t ace_buffer_read(ace_buffer_t buf, void* data, size_t size);

/* 复制缓冲区内容；同一设备优先使用后端拷贝，跨设备自动经主机暂存 */
ACE_API ace_error_t ace_buffer_copy(ace_buffer_t dst, ace_buffer_t src, size_t size);

/* ----------------------------------------------------------------------------
 * 零拷贝导入调用方已有的内存
 *
 * 用途：把已经在调用方手里的内存（mmap 出来的权重文件、hipHostMalloc 的锁页
 * 内存、自己的分配器给的显存）交给后端直接用，不复制。
 * -------------------------------------------------------------------------- */

/* 底层内存归谁释放。**不加引用计数**：OWN_NONE 下调用方必须在 ace_finish（或
 * 同一 stream 的 ace_stream_sync）之后、且在最后释放句柄之后再自己释放 ptr。 */
typedef enum {
    ACE_BUF_OWN_NONE = 0,  /* 调用方持有；ace_buffer_free 只回收句柄与后端视图对象 */
    ACE_BUF_OWN_FREE = 1,  /* 所有权转移给 ace，由 ace 释放；v1 只接受 CPU host 内存，
                            * 且 ptr 必须是 malloc/calloc/aligned_alloc 的分配起点 */
} ace_buffer_own_t;

/* 视图属性（ace_buffer_wrap 的 flags 位词） */
#define ACE_BUF_F_READONLY 0x1u  /* 只读视图：不得作为写/拷贝目标（缺省可写） */
#define ACE_BUF_F_DEVICE   0x2u  /* ptr 是内核可直接寻址的设备地址（否则是主机地址） */

/* 包装前的能力查询：caps 是 ACE_CAPF_WRAP_* 的位或，0 表示不支持任何形式。
 * ACE_OK 只表示"查询成立"，**不代表支持**。caps 是承诺：caps & X 成立时对应形式
 * 的 ace_buffer_wrap 不会以能力理由返回 ACE_ERROR_NOT_SUPPORTED；不成立时一定会。
 * 不带 dtype、与 dtype 无关（wrap 只做指针与映射，和格式无关）。 */
#define ACE_CAPF_WRAP_HOST   0x8u   /* 接受主机地址（malloc 或页锁定主机内存） */
#define ACE_CAPF_WRAP_DEVICE 0x10u  /* 接受设备地址 */
#define ACE_CAPF_WRAP_FREE   0x20u  /* 接受 ACE_BUF_OWN_FREE */

/* 把调用方已有的内存包装成 ace_buffer_t，不复制。
 *
 * dtype 只声明**基址对齐粒度**：align = ace_dtype_align(dtype)，用它校验 ptr；
 * 不存进句柄，也不校验 size % 块字节（专家 blob 不是 144/176 的整数倍）。
 * flags 是 ACE_BUF_F_* 的位或。切片继承 READONLY（不能把只读变可写）。
 *
 * 失败时的不变式：任何非 ACE_OK 返回都保证没有创建句柄、没有改动 ptr 指向的
 * 内存、没有改变所有权、不写 *out，调用方可以原样改用别的路径。
 * 检查顺序：参数 → 能力 → 对齐 → 分配。
 * 错误码：参数非法 → ACE_ERROR_INVALID；该地址空间/所有权不被支持 →
 *         ACE_ERROR_NOT_SUPPORTED（可回退）；ptr 未达 align → ACE_ERROR_INVALID
 *         （不回退：加载期对齐后重试）；句柄或视图对象分配失败 → ACE_ERROR_MEM。
 *
 * 释放顺序（唯一承诺）：ace_finish → 先所有切片、再根句柄 → 仅 OWN_NONE 时
 * 由调用方释放 ptr。 */
ACE_API ace_error_t ace_buffer_wrap(ace_device_t dev, void* ptr, size_t size,
                                    ace_dtype_t dtype, ace_buffer_own_t own,
                                    unsigned int flags, ace_buffer_t* out);

/* 查询上一条的 caps（先问，不靠错误码猜）。 */
ACE_API ace_error_t ace_buffer_wrap_caps(ace_device_t dev, unsigned int* caps);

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

/* 异步流句柄（创建/销毁见 ace_runtime.h 的 ace_stream_create/ace_stream_sync） */
typedef struct ace_stream_* ace_stream_t;

/* 设备级活动流：设置后 ace_kernel_invoke / ace_kernel_launch（以及所有基于
 * 它们的内置/DSL 内核调用）都改为把内核异步入队到该流，不再逐次同步。
 * 逐次同步在 MI50 上约 10 us/次且与内核大小无关，一个 decode token 有七百
 * 多次内核调用，固定开销因此是数毫秒量级（实测 resid 2048 元素 19.7 -> 2.2 us）。
 * 语义：设置期间内核调用返回时结果不保证可见，调用方在读取结果前必须
 * ace_finish(dev) 或 ace_stream_sync(stream)。传 NULL 恢复默认逐次同步。
 * 后端不提供异步发射能力时返回 ACE_ERROR_NOT_SUPPORTED（不改变任何状态）。 */
ACE_API ace_error_t ace_set_active_stream(ace_device_t dev, ace_stream_t stream);

/* 在流上异步执行内核（参数模型与 ace_kernel_invoke 相同）。
 * 内置内核由后端直接异步入队（CUDA/HIP 原生流，OpenCL 流队列）；其余后端
 * 可能同步执行（语义一致，仅无重叠）。返回前不保证结果可见，需由调用方
 * ace_stream_sync(stream) 或 ace_finish(dev) 同步。 */
ACE_API ace_error_t ace_kernel_invoke_async(ace_device_t dev, ace_kernel_t kernel,
                                            ace_dtype_t dtype, size_t n,
                                            void** args, size_t* sizes, int nargs,
                                            ace_stream_t stream);

/* ----------------------------------------------------------------------------
 * 内置高性能内核（built-in kernels）
 *
 * 复杂运算（例如 Qwen4 的 GDN 状态更新）由各后端内置高性能实现。使用者不需要
 * 了解后端差异，也不存在“查询某设备是否支持某内置内核”的接口：每个内置内核
 * 在所有后端都有实现（性能不足的后端以等价语义模拟实现），调用方式与普通内核
 * 完全相同。使用端写一份 ACE_INVOKE 即可五端通用，例如：
 *
 *   ACE_INVOKE(dev, builtin_gdn_step, dtype, (size_t)h_v * S,
 *              S, h_k, h_v, pair_mode, q, k, v, gate, beta, state, o);
 *
 * 也可以直接用下方类型安全的 inline 友好封装。
 * ---------------------------------------------------------------------------- */

/* 内置内核句柄（按内核名取，返回的句柄与普通 ACE_KERNEL 句柄等价）。 */
ACE_API ace_kernel_t ace_builtin_kernel(const char* name);

/* 内置内核：GDN (gated delta net) 单 token 状态更新。
 * 参数语义与 ACE_KERNEL(builtin_gdn_step, ...) 一致：
 *   q/k 形状 (h_k, S)，v/o 形状 (h_v, S)，gate/beta 形状 (h_v,)，
 *   state 形状 (S, h_v, S)（i,h,j 布局，float）。
 * 支持任意 S 与两种 head 配对（pair_mode: 0=Qwen4 grouped, 1=GGUF modulo）。 */
#define _ace_get_builtin_gdn_step() ace_builtin_kernel("builtin_gdn_step")

static inline ace_error_t ace_builtin_gdn_step(ace_device_t dev, ace_dtype_t dtype,
                                               int S, int h_k, int h_v, int pair_mode,
                                               ace_buffer_t q, ace_buffer_t k, ace_buffer_t v,
                                               ace_buffer_t gate, ace_buffer_t beta,
                                               ace_buffer_t state, ace_buffer_t o) {
    int aS = S, aHK = h_k, aHV = h_v, aPair = pair_mode;
    void* args[] = {&aS, &aHK, &aHV, &aPair, q, k, v, gate, beta, state, o};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_gdn_step(), dtype,
                             (size_t)h_v * (size_t)S, args, sizes, 11);
}

/* 内置内核：GDN 多 token 扫描，一次推进 T 个 token。
 * 语义等价于按 token 顺序调用 ace_builtin_gdn_step T 次（同一 state 递推）：
 *   q/k 形状 (T, h_k, S)，v/o 形状 (T, h_v, S)，gate/beta 形状 (T, h_v)，
 *   state 形状 (S, h_v, S) 跨 token 共享（原地更新）。
 * prefill 用它可让 state 的读写按 T 摊薄：GPU 后端在 S==128 时整段只读一遍
 * state 写一遍，其余后端以逐 token 等价实现落地。T==1 与单步语义相同。 */
#define _ace_get_builtin_gdn_scan() ace_builtin_kernel("builtin_gdn_scan")

static inline ace_error_t ace_builtin_gdn_scan(ace_device_t dev, ace_dtype_t dtype,
                                               int S, int h_k, int h_v, int pair_mode, int T,
                                               ace_buffer_t q, ace_buffer_t k, ace_buffer_t v,
                                               ace_buffer_t gate, ace_buffer_t beta,
                                               ace_buffer_t state, ace_buffer_t o,
                                               int qkv_stride) {
    int aS = S, aHK = h_k, aHV = h_v, aPair = pair_mode, aT = T, aStride = qkv_stride;
    void* args[] = {&aS, &aHK, &aHV, &aPair, &aT, &aStride, q, k, v, gate, beta, state, o};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(int), 0, 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_gdn_scan(), dtype,
                             (size_t)h_v * (size_t)S * (size_t)T, args, sizes, 13);
}

/* 内置内核：量化 GEMV（decode 权重带宽热点），统一入口 builtin_gemv。
 *   x[K] 激活，w 量化权重矩阵，y[N] 输出；布局由 fmt 决定：
 *   ACE_DTYPE_Q4_K / Q5_K / Q6_K / Q4_0 / Q8_0（GGUF 原生块布局），
 *   ACE_DTYPE_Q8_PACKED（打包 int8 + 每 32 元素 float 缩放，需额外 sc 缓冲区）。
 * 非 Q8_PACKED 格式忽略 sc（传 NULL 即可）。N 为输出行数。
 * 所有后端都有实现（CPU 为等价模拟），调用方不区分设备。 */
#define _ace_get_builtin_gemv() ace_builtin_kernel("builtin_gemv")

static inline ace_error_t ace_builtin_gemv(ace_device_t dev, ace_dtype_t dtype,
                                           ace_dtype_t fmt,
                                           ace_buffer_t x, ace_buffer_t w, ace_buffer_t sc,
                                           ace_buffer_t y, int N, int K) {
    int aN = N, aK = K, aFmt = (int)fmt;
    void* args[] = {x, w, sc, y, &aN, &aK, &aFmt};
    int sizes[] = {0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int)};
    return ace_kernel_invoke(dev, _ace_get_builtin_gemv(), dtype,
                             (size_t)N, args, sizes, 7);
}

/* 内置内核：small-M 量化 GEMV（投机解码 / MTP 的验证窗口）。
 * x 形状 (M, K)，y 形状 (M, N)，M 行激活共享同一份权重解码。
 * fmt 为 ACE_DTYPE_Q4_K / Q5_K / Q6_K / Q4_0 / Q8_0 / Q8_PACKED：
 *   - Q8_PACKED 用 sc（每行 scw=(K+31)/32 个 float）；
 *   - 其余格式忽略 sc（传 NULL 即可）。
 * 调用方始终是这一个入口，不需要按格式换函数。 */
#define _ace_get_builtin_gemv_batch() ace_builtin_kernel("builtin_gemv_batch")

static inline ace_error_t ace_builtin_gemv_batch(ace_device_t dev, ace_dtype_t dtype,
                                                 ace_dtype_t fmt,
                                                 ace_buffer_t x, ace_buffer_t w,
                                                 ace_buffer_t sc, ace_buffer_t y,
                                                 int N, int K, int M) {
    int aN = N, aK = K, aM = M, aFmt = (int)fmt;
    void* args[] = {x, w, sc, y, &aN, &aK, &aM, &aFmt};
    int sizes[] = {0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
    return ace_kernel_invoke(dev, _ace_get_builtin_gemv_batch(), dtype,
                             (size_t)N * (size_t)M, args, sizes, 8);
}

/* 内置内核：量化 GEMV + top-K softmax 融合（MoE 路由的 decode 热路径）。
 *   y[N] = gemv(x, w)，随后对 y 的 N 个 logit 做 top-k softmax：
 *   idx[N?] —— 实际是 idx[ktop]、weights[ktop]，语义与 builtin_topk_softmax 的
 *   T=1、E=N 完全相同（normalize != 0 时在 top-k 内重新归一化）。
 * w 为 Q8_PACKED 布局（sc 必填）；y 的类型与激活 dtype 一致。
 * 后端可以在同一个内核里完成（HIP 静态内核：最后一个块收尾），也可以用两次
 * 调用模拟，调用方不区分。融合路径要求单一流（内部有跨块计数器）。
 * 收益：省掉一次内核发射（decode 每层一次）。 */
#define _ace_get_builtin_gemv_topk() ace_builtin_kernel("builtin_gemv_topk")

static inline ace_error_t ace_builtin_gemv_topk(ace_device_t dev, ace_dtype_t dtype,
                                                ace_buffer_t x, ace_buffer_t w,
                                                ace_buffer_t sc, ace_buffer_t y,
                                                int N, int K, int ktop, int normalize,
                                                ace_buffer_t idx, ace_buffer_t wt) {
    int aN = N, aK = K, aKtop = ktop, aNorm = normalize;
    void* args[] = {x, w, sc, y, &aN, &aK, &aKtop, &aNorm, idx, wt};
    int sizes[] = {0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_gemv_topk(), dtype,
                             (size_t)ktop, args, sizes, 10);
}

/* 内置内核：GQA + int8 KV cache 注意力（decode / prefill 共用，Qwen4 热点）。
 *   Q/O 形状 (M, H, D)（dtype = T），Kq/Vq 形状 (N, Hkv, D)（signed char），
 *   Ksc/Vsc 形状 (N, Hkv)（float，逐 (token, head) 缩放）。
 *   k = Kq * Ksc，v = Vq * Vsc；GQA 映射 hk = h / (H/Hkv)。
 *   query m 在 KV 序列中的绝对位置 cur = N - M + m（decode M=1 -> N-1，
 *   prefill M=N -> m）；causal 时 hi = min(N, cur+1)；
 *   winsz > 0 时 lo = max(0, cur-winsz+1)。online softmax，不物化 score 矩阵。
 *   D <= 128；所有后端都有实现（CPU 为等价模拟），调用方不区分设备。 */
#define _ace_get_builtin_attention() ace_builtin_kernel("builtin_attention")

static inline ace_error_t ace_builtin_attention(ace_device_t dev, ace_dtype_t dtype,
                                                int M, int N, int H, int Hkv, int D,
                                                float scale, int causal, int winsz,
                                                ace_buffer_t Q, ace_buffer_t Kq,
                                                ace_buffer_t Vq, ace_buffer_t Ksc,
                                                ace_buffer_t Vsc, ace_buffer_t O) {
    int aM = M, aN = N, aH = H, aHkv = Hkv, aD = D, aCausal = causal, aWin = winsz;
    void* args[] = {&aM, &aN, &aH, &aHkv, &aD, &scale, &aCausal, &aWin,
                    Q, Kq, Vq, Ksc, Vsc, O};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(float), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_attention(), dtype,
                             (size_t)M * (size_t)H, args, sizes, 14);
}

/* 内置内核：稀疏选择注意力（Qwen4 QSA 的消费端，v1.30.0）。
 *   Q/O 形状 (M, H, D)（dtype = T），Kq/Vq 形状 (N, Hkv, D)（signed char），
 *   Ksc/Vsc 形状 (N, Hkv)（float），与 builtin_attention 相同。
 *   cells 形状 (M, sel_stride)（int32，升序绝对 KV 位置），ncells 形状 (M)（int32）：
 *   ncells[m] 是第 m 行 cells 中有效位置个数，< 0 表示这一行不稀疏（按因果窗口
 *   [lo, hi) 全量算，语义同 builtin_attention）。每行只 attend 列出的位置，
 *   数值上是普通 softmax 在这些位置上的归一化。
 *   典型用法：长序列（> QSA_TOP_K）时由 indexer 选出 top-512 块 ×4 = 2048 个位置
 *   加本地窗口；短序列直接传 ncells[m] = -1。
 *   所有后端都有实现（CPU 为等价模拟），调用方不区分设备。 */
#define _ace_get_builtin_attention_sel() ace_builtin_kernel("builtin_attention_sel")

static inline ace_error_t ace_builtin_attention_sel(ace_device_t dev, ace_dtype_t dtype,
                                                    int M, int N, int H, int Hkv, int D,
                                                    float scale, int causal, int winsz,
                                                    ace_buffer_t Q, ace_buffer_t Kq,
                                                    ace_buffer_t Vq, ace_buffer_t Ksc,
                                                    ace_buffer_t Vsc, ace_buffer_t cells,
                                                    ace_buffer_t ncells, int sel_stride,
                                                    ace_buffer_t O) {
    int aM = M, aN = N, aH = H, aHkv = Hkv, aD = D, aCausal = causal, aWin = winsz;
    int aStride = sel_stride;
    void* args[] = {&aM, &aN, &aH, &aHkv, &aD, &scale, &aCausal, &aWin,
                    Q, Kq, Vq, Ksc, Vsc, cells, ncells, &aStride, O};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(float), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0,
                   sizeof(int), 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_attention_sel(), dtype,
                             (size_t)M * (size_t)H, args, sizes, 17);
}

/* 内置内核：QSA indexer 的块打分（Qwen4 QSA 的选择端第一步，v1.32.0）。
 *   Q 形状 (M, Hq, D)（float，已归一化并旋转的 indexer 查询），
 *   K 形状 (nblk, D)（float，每 block 个 cell 池化成的块 key），
 *   S 形状 (M, sstride)（float，只写前 nblk 列）：
 *       S[m][b] = Σ_h relu(dot(K[b], Q[m,h]))
 *   relu 是逐 head 的，求和在后：relu(Σ_h …) 是另一种读法，数值不同。
 *   全部 FP32（indexer key 不做量化，选择边界对舍入敏感）。所有后端都有
 *   实现（CPU/OpenCL/Vulkan 为等价模拟），调用方不区分设备。 */
#define _ace_get_builtin_qsa_block_score() ace_builtin_kernel("builtin_qsa_block_score")

static inline ace_error_t ace_builtin_qsa_block_score(ace_device_t dev,
                                                     int M, int nblk, int Hq, int D,
                                                     ace_buffer_t Q, ace_buffer_t K,
                                                     ace_buffer_t S, int sstride) {
    int aM = M, aNblk = nblk, aHq = Hq, aD = D, aSt = sstride;
    void* args[] = {&aM, &aNblk, &aHq, &aD, Q, K, S, &aSt};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0,
                   sizeof(int)};
    return ace_kernel_invoke(dev, _ace_get_builtin_qsa_block_score(),
                             ACE_DTYPE_FLOAT32, (size_t)M * (size_t)nblk,
                             args, sizes, 8);
}

/* 内置内核：QSA indexer 的块选择（v1.32.0，选哪些 KV 位置）。
 *   输入 S 形状 (M, sstride) 为 builtin_qsa_block_score 的块分数，
 *   block 是一个池化块的 cell 数（Qwen4 为 4），top_k 是选择预算（2048）。
 *   第 m 行可见 n_kv = N - M + 1 + m 个 cell（与 builtin_attention_sel 的
 *   cur+1 同口径），宽度 width = min(n_kv, top_k + block - 1)：
 *   cells 形状 (M, sel_stride)（int32，升序绝对位置）写 width 个位置，
 *   ncells 形状 (M)（int32）写 width。规则：取分数最大的 width 个 cell，
 *   同分按 cell 下标升序；不足一个块的尾部 cell 永远入选。
 *   与 builtin_attention_sel 直接串联：ncells[m] 即该行的 nc = 选择列表长度，
 *   短序列（n_kv <= top_k + block - 1）时它等于 n_kv（恒等选择），调用方也可
 *   跳过本内核、直接给 ncells[m] = -1 走 dense 路径。
 *   sel_stride 必须 >= top_k + block - 1；所有后端都有实现（CPU/OpenCL/
 *   Vulkan 为等价模拟），调用方不区分设备。 */
#define _ace_get_builtin_qsa_block_topk() ace_builtin_kernel("builtin_qsa_block_topk")

static inline ace_error_t ace_builtin_qsa_block_topk(ace_device_t dev,
                                                    int M, int N, int block, int top_k,
                                                    int nblk, ace_buffer_t S, int sstride,
                                                    ace_buffer_t cells, ace_buffer_t ncells,
                                                    int sel_stride) {
    int aM = M, aN = N, aB = block, aK = top_k, aNblk = nblk;
    int aSt = sstride, aSel = sel_stride;
    void* args[] = {&aM, &aN, &aB, &aK, &aNblk, &aSt, S, cells, ncells, &aSel};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(int), 0, 0, 0, sizeof(int)};
    return ace_kernel_invoke(dev, _ace_get_builtin_qsa_block_topk(),
                             ACE_DTYPE_FLOAT32, (size_t)M, args, sizes, 10);
}

/* 内置内核：MoE 路由 top-k softmax（Qwen4 MoE 每 token 选专家热点）。
 *   logits 形状 (T, E)（float），idx 形状 (T, K)（int），weights 形状 (T, K)（float）。
 *   每 token 对 E 个 logits 做数值稳定 softmax 后取 top-K（按 score 降序，
 *   同分时较小专家下标优先）；normalize != 0 时在 top-K 内重新归一化使权重和为 1。
 *   K <= E；所有后端都有实现（CPU 为等价模拟），调用方不区分设备。 */
#define _ace_get_builtin_topk_softmax() ace_builtin_kernel("builtin_topk_softmax")

static inline ace_error_t ace_builtin_topk_softmax(ace_device_t dev,
                                                   int T, int E, int K, int normalize,
                                                   ace_buffer_t logits, ace_buffer_t idx,
                                                   ace_buffer_t weights) {
    int aT = T, aE = E, aK = K, aN = normalize;
    void* args[] = {&aT, &aE, &aK, &aN, logits, idx, weights};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_topk_softmax(), ACE_DTYPE_FLOAT32,
                             (size_t)T, args, sizes, 7);
}

/* 内置内核：MoE 路由重排（按专家分组，生成 offsets[E+1] 与 slot_map[T*K]）。
 *   idx[T*K] 为每 token 选中的专家下标（如 builtin_topk_softmax 的输出 idx）；
 *   offsets[E+1] 为专家分组前缀和（offsets[0]=0, offsets[E]=T*K）；
 *   slot_map[T*K] 为每个 (t,k) 在分组缓冲区中的槽位（组内按 (t,k) 扫描顺序，
 *   跨后端结果完全一致）。所有后端都有实现（CPU 为等价模拟）。 */
#define _ace_get_builtin_moe_route() ace_builtin_kernel("builtin_moe_route")

static inline ace_error_t ace_builtin_moe_route(ace_device_t dev, int T, int K, int E,
                                                ace_buffer_t idx, ace_buffer_t offsets,
                                                ace_buffer_t slot_map) {
    int aT = T, aK = K, aE = E;
    void* args[] = {&aT, &aK, &aE, idx, offsets, slot_map};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_moe_route(), ACE_DTYPE_FLOAT32,
                             (size_t)T * (size_t)K, args, sizes, 6);
}

/* 内置内核：专家 tile 动态分配（MoE 分组 GEMM 调度）。
 *   对每个专家 e，n_e = offsets[e+1]-offsets[e]，占用 ceil(n_e/TM) 个 tile；
 *   按专家顺序输出 tile_expert[t]（专家号）、tile_row0[t]（分组缓冲区起始行）、
 *   num_tiles[0]（总 tile 数）。输出容量由调用方保证：
 *   tile_expert/tile_row0 至少 E + T*K/TM 个 int。 */
#define _ace_get_builtin_moe_tile_alloc() ace_builtin_kernel("builtin_moe_tile_alloc")

static inline ace_error_t ace_builtin_moe_tile_alloc(ace_device_t dev, int E, int TM,
                                                     ace_buffer_t offsets,
                                                     ace_buffer_t tile_expert,
                                                     ace_buffer_t tile_row0,
                                                     ace_buffer_t num_tiles) {
    int aE = E, aTM = TM;
    void* args[] = {&aE, &aTM, offsets, tile_expert, tile_row0, num_tiles};
    int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_moe_tile_alloc(), ACE_DTYPE_FLOAT32,
                             (size_t)E, args, sizes, 6);
}

/* 内置内核：MoE 激活/权重重排（token -> 专家分组缓冲区）。
 *   x[T, D]（类型 T）与 weights[T, K]（float）按 slot_map[T*K] 重排到
 *   sorted_x[T*K, D] 与 sorted_weights[T*K]：slot = slot_map[t*K+k] 时
 *   sorted_x[slot,:] = x[t,:]，sorted_weights[slot] = weights[t*K+k]。 */
#define _ace_get_builtin_moe_gather() ace_builtin_kernel("builtin_moe_gather")

static inline ace_error_t ace_builtin_moe_gather(ace_device_t dev, ace_dtype_t dtype,
                                                 int T, int K, int D,
                                                 ace_buffer_t x, ace_buffer_t slot_map,
                                                 ace_buffer_t weights,
                                                 ace_buffer_t sorted_x,
                                                 ace_buffer_t sorted_weights) {
    int aT = T, aK = K, aD = D;
    void* args[] = {&aT, &aK, &aD, x, slot_map, weights, sorted_x, sorted_weights};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_moe_gather(), dtype,
                             (size_t)T * (size_t)K, args, sizes, 8);
}

/* 内置内核：MoE 专家输出加权聚合（专家分组缓冲区 -> token）。
 *   out[t, d] = sum_k weights[t*K+k] * sorted_y[slot_map[t*K+k], d]；
 *   sorted_y[T*K, D] 与 out[T, D] 类型为 T，weights 为 float。 */
#define _ace_get_builtin_moe_combine() ace_builtin_kernel("builtin_moe_combine")

static inline ace_error_t ace_builtin_moe_combine(ace_device_t dev, ace_dtype_t dtype,
                                                  int T, int K, int D,
                                                  ace_buffer_t sorted_y,
                                                  ace_buffer_t slot_map,
                                                  ace_buffer_t weights,
                                                  ace_buffer_t out) {
    int aT = T, aK = K, aD = D;
    void* args[] = {&aT, &aK, &aD, sorted_y, slot_map, weights, out};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_moe_combine(), dtype,
                             (size_t)T * (size_t)D, args, sizes, 7);
}

/* 内置内核：通用 GEMM（统一入口 builtin_gemm，格式由参数选择）。
 *   x[M, K] 激活、y[M, N]（类型 T = FLOAT32/FLOAT16/BFLOAT16），w 权重：
 *   - fmt 为权重格式（ace_dtype_t）：
 *       ACE_DTYPE_Q8_PACKED：打包 int8 权重 + 每 32 K 元素 float 缩放
 *       （每行 kw=(K+3)/4 个 unsigned int，4 个 int8/字；sc[N, scw]，
 *       scw=(K+31)/32）；
 *       ACE_DTYPE_FLOAT32 / FLOAT16 / BFLOAT16：稠密权重 w[N, K]（行主序，
 *       与 dtype 同类型，sc 忽略），即不做反量化的普通 GEMM；只支持
 *       afmt = ACE_ACT_FMT_T。后端可自行决定是否调用厂商库实现（例如 HIP
 *       的大形状走 rocBLAS），对使用者透明，不需要新增接口；
 *   - afmt 为激活格式（ace_act_fmt_t）：
 *       ACE_ACT_FMT_T：x 为类型 T 激活，xsc 忽略（可传 NULL）；
 *       ACE_ACT_FMT_INT8：x 为 int8 量化激活 [M, K]，xsc[M, scw] 为每 32
 *       K 元素一个 float 缩放，块内 int32 点积（CUDA/HIP 用 dp4a/sdot4），
 *       块末统一乘 xsc*sc。
 *   y[m, n] = sum_k x[m, k] * dequant(w[n, k])。M 任意（decode M=1 到
 *   prefill 小批量均支持）；所有后端都有实现。 */
#define _ace_get_builtin_gemm() ace_builtin_kernel("builtin_gemm")

static inline ace_error_t ace_builtin_gemm(ace_device_t dev, ace_dtype_t dtype,
                                           ace_dtype_t fmt, ace_act_fmt_t afmt,
                                           int M, int N, int K,
                                           ace_buffer_t x, ace_buffer_t xsc,
                                           ace_buffer_t w, ace_buffer_t sc,
                                           ace_buffer_t y) {
    int aM = M, aN = N, aK = K, aFmt = (int)fmt, aAfmt = (int)afmt;
    void* args[] = {&aM, &aN, &aK, &aFmt, &aAfmt, x, x, xsc, w, sc, y};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_gemm(), dtype,
                             (size_t)M * (size_t)N, args, sizes, 11);
}

/* 内置内核：MoE 分组/变长 GEMM（统一入口 builtin_moe_gemm，与
 *   builtin_moe_tile_alloc 配套）。
 *   tile_expert/tile_row0/offsets/num_tiles 来自 tile_alloc；tile 容量 cap
 *   由调用方给出（>= num_tiles[0]，一般取 E + (T*K + TM - 1)/TM）。
 *   权重按专家分片堆叠：w 为 [E, N, kw] 打包 int8（kw=(K+3)/4），sc 为
 *   [E, N, scw]（scw=(K+31)/32）；fmt 为权重格式（同 builtin_gemm，当前
 *   支持 ACE_DTYPE_Q8_PACKED）。
 *   激活格式由 afmt 选择：
 *   - ACE_ACT_FMT_T：sorted_x[T*K, K] 为类型 T 分组激活，sorted_xsc 忽略；
 *   - ACE_ACT_FMT_INT8：sorted_x 为 int8 分组激活 [T*K, K]，
 *     sorted_xsc[T*K, scw] 为每 32 K 元素 float 缩放。
 *   sorted_y[T*K, N] 为分组输出（类型 T）。tile 内 e = tile_expert[t]，
 *   sorted_y[r, n] = sum_k sorted_x[r, k] * dequant(w[e,n,k]) * sc[e,n,k/32]。 */
#define _ace_get_builtin_moe_gemm() ace_builtin_kernel("builtin_moe_gemm")

static inline ace_error_t ace_builtin_moe_gemm(ace_device_t dev, ace_dtype_t dtype,
                                               ace_dtype_t fmt, ace_act_fmt_t afmt,
                                               int E, int N, int K, int TM, int cap,
                                               ace_buffer_t tile_expert,
                                               ace_buffer_t tile_row0,
                                               ace_buffer_t offsets,
                                               ace_buffer_t num_tiles,
                                               ace_buffer_t sorted_x,
                                               ace_buffer_t sorted_xsc,
                                               ace_buffer_t w, ace_buffer_t sc,
                                               ace_buffer_t sorted_y) {
    int aE = E, aN = N, aK = K, aTM = TM, aCap = cap;
    int aFmt = (int)fmt, aAfmt = (int)afmt;
    void* args[] = {&aE, &aN, &aK, &aTM, &aCap, &aFmt, &aAfmt,
                    tile_expert, tile_row0, offsets, num_tiles,
                    sorted_x, sorted_x, sorted_xsc, w, sc, sorted_y};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   sizeof(int), sizeof(int),
                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, _ace_get_builtin_moe_gemm(), dtype,
                             (size_t)cap * (size_t)N, args, sizes, 17);
}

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
        case ACE_ERROR_NOT_SUPPORTED: return "Not supported by backend";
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

        /* 允许可选缓冲区传 nullptr（例如 builtin_gemv 的非 Q8_PACKED 格式 sc）。 */
        template<typename... Args>
        KInvoker(std::nullptr_t, Args... rest) : KInvoker(rest...) {
            assert(nArgs < MAX_INVOKE_ARGS);
            pArgSizes[nArgs] = 0;
            pArgType[nArgs] = EBuffer;
            pArgs[nArgs++].ptr = nullptr;
        }

        KInvoker() : nArgs(0) {}

        void collect(void** _args, size_t* _sizes) {
            /* 递归构造会逆序收集参数，这里恢复为调用时的顺序 */
            for (int i = 0; i < nArgs / 2; i++) {
                int j = nArgs - 1 - i;
                int ts = pArgSizes[i]; pArgSizes[i] = pArgSizes[j]; pArgSizes[j] = ts;
                EInvokeArgType tt = pArgType[i]; pArgType[i] = pArgType[j]; pArgType[j] = tt;
                auto tmp = pArgs[i]; pArgs[i] = pArgs[j]; pArgs[j] = tmp;
            }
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
                _sizes[i] = (size_t)pArgSizes[i];
            }
        }
        ace_error_t invoke(ace_device_t device, ace_kernel_t kernel, ace_dtype_t dtype, size_t n) {
            void* _args[MAX_INVOKE_ARGS];
            size_t _sizes[MAX_INVOKE_ARGS];
            collect(_args, _sizes);
            int _sizes_i[MAX_INVOKE_ARGS];
            for (int i = 0; i < nArgs; i++) _sizes_i[i] = (int)_sizes[i];
            return ace_kernel_invoke(device, kernel, dtype, n, _args, _sizes_i, nArgs);
        }
        ace_error_t invoke_async(ace_device_t device, ace_kernel_t kernel, ace_dtype_t dtype,
                                 size_t n, ace_stream_t stream) {
            void* _args[MAX_INVOKE_ARGS];
            size_t _sizes[MAX_INVOKE_ARGS];
            collect(_args, _sizes);
            return ace_kernel_invoke_async(device, kernel, dtype, n, _args, _sizes, nArgs, stream);
        }
    };

    /* ACE_INVOKE: C++ 类型安全宏 */
    #define ACE_INVOKE(dev, kernel_name, dtype, n, ...) \
        KInvoker(__VA_ARGS__).invoke(dev, _ace_get_##kernel_name(), dtype, n)

    /* ACE_INVOKE_ASYNC: 在流上异步执行（stream 位于 n 之后） */
    #define ACE_INVOKE_ASYNC(dev, kernel_name, dtype, n, stream, ...) \
        KInvoker(__VA_ARGS__).invoke_async(dev, _ace_get_##kernel_name(), dtype, n, stream)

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

    /* ACE_INVOKE_ASYNC: 在流上异步执行（stream 位于 n 之后） */
    #define ACE_INVOKE_ASYNC(dev, kernel_name, dtype, n, stream, ...) \
        ace_kernel_invoke_async(dev, _ace_get_##kernel_name(), dtype, n, \
            (void*[]){ _ACE_ARGS(__VA_ARGS__) }, \
            (size_t[]){ _ACE_SIZES(__VA_ARGS__) }, \
            _ACE_NARGS(__VA_ARGS__), stream)
#endif

#endif /* ACE_H */
