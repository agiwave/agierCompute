/**
 * @file engine_primitives.c
 * @brief CPU 复杂原语实现（通过 ACE_API 内置到核心/CPU 后端）
 *
 * 设计目的：
 *   与 GPU 后端（NVRTC/HIPRTC/OpenCL/Vulkan 在 JIT 时注入 __device__ 实现）
 *   对称，CPU 侧的集合原语也由后端提供，而不是把几十行位操作实现写进
 *   include/ace.h 的 _ACE_CPU_KERNEL_MEMBERS 宏里（每个内核结构体都会内联一份）。
 *
 *   include/ace.h 中只保留 ACE_API 函数声明 + 一行薄转发（k_f32_to_f16、
 *   atomic_add 等），真实实现集中在本文件，随 ace_core 导出，用户程序无需
 *   额外链接即可使用；编译器内建与平台分叉也不再污染公共头文件。
 *
 * 语义与 CUDA/HIP/OpenCL/Vulkan 前缀中的同名原语严格一致（五端统一）。
 */
#include "ace.h"
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#if defined(_MSC_VER)
  #include <windows.h>   /* MemoryBarrier() */
#endif

/* ----------------------------------------------------------------------------
 * CPU 原子原语（由 ace_core 导出，头文件仅 ACE_API 声明 + 薄转发）
 *
 * 把编译器内建与平台分叉（MSVC Interlocked / GCC-Clang __atomic）集中在本文件，
 * 避免 include/ace.h 暴露 <intrin.h> 与 #if _MSC_VER 等实现细节。
 * CPU 后端在 OpenMP 并行路径下会有多线程同时执行同一内核，因此这些必须是
 * 真正的原子操作；浮点 atomicAdd 无硬件内建，通过整数位模式 CAS 循环实现。
 * ---------------------------------------------------------------------------- */
#if defined(_MSC_VER)
  #include <intrin.h>

  int ace_cpu_atomic_add_i32(int* p, int v) {
      return (int)_InterlockedExchangeAdd((volatile long*)p, (long)v);
  }
  long long ace_cpu_atomic_add_i64(long long* p, long long v) {
      return _InterlockedExchangeAdd64(p, v);
  }
  float ace_cpu_atomic_add_f32(float* p, float v) {
      volatile long* ip = (volatile long*)p;
      long old = _InterlockedCompareExchange(ip, 0, 0), desired;
      float fo, fn;
      for (;;) {
          memcpy(&fo, &old, sizeof(float));
          fn = fo + v;
          memcpy(&desired, &fn, sizeof(float));
          long prev = _InterlockedCompareExchange(ip, desired, old);
          if (prev == old) return fo;
          old = prev;
      }
  }
  double ace_cpu_atomic_add_f64(double* p, double v) {
      volatile __int64* ip = (volatile __int64*)p;
      __int64 old = _InterlockedCompareExchange64(ip, 0, 0), desired;
      double fo, fn;
      for (;;) {
          memcpy(&fo, &old, sizeof(double));
          fn = fo + v;
          memcpy(&desired, &fn, sizeof(double));
          __int64 prev = _InterlockedCompareExchange64(ip, desired, old);
          if (prev == old) return fo;
          old = prev;
      }
  }
  int ace_cpu_atomic_cas_i32(int* p, int expected, int val) {
      return (int)_InterlockedCompareExchange((volatile long*)p, (long)val, (long)expected);
  }
  int ace_cpu_atomic_xchg_i32(int* p, int v) {
      return (int)_InterlockedExchange((volatile long*)p, (long)v);
  }
  int ace_cpu_atomic_and_i32(int* p, int v) {
      return (int)_InterlockedAnd((volatile long*)p, (long)v);
  }
  int ace_cpu_atomic_or_i32(int* p, int v) {
      return (int)_InterlockedOr((volatile long*)p, (long)v);
  }
  int ace_cpu_atomic_xor_i32(int* p, int v) {
      return (int)_InterlockedXor((volatile long*)p, (long)v);
  }
  int ace_cpu_atomic_max_i32(int* p, int v) {
      int old = (int)_InterlockedCompareExchange((volatile long*)p, 0, 0);
      while (v > old) {
          int prev = (int)_InterlockedCompareExchange((volatile long*)p, (long)v, (long)old);
          if (prev == old) break;
          old = prev;
      }
      return old;
  }
  int ace_cpu_atomic_min_i32(int* p, int v) {
      int old = (int)_InterlockedCompareExchange((volatile long*)p, 0, 0);
      while (v < old) {
          int prev = (int)_InterlockedCompareExchange((volatile long*)p, (long)v, (long)old);
          if (prev == old) break;
          old = prev;
      }
      return old;
  }

#else /* GCC / Clang */

  int ace_cpu_atomic_add_i32(int* p, int v) {
      return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
  }
  long long ace_cpu_atomic_add_i64(long long* p, long long v) {
      return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
  }
  float ace_cpu_atomic_add_f32(float* p, float v) {
      uint32_t* ip = (uint32_t*)p;
      uint32_t old = __atomic_load_n(ip, __ATOMIC_SEQ_CST), desired;
      float fo, fn;
      do {
          memcpy(&fo, &old, sizeof(float));
          fn = fo + v;
          memcpy(&desired, &fn, sizeof(float));
      } while (!__atomic_compare_exchange_n(ip, &old, desired, false,
                                            __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
      return fo;
  }
  double ace_cpu_atomic_add_f64(double* p, double v) {
      uint64_t* ip = (uint64_t*)p;
      uint64_t old = __atomic_load_n(ip, __ATOMIC_SEQ_CST), desired;
      double fo, fn;
      do {
          memcpy(&fo, &old, sizeof(double));
          fn = fo + v;
          memcpy(&desired, &fn, sizeof(double));
      } while (!__atomic_compare_exchange_n(ip, &old, desired, false,
                                            __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
      return fo;
  }
  int ace_cpu_atomic_max_i32(int* p, int v) {
      int old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
      while (v > old) {
          if (__atomic_compare_exchange_n(p, &old, v, false,
                                          __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) break;
      }
      return old;
  }
  int ace_cpu_atomic_min_i32(int* p, int v) {
      int old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
      while (v < old) {
          if (__atomic_compare_exchange_n(p, &old, v, false,
                                          __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) break;
      }
      return old;
  }
  int ace_cpu_atomic_cas_i32(int* p, int expected, int val) {
      int old = expected;
      __atomic_compare_exchange_n(p, &old, val, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
      return old; /* 成功时等于 expected，失败时为当前值 —— 均为“旧值”，符合 atomicCAS 语义 */
  }
  int ace_cpu_atomic_xchg_i32(int* p, int v) {
      return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST);
  }
  int ace_cpu_atomic_and_i32(int* p, int v) {
      return __atomic_fetch_and(p, v, __ATOMIC_SEQ_CST);
  }
  int ace_cpu_atomic_or_i32(int* p, int v) {
      return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST);
  }
  int ace_cpu_atomic_xor_i32(int* p, int v) {
      return __atomic_fetch_xor(p, v, __ATOMIC_SEQ_CST);
  }

#endif

/* inc/dec 复用整数原子加，避免额外导出符号 */
int ace_cpu_atomic_inc_i32(int* p) { return ace_cpu_atomic_add_i32(p, 1); }
int ace_cpu_atomic_dec_i32(int* p) { return ace_cpu_atomic_add_i32(p, -1); }

/* ---------- FP16 (IEEE 754 binary16, little-endian 位模式) <-> FP32 ---------- */

float ace_cpu_f16_to_f32(unsigned short h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t u;
    if (exp == 0u) {
        if (man == 0u) u = sign;
        else {
            float v = (float)man * 5.9604644775390625e-8f; /* 2^-24 */
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        /* inf / NaN：NaN 按 IEEE 硬件语义置 quiet 位并保留载荷 */
        u = sign | (man ? 0x7FC00000u : 0x7F800000u) | (man << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

unsigned short ace_cpu_f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t absu = u & 0x7FFFFFFFu;
    if (absu >= 0x7F800000u)
        return (unsigned short)(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));
    if (absu < 0x38800000u) { /* FP16 次正规数/下溢（round-to-nearest-even） */
        if (absu < 0x33000000u) return (unsigned short)sign;
        uint32_t e = absu >> 23;
        uint32_t mant = (absu & 0x7FFFFFu) | 0x800000u;
        uint32_t shift = 126u - e;
        uint32_t k = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t hval = 1u << (shift - 1u);
        if (rem > hval || (rem == hval && (k & 1u))) k++;
        return (unsigned short)(sign | k);
    }
    uint32_t exp = (absu >> 23) - 112u;
    uint32_t mant = absu & 0x7FFFFFu;
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) m++;
    if (m >= 1024u) { m = 0u; exp++; }
    if (exp >= 31u) return (unsigned short)(sign | 0x7C00u);
    return (unsigned short)(sign | (exp << 10) | m);
}

/* ---------- BF16 (截断高位, round-to-nearest-even) <-> FP32 ---------- */

float ace_cpu_bf16_to_f32(unsigned short h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

unsigned short ace_cpu_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return (unsigned short)((u >> 16) | 0x40u); /* NaN 保活 */
    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/* ---------- int8x4 点积累加 / 融合乘加 ---------- */

int ace_cpu_dot4_i8(int a, int b, int c) {
    int s = c;
    s += (int)(signed char)(a & 255) * (int)(signed char)(b & 255);
    s += (int)(signed char)((a >> 8) & 255) * (int)(signed char)((b >> 8) & 255);
    s += (int)(signed char)((a >> 16) & 255) * (int)(signed char)((b >> 16) & 255);
    s += (int)(signed char)((a >> 24) & 255) * (int)(signed char)((b >> 24) & 255);
    return s;
}

float ace_cpu_fma(float a, float b, float c) {
    return fmaf(a, b, c);
}

/* 内存写可见性屏障：与 GPU 后端 JIT 注入的 k_threadfence /
 * k_threadfence_system 语义对齐。CPU 侧统一用顺序一致屏障，
 * 既保证同进程其他线程可见，也保证跨设备/宿主可见。 */
void ace_cpu_threadfence(void) {
#if defined(_MSC_VER)
    MemoryBarrier();
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

/* ---------- 块级集合原语骨架（归约 / 前缀扫描） ----------
 * 与 GPU 后端 JIT 注入的 k_reduce_xxx / k_prefix_scan 语义一致：
 *   - work 为 ACE_SHARED(T, work, N) 分配的共享工作区，N >= bsize；
 *   - combine(dst, src) 为元素二元运算，由头文件薄转发以 X 自带运算符提供，
 *     避免在此复刻 fp16/bf16 仿真语义造成双份真源；
 *   - 结果写入 work[0]（归约）或 work[LID]（扫描），对所有线程可见。
 *
 * 采用「先并行写槽 + 一次屏障 + lid==0 顺序归约/扫描 + 一次屏障」，
 * 固定 2 次屏障，支持任意 bsize（含非 2 的幂），在 CPU 上彻底消除
 * 通用树形归约的 log2(BSIZE) 次屏障风暴；OpenMP 屏障由 ace_cpu_barrier
 * 委托给 CPU 后端，非并行区（bsize==1）自动退化为无屏障空操作。 */
void ace_cpu_block_reduce(const void* val, void* work, int lid, int bsize,
                          size_t elem_size, ace_cpu_combine_fn combine) {
    unsigned char* w = (unsigned char*)work;
    memcpy(w + (size_t)lid * elem_size, val, elem_size);
    ace_cpu_barrier();
    if (lid == 0) {
        for (int i = 1; i < bsize; i++)
            combine(w, w + (size_t)i * elem_size);
    }
    ace_cpu_barrier();
}

void ace_cpu_block_scan(const void* val, void* work, int lid, int bsize,
                        size_t elem_size, ace_cpu_combine_fn combine) {
    unsigned char* w = (unsigned char*)work;
    memcpy(w + (size_t)lid * elem_size, val, elem_size);
    ace_cpu_barrier();
    if (lid == 0) {
        for (int i = 1; i < bsize; i++)
            combine(w + (size_t)i * elem_size, w + (size_t)(i - 1) * elem_size);
    }
    ace_cpu_barrier();
}
