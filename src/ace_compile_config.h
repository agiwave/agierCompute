/**
 * @file ace_compile_config.h
 * @brief 内部头文件：每内核 JIT 编译配置（暂不对外暴露）
 *
 * 用户只需包含 ace.h；此头文件仅由引擎内部、后端插件与测试引用。
 */
#ifndef ACE_COMPILE_CONFIG_H
#define ACE_COMPILE_CONFIG_H

#include "ace.h"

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
    int max_threads;  /* >0: 生成 __launch_bounds__(max_threads)（CUDA/HIP；影响寄存器/occupancy） */
    int max_regs;     /* >0: 每线程寄存器上限（CUDA: --maxrregcount=N；其余后端忽略） */
    int opt_level;    /* 优化级别：0=后端默认（HIP -O2）；3=启用 -O3（HIP；CUDA/NVRTC 无此旋钮） */
} ace_compile_config_t;

/* 编译配置辅助：返回全默认配置 */
static inline ace_compile_config_t ace_compile_default(void) {
    ace_compile_config_t c = {0, 0, 0, 0u, 0, 0, 0};
    return c;
}

#ifdef __cplusplus
extern "C" {
#endif

/* 设置内核的 JIT 编译配置（影响各后端编译选项与缓存键）。
 * config 为 NULL 时恢复默认配置。返回 ACE_OK/ACE_ERROR_INVALID。 */
ACE_API ace_error_t ace_kernel_set_config(ace_kernel_t kernel,
                                          const ace_compile_config_t* config);

/* 查询内核当前的编译配置 */
ACE_API ace_error_t ace_kernel_get_config(ace_kernel_t kernel,
                                          ace_compile_config_t* out);

#ifdef __cplusplus
}
#endif

#endif /* ACE_COMPILE_CONFIG_H */
