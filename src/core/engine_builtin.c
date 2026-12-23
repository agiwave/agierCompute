/**
 * @file engine_builtin.c
 * @brief 内置高性能内核的名称表（句柄注册）
 *
 * 核心只定义内置内核的名字，不提供任何统一实现：每个后端必须在自己的
 * *_builtin_kernels.c 中为全部内置内核提供高性能实现（无法特化的后端以等价
 * 语义模拟实现），并在 ace_backend_init_extra() 中注册。这样内置内核才能
 * 真正发挥各后端的能力，而不是退化成 core 里的一份通用代码。
 *
 * 调用方通过 ace_builtin_kernel(name) / include/ace.h 的 inline 封装 /
 * ACE_INVOKE(dev, builtin_xxx, ...) 使用，不需要感知后端差异。
 */
#include "engine_internal.h"

#include <string.h>

static const char* const g_builtin_kernel_names[] = {
    "builtin_gdn_step",
    "builtin_gdn_scan",
    "builtin_gemv",
    "builtin_gemv_batch",
    "builtin_gemv_topk",
    "builtin_attention",
    "builtin_attention_sel",
    "builtin_qsa_block_score",
    "builtin_qsa_block_topk",
    "builtin_topk_softmax",
    "builtin_moe_route",
    "builtin_moe_tile_alloc",
    "builtin_moe_gather",
    "builtin_moe_combine",
    "builtin_gemm",
    "builtin_moe_gemm",
    "builtin_moe_gu_sw",
    "builtin_moe_dec_gu",
    "builtin_moe_dec_dn",
    "ace_llm_moe_gu_kq",
    "ace_llm_moe_down_kq",
};

ace_kernel_t ace_builtin_kernel(const char* name) {
    if (!name) return NULL;
    size_t n = sizeof(g_builtin_kernel_names) / sizeof(g_builtin_kernel_names[0]);
    for (size_t i = 0; i < n; i++) {
        if (strcmp(name, g_builtin_kernel_names[i]) == 0) {
            return ace_kernel_register_builtin(name);
        }
    }
    return NULL;
}
