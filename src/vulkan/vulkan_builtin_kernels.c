/**
 * @file vulkan_builtin_kernels.c
 * @brief Vulkan 后端内置高性能内核
 *
 * 内置内核由后端持有源码并注册，调用方通过同一 ACE_INVOKE / inline 封装使用，
 * 不区分设备。S<=128 走 row-group GDN DSL（软件渲染器自动切换为无屏障串行
 * 变体）；S>128 走一线程一列的通用路径，保证任意形状都有实现。
 */
#include "vulkan_backend.h"

#include <string.h>

#ifdef VULKAN_AVAILABLE

static const char* VK_BUILTIN_GDN_STEP_DSL_SRC =
    "void builtin_gdn_step(int S, int h_k, int h_v, int pair_mode, \n"
    "                      T* q, T* k, T* v, \n"
    "                      float* gate, float* beta, \n"
    "                      float* state, T* o) { \n"
    "    ACE_SHARED(float, work, 256); \n"
    "    k_gdn_step(q, k, v, gate, beta, state, o, S, h_k, h_v, pair_mode, work); \n"
    "} \n";

static const char* VK_BUILTIN_GDN_STEP_SERIAL_SRC =
    "void builtin_gdn_step(int S, int h_k, int h_v, int pair_mode, \n"
    "                      T* q, T* k, T* v, \n"
    "                      float* gate, float* beta, \n"
    "                      float* state, T* o) { \n"
    "    int idx = GID; \n"
    "    int cols = h_v * S; \n"
    "    if (idx >= cols) return; \n"
    "    int h = idx / S; \n"
    "    int j = idx - h * S; \n"
    "    int qh = (pair_mode == 0) ? (h / (h_v / h_k)) : (h % h_k); \n"
    "    float g = kexp(gate[h]); \n"
    "    float b = beta[h]; \n"
    "    float sk = 0.0f; \n"
    "    for (int i = 0; i < S; i++) \n"
    "        sk += (state[((i * h_v) + h) * S + j] * g) * k_to_float(k[qh * S + i]); \n"
    "    float d = (k_to_float(v[h * S + j]) - sk) * b; \n"
    "    float ov = 0.0f; \n"
    "    for (int i = 0; i < S; i++) { \n"
    "        float kk = k_to_float(k[qh * S + i]); \n"
    "        int off = ((i * h_v) + h) * S + j; \n"
    "        float si = state[off] * g + kk * d; \n"
    "        state[off] = si; \n"
    "        ov += si * k_to_float(q[qh * S + i]); \n"
    "    } \n"
    "    o[h * S + j] = k_from_float(ov * krsqrt((float)S)); \n"
    "} \n";

ace_error_t vk_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs) {
    (void)cfg;
    if (!dev || nargs != 11 || !args || !sizes) return ACE_ERROR_INVALID;

    int S = *(const int*)args[0];
    int h_v = *(const int*)args[2];
    if (S <= 0 || h_v <= 0) return ACE_ERROR_INVALID;

    int fast = (S <= 128);
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = fast ? -3001 : -3002;
    def.name = "builtin_gdn_step";
    def.src = fast ? VK_BUILTIN_GDN_STEP_DSL_SRC : VK_BUILTIN_GDN_STEP_SERIAL_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = fast
        ? ace_launch_gdn_step(h_v, S)
        : ace_launch_1d((size_t)h_v * (size_t)S, 256);

    size_t arg_sizes[32];
    for (int i = 0; i < nargs; i++) arg_sizes[i] = (size_t)sizes[i];
    return vk_kernel_launch(dev, &def, &c, args, arg_sizes, nargs);
}

#endif /* VULKAN_AVAILABLE */
