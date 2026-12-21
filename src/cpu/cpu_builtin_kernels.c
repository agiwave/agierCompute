/**
 * @file cpu_builtin_kernels.c
 * @brief CPU 后端内置内核实现
 *
 * CPU 作为参考后端，以与 GPU 完全一致的语义模拟实现全部内置内核。
 * 这里不做性能特化，只保证任意形状/任意 dtype 都正确；调用方不区分设备。
 */
#include "ace.h"
#include "../ace_backend_api.h"

static ace_error_t cpu_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs) {
    (void)dev;
    (void)cfg;
    (void)sizes;
    if (!args || nargs != 11) return ACE_ERROR_INVALID;
    int S = *(const int*)args[0];
    int h_k = *(const int*)args[1];
    int h_v = *(const int*)args[2];
    int pair_mode = *(const int*)args[3];
    const void* q = args[4];
    const void* k = args[5];
    const void* v = args[6];
    const float* gate = (const float*)args[7];
    const float* beta = (const float*)args[8];
    float* state = (float*)args[9];
    void* o = args[10];
    if (S <= 0 || h_k <= 0 || h_v <= 0) return ACE_ERROR_INVALID;
    for (int head = 0; head < h_v; head++) {
        for (int col = 0; col < S; col++) {
            ace_cpu_gdn_step(dtype, q, k, v, gate, beta, state, o,
                             S, h_k, h_v, pair_mode, NULL,
                             head, col / 32, col % 32, 0);
        }
    }
    return ACE_OK;
}

void cpu_register_builtin_kernels(void) {
    ace_builtin_register("CPU", "builtin_gdn_step", cpu_builtin_gdn_step_launch);
}
