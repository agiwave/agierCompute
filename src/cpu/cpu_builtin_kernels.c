/**
 * @file cpu_builtin_kernels.c
 * @brief CPU 后端内置内核实现
 *
 * CPU 作为参考后端，以与 GPU 完全一致的语义模拟实现全部内置内核。
 * 这里不做性能特化，只保证任意形状/任意 dtype 都正确；调用方不区分设备。
 * 实现完全由 CPU 后端持有，core 侧不包含任何内置内核的计算源码。
 */
#include "ace.h"
#include "../ace_backend_api.h"

#include <math.h>

static float cpu_gdn_load_elem(const void* base, size_t idx, ace_dtype_t dtype) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32: return ((const float*)base)[idx];
        case ACE_DTYPE_FLOAT64: return (float)((const double*)base)[idx];
        case ACE_DTYPE_INT32:   return (float)((const int32_t*)base)[idx];
        case ACE_DTYPE_INT64:   return (float)((const int64_t*)base)[idx];
        case ACE_DTYPE_FLOAT16: return float16_to_float(((const ace_float16_t*)base)[idx]);
        case ACE_DTYPE_BFLOAT16: return bfloat16_to_float(((const ace_bfloat16_t*)base)[idx]);
        case ACE_DTYPE_INT8:    return (float)((const int8_t*)base)[idx];
        case ACE_DTYPE_UINT8:
        case ACE_DTYPE_BOOL:    return (float)((const uint8_t*)base)[idx];
        case ACE_DTYPE_INT16:   return (float)((const int16_t*)base)[idx];
        default:                return 0.0f;
    }
}

static void cpu_gdn_store_elem(void* base, size_t idx, ace_dtype_t dtype, float v) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32: ((float*)base)[idx] = v; break;
        case ACE_DTYPE_FLOAT64: ((double*)base)[idx] = (double)v; break;
        case ACE_DTYPE_INT32:   ((int32_t*)base)[idx] = (int32_t)v; break;
        case ACE_DTYPE_INT64:   ((int64_t*)base)[idx] = (int64_t)v; break;
        case ACE_DTYPE_FLOAT16: ((ace_float16_t*)base)[idx] = float_to_float16(v); break;
        case ACE_DTYPE_BFLOAT16: ((ace_bfloat16_t*)base)[idx] = float_to_bfloat16(v); break;
        case ACE_DTYPE_INT8:    ((int8_t*)base)[idx] = (int8_t)v; break;
        case ACE_DTYPE_UINT8:
        case ACE_DTYPE_BOOL:    ((uint8_t*)base)[idx] = (uint8_t)v; break;
        case ACE_DTYPE_INT16:   ((int16_t*)base)[idx] = (int16_t)v; break;
        default: break;
    }
}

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

    /* 每列独立：decay 先于 rank-1 更新，从更新后的 state 读出 o。 */
    for (int head = 0; head < h_v; head++) {
        int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k);
        float g = expf(gate[head]);
        float b = beta[head];
        for (int col = 0; col < S; col++) {
            float sk = 0.0f;
            for (int i = 0; i < S; i++) {
                float si = state[((size_t)i * h_v + head) * S + col];
                sk += (si * g) * cpu_gdn_load_elem(k, (size_t)qh * S + i, dtype);
            }
            float delta = (cpu_gdn_load_elem(v, (size_t)head * S + col, dtype) - sk) * b;
            float ov = 0.0f;
            for (int i = 0; i < S; i++) {
                float kk = cpu_gdn_load_elem(k, (size_t)qh * S + i, dtype);
                size_t off = ((size_t)i * h_v + head) * S + col;
                float si = state[off] * g + kk * delta;
                state[off] = si;
                ov += si * cpu_gdn_load_elem(q, (size_t)qh * S + i, dtype);
            }
            cpu_gdn_store_elem(o, (size_t)head * S + col, dtype,
                               ov * (1.0f / sqrtf((float)S)));
        }
    }
    return ACE_OK;
}

void cpu_register_builtin_kernels(void) {
    ace_builtin_register("CPU", "builtin_gdn_step", cpu_builtin_gdn_step_launch);
}
