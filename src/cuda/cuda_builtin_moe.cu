/**
 * @file cuda_builtin_moe.cu
 * @brief CUDA 后端内置 MoE / INT8 GEMM 内核（构建期 nvcc 静态编译为 fatbin）
 *
 * 覆盖：
 *   builtin_topk_softmax  (T, E, K, normalize, logits, idx, weights)
 *   builtin_moe_route     (T, K, E, idx, offsets, slot_map)
 *   builtin_moe_tile_alloc(E, TM, offsets, tile_expert, tile_row0, num_tiles)
 *   builtin_moe_gather_{f32,f16,bf16}
 *   builtin_moe_combine_{f32,f16,bf16}
 *   builtin_gemm_i8_{f32,f16,bf16}
 */
#include "../moe_device.h"

extern "C" __global__ void __launch_bounds__(128)
builtin_topk_softmax(int T, int E, int K, int normalize,
                     const float* logits, int* idx, float* weights) {
    ace_topk_softmax_body(T, E, K, normalize, logits, idx, weights);
}

extern "C" __global__ void __launch_bounds__(128)
builtin_moe_route(int T, int K, int E, const int* idx, int* offsets, int* slot_map) {
    ace_moe_route_body(T, K, E, idx, offsets, slot_map);
}

extern "C" __global__ void
builtin_moe_tile_alloc(int E, int TM, const int* offsets,
                       int* tile_expert, int* tile_row0, int* num_tiles) {
    ace_moe_tile_alloc_body(E, TM, offsets, tile_expert, tile_row0, num_tiles);
}

#define ACE_MOE_T_ENTRIES(DT, SFX) \
extern "C" __global__ void __launch_bounds__(128) \
builtin_moe_gather_##SFX(int Tn, int K, int D, const DT* x, const int* slot_map, \
                         const float* weights, DT* sorted_x, float* sorted_weights) { \
    ace_moe_gather_body<DT>(Tn, K, D, x, slot_map, weights, sorted_x, sorted_weights); \
} \
extern "C" __global__ void __launch_bounds__(128) \
builtin_moe_combine_##SFX(int Tn, int K, int D, const DT* sorted_y, const int* slot_map, \
                          const float* weights, DT* out) { \
    ace_moe_combine_body<DT>(Tn, K, D, sorted_y, slot_map, weights, out); \
} \
extern "C" __global__ void __launch_bounds__(128) \
builtin_gemm_i8_##SFX(int M, int N, int K, const DT* x, const unsigned int* w, \
                      const float* sc, DT* y) { \
    ace_gemm_i8_body<DT>(M, N, K, x, w, sc, y); \
} \
extern "C" __global__ void __launch_bounds__(128) \
builtin_moe_gemm_i8_##SFX(int E, int N, int K, int TM, int cap, \
                          const int* tile_expert, const int* tile_row0, \
                          const int* offsets, const int* num_tiles, \
                          const DT* sorted_x, const unsigned int* w, \
                          const float* sc, DT* sorted_y) { \
    ace_moe_gemm_i8_body<DT>(E, N, K, TM, cap, tile_expert, tile_row0, offsets, \
                             num_tiles, sorted_x, w, sc, sorted_y); \
} \
extern "C" __global__ void __launch_bounds__(128) \
builtin_gemm_i8_a8_##SFX(int M, int N, int K, const signed char* xq, \
                         const float* xsc, const unsigned int* w, \
                         const float* sc, DT* y) { \
    ace_gemm_i8_a8_body<DT>(M, N, K, xq, xsc, w, sc, y); \
}

ACE_MOE_T_ENTRIES(float, f32)
ACE_MOE_T_ENTRIES(__half, f16)
ACE_MOE_T_ENTRIES(ace_bf16_t, bf16)
