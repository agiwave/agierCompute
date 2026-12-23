/**
 * @file hip_builtin_qsa.cpp
 * @brief HIP 后端内置 QSA indexer 内核（块打分 + 块选择），构建期静态编译为 hsaco
 *
 * 与 CUDA 版本共用 src/qsa_select_device.h。两个内核都只处理 FP32：
 * indexer key 在 Strata 里就是 FP32（拒绝 FP16/INT8，选择边界对舍入敏感），
 * 所以这里没有 f16/bf16 实例，dtype 参数对内容没有影响。
 *
 * 与所有其他内置内核一样，调用方只写一份 ACE_INVOKE / inline 封装，
 * 由后端按设备与形状选择入口。
 */
#include "../qsa_select_device.h"

/* 一个 wave 一个 (m, b)，grid = (ceil(nblk / waves), M)。 */
extern "C" __global__ void __launch_bounds__(256)
builtin_qsa_block_score(int M, int nblk, int Hq, int D,
                        const float* Q, const float* K,
                        float* S, int sstride) {
    ace_qsa_block_score_body(M, nblk, Hq, D, Q, K, S, sstride);
}

/* 多 query × 同一块的分块打分（Hq=4、D=128）：4 个 lane 一组持一条 query
 * （每个 lane 4 个 head × 32 维，Q 常驻寄存器）。grid = (块分片, ceil(M/QG))，
 * 128 线程 = 32 组；QG 是一条 query 占几组、BG 是一轮里有几个块。 */
extern "C" __global__ void __launch_bounds__(128)
builtin_qsa_block_score_tile(int M, int nblk, int Hq, int D,
                             const float* Q, const float* K,
                             float* S, int sstride, int QG, int BG) {
    (void)Hq;
    (void)D;
    ace_qsa_block_score_tile_body<128>(M, nblk, Q, K, S, sstride, QG, BG);
}

/* 一行一个 block，grid = M。decode（M 很小）时整个 topk 只有一个 workgroup，
 * 用 1024 线程把单行的访存并行度拉满；prefill 一行一个 workgroup 已经填满
 * GPU，用 256 线程保持占用率。两个实例编进同一个 hsaco，由 launcher 按 M 选。 */
extern "C" __global__ void __launch_bounds__(256)
builtin_qsa_block_topk(int M, int N, int block, int top_k, int nblk, int sstride,
                       const float* S, int* cells, int* ncells, int sel_stride) {
    ace_qsa_block_topk_body<256>(M, N, block, top_k, nblk, sstride,
                                 S, cells, ncells, sel_stride);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_qsa_block_topk_wide(int M, int N, int block, int top_k, int nblk, int sstride,
                            const float* S, int* cells, int* ncells, int sel_stride) {
    ace_qsa_block_topk_body<1024>(M, N, block, top_k, nblk, sstride,
                                  S, cells, ncells, sel_stride);
}

/* 键缓存版：每线程把 nbid/1024 个键（8 或 16 个）读进寄存器，后面 4 级直方图 +
 * 计数 + 输出都不再回全局。launcher 保证 nbid <= 1024*PER（128k 上下文需要 32
 * 个/线程，1024 线程下 64 个 VGPR 不够，会溢出到 scratch，所以不用缓存版）。 */
extern "C" __global__ void __launch_bounds__(1024)
builtin_qsa_block_topk_c8(int M, int N, int block, int top_k, int nblk, int sstride,
                          const float* S, int* cells, int* ncells, int sel_stride) {
    ace_qsa_block_topk_body<1024, 8>(M, N, block, top_k, nblk, sstride,
                                     S, cells, ncells, sel_stride);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_qsa_block_topk_c16(int M, int N, int block, int top_k, int nblk, int sstride,
                           const float* S, int* cells, int* ncells, int sel_stride) {
    ace_qsa_block_topk_body<1024, 16>(M, N, block, top_k, nblk, sstride,
                                      S, cells, ncells, sel_stride);
}

/* 每行多 workgroup 版（decode 128k）：一次调用里串 hist×4 → count → emit，
 * grid = (nchunk, M)，由 launcher 依次提交。 */
extern "C" __global__ void __launch_bounds__(1024)
builtin_qsa_topk_pw_hist(int M, int N, int block, int top_k, int nblk, int sstride,
                         int sel_stride, const float* S, int* partCur,
                         const int* partPrev, int nchunk, int level,
                         int* statePrev, int* stateNext) {
    ace_qsa_pw_hist_body<1024>(M, N, block, top_k, nblk, sstride, sel_stride,
                               S, partCur, partPrev, nchunk, level,
                               statePrev, stateNext);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_qsa_topk_pw_count(int M, int N, int block, int top_k, int nblk, int sstride,
                          int sel_stride, const float* S, const int* partPrev,
                          int nchunk, int* statePrev, int* stateNext, int* cnt) {
    ace_qsa_pw_count_body<1024>(M, N, block, top_k, nblk, sstride, sel_stride,
                                S, partPrev, nchunk, statePrev, stateNext, cnt);
}

extern "C" __global__ void __launch_bounds__(1024)
builtin_qsa_topk_pw_emit(int M, int N, int block, int top_k, int nblk, int sstride,
                         int sel_stride, const float* S, const int* cnt, int nchunk,
                         const int* statePrev, int* cells, int* ncells) {
    ace_qsa_pw_emit_body<1024>(M, N, block, top_k, nblk, sstride, sel_stride,
                               S, cnt, nchunk, statePrev, cells, ncells);
}
