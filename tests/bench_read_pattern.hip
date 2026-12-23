/* 纯读微基准：只判定"这套读模式的上限是多少"，不做任何解码与乘加。
 *
 * 判据（来自协调要求）：同一份真实 GGUF 字节，只把读到的字节累加成一个校验和。
 *   - 若纯读 ≈ 35 GB/s  -> 瓶颈是读模式（块步长不连续、粒度太细），优化方向是向量化/合并访问
 *   - 若纯读 >= 200 GB/s -> 瓶颈是 global->寄存器->LDS->寄存器 + 每 stage 两次屏障这条链
 *
 * 三种线程到字节的映射：
 *   m0  每线程取自己的块（块长 144/176/210/136 B，块间不连续，块内按 16 B 读）
 *   m1  连续线程取连续 16 B（全域合并）
 *   m2  每线程取自己的块，但按 32 位粒度读（对照 m0：看粒度的影响）
 *
 * 另有"三点实验"（a/b/c + 一档对照 d，见 read_stage_bw 的注释）：同一套映射、每 stage
 * 推进 64 个 K 值，只变"每 stage 一次屏障"与"每 CU 的 block 数"，用来把屏障代价与
 * 并发收益分开量；以及"增量阶梯"（STEP 1..4 + 4'/4c/4b，见 ladder_bw 与 ladder_body_bw
 * 的注释）：同一套取数映射下逐段加上 Q4_K 解码、LDS 往返、完整内层（88 个 uint4 的
 * LDS 读 ± 1024 条 dp4a），看每一段各值多少。
 *
 * 不碰库内任何文件、不加注册名、不需要 ace 头；设备缓冲直接用 HIP 运行时。
 * 用法：MOE_GGUF=<path> ./bench_read_pattern [cuda|hip] [GiB]
 */
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CK(x)                                                                     \
    do {                                                                          \
        hipError_t e_ = (x);                                                      \
        if (e_ != hipSuccess) {                                                   \
            printf("HIP 失败 %s @%d: %s\n", #x, __LINE__, hipGetErrorString(e_)); \
            exit(2);                                                              \
        }                                                                         \
    } while (0)

/* m0/m2：每线程负责一个"逻辑块"，块内按 16 B（或 4 B）读完自己的块 */
__global__ void read_own_block(const unsigned int* __restrict__ src, size_t nblk, int bw,
                               unsigned int* __restrict__ sink) {
    unsigned int s = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (bw == 16) {
        for (size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x; b < nblk; b += stride) {
            const uint4* p = (const uint4*)((const char*)src + b * 144);
            /* 块内的 9 个 uint4 全部读并全部进校验和：少读一个就会被算成虚高带宽
             * （曾经只读 1 个，把 144 B 那行报成了 1570 GB/s）。 */
            for (int i = 0; i < 9; i++) {
                uint4 v = p[i];
                s += v.x ^ v.y ^ v.z ^ v.w;
            }
        }
    } else {
        for (size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x; b < nblk; b += stride) {
            const unsigned int* p = (const unsigned int*)((const char*)src + b * 144);
            for (int i = 0; i < 36; i++) s += p[i];
        }
    }
    if (s == 0xdeadbeefu) sink[threadIdx.x] = s;
}

/* m1：连续线程读连续 16 B */
__global__ void read_coalesced(const uint4* __restrict__ src, size_t n16,
                               unsigned int* __restrict__ sink) {
    unsigned int s = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
        uint4 v = src[i];
        s += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0xdeadbeefu) sink[threadIdx.x] = s;
}

/* 同一内核换块长：用 blk 参数化，映射与 m0 完全一致，只改步长 */
__global__ void read_own_block_len(const unsigned int* __restrict__ src, size_t nblk, int blk,
                                   unsigned int* __restrict__ sink) {
    unsigned int s = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const int n16 = blk / 16;
    for (size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x; b < nblk; b += stride) {
        const uint4* p = (const uint4*)((const char*)src + b * (size_t)blk);
        for (int i = 0; i < n16; i++) {
            uint4 v = p[i];
            s += v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (s == 0xdeadbeefu) sink[threadIdx.x] = s;
}

/* ============================================================================
 * 三点实验（a/b/c）+ 一档对照（d）：把"每 stage 一次屏障"和"每 CU 的 block 数"分开量
 *
 * 映射与 m2 完全相同（每线程一个 144 B 块、32 位粒度、块步长 144 B 不连续），只是
 * 把每个块切成 4 个 stage，一个 stage 推进 64 个 Q4_K 值 = 36 B = 9 个 dword——这正是
 * 分组 GEMM 内核里"每 stage 前进 64 个 K 值"的粒度。只变两件事：
 *   MODE 0：stage 之间不设屏障（上界）。注意它不等于 m2 的 351.5 GB/s 那一档：
 *           这里用 48 KB LDS 把每 CU 钉在 1 个 block，实测 516~555 GB/s，比 m2 高——
 *           351.5 只是 grid 1024、占用率不受控时的数（见 docs/KERNEL_BENCH.md §9.16）
 *   MODE 1：每 stage 一次 __syncthreads()
 *   MODE 2：与 MODE 1 是同一份代码，只把动态 LDS 从 48 KB 减到 24 KB，让每 CU 从
 *           1 个 block 变成 2 个（gfx906 每 CU 64 KB LDS）
 *   MODE 3：对照档。与 MODE 1 相比不加 block/CU，改成每轮读两个块，把同一时刻的
 *           工作集同样翻倍——用来把"并发翻倍"和"工作集翻倍"两个变量拆开
 *
 * 这里 LDS **只是占用率旋钮**，不真的搬数据。所以 (c) 回答的是"每 CU 并发翻倍能不能
 * 补回屏障的损失"，不是"LDS 布局减半后的真实内核"；后者要另做一版带 LDS 往返的。
 * 四个 MODE 编成四个独立符号，rocprof 才能按内核名分开归计数。
 * ============================================================================ */
#define RSP_DW_PER_STAGE 9      /* 一个 stage = 64 个 Q4_K 值 = 36 B */
#define RSP_STAGES 4            /* 一个 144 B 块 = 4 个 stage */

template <int MODE>
__global__ void read_stage_bw(const unsigned int* __restrict__ src, size_t nblk, int niter,
                              unsigned int* __restrict__ sink) {
    extern __shared__ unsigned int lds_pad[];   /* 只用于定占用率，不读写 */
    (void)lds_pad;
    const int NB = (MODE == 3) ? 2 : 1;         /* (d) 每轮两个块：工作集翻倍、block/CU 不变 */
    unsigned int s = 0;
    const size_t nt = (size_t)gridDim.x * (size_t)blockDim.x;
    const size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    for (int it = 0; it < niter; it++) {
        if (MODE == 4) {
            /* (e) 一个 144 B 块一次读完（9 个 uint4），每个块一次屏障 —— 对照"块头 4 +
             * 载荷 8 分 4 个 stage"的读法，量省掉块头复读值多少 */
            const size_t b = tid + (size_t)it * nt;
            if (b < nblk) {
                const uint4* const q = (const uint4*)((const char*)src + b * 144);
                #pragma unroll
                for (int i = 0; i < 9; i++) {
                    const uint4 v = q[i];
                    s += v.x ^ v.y ^ v.z ^ v.w;
                }
            }
            __syncthreads();
            continue;
        }
        /* stage 在外、块在内：与内核"所有线程一起推进同一 stage"的时序一致 */
        for (int st = 0; st < RSP_STAGES; st++) {
            #pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                const size_t b = tid + ((size_t)it * NB + nb) * nt;
                /* 屏障必须在条件之外：条件里的 __syncthreads() 会让块内线程数不一致 */
                if (b < nblk) {
                    const unsigned int* q =
                        (const unsigned int*)((const char*)src + b * 144) + st * RSP_DW_PER_STAGE;
                    #pragma unroll
                    for (int i = 0; i < RSP_DW_PER_STAGE; i++) s += q[i];
                }
            }
            if (MODE != 0) __syncthreads();
        }
    }
    if (s == 0xdeadbeefu) sink[threadIdx.x] = s;
}

/* 每个 MODE 一份启动 + 一次占用率核对（返回值是实测的每 CU 活跃 block 数） */
template <int MODE>
static int launch_stage(int grid, int lds_bytes, size_t nblk, int niter, const unsigned int* d,
                        unsigned int* sink) {
    if (MODE != 0)
        CK(hipFuncSetAttribute((const void*)&read_stage_bw<MODE>,
                               hipFuncAttributeMaxDynamicSharedMemorySize, lds_bytes));
    int occ = 0;
    CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, read_stage_bw<MODE>, 256,
                                                    (size_t)lds_bytes));
    read_stage_bw<MODE><<<grid, 256, (size_t)lds_bytes>>>(d, nblk, niter, sink);
    return occ;
}

/* ============================================================================
 * 增量阶梯（STEP 1..4）：每档只比上一档多一段，量"解码""LDS 往返"各值多少
 *
 * 五档同一份字节、同一套取数映射、同一 1 block/CU、每 stage 恰好一次屏障：
 *   STEP 1 纯读：每 stage 读 16 B 块头 + 32 B 载荷——就是内核 load_stage 对
 *          Q4_K 的读法（`ace_q4k_stage32` 每次调用都重读块头 d0..d3，所以一个
 *          144 B 块在 4 个 stage 里会被读 192 B；这不是本测具发明的）
 *   STEP 2 + Q4_K 解码（与 ace_q4k_stage32 同一套位运算），结果留寄存器，不写 LDS
 *   STEP 3 + 写 LDS 再读回（不解码，只测往返）。LDS 布局与内核一致：2 个 ping-pong
 *          缓冲、行步长 20 dword（16 用 + 4 填充，= ACE_GU_LD）、uint4 粒度；
 *          每线程写自己那 8 个 dword（wr = tid>>1、wp = tid&1），读回 4 行
 *          （lane + 32*i, i<4）x 2 个 blk，与内核 compute 段读权重的形态一致
 *   STEP 4 + 解码 + 写 LDS 读回，不做 dp4a
 *   STEP 5 是库内的完整 body，不在本测具里（见 docs/KERNEL_BENCH.md §9.15）
 *
 * 与内核的已知差距（有意不补，免得把两件事混在一起）：只有权重流，没有激活流
 * （内核每 stage 还要写 8 个 dword 激活、读 16 个激活行）、没有 epilogue、没有
 * 128 行 tile 的跨 stage 复用。
 * ============================================================================ */
#define LAD_LD 20       /* = ACE_GU_LD：LDS 每行 20 dword（16 用 + 4 填充） */
#define LAD_BM 128      /* = ACE_GU_BM：LDS 每缓冲 128 行 */

template <int STEP>
__global__ void ladder_bw(const unsigned int* __restrict__ src, size_t nblk, int niter,
                          unsigned int* __restrict__ sink) {
    extern __shared__ __align__(16) unsigned int lds_lad[];
    unsigned int s = 0;
    const int tid = (int)threadIdx.x;
    const int wr = tid >> 1, wp = tid & 1;      /* 与内核的权重写入映射一致 */
    const int lane = tid & 31;                  /* 与内核的权重读回映射一致 */
    const size_t nt = (size_t)gridDim.x * (size_t)blockDim.x;
    const size_t gtid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    for (int it = 0; it < niter; it++) {
        const size_t b = gtid + (size_t)it * nt;
        const int ok = (b < nblk) ? 1 : 0;
        const unsigned char* const blk = (const unsigned char*)src + (ok ? b : 0) * 144;
        #pragma unroll 1
        for (int st = 0; st < 4; st++) {
            const uint4 hdr = *(const uint4*)blk;                    /* d | dmin | 6 位缩放 */
            const uint4 p0 = *(const uint4*)(blk + 16 + st * 32);
            const uint4 p1 = *(const uint4*)(blk + 16 + st * 32 + 16);
            if (STEP == 1) {
                if (ok)
                    s += hdr.x ^ hdr.y ^ hdr.z ^ hdr.w ^ p0.x ^ p0.y ^ p0.z ^ p0.w ^
                         p1.x ^ p1.y ^ p1.z ^ p1.w;
                __syncthreads();
            } else {
                uint4 c0, c1;
                unsigned int si = 0, mi = 0;
                if (STEP == 3) {
                    c0 = p0;                        /* 不解码，只测 LDS 往返 */
                    c1 = p1;
                } else {
                    /* Q4_K 子块解码，位运算与 ace_q4k_stage32 逐条对应 */
                    const int ib = 2 * st + wp;
                    const unsigned int pp = (ib & 1) ? 4 : 0;
                    const int j = ib & 3;
                    if (ib < 4) {
                        si = (hdr.y >> (8 * j)) & 63u;
                        mi = (hdr.z >> (8 * j)) & 63u;
                    } else {
                        const unsigned int s_hi = (hdr.y >> (8 * j)) & 255u;
                        const unsigned int s_md = (hdr.z >> (8 * j)) & 255u;
                        const unsigned int s_lo = (hdr.w >> (8 * j)) & 255u;
                        si = (s_lo & 15u) | ((s_hi >> 6) << 4);
                        mi = (s_lo >> 4) | ((s_md >> 6) << 4);
                    }
                    c0.x = (p0.x >> pp) & 0x0F0F0F0Fu;
                    c0.y = (p0.y >> pp) & 0x0F0F0F0Fu;
                    c0.z = (p0.z >> pp) & 0x0F0F0F0Fu;
                    c0.w = (p0.w >> pp) & 0x0F0F0F0Fu;
                    c1.x = (p1.x >> pp) & 0x0F0F0F0Fu;
                    c1.y = (p1.y >> pp) & 0x0F0F0F0Fu;
                    c1.z = (p1.z >> pp) & 0x0F0F0F0Fu;
                    c1.w = (p1.w >> pp) & 0x0F0F0F0Fu;
                }
                if (STEP == 2) {
                    if (ok)
                        s += c0.x ^ c0.y ^ c0.z ^ c0.w ^ c1.x ^ c1.y ^ c1.z ^ c1.w ^ si ^ mi;
                    __syncthreads();
                } else {
                    /* 写自己那 8 个 dword → 屏障 → 读回 4 行 x 2 个 blk（内核形态） */
                    unsigned int* const W = lds_lad + (st & 1) * (LAD_BM * LAD_LD);
                    if (ok) {
                        uint4* const d = (uint4*)(W + wr * LAD_LD + wp * 8);
                        d[0] = c0;
                        d[1] = c1;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int blk2 = 0; blk2 < 2; blk2++) {
                        #pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const unsigned int* q = W + (lane + 32 * i) * LAD_LD + blk2 * 8;
                            const uint4 a0 = *(const uint4*)q;
                            const uint4 a1 = *(const uint4*)(q + 4);
                            s += a0.x ^ a0.y ^ a0.z ^ a0.w ^ a1.x ^ a1.y ^ a1.z ^ a1.w;
                        }
                    }
                }
            }
        }
    }
    if (s == 0xdeadbeefu) sink[threadIdx.x] = s;
}

template <int STEP>
static int launch_ladder(int grid, int lds_bytes, size_t nblk, int niter, const unsigned int* d,
                         unsigned int* sink) {
    CK(hipFuncSetAttribute((const void*)&ladder_bw<STEP>,
                           hipFuncAttributeMaxDynamicSharedMemorySize, lds_bytes));
    int occ = 0;
    CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, ladder_bw<STEP>, 256,
                                                    (size_t)lds_bytes));
    ladder_bw<STEP><<<grid, 256, (size_t)lds_bytes>>>(d, nblk, niter, sink);
    return occ;
}

/* ============================================================================
 * STEP 4b：真实内层（tile 版，128 行全活）
 *
 * 全局读与 STEP 4 完全一样（每线程每 stage 读自己那行的 16 B 块头 + 32 B 载荷），
 * 屏障之后走库内 `ace_moe_gemm_gu_body` 的内层：每 blk 读 4 个权重行（`lane + 32*i`）
 * + 16 个激活行，每 (j,i) 8 条 dp4a，块末 1 次 mul24 组合 + 2 次 fma（Q4_K 的
 * sc/min 形态），累加器 acc[16][4] 只留寄存器、不写回。LDS 布局与容量照抄库内
 * Q4_K 路径：sw 2*128*20、权重记录 2*2*128*4、sa 2*128*20、激活缩放 2*2*128、
 * 激活码和 2*2*128 = 13312 dword = **53248 B**（库内同值，所以占用也同为 1 block/CU）。
 *
 * 与真实 body 的差别只有三处（都可量化，写进 §9.18）：
 *   1. 128 行全活：库内 prefill 每 tile 平均 32.6 行活，只有 2/8 个 wave 在算；这一档
 *      每字节的 dp4a 密度因此是库内的 4 倍。若 dp4a 是主因，它会比 33.7 GB/s 再慢
 *      约 4 倍——这是本档的**可证伪预测**。
 *   2. 没有激活的全局流：激活用解码结果合成后写进 sa，所以 DRAM 流量与 STEP 4 相同。
 *   3. 没有 epilogue（SwiGLU + 量化写回）。
 * ============================================================================ */
__device__ __forceinline__ int lad_dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

#define LAD_R_BASE (2 * LAD_BM * LAD_LD)                        /* 权重记录 */
#define LAD_A_BASE (LAD_R_BASE + 2 * (2 * LAD_BM * 4))          /* 激活码 */
#define LAD_AS_BASE (LAD_A_BASE + 2 * LAD_BM * LAD_LD)          /* 激活缩放 */
#define LAD_SS_BASE (LAD_AS_BASE + 2 * 2 * LAD_BM)              /* 激活码和 */
#define LAD_BODY_DWORDS (LAD_SS_BASE + 2 * 2 * LAD_BM)          /* 13312 dword */
#define LAD_BODY_BYTES (4 * LAD_BODY_DWORDS)                    /* 53248 B */

template <int DP>   /* DP=1：走 dp4a（真实内层）；DP=0：同样的 LDS 读与循环结构，只做 xor */
__global__ void __launch_bounds__(256, 1)
ladder_body_bw(const unsigned int* __restrict__ src, size_t nblk, int niter,
               unsigned int* __restrict__ sink) {
    extern __shared__ __align__(16) unsigned int lds_lad[];
    const int tid = (int)threadIdx.x;
    const int wr = tid >> 1, wp = tid & 1;
    const int lane = tid & 31;
    const int wave = tid >> 5;                  /* 与库内一致：软件 32 lane 一组 */
    unsigned int* const sw = lds_lad;
    unsigned int* const sr = lds_lad + LAD_R_BASE;
    unsigned int* const sa = lds_lad + LAD_A_BASE;
    float* const sas = (float*)(lds_lad + LAD_AS_BASE);
    float* const ssum = (float*)(lds_lad + LAD_SS_BASE);
    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[j][i] = 0.0f;
    const int ebase = 16 * wave;
    const size_t nt = (size_t)gridDim.x * (size_t)blockDim.x;
    const size_t gtid = (size_t)blockIdx.x * blockDim.x + (size_t)threadIdx.x;
    for (int it = 0; it < niter; it++) {
        const size_t b0 = gtid + (size_t)it * nt;
        const int ok = (b0 < nblk) ? 1 : 0;
        const unsigned char* const blk = (const unsigned char*)src + (ok ? b0 : 0) * 144;
        #pragma unroll 1
        for (int st = 0; st < 4; st++) {
            /* ---- 全局读 + Q4_K 解码（与 STEP 4 逐条相同） ---- */
            const int ib = 2 * st + wp;
            const uint4 hdr = *(const uint4*)blk;
            const uint4 p0 = *(const uint4*)(blk + 16 + st * 32);
            const uint4 p1 = *(const uint4*)(blk + 16 + st * 32 + 16);
            const unsigned int pp = (ib & 1) ? 4 : 0;
            const int jj = ib & 3;
            unsigned int si, mi;
            if (ib < 4) {
                si = (hdr.y >> (8 * jj)) & 63u;
                mi = (hdr.z >> (8 * jj)) & 63u;
            } else {
                const unsigned int s_hi = (hdr.y >> (8 * jj)) & 255u;
                const unsigned int s_md = (hdr.z >> (8 * jj)) & 255u;
                const unsigned int s_lo = (hdr.w >> (8 * jj)) & 255u;
                si = (s_lo & 15u) | ((s_hi >> 6) << 4);
                mi = (s_lo >> 4) | ((s_md >> 6) << 4);
            }
            uint4 c0, c1;
            c0.x = (p0.x >> pp) & 0x0F0F0F0Fu;
            c0.y = (p0.y >> pp) & 0x0F0F0F0Fu;
            c0.z = (p0.z >> pp) & 0x0F0F0F0Fu;
            c0.w = (p0.w >> pp) & 0x0F0F0F0Fu;
            c1.x = (p1.x >> pp) & 0x0F0F0F0Fu;
            c1.y = (p1.y >> pp) & 0x0F0F0F0Fu;
            c1.z = (p1.z >> pp) & 0x0F0F0F0Fu;
            c1.w = (p1.w >> pp) & 0x0F0F0F0Fu;
            /* ---- 写 LDS：权重码 + 记录 + 合成激活 + 缩放（映射与库内一致） ---- */
            const int bb = st & 1;
            if (ok) {
                uint4* const dw = (uint4*)(sw + bb * (LAD_BM * LAD_LD) + wr * LAD_LD + wp * 8);
                dw[0] = c0;
                dw[1] = c1;
                *(uint4*)(sr + bb * (2 * LAD_BM * 4) + (wp * LAD_BM + wr) * 4) =
                    make_uint4(si, si, __float_as_uint(1.0f), __float_as_uint((float)mi));
                uint4* const da = (uint4*)(sa + bb * (LAD_BM * LAD_LD) + wr * LAD_LD + wp * 8);
                da[0] = c1;     /* 合成激活：不再开一条全局流 */
                da[1] = c0;
                sas[bb * (2 * LAD_BM) + wp * LAD_BM + wr] = (float)si;
                ssum[bb * (2 * LAD_BM) + wp * LAD_BM + wr] = (float)(si + mi);
            }
            __syncthreads();
            /* ---- 内层（库内 ace_moe_gemm_gu_body 的 compute 段，128 行全活） ---- */
            const unsigned int* const W = sw + bb * (LAD_BM * LAD_LD);
            const unsigned int* const R = sr + bb * (2 * LAD_BM * 4);
            const unsigned int* const Ab = sa + bb * (LAD_BM * LAD_LD);
            const float* const Da = sas + bb * (2 * LAD_BM);
            const float* const Sa = ssum + bb * (2 * LAD_BM);
            #pragma unroll 1
            for (int b2 = 0; b2 < 2; b2++) {
                uint4 wv[4][2];
                uint4 rc4[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int row = lane + 32 * i;
                    const unsigned int* const p = W + row * LAD_LD + b2 * 8;
                    wv[i][0] = *(const uint4*)p;
                    wv[i][1] = *(const uint4*)(p + 4);
                    rc4[i] = *(const uint4*)(R + (b2 * LAD_BM + row) * 4);
                }
                #pragma unroll
                for (int j = 0; j < 16; j++) {
                    const int ej = ebase + j;
                    const float ax = Da[b2 * LAD_BM + ej];
                    const float as = Sa[b2 * LAD_BM + ej];
                    const unsigned int* const q = Ab + ej * LAD_LD + b2 * 8;
                    const uint4 a0 = *(const uint4*)q;
                    const uint4 a1 = *(const uint4*)(q + 4);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        if (DP) {
                            int s0 = lad_dp4a((int)wv[i][0].x, (int)a0.x, 0);
                            s0 = lad_dp4a((int)wv[i][0].y, (int)a0.y, s0);
                            s0 = lad_dp4a((int)wv[i][0].z, (int)a0.z, s0);
                            s0 = lad_dp4a((int)wv[i][0].w, (int)a0.w, s0);
                            int s1 = lad_dp4a((int)wv[i][1].x, (int)a1.x, 0);
                            s1 = lad_dp4a((int)wv[i][1].y, (int)a1.y, s1);
                            s1 = lad_dp4a((int)wv[i][1].z, (int)a1.z, s1);
                            s1 = lad_dp4a((int)wv[i][1].w, (int)a1.w, s1);
                            const int t = __mul24(s0, (int)rc4[i].x) + __mul24(s1, (int)rc4[i].y);
                            acc[j][i] = fmaf((float)t, __uint_as_float(rc4[i].z) * ax, acc[j][i]);
                            acc[j][i] = fmaf(__uint_as_float(rc4[i].w), as, acc[j][i]);
                        } else {
                            /* 同样的 8 个 dword 与 2 个缩放都读到，只是不做 dp4a */
                            acc[j][i] += (float)(wv[i][0].x ^ wv[i][0].y ^ wv[i][0].z ^ wv[i][0].w ^
                                                 wv[i][1].x ^ wv[i][1].y ^ wv[i][1].z ^ wv[i][1].w ^
                                                 a0.x ^ a0.y ^ a1.z ^ a1.w ^ (ax != as ? 1u : 0u)) +
                                         (float)rc4[i].x;
                        }
                    }
                }
            }
        }
    }
    unsigned int s = 0;
    #pragma unroll
    for (int j = 0; j < 16; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++) s ^= __float_as_uint(acc[j][i]);
    if (s == 0xdeadbeefu) sink[threadIdx.x] = s;
}

template <int DP>
static int launch_body(int grid, int lds_bytes, size_t nblk, int niter, const unsigned int* d,
                       unsigned int* sink) {
    CK(hipFuncSetAttribute((const void*)&ladder_body_bw<DP>,
                           hipFuncAttributeMaxDynamicSharedMemorySize, lds_bytes));
    int occ = 0;
    CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, ladder_body_bw<DP>, 256,
                                                    (size_t)lds_bytes));
    ladder_body_bw<DP><<<grid, 256, (size_t)lds_bytes>>>(d, nblk, niter, sink);
    return occ;
}

static double now_ms(hipEvent_t a, hipEvent_t b) {
    float ms = 0.0f;
    CK(hipEventElapsedTime(&ms, a, b));
    return (double)ms;
}

int main(int argc, char** argv) {
    const char* path = getenv("MOE_GGUF");
    const double gib = (argc > 2) ? atof(argv[2]) : 4.0;
    if (!path) {
        printf("需要 MOE_GGUF=<真实 GGUF 路径>（只读 mmap/pread，不上传整文件）\n");
        return 2;
    }
    const size_t bytes = (size_t)(gib * 1024.0 * 1024.0 * 1024.0);
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        printf("打不开 %s\n", path);
        return 2;
    }
    char* host = (char*)malloc(bytes);
    if (!host) {
        printf("主机缓冲 %zu 字节分配失败\n", bytes);
        return 2;
    }
    /* 从 1 GiB 处开始读：避开文件头，取的是模型数据区里的真实字节 */
    const off_t off = (off_t)(1024.0 * 1024.0 * 1024.0);
    size_t got = 0;
    while (got < bytes) {
        ssize_t n = pread(fd, host + got, bytes - got, off + (off_t)got);
        if (n <= 0) break;
        got += (size_t)n;
    }
    close(fd);
    if (got < bytes) {
        printf("文件不足：只读到 %.2f GiB\n", (double)got / 1073741824.0);
        return 2;
    }

    unsigned int* d = NULL;
    CK(hipMalloc(&d, bytes));
    CK(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice));
    free(host);
    unsigned int* sink = NULL;
    CK(hipMalloc(&sink, 4096));

    const int nthreads = 256;
    const int nblocks = 1024;
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));

    printf("纯读：%.2f GiB 真实文件字节（从 1 GiB 偏移起），grid %d x %d，每项 3 次取最小\n",
           (double)bytes / 1073741824.0, nblocks, nthreads);
    printf("%-28s %10s %10s\n", "映射", "GB/s", "ms");

    struct { const char* name; int mode; int blk; } cases[] = {
        {"m1 合并 16B（连续线程）", 1, 16},
        {"m0 每线程自己的块 144B/16B", 0, 144},
        {"m2 每线程自己的块 144B/32b", 2, 144},
        {"m0 每线程自己的块 136B/16B", 3, 136},
        {"m0 每线程自己的块 176B/16B", 3, 176},
        {"m0 每线程自己的块 210B/16B", 3, 210},
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        double best = 1e30;
        for (int r = 0; r < 3; r++) {
            CK(hipEventRecord(e0));
            if (cases[c].mode == 1)
                read_coalesced<<<nblocks, nthreads>>>((const uint4*)d, bytes / 16, sink);
            else if (cases[c].mode == 0)
                read_own_block<<<nblocks, nthreads>>>(d, bytes / 144, 16, sink);
            else if (cases[c].mode == 2)
                read_own_block<<<nblocks, nthreads>>>(d, bytes / 144, 4, sink);
            else
                read_own_block_len<<<nblocks, nthreads>>>(d, bytes / (size_t)cases[c].blk,
                                                          cases[c].blk, sink);
            CK(hipEventRecord(e1));
            CK(hipEventSynchronize(e1));
            const double ms = now_ms(e0, e1);
            if (ms < best) best = ms;
        }
        printf("%-28s %10.1f %10.3f\n", cases[c].name,
               (double)bytes / 1e9 / (best / 1000.0), best);
    }

    /* ---- 三点实验：屏障 × 每 CU 的 block 数 ----
     * 同一份字节、同一套映射；每档 5 次取最小（这一档的差在 8~20%，3 次的抖动太大）。(a)/(b) 的 LDS 48 KB 把每 CU 钉在
     * 1 个 block，(c) 24 KB 让每 CU 放 2 个；占用率由 hipOccupancy 实测并打印。
     * gfx906 的 wavefront 是 64 lane，所以 256 线程 = 4 个硬件 wavefront
     * （= 8 个 32-lane 软件组）：表里两个口径都印出来，免得 8/16 这种说法有歧义。 */
    {
        int ncu = 0;
        hipDeviceProp_t prop;
        CK(hipGetDeviceProperties(&prop, 0));
        ncu = prop.multiProcessorCount;
        const size_t nblk144 = bytes / 144;
        printf("\n三点实验 a/b/c + 对照 d（同一份字节；映射同上 m2，每 stage 9 dword = 64 个 K 值）\n");
        printf("L2 = %.1f MB；并发工作集 = grid x 256 线程 x 144 B（每档每线程一轮正好一个块）\n",
               (double)prop.l2CacheSize / 1048576.0);
        printf("%-32s %9s %8s %7s %6s %8s %8s %8s %8s\n", "变体", "GB/s", "ms", "block/CU",
               "实测", "dynLDS", "硬件wf/CU", "软件组/CU", "工作集MB");
        struct { const char* name; int mode; int lds_bytes; int per_cu; } vc[] = {
            {"a 无屏障", 0, 48 * 1024, 1},
            {"b 每 stage 屏障", 1, 48 * 1024, 1},
            {"c 每 stage 屏障，LDS 减半", 2, 24 * 1024, 2},
            {"d 对照：屏障、1 block/CU、工作集翻倍", 3, 48 * 1024, 1},
            {"e 一个块一次读完（9 uint4，每块 1 次屏障）", 4, 48 * 1024, 1},
        };
        for (size_t c = 0; c < sizeof(vc) / sizeof(vc[0]); c++) {
            const int grid = ncu * vc[c].per_cu;
            const size_t nt = (size_t)grid * nthreads;
            const int nb = (vc[c].mode == 3) ? 2 : 1;
            const int niter = (int)((nblk144 + (size_t)nb * nt - 1) / ((size_t)nb * nt));
            int occ = 0;
            double best = 1e30;
            for (int r = 0; r < 5; r++) {
                CK(hipEventRecord(e0));
                switch (vc[c].mode) {
                    case 0: occ = launch_stage<0>(grid, vc[c].lds_bytes, nblk144, niter, d, sink); break;
                    case 1: occ = launch_stage<1>(grid, vc[c].lds_bytes, nblk144, niter, d, sink); break;
                    case 2: occ = launch_stage<2>(grid, vc[c].lds_bytes, nblk144, niter, d, sink); break;
                    case 4: occ = launch_stage<4>(grid, vc[c].lds_bytes, nblk144, niter, d, sink); break;
                    default: occ = launch_stage<3>(grid, vc[c].lds_bytes, nblk144, niter, d, sink); break;
                }
                CK(hipEventRecord(e1));
                CK(hipEventSynchronize(e1));
                const double ms = now_ms(e0, e1);
                if (ms < best) best = ms;
            }
            printf("%-32s %9.1f %8.3f %7d %6d %7dK %8d %8d %8.2f\n", vc[c].name,
                   (double)nblk144 * 144.0 / 1e9 / (best / 1000.0), best, vc[c].per_cu, occ,
                   vc[c].lds_bytes / 1024, occ * (nthreads / 64), occ * (nthreads / 32),
                   (double)nb * nt * 144.0 / 1e6);
        }
        printf("（CU 数 %d；每档 grid = CU × block/CU，niter 由块数均分，屏障对全块一致）\n",
               ncu);
    }

    /* ---- 增量阶梯 STEP 1..4（STEP 5 = 库内完整 body，见 docs/KERNEL_BENCH.md §9.15）----
     * 全部 1 block/CU（dynLDS 48 KB，里面只用到 20 KB 的 ping-pong 缓冲）、每 stage
     * 一次屏障、同一份字节与同一套取数映射，所以相邻两档的差就是新增那一段的代价。 */
    {
        int ncu2 = 0;
        hipDeviceProp_t prop2;
        CK(hipGetDeviceProperties(&prop2, 0));
        ncu2 = prop2.multiProcessorCount;
        const size_t nblk144 = bytes / 144;
        const int grid = ncu2;                      /* 1 block/CU */
        const size_t nt = (size_t)grid * nthreads;
        const int niter = (int)((nblk144 + nt - 1) / nt);
        const char* names[4] = {
            "1 纯读（块头 4 + 载荷 8 dword/stage）",
            "2 + Q4_K 解码（留寄存器，不写 LDS）",
            "3 + 写 LDS 读回（不解码，4 行放大）",
            "4 + 解码 + 写 LDS 读回（无 dp4a）",
        };
        printf("\n增量阶梯（1 block/CU、每 stage 一次屏障、同一套取数映射；每档 5 次取最小）\n");
        printf("%-40s %9s %8s %10s\n", "档", "GB/s", "ms", "对上一档");
        double prev = 0.0;
        for (int st = 1; st <= 4; st++) {
            double best = 1e30;
            for (int r = 0; r < 5; r++) {
                CK(hipEventRecord(e0));
                switch (st) {
                    case 1: launch_ladder<1>(grid, 48 * 1024, nblk144, niter, d, sink); break;
                    case 2: launch_ladder<2>(grid, 48 * 1024, nblk144, niter, d, sink); break;
                    case 3: launch_ladder<3>(grid, 48 * 1024, nblk144, niter, d, sink); break;
                    default: launch_ladder<4>(grid, 48 * 1024, nblk144, niter, d, sink); break;
                }
                CK(hipEventRecord(e1));
                CK(hipEventSynchronize(e1));
                const double ms = now_ms(e0, e1);
                if (ms < best) best = ms;
            }
            const double gbps = (double)nblk144 * 144.0 / 1e9 / (best / 1000.0);
            char dlt[32];
            if (prev > 0.0) snprintf(dlt, sizeof(dlt), "%+.1f%%", (gbps / prev - 1.0) * 100.0);
            else snprintf(dlt, sizeof(dlt), "—");
            printf("%-40s %9.1f %8.3f %10s\n", names[st - 1], gbps, best, dlt);
            prev = gbps;
        }
        printf("（STEP 5 = 库内完整 body，不在本测具里：M=1044 prefill 段 33.7 GB/s，"
               "见 §9.15）\n");

        /* ---- 4' 与 4b：LDS 换成库内 Q4_K 路径的 53248 B（仍 1 block/CU），让 4 -> 4b
         * 的差只来自"内层那 1024 条 dp4a + 72~80 个 uint4 的 LDS 读" ---- */
        int occb = 0;
        double best4p = 1e30, best4b = 1e30;
        for (int r = 0; r < 5; r++) {
            CK(hipEventRecord(e0));
            occb = launch_ladder<4>(grid, LAD_BODY_BYTES, nblk144, niter, d, sink);
            CK(hipEventRecord(e1));
            CK(hipEventSynchronize(e1));
            const double ms = now_ms(e0, e1);
            if (ms < best4p) best4p = ms;
        }
        double best4c = 1e30;
        for (int r = 0; r < 5; r++) {
            CK(hipEventRecord(e0));
            const int o2 = launch_body<0>(grid, LAD_BODY_BYTES, nblk144, niter, d, sink);
            occb = (o2 < occb) ? o2 : occb;
            CK(hipEventRecord(e1));
            CK(hipEventSynchronize(e1));
            const double ms = now_ms(e0, e1);
            if (ms < best4c) best4c = ms;
        }
        for (int r = 0; r < 5; r++) {
            CK(hipEventRecord(e0));
            const int o3 = launch_body<1>(grid, LAD_BODY_BYTES, nblk144, niter, d, sink);
            occb = (o3 < occb) ? o3 : occb;
            CK(hipEventRecord(e1));
            CK(hipEventSynchronize(e1));
            const double ms = now_ms(e0, e1);
            if (ms < best4b) best4b = ms;
        }
        const double g4p = (double)nblk144 * 144.0 / 1e9 / (best4p / 1000.0);
        const double g4c = (double)nblk144 * 144.0 / 1e9 / (best4c / 1000.0);
        const double g4b = (double)nblk144 * 144.0 / 1e9 / (best4b / 1000.0);
        printf("\n同一档换到库内 LDS 容量（%d B，仍 %d block/CU）：\n", LAD_BODY_BYTES, occb);
        printf("%-40s %9s %8s %10s\n", "档", "GB/s", "ms", "对上一档");
        printf("%-40s %9.1f %8.3f %10s\n", "4' 写 LDS 读回（只有 8 个 uint4 读）", g4p, best4p, "—");
        printf("%-40s %9.1f %8.3f %9.1f%%\n", "4c 完整内层的 LDS 读（80 uint4，无 dp4a）", g4c,
               best4c, (g4c / g4p - 1.0) * 100.0);
        printf("%-40s %9.1f %8.3f %9.1f%%\n", "4b + dp4a（1024 条/stage）", g4b, best4b,
               (g4b / g4c - 1.0) * 100.0);
    }
    return 0;
}
