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
 * 并发收益分开量。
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
    return 0;
}
