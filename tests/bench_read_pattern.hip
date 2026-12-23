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
    return 0;
}
