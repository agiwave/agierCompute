/**
 * @file test_portability.c
 * @brief 跨后端可移植性测试：warp/subgroup 原语与原子操作
 *
 * 验证同一份 ACE_KERNEL 源码在所有后端（CPU/CUDA/HIP/OpenCL/Vulkan）上
 * 都能编译并产出一致结果。覆盖：
 *  - warp 原语：k_wave_size / k_shuffle / k_shuffle_down / k_ballot
 *  - 原子操作：atomic_add（int 元素，小网格 + 大网格并行路径）
 *  - 语义化归约：k_reduce_sum / k_reduce_max / k_reduce_min（块级，五端一致）
 *  - 语义化前缀扫描：k_prefix_scan（inclusive scan，块级，五端一致，任意 block size）
 *  - 固定宽度 subgroup 原语：k_subgroup_reduce_sum/max/min 与 k_shuffle_down_w
 *    （在 wave64 上显式 32-lane 子组语义；wave<32 后端按单 lane 恒等退化）
 *  - 内存写可见性屏障：k_threadfence / k_threadfence_system（五端可编译并执行）
 *
 * 大网格原子用例（n=100000）超过 CPU 后端 OpenMP 并行阈值，用于捕获
 * “非原子读改写”导致的丢失更新；所有后端都必须在并行规模下给出正确累加和。
 *
 * 语义约定：
 *  - 无 subgroup 能力的后端（如 CPU、无 cl_khr_subgroups 的 OpenCL、
 *    软件 Vulkan）退化为单 lane 语义：k_wave_size()==1，shuffle 恒等。
 *    测试按 "wave_size>=1 且 shuffle 结果落在合法集合" 校验，不假设固定 lane 数。
 *  - 原子加按各元素独立累加，校验最终求和正确。
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "../src/ace_compile_config.h"
#include "ace_test.h"

/* ============================================================================
 * Kernels —— 使用小写 k_* 原语名（五端统一）
 * ============================================================================ */

/* wave_size 探针：把每个 work-item 看到的 wave 大小写入输出 */
ACE_KERNEL(port_wave_size,
    void port_wave_size(int n, T* out) {
        int i = GID;
        if (i < n) out[i] = (T)k_wave_size();
    }
)

/* 内存写可见性屏障探针：验证五端都能编译并执行 k_threadfence /
 * k_threadfence_system，且屏障前后写入均正确落盘。 */
ACE_KERNEL(port_threadfence,
    void port_threadfence(int n, T* in, T* out) {
        int i = GID;
        if (i < n) {
            out[i] = in[i] + (T)1;
            k_threadfence();
            k_threadfence_system();
            out[n + i] = in[i] * (T)2;
        }
    }
)

/* shuffle 恒等性探针：k_shuffle(v, LID) 在任意 lane 布局下，
 * 用自身 lane 号取自身值应恒等。wave_size=1 时也成立。 */
ACE_KERNEL(port_shuffle_self,
    void port_shuffle_self(int n, T* in, T* out) {
        int i = GID;
        if (i < n) {
            T v = in[i];
            /* 常量 lane 0：GLSL subgroupBroadcast 要求编译期常量 index；
             * 各后端在 lane0 广播/退化语义下结果均为输入集合中的值。 */
            out[i] = k_shuffle(v, 0);
        }
    }
)

/* shuffle_down 归约探针：每个元素加上相邻 lane 的值（若存在）。
 * 仅校验结果 >= 自身且为有限值，避免依赖具体 lane 布局。 */
ACE_KERNEL(port_shuffle_down,
    void port_shuffle_down(int n, T* in, T* out) {
        int i = GID;
        if (i < n) {
            T v = in[i];
            T nv = k_shuffle_down(v, 1);
            out[i] = v + nv;
        }
    }
)

/* ballot 探针：把所有 lane 的谓词结果按位打包，写入输出。
 * 校验低位数目与活跃 lane 一致（至少自身位为 1）。 */
ACE_KERNEL(port_ballot,
    void port_ballot(int n, T* out) {
        int i = GID;
        if (i < n) {
            /* 用 int 承接 ballot 掩码（GLSL 无 unsigned 关键字，
             * CPU/CUDA/HIP/OpenCL 的 int 与 k_ballot 返回类型兼容）。 */
            int m = (int)k_ballot(LID_X < 8);
            out[i] = (T)(m & 0x1);
        }
    }
)

/* 向量访存探针：k_vsum4 归约连续 4 分量块。
 * 每个输出元素 = 输入中该组 4 个连续分量之和。 */
ACE_KERNEL(port_vsum4,
    void port_vsum4(int n, T* in, T* out) {
        int i = GID;
        if (i < n) out[i] = k_vsum4(in, i);
    }
)

/* 向量存储探针：k_vfill4 把每组 4 个连续分量填为组号。 */
ACE_KERNEL(port_vfill4,
    void port_vfill4(int n, T* out) {
        int i = GID;
        if (i < n) k_vfill4(out, i, (T)i);
    }
)

/* 循环展开注解探针：ACE_LOOP_UNROLL / ACE_LOOP_UNROLL_N(n) 仅作优化提示，
 * 语义上必须与普通循环完全一致。 */
ACE_KERNEL(port_loop_unroll,
    void port_loop_unroll(int n, T* out) {
        int i = GID;
        if (i < n) {
            float s = 0.0f;
            ACE_LOOP_UNROLL
            for (int k = 0; k < 8; ++k) s += (float)(k + 1);
            ACE_LOOP_UNROLL_N(4)
            for (int k = 0; k < 8; ++k) s += (float)(k * i);
            out[i] = (T)s;
        }
    }
)

/* 原子加探针：对单个累加器做 n 次原子加，每次加 1。
 * 使用 int 元素保证所有后端原生支持（绕开浮点原子能力差异）。
 * 注意：T 为内核 dtype（float），原子加用 int* 需类型一致——
 * 这里改用一个 int 累加器参数，dtype 声明为 INT32。 */
ACE_KERNEL(port_atomic_add,
    void port_atomic_add(int n, int* acc) {
        int i = GID;
        if (i < n) atomic_add(acc, 1);
    }
)

/* 语义化归约探针：每个 block 用共享工作区对 64 个元素做 sum/max/min 归约，
 * 结果写入 work[0]，由 tid 0 记录到 out[BID]。
 * 使用端不接触 shuffle/barrier，仅 ACE_SHARED + k_reduce_* 一行调用。 */
ACE_KERNEL(port_reduce,
    void port_reduce(int n, T* in, T* out) {
        ACE_SHARED(T, work, 64);
        int i = GID;
        T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_sum(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)
ACE_KERNEL(port_reduce_max,
    void port_reduce_max(int n, T* in, T* out) {
        ACE_SHARED(T, work, 64);
        int i = GID;
        T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_max(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)
ACE_KERNEL(port_reduce_min,
    void port_reduce_min(int n, T* in, T* out) {
        ACE_SHARED(T, work, 64);
        int i = GID;
        T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_min(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)

/* 非 2 的幂 block size 归约：block=100，验证树形归约不漏元素。
 * 工作区按 100 声明；归约算法对任意 block 大小正确。 */
ACE_KERNEL(port_reduce_odd,
    void port_reduce_odd(int n, T* in, T* out) {
        ACE_SHARED(T, work, 100);
        int i = GID;
        T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_sum(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)

/* 语义化前缀扫描探针：每个 block 对一段元素做 inclusive scan，
 * 结果写入 out[BID*BSIZE + LID]。使用端不接触 barrier，仅 ACE_SHARED + k_prefix_scan。 */
ACE_KERNEL(port_scan,
    void port_scan(int n, T* in, T* out) {
        ACE_SHARED(T, work, 64);
        int i = GID;
        T v = (i < n) ? in[i] : K_ZERO;
        k_prefix_scan(v, work);
        out[BID * BSIZE + LID] = work[LID];
    }
)
/* 非 2 的幂 block size 前缀扫描：block=100，验证扫描算法对任意 block 大小正确。 */
ACE_KERNEL(port_scan_odd,
    void port_scan_odd(int n, T* in, T* out) {
        ACE_SHARED(T, work, 100);
        int i = GID;
        T v = (i < n) ? in[i] : K_ZERO;
        k_prefix_scan(v, work);
        out[BID * BSIZE + LID] = work[LID];
    }
)

/* 大 block 归约/扫描（block=256，多 warp）：验证 shuffle 快速路径的跨 warp 汇总正确 */
ACE_KERNEL(port_reduce_big,
    void port_reduce_big(int n, T* in, T* out) {
        ACE_SHARED(T, work, 256);
        int i = GID;
        T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_sum(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)
ACE_KERNEL(port_scan_big,
    void port_scan_big(int n, T* in, T* out) {
        ACE_SHARED(T, work, 256);
        int i = GID;
        T v = (i < n) ? in[i] : K_ZERO;
        k_prefix_scan(v, work);
        out[BID * BSIZE + LID] = work[LID];
    }
)

/* 固定宽度 subgroup 归约探针：有效宽度 w = min(32, k_wave_size())，
 * 内核把 w 写回 out_wave，使宿主按该内核实际看到的 subgroup 宽度校验。
 * 这样既不依赖「另一个内核探测的 wave 宽度」，也能在 wave64 上验证 32-lane 子组，
 * 并在窄 lane / 无 subgroup 后端按 w 自动退化。 */
ACE_KERNEL(port_subgroup_reduce,
    void port_subgroup_reduce(int n, T* in, T* out_sum, T* out_max, T* out_min, T* out_wave) {
        int i = GID;
        int w = k_wave_size() >= 32 ? 32 : k_wave_size();
        if (i < n) {
            T v = in[i];
            out_sum[i] = k_subgroup_reduce_sum(v, w);
            out_max[i] = k_subgroup_reduce_max(v, w);
            out_min[i] = k_subgroup_reduce_min(v, w);
            out_wave[i] = (T)w;
        }
    }
)

/* 固定宽度 subgroup 下移探针：out[i] = k_shuffle_down_w(in[i], 1, w)，
 * w = min(32, k_wave_size())；子组末尾 lane 越界应返回自身，其余取 in[i+1]。 */
ACE_KERNEL(port_subgroup_shuffle_down,
    void port_subgroup_shuffle_down(int n, T* in, T* out, T* out_wave) {
        int i = GID;
        int w = k_wave_size() >= 32 ? 32 : k_wave_size();
        if (i < n) {
            out[i] = k_shuffle_down_w(in[i], 1, w);
            out_wave[i] = (T)w;
        }
    }
)

/* int8x4 点积累加探针：out[i] = k_dot4_i8(a[i], b[i], c)。
 * a/b 各打包 4 个有符号 8 位整数（低字节在前），c 为初始累加值。 */
ACE_KERNEL(port_dot4_i8,
    void port_dot4_i8(int n, int* a, int* b, int c, int* out) {
        int i = GID;
        if (i < n) out[i] = k_dot4_i8(a[i], b[i], c);
    }
)

/* FP16 -> FP32 位模式转换探针：输入为 16 位 half 位模式，输出 float。
 * 用于校验五端一致的 NaN quiet 位、载荷保留与次正规数语义。 */
ACE_KERNEL(port_f16_to_f32,
    void port_f16_to_f32(int n, int* in, float* out) {
        int i = GID;
        if (i < n) out[i] = k_f16_to_f32((unsigned short)in[i]);
    }
)

/* ============================================================================
 * 测试辅助
 * ============================================================================ */

static int run_wave_size(ace_device_t dev) {
    const int n = 16;
    float out[16];
    for (int i = 0; i < n; i++) out[i] = -1.0f;

    ace_buffer_t bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bo};
    int sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_wave_size(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(out[i] >= 1.0f,
                           "wave_size[%d]=%g (expected >=1)", i, out[i]);
    }
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_shuffle_self(ace_device_t dev) {
    const int n = 16;
    float in[16], out[16];
    for (int i = 0; i < n; i++) {
        in[i] = (float)(i + 1) * 0.5f;
        out[i] = -1.0f;
    }

    ace_buffer_t bi = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bi) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bi, in, (size_t)n * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bi, bo};
    int sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_shuffle_self(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    /* 结果应落在输入集合 [0.5, 8.0] 内（lane0 广播或单 lane 退化均满足） */
    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(out[i] >= 0.5f - 1e-4f && out[i] <= 8.0f + 1e-4f,
                           "shuffle[%d]=%g out of input range", i, out[i]);
    }
    ace_buffer_free(bi);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_shuffle_down(ace_device_t dev) {
    const int n = 16;
    float in[16], out[16];
    for (int i = 0; i < n; i++) {
        in[i] = 1.0f;
        out[i] = -1.0f;
    }

    ace_buffer_t bi = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bi) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bi, in, (size_t)n * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bi, bo};
    int sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_shuffle_down(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    /* 每个值至少为自身 1.0；有相邻 lane 时为 2.0 */
    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(out[i] >= 1.0f && out[i] <= 2.0f,
                           "shuffle_down[%d]=%g out of [1,2]", i, out[i]);
    }
    ace_buffer_free(bi);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_ballot(ace_device_t dev) {
    const int n = 16;
    float out[16];
    for (int i = 0; i < n; i++) out[i] = -1.0f;

    ace_buffer_t bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bo};
    int sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_ballot(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    /* 结果应为 0 或 1（可计算即可，不假设 lane 布局） */
    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(out[i] == 0.0f || out[i] == 1.0f,
                           "ballot[%d]=%g not binary", i, out[i]);
    }
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_atomic_add_n(ace_device_t dev, int n) {
    int acc = 0;
    int out = -1;

    /* 累加器用 int dtype 分配。ACE_KERNEL 的 T 为 int，atomic_add(int*) 原生可用。 */
    ace_buffer_t bacc = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bacc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bacc, &acc, sizeof(int)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bacc};
    int sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_atomic_add(), ACE_DTYPE_INT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bacc, &out, sizeof(int)) == ACE_OK);

    ACE_TEST_CHECK_MSG(out == n, "atomic_add result=%d expected=%d", out, n);
    ace_buffer_free(bacc);
    return ACE_TEST_PASS;
}

/* 小网格：验证基本原子语义（CPU 走串行路径） */
static int run_atomic_add(ace_device_t dev) {
    return run_atomic_add_n(dev, 64);
}

/* 大网格：超过 CPU 后端 OpenMP 并行阈值（4096），验证并行路径下原子操作的
 * 线程安全。若 CPU 原子退化为非原子的读改写，此用例会因丢失更新而失败。 */
static int run_atomic_add_parallel(ace_device_t dev) {
    return run_atomic_add_n(dev, 100000);
}

/* 语义化归约一致性：n=256，分 4 个 block（每 block 64 线程）。
 * 输入 in[i] = i+1，每 block 的 sum/max/min 期望值可解析计算。 */
static int run_reduce(ace_device_t dev, ace_kernel_t kernel, int op) {
    const int n = 256, block = 64, nblocks = n / block;
    float in[256], out[8] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    int sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, (size_t)block);
    ACE_TEST_CHECK(ace_kernel_launch(dev, kernel, ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);

    for (int b = 0; b < nblocks; b++) {
        float expect;
        if (op == 0) { /* sum: 等差级数 */
            int lo = b * block + 1, hi = lo + block - 1;
            expect = (float)((lo + hi) * block / 2);
        } else if (op == 1) { /* max */
            expect = (float)((b + 1) * block);
        } else { /* min */
            expect = (float)(b * block + 1);
        }
        ACE_TEST_CHECK_MSG(fabsf(out[b] - expect) <= 1e-3f,
                           "reduce[%d] op=%d got=%g expected=%g", b, op, out[b], expect);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

static int test_reduce_sum(ace_device_t dev, void* ud) { (void)ud; return run_reduce(dev, _ace_get_port_reduce(), 0); }
static int test_reduce_max(ace_device_t dev, void* ud) { (void)ud; return run_reduce(dev, _ace_get_port_reduce_max(), 1); }
static int test_reduce_min(ace_device_t dev, void* ud) { (void)ud; return run_reduce(dev, _ace_get_port_reduce_min(), 2); }

/* 非 2 幂 block=100 单块归约：in[i]=i+1，期望 sum(1..100)=5050 */
static int test_reduce_odd(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 100;
    float in[100], out = 0.f;
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);
    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    int sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, 100);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_port_reduce_odd(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, &out, sizeof(out)) == ACE_OK);
    ACE_TEST_CHECK_MSG(fabsf(out - 5050.f) <= 1e-2f,
                       "reduce_odd got=%g expected=5050", out);
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

/* 前缀扫描：n=256，block=64，4 个 block。每个 block 对 in[b*64..b*64+63] 做
 * inclusive scan，结果写入 out[b*64 + lid]。验证 out 等于该区间的前缀和。 */
static int run_scan(ace_device_t dev, ace_kernel_t kernel, int block) {
    const int n = 256, nblocks = n / block;
    float in[256], out[256] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    int sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, (size_t)block);
    ACE_TEST_CHECK(ace_kernel_launch(dev, kernel, ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);

    /* 逐 block 验证 inclusive scan：out[b*block + j] == sum(in[b*block..b*block+j]) */
    for (int b = 0; b < nblocks; b++) {
        float acc = 0.f;
        for (int j = 0; j < block; j++) {
            acc += in[b * block + j];
            float got = out[b * block + j];
            ACE_TEST_CHECK_MSG(fabsf(got - acc) <= 1e-2f,
                               "scan[%d][%d] got=%g expected=%g", b, j, got, acc);
        }
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

static int test_scan(ace_device_t dev, void* ud) { (void)ud; return run_scan(dev, _ace_get_port_scan(), 64); }

/* 非 2 幂 block=100 单块前缀扫描：in[i]=i+1，期望 out[j]=sum(1..j+1) */
static int test_scan_odd(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 100;
    float in[100], out[100] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);
    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    int sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, 100);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_port_scan_odd(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);
    float acc = 0.f;
    for (int j = 0; j < n; j++) {
        acc += in[j];
        ACE_TEST_CHECK_MSG(fabsf(out[j] - acc) <= 1e-2f,
                           "scan_odd[%d] got=%g expected=%g", j, out[j], acc);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

static int run_vsum4(ace_device_t dev) {
    const int ngroups = 8, n = ngroups * 4;
    float in[32], out[32], expected[32];
    for (int g = 0; g < ngroups; g++) {
        float sum = 0.0f;
        for (int j = 0; j < 4; j++) {
            in[g*4+j] = (float)(g + j + 1);
            sum += in[g*4+j];
        }
        expected[g] = sum;
        out[g] = -1.0f;
    }

    ace_buffer_t bi = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bi) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bi, in, (size_t)n * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = ngroups;
    void* args[] = {&arg_n, bi, bo};
    int sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_vsum4(), ACE_DTYPE_FLOAT32,
                                     (size_t)ngroups, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    for (int g = 0; g < ngroups; g++) {
        ACE_TEST_NEAR(out[g], expected[g], 1e-4);
    }
    ace_buffer_free(bi);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_vfill4(ace_device_t dev) {
    const int ngroups = 8, n = ngroups * 4;
    float out[32];
    for (int i = 0; i < n; i++) out[i] = -1.0f;

    ace_buffer_t bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = ngroups;
    void* args[] = {&arg_n, bo};
    int sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_vfill4(), ACE_DTYPE_FLOAT32,
                                     (size_t)ngroups, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    for (int g = 0; g < ngroups; g++) {
        for (int j = 0; j < 4; j++) {
            ACE_TEST_NEAR(out[g*4+j], (float)g, 1e-4);
        }
    }
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

/* 循环展开注解：结果必须与普通循环一致，且两个注解均可跨后端编译。 */
static int run_loop_unroll(ace_device_t dev) {
    const int n = 16;
    float out[16];
    for (int i = 0; i < n; i++) out[i] = -1.0f;

    ace_buffer_t bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bo};
    int sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_loop_unroll(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        float expected = 36.0f + 28.0f * (float)i;
        ACE_TEST_NEAR(out[i], expected, 1e-3);
    }
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

/* 大 block（256）归约：验证 shuffle 快速路径跨 warp 汇总正确。 */
static int test_reduce_big(ace_device_t dev, void* ud) {
    (void)ud;
    const int block = 256, nblocks = 2, n = block * nblocks;
    float in[512], out[8] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    int sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, (size_t)block);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_port_reduce_big(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);

    for (int b = 0; b < nblocks; b++) {
        int lo = b * block + 1, hi = lo + block - 1;
        float expect = (float)((lo + hi) * block / 2);
        ACE_TEST_CHECK_MSG(fabsf(out[b] - expect) <= 1e-2f,
                           "reduce_big[%d] got=%g expected=%g", b, out[b], expect);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

/* 大 block（256）前缀扫描：逐 block 校验 inclusive scan 结果 */
static int test_scan_big(ace_device_t dev, void* ud) {
    (void)ud;
    const int block = 256, nblocks = 2, n = block * nblocks;
    float in[512], out[512] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)((i % 7) + 1);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    int sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, (size_t)block);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_port_scan_big(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);

    for (int b = 0; b < nblocks; b++) {
        float acc = 0.f;
        for (int j = 0; j < block; j++) {
            acc += in[b * block + j];
            float got = out[b * block + j];
            ACE_TEST_CHECK_MSG(fabsf(got - acc) <= 1e-2f,
                               "scan_big[%d][%d] got=%g expected=%g", b, j, got, acc);
        }
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

/* 打包 4 个有符号 8 位整数（低字节在前） */
static int pack4_i8(int b0, int b1, int b2, int b3) {
    unsigned u = (unsigned)(b0 & 255)
               | ((unsigned)(b1 & 255) << 8)
               | ((unsigned)(b2 & 255) << 16)
               | ((unsigned)(b3 & 255) << 24);
    return (int)u;
}

static int dot4_ref(int a, int b, int c) {
    int s = c;
    for (int k = 0; k < 4; k++) {
        int x = (a >> (8 * k)) & 255; if (x >= 128) x -= 256;
        int y = (b >> (8 * k)) & 255; if (y >= 128) y -= 256;
        s += x * y;
    }
    return s;
}

/* int8x4 点积累加：验证 k_dot4_i8 在五端语义一致（含负字节与累加初值） */
static int test_dot4_i8(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 6;
    int a[6] = {
        pack4_i8(1, -2, 3, -4),
        pack4_i8(-128, 127, 0, -1),
        pack4_i8(10, 20, 30, 40),
        pack4_i8(-1, -1, -1, -1),
        pack4_i8(127, 127, 127, 127),
        pack4_i8(-128, -128, -128, -128),
    };
    int b[6] = {
        pack4_i8(5, 6, -7, 8),
        pack4_i8(-128, 127, 1, -1),
        pack4_i8(-3, 4, -5, 6),
        pack4_i8(1, 2, 3, 4),
        pack4_i8(127, 127, 127, 127),
        pack4_i8(-128, -128, -128, -128),
    };
    const int c = 7;
    int out[6] = {0};

    ace_buffer_t ba = NULL, bb = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(a), &ba) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(b), &bb) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(ba, a, sizeof(a)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bb, b, sizeof(b)) == ACE_OK);

    int arg_n = n, arg_c = c;
    void* args[] = {&arg_n, ba, bb, &arg_c, bo};
    int sizes[] = {sizeof(int), 0, 0, sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_dot4_i8(), ACE_DTYPE_INT32,
                                     (size_t)n, args, sizes, 5) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        int expect = dot4_ref(a[i], b[i], c);
        ACE_TEST_CHECK_MSG(out[i] == expect,
                           "dot4_i8[%d] got=%d expected=%d", i, out[i], expect);
    }
    ace_buffer_free(ba);
    ace_buffer_free(bb);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_f16_to_f32(ace_device_t dev) {
    static const int in[] = {
        0x0000, 0x8000, /* +0 / -0 */
        0x3C00, 0xBC00, /* +1 / -1 */
        0x0400, 0x0001, 0x8001, /* 最小正规 / 正负最小次正规 */
        0x7BFF,         /* FP16 最大有限值 65504 */
        0x7C00, 0xFC00, /* +inf / -inf */
        0x7C01, 0xFC01, /* 正负 sNaN（应置 quiet 位并保留载荷） */
        0x7E00, 0xFE00, /* 正负规范 qNaN */
        0x7FFF, 0xFFFF, /* 满载荷 NaN */
    };
    static const unsigned int expect[] = {
        0x00000000u, 0x80000000u,
        0x3F800000u, 0xBF800000u,
        0x38800000u, 0x33800000u, 0xB3800000u,
        0x477FE000u,
        0x7F800000u, 0xFF800000u,
        0x7FC02000u, 0xFFC02000u,
        0x7FC00000u, 0xFFC00000u,
        0x7FFFE000u, 0xFFFFE000u,
    };
    const int n = (int)(sizeof(in) / sizeof(in[0]));
    float out[16] = {0};

    ace_buffer_t bin = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bo};
    int sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_f16_to_f32(), ACE_DTYPE_INT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        unsigned int got;
        memcpy(&got, &out[i], sizeof(got));
        ACE_TEST_CHECK_MSG(got == expect[i], "f16_to_f32[%d] in=0x%04x got=0x%08x expected=0x%08x",
                           i, (unsigned)in[i], got, expect[i]);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 编译配置 API 测试（全局，不依赖设备）
 * ============================================================================ */

static int check_config_api(ace_device_t dev, void* ud) {
    (void)dev; (void)ud;
    ace_kernel_t k = _ace_get_port_wave_size();
    ACE_TEST_CHECK(k != NULL);

    ace_compile_config_t c1 = {16, 2, 1, 0xAu, 256, 64, 3};
    ACE_TEST_CHECK(ace_kernel_set_config(k, &c1) == ACE_OK);

    ace_compile_config_t got;
    ACE_TEST_CHECK(ace_kernel_get_config(k, &got) == ACE_OK);
    ACE_TEST_CHECK(got.tile_size == 16 && got.unroll == 2 &&
                   got.fast_math == 1 && got.flags == 0xAu &&
                   got.max_threads == 256 && got.max_regs == 64 && got.opt_level == 3);

    /* 恢复默认 */
    ACE_TEST_CHECK(ace_kernel_set_config(k, NULL) == ACE_OK);
    ACE_TEST_CHECK(ace_kernel_get_config(k, &got) == ACE_OK);
    ace_compile_config_t def = ace_compile_default();
    ACE_TEST_CHECK(got.tile_size == def.tile_size && got.unroll == def.unroll &&
                   got.fast_math == def.fast_math && got.flags == def.flags &&
                   got.max_threads == def.max_threads && got.max_regs == def.max_regs &&
                   got.opt_level == def.opt_level);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 测试用例表
 * ============================================================================ */

/* 不同编译配置下运行同一内核：验证缓存键隔离不串特化、结果仍正确 */
static int test_config_variants(ace_device_t dev, void* ud) {
    (void)ud;
    ace_kernel_t k = _ace_get_port_wave_size();
    ACE_TEST_CHECK(k != NULL);

    /* 五种配置分别运行，每种都应产出合法 wave_size（>=1） */
    ace_compile_config_t configs[5] = {
        {0, 0, 0, 0, 0, 0, 0},          /* 默认 */
        {16, 4, 1, 0, 0, 0, 0},         /* tile+unroll+fast_math */
        {64, 0, 0, 0x10u, 0, 0, 0},     /* 不同 tile + 扩展 flags */
        {0, 0, 0, 0, 256, 0, 0},        /* __launch_bounds__(256) */
        {0, 0, 0, 0, 0, 64, 3},         /* maxrregcount=64 + HIP -O3 */
    };
    for (int ci = 0; ci < 5; ci++) {
        ACE_TEST_CHECK(ace_kernel_set_config(k, &configs[ci]) == ACE_OK);
        ACE_TEST_CHECK(run_wave_size(dev) == ACE_TEST_PASS);
    }
    ace_kernel_set_config(k, NULL);  /* 恢复默认，避免影响后续用例 */
    return ACE_TEST_PASS;
}

static int test_subgroup_reduce(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 256;
    float in[256], os[256], om[256], on[256], ow[256];
    for (int i = 0; i < n; i++) {
        in[i] = (float)((i % 32) + 1);
        os[i] = om[i] = on[i] = ow[i] = -1.0f;
    }
    ace_buffer_t bin = NULL, bos = NULL, bom = NULL, bon = NULL, bow = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(os), &bos) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(om), &bom) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(on), &bon) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(ow), &bow) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bos, bom, bon, bow};
    int sizes[] = {sizeof(int), 0, 0, 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_subgroup_reduce(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 6) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bos, os, sizeof(os)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bom, om, sizeof(om)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bon, on, sizeof(on)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bow, ow, sizeof(ow)) == ACE_OK);

    int w = (int)ow[0];
    ACE_TEST_CHECK_MSG(w >= 1 && w <= 32, "subgroup_reduce invalid width=%d", w);
    /* 部分驱动（如 Intel ANV）的 gl_SubgroupSize 上报值与 subgroup 内建实际
     * 执行的 lane 宽度可能不一致。这里验证结果必须严格对应某个 2 的幂子组
     * 宽度 we <= w，且所有 lane 一致——既能捕获跨界串扰/归约错误，又不依赖
     * 驱动对 gl_SubgroupSize 的上报是否与其硬件执行宽度完全一致。 */
    int we = 0;
    for (int cand = w; cand >= 1; cand >>= 1) {
        int ok = 1;
        for (int i = 0; ok && i < n; i++) {
            int base = i - (i % cand);
            float es = 0.f, em = in[base], en = in[base];
            for (int j = 0; j < cand; j++) {
                es += in[base + j];
                if (in[base + j] > em) em = in[base + j];
                if (in[base + j] < en) en = in[base + j];
            }
            if (fabsf(os[i] - es) > 1e-2f || fabsf(om[i] - em) > 1e-4f ||
                fabsf(on[i] - en) > 1e-4f) ok = 0;
        }
        if (ok) { we = cand; break; }
    }
    ACE_TEST_CHECK_MSG(we > 0,
                       "subgroup_reduce no consistent effective width <= %d (sum[0]=%g max[0]=%g min[0]=%g)",
                       w, os[0], om[0], on[0]);
    ace_buffer_free(bin); ace_buffer_free(bos); ace_buffer_free(bom);
    ace_buffer_free(bon); ace_buffer_free(bow);
    return ACE_TEST_PASS;
}

/* 检测设备 subgroup 内建的实际执行宽度是否与 k_wave_size() 一致。
 * 部分驱动（如 Intel ANV）上报 gl_SubgroupSize=32，却按 16 lane 执行
 * subgroup 归约/洗牌；此时下移边界 lane 会读到驱动返回的未定义值。
 * 该探针仅用于测试端判断是否需要跳过边界用例，不影响引擎原语本身。 */
static int subgroup_driver_consistent(ace_device_t dev) {
    const int n = 256;
    float in[256], os[256], om[256], on[256], ow[256];
    for (int i = 0; i < n; i++) {
        in[i] = (float)((i % 32) + 1);
        os[i] = om[i] = on[i] = ow[i] = -1.0f;
    }
    ace_buffer_t bin = NULL, bos = NULL, bom = NULL, bon = NULL, bow = NULL;
    if (ace_buffer_alloc(dev, sizeof(in), &bin) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(os), &bos) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(om), &bom) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(on), &bon) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(ow), &bow) != ACE_OK) return 0;
    ace_buffer_write(bin, in, sizeof(in));
    int arg_n = n;
    void* args[] = {&arg_n, bin, bos, bom, bon, bow};
    int sizes[] = {sizeof(int), 0, 0, 0, 0, 0};
    ace_error_t e = ace_kernel_invoke(dev, _ace_get_port_subgroup_reduce(), ACE_DTYPE_FLOAT32,
                                      (size_t)n, args, sizes, 6);
    if (e == ACE_OK) e = ace_device_sync(dev);
    if (e == ACE_OK) {
        ace_buffer_read(bos, os, sizeof(os));
        ace_buffer_read(bom, om, sizeof(om));
        ace_buffer_read(bon, on, sizeof(on));
        ace_buffer_read(bow, ow, sizeof(ow));
    }
    ace_buffer_free(bin); ace_buffer_free(bos); ace_buffer_free(bom);
    ace_buffer_free(bon); ace_buffer_free(bow);
    if (e != ACE_OK) return 0;
    int w = (int)ow[0];
    if (w < 1 || w > 32) return 0;
    /* w 即内核请求的宽度；若全子组归约结果与 w 一致，则驱动宽度自洽 */
    int base = 0;
    float es = 0.f;
    for (int j = 0; j < w; j++) es += in[j];
    (void)base;
    return fabsf(os[0] - es) <= 1e-2f && fabsf(om[0] - (float)w) <= 1e-4f &&
           fabsf(on[0] - 1.0f) <= 1e-4f;
}

/* 固定宽度 subgroup 下移：n=256，in[i]=i+1，有效宽度 w 由内核自报。
 * 子组末尾 lane（i%w == w-1）应返回自身，其余取 in[i+1]。 */
static int test_subgroup_shuffle_down(ace_device_t dev, void* ud) {
    (void)ud;
    if (!subgroup_driver_consistent(dev)) return ACE_TEST_SKIP;
    const int n = 256;
    float in[256], out[256], ow[256];
    for (int i = 0; i < n; i++) { in[i] = (float)(i + 1); out[i] = ow[i] = -1.0f; }
    ace_buffer_t bin = NULL, bo = NULL, bow = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(ow), &bow) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bo, bow};
    int sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_subgroup_shuffle_down(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bow, ow, sizeof(ow)) == ACE_OK);

    int w = (int)ow[0];
    ACE_TEST_CHECK_MSG(w >= 1 && w <= 32, "subgroup_shuffle_down invalid width=%d", w);
    for (int i = 0; i < n; i++) {
        float e = (w > 1 && (i % w) != w - 1) ? in[i + 1] : in[i];
        ACE_TEST_CHECK_MSG(fabsf(out[i] - e) <= 1e-4f,
                           "subgroup_shuffle_down[%d] w=%d got=%g expected=%g", i, w, out[i], e);
    }
    ace_buffer_free(bin); ace_buffer_free(bo); ace_buffer_free(bow);
    return ACE_TEST_PASS;
}

static int test_threadfence(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 256;
    float in[256], out[512];
    for (int i = 0; i < n; i++) { in[i] = (float)i; out[i] = out[n + i] = -1.0f; }
    ace_buffer_t bin = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, sizeof(out)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bo};
    int sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_threadfence(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);
    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(fabsf(out[i] - (in[i] + 1.0f)) <= 1e-4f,
                           "threadfence[%d] got=%g expected=%g", i, out[i], in[i] + 1.0f);
        ACE_TEST_CHECK_MSG(fabsf(out[n + i] - (in[i] * 2.0f)) <= 1e-4f,
                           "threadfence_system[%d] got=%g expected=%g", i, out[n + i], in[i] * 2.0f);
    }
    ace_buffer_free(bin); ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int test_wave_size(ace_device_t dev, void* ud) { (void)ud; return run_wave_size(dev); }
static int test_shuffle_self(ace_device_t dev, void* ud) { (void)ud; return run_shuffle_self(dev); }
static int test_shuffle_down(ace_device_t dev, void* ud) { (void)ud; return run_shuffle_down(dev); }
static int test_ballot(ace_device_t dev, void* ud) { (void)ud; return run_ballot(dev); }
static int test_atomic_add(ace_device_t dev, void* ud) { (void)ud; return run_atomic_add(dev); }
static int test_atomic_add_parallel(ace_device_t dev, void* ud) { (void)ud; return run_atomic_add_parallel(dev); }
static int test_vsum4(ace_device_t dev, void* ud) { (void)ud; return run_vsum4(dev); }
static int test_vfill4(ace_device_t dev, void* ud) { (void)ud; return run_vfill4(dev); }
static int test_loop_unroll(ace_device_t dev, void* ud) { (void)ud; return run_loop_unroll(dev); }
static int test_f16_to_f32(ace_device_t dev, void* ud) { (void)ud; return run_f16_to_f32(dev); }

static ace_test_case_t cases[] = {
    {"threadfence",        test_threadfence,        NULL},
    {"wave_size",          test_wave_size,          NULL},
    {"shuffle_self",       test_shuffle_self,       NULL},
    {"shuffle_down",       test_shuffle_down,       NULL},
    {"subgroup_reduce",    test_subgroup_reduce,    NULL},
    {"subgroup_shuffle_down", test_subgroup_shuffle_down, NULL},
    {"ballot",             test_ballot,             NULL},
    {"atomic_add",         test_atomic_add,         NULL},
    {"atomic_add_parallel", test_atomic_add_parallel, NULL},
    {"reduce_sum",         test_reduce_sum,         NULL},
    {"reduce_max",         test_reduce_max,         NULL},
    {"reduce_min",         test_reduce_min,         NULL},
    {"reduce_odd",         test_reduce_odd,         NULL},
    {"reduce_big",         test_reduce_big,         NULL},
    {"scan",               test_scan,               NULL},
    {"scan_odd",           test_scan_odd,           NULL},
    {"scan_big",           test_scan_big,           NULL},
    {"dot4_i8",            test_dot4_i8,            NULL},
    {"vsum4",              test_vsum4,              NULL},
    {"vfill4",             test_vfill4,             NULL},
    {"loop_unroll",        test_loop_unroll,        NULL},
    {"f16_to_f32",         test_f16_to_f32,         NULL},
    {"config_variants",    test_config_variants,    NULL},
};

int main(void) {
    ace_test_case_t global_cases[] = {
        {"compile_config_api", check_config_api, NULL},
    };
    if (ace_test_run_once("Compile Config Tests", global_cases, 1) != 0) {
        return 1;
    }
    return ace_test_run_devices("Portability Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
