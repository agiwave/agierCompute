/**
 * @file engine_moe.c
 * @brief 专家 gate/up 段的内部实现选择（不对外 API）
 *
 * 接口边界：公开头文件只表达"跑一层 MoE 专家 FFN"；走哪条实现、tile 怎么分
 * 由库内部按张量格式、形状与后端能力判定。这里的入口只给仓库内部工具
 * （基准、测试）做分段计时与逐段对拍，声明在 engine_moe_internal.h。
 *
 * 融合内核 `builtin_moe_gu_sw` 的形态移植自 Strata-gfx906 的 `i8b_kernel`
 * （engine/src/kernels/cuda/i8_expert.cuh）：128 行权重 x 128 个激活行的 tile、
 * K 按 64 个值一个 stage 双缓冲、gate/up 融进同一个内核、激活在 LDS 里被整个
 * tile 共享、SwiGLU 与 H 的量化在 epilogue。这是唯一的开发基线（下称 B）。
 * 权重数据面到 v1.43.0 才补齐：Q8_PACKED（展开 int8 + 独立缩放）与 Q4_K
 * （checkpoint 原样的 144 字节块）两个表项都由这一个内核吃。
 *
 * 历史上另有三条路：ace 自研的 64 行单缓冲变体（v1.42，builtin_moe_gu_sw2）、
 * 基准侧逐段发射的四段链路、库内四段回退。前两条已删除/冻结（见
 * docs/KERNEL_BENCH.md §9 的路径表），四段链路只在融合内核不可用时回退。
 */
#include <stdlib.h>

#include "ace.h"
#include "ace_llm.h"
#include "engine_moe_internal.h"

/* 每设备记一次"有没有融合内核"，避免每层都去探测（探测失败会打一条后端日志）。 */
#define ACE_MOE_GU_MAX_DEV 8
static struct {
    ace_device_t dev;
    int ok;
} g_moe_gu_cap[ACE_MOE_GU_MAX_DEV];
static int g_moe_gu_cap_n = 0;

static int moe_gu_cap_get(ace_device_t dev) {
    for (int i = 0; i < g_moe_gu_cap_n; i++) {
        if (g_moe_gu_cap[i].dev == dev) return g_moe_gu_cap[i].ok;
    }
    return -1;   /* 未知 */
}

static void moe_gu_cap_set(ace_device_t dev, int ok) {
    for (int i = 0; i < g_moe_gu_cap_n; i++) {
        if (g_moe_gu_cap[i].dev == dev) { g_moe_gu_cap[i].ok = ok; return; }
    }
    if (g_moe_gu_cap_n >= ACE_MOE_GU_MAX_DEV) return;
    g_moe_gu_cap[g_moe_gu_cap_n].dev = dev;
    g_moe_gu_cap[g_moe_gu_cap_n].ok = ok;
    g_moe_gu_cap_n++;
}

/* 融合内核的一次发射（args 顺序是内核 ABI，见 src/moe_device.h）。 */
static ace_error_t moe_gu_fused_invoke(const char* kname, ace_device_t dev,
                                       ace_dtype_t dtype, ace_dtype_t fmt,
                                       int wblk_bytes,
                                       int E, int N, int K, int TM, int cap,
                                       ace_buffer_t tile_expert, ace_buffer_t tile_row0,
                                       ace_buffer_t offsets, ace_buffer_t num_tiles,
                                       ace_buffer_t xq, ace_buffer_t xsc,
                                       ace_buffer_t gw, ace_buffer_t gsc,
                                       ace_buffer_t uw, ace_buffer_t usc,
                                       ace_buffer_t hq, ace_buffer_t hsc) {
    int aE = E, aN = N, aK = K, aTM = TM, aCap = cap;
    int aFmt = (int)fmt, aWblk = wblk_bytes;
    void* args[] = {&aE, &aN, &aK, &aTM, &aCap,
                    tile_expert, tile_row0, offsets, num_tiles,
                    xq, xsc, gw, gsc, uw, usc, hq, hsc, &aFmt, &aWblk};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, sizeof(int), sizeof(int)};
    return ace_kernel_invoke(dev, ace_builtin_kernel(kname), dtype,
                             (size_t)cap, args, sizes, 19);
}

static int moe_gu_err_is_missing(ace_error_t rc) {
    return rc == ACE_ERROR_NOT_SUPPORTED || rc == ACE_ERROR_BACKEND ||
           rc == ACE_ERROR_NOT_FOUND;
}

/* 专家 gate/up 段只有一条实现、一个注册名：移植自 Strata i8b_kernel 的 128 行
 * 双缓冲融合内核 builtin_moe_gu_sw。Q8_PACKED 与 GGUF 原始块都是它的参数
 * （fmt + 块字节数），名字里不出现数据格式（docs/BACKEND_CONTRACT.md §4）。
 * ace 自研的 64 行单缓冲变体（v1.42）与非融合的四段链路只作为融合内核不可用时
 * 的回退，两者都没有默认可达的开关（内部基准要跑四段时自己逐段发射）。 */
#define ACE_MOE_GU_TM 128   /* 融合内核一个 block 覆盖的激活行数（I8B_BM） */

/* 原始块表项的 tile 行数固定 128（Strata i8b_kernel 的 entry 边长）。tile 列表的
 * 容量由调用方给（cap 是列表的元素数），行粒度变粗只会让 tile 数变少，所以重建
 * 不需要额外缓冲：直接把列表按 128 行重排到调用方的三个 buffer 里。 */
static ace_error_t moe_relist_tiles(ace_device_t dev, int E, int tm,
                                    ace_buffer_t offsets, ace_buffer_t num_tiles,
                                    ace_buffer_t tile_expert, ace_buffer_t tile_row0) {
    return ace_builtin_moe_tile_alloc(dev, E, tm, offsets, tile_expert, tile_row0,
                                      num_tiles);
}

/* tile 数的上界：有行的专家各占至少 1 个 tile，其余行按 TM 切，所以
 * 总 tile 数 <= E + ceil(rows / TM)。n_e == 0 的专家不占 tile，所以这是上界
 * 而不是精确值——正好可以当作"不用问设备就一定够"的判据。 */
static int moe_tiles_ub(int E, int rows, int TM) {
    if (E <= 0 || rows <= 0 || TM <= 0) return 0;
    long ub = (long)E + ((long)rows + (long)TM - 1) / (long)TM;
    return (ub > 0x7fffffffL) ? 0x7fffffff : (int)ub;
}

/* 容量校验（v1.46.0）：cap 是调用方给的 tile 列表容量（元素数）。
 *
 * 以前容量不足没有返回码：内核按 grid=cap 发射、对 tile >= num_tiles[0] 直接
 * 返回，调用方拿到的是"只算了一部分 tile"的半截输出，而且 tile 列表本身可能
 * 已被写越界。这里在阶段入口判定一次：
 *   - cap >= 上界：一定够，不做任何设备读（正常路径零同步）；
 *   - 否则读一次 num_tiles[0]（4 B，每次阶段调用一次；一次阶段里有 2~3 次发射，
 *     这里不是每 kernel、更不是每 tile），确实超出就返回 INVALID——cap 是调用方
 *     给的容量，错的在调用方，不能回退。
 * INVALID 在发射任何计算之前返回，所以不会产出半截结果。
 * 注意：tile 列表是调用方在调用本阶段之前自己构建的，构建期的越界写由调用方
 * 按 include/ace.h 的约定（容量 >= E + T*K/TM）保证；本函数只能判定"这次调用
 * 的 cap 够不够"，不能替调用方收回已经发生的写。 */
static ace_error_t moe_tiles_cap_check(int E, int rows, int TM,
                                       int cap, ace_buffer_t num_tiles) {
    if (!num_tiles) return ACE_ERROR_INVALID;
    if (cap >= moe_tiles_ub(E, rows, TM)) return ACE_OK;
    int nt = 0;
    ace_error_t rc = ace_buffer_read(num_tiles, &nt, sizeof(nt));
    if (rc != ACE_OK) return rc;
    if (nt < 0 || nt > cap) return ACE_ERROR_INVALID;
    return ACE_OK;
}

ACE_API ace_error_t ace_moe_gu_stage(ace_device_t dev, ace_dtype_t dtype,
                                     ace_dtype_t fmt,
                                     int rows, int E, int N, int K, int TM, int cap,
                                     ace_buffer_t tile_expert, ace_buffer_t tile_row0,
                                     ace_buffer_t offsets, ace_buffer_t num_tiles,
                                     ace_buffer_t xq, ace_buffer_t xsc,
                                     ace_buffer_t gw, ace_buffer_t gsc,
                                     ace_buffer_t uw, ace_buffer_t usc,
                                     ace_buffer_t hq, ace_buffer_t hsc,
                                     int* used_fused) {
    if (!dev || rows <= 0 || E <= 0 || N <= 0 || K <= 0 || TM <= 0 || cap <= 0)
        return ACE_ERROR_INVALID;
    if (used_fused) *used_fused = 0;
    {
        ace_error_t caprc = moe_tiles_cap_check(E, rows, TM, cap, num_tiles);
        if (caprc != ACE_OK) return caprc;
    }

    /* 数据格式只经唯一表判定：块值数 256 的格式走原始块数据面（块字节数还要
     * 下发给内核），其余走打包 int8 数据面。没有格式清单，也没有第二张表。 */
    const ace_dtype_pack_t wp = ace_dtype_pack_info(fmt);
    const int packed = (fmt == ACE_DTYPE_Q8_PACKED);
    const int kq = (!packed && wp.elems == 256);
    const int wblk = kq ? (int)wp.bytes : 0;
    /* 融合路径要求 K、N 都是 64 的整数倍（tile 与 stage 的形状）；原始块的块是
     * 256 个值一个，所以要求更严。 */
    const int kunit = kq ? (int)wp.elems : 64;
    if (((K % kunit) == 0) && ((N & 63) == 0) && moe_gu_cap_get(dev) != 0) {
        /* tile 行数由这里自己定：融合内核是"一个 block 覆盖 tile 的全部激活行"，
         * 行数小于 128 就会有多半 lane 组空转，所以调用方的 TM 只当容量提示——
         * 不够时在这里按 128 行重建 tile 列表。其它段（down）用调用方的几何。 */
        const int tm_f = ACE_MOE_GU_TM;
        ace_buffer_t te = tile_expert, tr = tile_row0, nt = num_tiles;
        ace_buffer_t bte2 = NULL, btr2 = NULL, bnt2 = NULL;
        if (TM < tm_f) {
            if (kq) {
                /* 行粒度变粗只会让 tile 数变少，调用方的容量一定够。 */
                ace_error_t rr = moe_relist_tiles(dev, E, tm_f, offsets, num_tiles,
                                                  tile_expert, tile_row0);
                if (rr != ACE_OK) return rr;
                TM = tm_f;
            } else {
                int ncap = E + (rows + tm_f - 1) / tm_f + 4;
                if (ace_buffer_alloc(dev, (size_t)ncap * sizeof(int), &bte2) == ACE_OK &&
                    ace_buffer_alloc(dev, (size_t)ncap * sizeof(int), &btr2) == ACE_OK &&
                    ace_buffer_alloc(dev, sizeof(int), &bnt2) == ACE_OK &&
                    ace_builtin_moe_tile_alloc(dev, E, tm_f, offsets, bte2, btr2, bnt2) == ACE_OK) {
                    te = bte2; tr = btr2; nt = bnt2;
                    TM = tm_f;
                    cap = ncap;
                }
            }
        }
        ace_error_t rc = moe_gu_fused_invoke("builtin_moe_gu_sw", dev, dtype, fmt,
                                             wblk, E, N, K, TM, cap,
                                             te, tr, offsets, nt,
                                             xq, xsc, gw, gsc, uw, usc, hq, hsc);
        ace_buffer_free(bte2);
        ace_buffer_free(btr2);
        ace_buffer_free(bnt2);
        if (rc == ACE_OK) {
            moe_gu_cap_set(dev, 1);
            if (used_fused) *used_fused = 1;
            return ACE_OK;
        }
        if (!moe_gu_err_is_missing(rc)) return rc;
        moe_gu_cap_set(dev, 0);
    }

    /* 四段链路：gate 分组 GEMM -> up 分组 GEMM -> swiglu -> 量化 H */
    size_t es = (dtype == ACE_DTYPE_FLOAT32) ? 4u : 2u;
    ace_buffer_t sg = NULL, su = NULL, sa = NULL;
    ace_error_t rc = ace_buffer_alloc(dev, (size_t)rows * (size_t)N * es, &sg);
    if (rc == ACE_OK) rc = ace_buffer_alloc(dev, (size_t)rows * (size_t)N * es, &su);
    if (rc == ACE_OK) rc = ace_buffer_alloc(dev, (size_t)rows * (size_t)N * es, &sa);
    if (rc == ACE_OK) {
        rc = ace_builtin_moe_gemm(dev, dtype, fmt, ACE_ACT_FMT_INT8,
                                  E, N, K, TM, cap, tile_expert, tile_row0, offsets,
                                  num_tiles, xq, xsc, gw, gsc, sg);
    }
    if (rc == ACE_OK) {
        rc = ace_builtin_moe_gemm(dev, dtype, fmt, ACE_ACT_FMT_INT8,
                                  E, N, K, TM, cap, tile_expert, tile_row0, offsets,
                                  num_tiles, xq, xsc, uw, usc, su);
    }
    if (rc == ACE_OK) rc = ace_llm_swiglu(dev, dtype, rows * N, sg, su, sa);
    if (rc == ACE_OK) rc = ace_llm_quantize_q8(dev, dtype, rows, N, sa, hq, hsc);
    ace_buffer_free(sg);
    ace_buffer_free(su);
    ace_buffer_free(sa);
    return rc;
}

ACE_API ace_error_t ace_moe_down_stage(ace_device_t dev, ace_dtype_t dtype,
                                       ace_dtype_t fmt,
                                       int rows, int E, int N, int K, int TM, int cap,
                                       ace_buffer_t tile_expert, ace_buffer_t tile_row0,
                                       ace_buffer_t offsets, ace_buffer_t num_tiles,
                                       ace_buffer_t xq, ace_buffer_t xsc,
                                       ace_buffer_t w, ace_buffer_t sc,
                                       ace_buffer_t y) {
    if (!dev || rows <= 0 || E <= 0 || N <= 0 || K <= 0 || TM <= 0 || cap <= 0)
        return ACE_ERROR_INVALID;
    {
        ace_error_t caprc = moe_tiles_cap_check(E, rows, TM, cap, num_tiles);
        if (caprc != ACE_OK) return caprc;
    }
    /* 原始块格式（每 256 个值一块）的 down 段按 128 个 entry 一个 block（Strata 的
     * i8b_kernel<·,false>）；这是形状决定，由唯一表的块值数判定，不看格式名。
     * 调用方的 tile 行数不足时按 128 重建列表，超过 128 时按 128 一段发射。 */
    const int kq_shape = (ace_dtype_pack_info(fmt).elems == 256);
    if (kq_shape && TM < 128) {
        ace_error_t rr = moe_relist_tiles(dev, E, 128, offsets, num_tiles,
                                          tile_expert, tile_row0);
        if (rr != ACE_OK) return rr;
        TM = 128;
        int cap2 = E + (rows + 127) / 128 + 4;
        if (cap2 < cap) cap = cap2;
    }
    if (kq_shape && TM > 128) return ACE_ERROR_NOT_SUPPORTED;
    return ace_builtin_moe_gemm(dev, dtype, fmt, ACE_ACT_FMT_INT8,
                                E, N, K, TM, cap, tile_expert, tile_row0, offsets,
                                num_tiles, xq, xsc, w, sc, y);
}
