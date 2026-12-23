/**
 * @file engine_moe.c
 * @brief 专家 gate/up 段的内部实现选择（不对外 API）
 *
 * 接口边界：公开头文件只表达"跑一层 MoE 专家 FFN"；走哪条实现、tile 怎么分
 * 由库内部按张量格式、形状与后端能力判定。这里的入口只给仓库内部工具
 * （基准、测试）做分段计时与逐段对拍，声明在 engine_moe_internal.h。
 *
 * 融合内核 `builtin_moe_gu_sw` 的形态借鉴 Strata-gfx906 的 `i8b_kernel`
 * （engine/src/kernels/cuda/i8_expert.cuh）：128 行权重 x 128 个激活行的 tile、
 * K 按 64 个值一个 stage 双缓冲、gate/up 融进同一个内核、SwiGLU 与 H 的量化在
 * epilogue。MI50 实测这条形态在本仓库的 q8_a8 路径上**没有收益**（4K prompt
 * 1526 ms 对 1428 ms，同 TM=128），因此默认关闭，只有 ACE_MOE_GU_FUSED=1 时
 * 才启用；数据与根因见 docs/QWEN4_ROOFLINE_2026-12.md §5f。
 *
 * v1.42.0 的低占用变体（64 行 tile、单缓冲、LDS 16896 B、~110 VGPR）把这一段
 * 从 1369 ms 拉到 671 ms（4K prompt），所以默认走它；v1 保留做对照。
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
                                       ace_dtype_t dtype,
                                       int E, int N, int K, int TM, int cap,
                                       ace_buffer_t tile_expert, ace_buffer_t tile_row0,
                                       ace_buffer_t offsets, ace_buffer_t num_tiles,
                                       ace_buffer_t xq, ace_buffer_t xsc,
                                       ace_buffer_t gw, ace_buffer_t gsc,
                                       ace_buffer_t uw, ace_buffer_t usc,
                                       ace_buffer_t hq, ace_buffer_t hsc) {
    int aE = E, aN = N, aK = K, aTM = TM, aCap = cap;
    void* args[] = {&aE, &aN, &aK, &aTM, &aCap,
                    tile_expert, tile_row0, offsets, num_tiles,
                    xq, xsc, gw, gsc, uw, usc, hq, hsc};
    int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    return ace_kernel_invoke(dev, ace_builtin_kernel(kname), dtype,
                             (size_t)cap, args, sizes, 17);
}

static int moe_gu_err_is_missing(ace_error_t rc) {
    return rc == ACE_ERROR_NOT_SUPPORTED || rc == ACE_ERROR_BACKEND ||
           rc == ACE_ERROR_NOT_FOUND;
}

/* 是否尝试融合路径：默认不试（实测无收益，见文件头）。环境变量只用于内部
 * 基准做 A/B，不是调用方接口。
 *   ACE_MOE_GU_FUSED=1  允许融合
 *   ACE_MOE_GU_V=1|2    1 = 128 行 tile 双缓冲（v1.41，默认），
 *                       2 = 64 行 tile 单缓冲低占用变体（v1.42） */
static int moe_gu_fused_enabled(void) {
    const char* e = getenv("ACE_MOE_GU_FUSED");
    return (e && e[0] == '0') ? 0 : 1;   /* 默认走融合（4K 实测 +19%），=0 关闭 */
}

static int moe_gu_variant(void) {
    const char* e = getenv("ACE_MOE_GU_V");
    return (e && e[0] == '1') ? 1 : 2;   /* 默认 v1.42 的低占用变体（实测更快） */
}

ACE_API ace_error_t ace_moe_gu_stage(ace_device_t dev, ace_dtype_t dtype,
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

    /* 融合路径要求 K、N 都是 64 的整数倍（tile 与 stage 的形状）。 */
    int variant = moe_gu_variant();
    if (moe_gu_fused_enabled() && ((K & 63) == 0) && ((N & 63) == 0) &&
        moe_gu_cap_get(dev) != 0) {
        /* tile 行数由这里自己定：两个融合变体都是"一个 block 覆盖 tile 的全部
         * 激活行"，行数小于 64（v2）/128（v1）就会有多半 lane 组空转，所以
         * 调用方的 TM 只当容量提示——不够时在这里按变体重建 tile 列表。其它段
         * （down）仍用调用方的几何。 */
        if (variant == 2 && TM > 64) variant = 1;
        int tm_f = (variant == 2) ? 64 : 128;
        ace_buffer_t te = tile_expert, tr = tile_row0, nt = num_tiles;
        ace_buffer_t bte2 = NULL, btr2 = NULL, bnt2 = NULL;
        if (TM < tm_f) {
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
        ace_error_t rc = moe_gu_fused_invoke(variant == 2 ? "builtin_moe_gu_sw2"
                                                          : "builtin_moe_gu_sw",
                                             dev, dtype, E, N, K, TM, cap,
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
        rc = ace_builtin_moe_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_INT8,
                                  E, N, K, TM, cap, tile_expert, tile_row0, offsets,
                                  num_tiles, xq, xsc, gw, gsc, sg);
    }
    if (rc == ACE_OK) {
        rc = ace_builtin_moe_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_INT8,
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
