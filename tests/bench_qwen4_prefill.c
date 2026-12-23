/**
 * @file bench_qwen4_prefill.c
 * @brief Qwen4-35B-A3B 端到端 prefill（M 行激活）整模型链路
 *
 * 目的：`bench_qwen4_decode` 只跑 1 token 前向，`bench_qwen4_mtp` 只到 M<=8 且
 * 投影走 small-M 的 batch GEMV、MoE 仍按每 token 发一次。两者都给不出与
 * Strata-gfx906 的 prefill 基线（同日实测 1132 / 1458 / 1513 tok/s @1K/4K/16K）
 * 可比的口径。本文件补的就是这一项：**一次前向吃 M 个 token**，投影走
 * `builtin_gemm`（M 行一次发射），MoE 走分组 GEMM（route/tile_alloc/gather/
 * moe_gemm×3/combine，每层一次），注意力走 `builtin_attention` 的 M 查询路径，
 * 最后只对**最后一个位置**算 LM head 与采样（真实 prefill 只需要一个 next
 * token 的 logits）。
 *
 * 与 decode 基准一致的部分（同一套几何、同一个合成权重约定）：
 *   n_embd=2048、40 层（30 GDN + 10 QSA）、GDN S=128/h_k=16/h_v=32、
 *   QSA H=16/Hkv=2/D=256 int8 KV、MoE E=256/top8/n_ff=512 + 一个共享专家、
 *   词表 248320。权重是合成数据：本文件只对时间、字节数与 FLOPs 负责，
 *   不对模型质量负责。
 *
 * 与真实引擎的已知差异（不影响量级，逐条写在这里）：
 *   - 每层复用同一份权重缓冲区（每层读的字节数与真实模型相同）；
 *   - embedding 查表不在计时内；
 *   - GDN 的 gate/beta 直接预置（真实引擎来自 ab 投影；decode 基准同样处理，
 *     该投影仍在 GDN 的融合投影里计时）；
 *   - KV cache 长度按 M 分配，本层 M 个新 token 写在 0..M-1 槽（causal prefill
 *     的等价工况）；
 *   - 不做投机解码。
 *
 * Usage: bench_qwen4_prefill [device_type] [M] [iters]
 *   M      一次前向的 token 数（默认 4096；1K/4K/16K 各跑一次即得到与
 *          Strata 三个读数可比的结果）
 *   iters  重复次数（默认 2；每次前向是秒级，取 2 次平均）
 *
 * 环境变量：
 *   QWEN4_PREFILL_AFMT=int8|t  激活格式（默认 int8：GEMM 走 dp4a/sdot4，
 *                              需要每次先做一次激活量化；t = 直接吃 F16 激活）
 *   QWEN4_PREFILL_TM=N         MoE 分组 GEMM 的每 tile 行数（默认 16；走融合
 *                              GU 路径时默认 128，与内核的 tile 形态一致）
 *   QWEN4_PREFILL_GU=0         专家 gate/up 显式改走四段链路（A，已冻结，只作
 *                              差分归因；默认 1 = B 融合内核 builtin_moe_gu_sw）
 *   QWEN4_PREFILL_WFMT=q4k|q5k|q6k|iq4xs|mixed
 *                              专家权重的块格式（默认 q4k = 模型的原样 Q4_K 原始
 *                              块，144 B/256 值、0.5625 B/值，输出不变）。mixed
 *                              按真实模型专家张量的格式分布摊到 40 层 × 3 个张量
 *                              上，见 wfmt_plan()。形状要求 K % 256 == 0（gate/up
 *                              的 K=2048、down 的 K=512 都满足），激活强制 int8。
 *   （旧开关 QWEN4_PREFILL_WQ8=1 仍在，等价于把专家权重换成 Q8_PACKED。）
 *   QWEN4_PREFILL_PROFILE=1    逐阶段打印（每次调用前后同步，仅供定位量级）
 *   QWEN4_PREFILL_ABLATE=1     逐阶段关掉后重跑整次前向，差值即该阶段代价
 *   QWEN4_PREFILL_SKIP=a,b     手动关掉指定阶段（actq/proj/gdn/attn/ropekv/...）
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace.h"
#include "ace_llm.h"
#include "../src/core/engine_moe_internal.h"   /* 内部分段入口（不对外） */
#include "ace_runtime.h"
#include "lib/ace_bench.h"

/* ---- 模型几何（与 bench_qwen4_decode.c / bench_qwen4_mtp.c 一致） ---- */
#define NW 2048        /* n_embd */
#define NLAYER 40      /* 层数：真实 GGUF 的 qwen4exp.block_count=41，最后 1 层是
                        * MTP/nextn 草稿层（推理时单独跑），trunk 为 40 层 */
#define QSA_EVERY 4    /* 每 4 层一个 QSA，其余 GDN */
#define HK 16          /* GDN k heads */
#define HV 32          /* GDN v heads */
#define GDN_S 128      /* GDN state 每头维度 */
#define QH 16          /* QSA q heads */
#define QKVH 2         /* QSA kv heads */
#define QD 256         /* QSA head_dim */
#define NEXP 256       /* MoE 专家数 */
#define KTOP 8         /* 每 token 激活专家数 */
#define IFF 512        /* 专家中间维 */
#define KQ_NFMT 4      /* C6：专家权重可选的块格式数（Q4_K/Q5_K/Q6_K/IQ4_XS） */
#define VOCAB 248320   /* 词表 */
#define NQSA_LAYER (NLAYER / QSA_EVERY)

#define QSA_Q (QH * QD)    /* 4096 */
#define QSA_KV (QKVH * QD) /* 512 */
#define GDN_QK (HK * GDN_S)  /* 2048 */
#define GDN_V (HV * GDN_S)   /* 4096 */
#define GDN_ROWS (2 * GDN_QK + 2 * GDN_V + 2 * HV) /* [q;k;v;z;ab] = 12352 */
#define KWH ((NW + 3) / 4)
#define SCWH ((NW + 31) / 32)
#define KWI ((IFF + 3) / 4)
#define SCWI ((IFF + 31) / 32)

#define CK(cond, what)                                                       \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("[PREFILL] 失败：%s (%s:%d)\n", what, __FILE__, __LINE__); \
            return -1;                                                       \
        }                                                                    \
    } while (0)

/* 阶段编号（消融与逐阶段打印共用） */
/* moe 拆成 GU（路由/重排/激活量化/gate/up/swiglu）与 DOWN（down/combine）两段：
 * 两者形状完全不同（GU: N=512 K=2048，DOWN: N=2048 K=512），逐段对照要分开看。 */
enum { S_NORM, S_ACTQ, S_PROJ, S_GDN, S_ATTN, S_ROPEKV,
       S_ROUTER, S_MOEGU, S_MOED, S_SH, S_RESID, S_HEAD, S_N };
static const char* wfmt_label(ace_dtype_t f) {
    switch (f) {
        case ACE_DTYPE_Q4_K: return "Q4_K 原始块（144 B/256 值，模型布局）";
        case ACE_DTYPE_Q5_K: return "Q5_K 原始块（176 B/256 值）";
        case ACE_DTYPE_Q6_K: return "Q6_K 原始块（210 B/256 值）";
        case ACE_DTYPE_IQ4_XS: return "IQ4_XS 原始块（136 B/256 值）";
        default: return "Q8_PACKED（共同布局对照，不代表模型）";
    }
}

static const char* const S_NAME[S_N] = {"norm", "actq", "proj", "gdn", "attn", "ropekv",
                                        "router", "moe_gu", "moe_down", "sh", "resid+norm",
                                        "head"};
static int g_skip[S_N];

typedef struct {
    ace_device_t dev;
    ace_dtype_t dt;
    size_t es;
    int M;          /* 一次前向的 token 数 */
    int TM;         /* MoE tile 行数 */
    int cap;        /* tile 容量 */
    int int8_act;   /* 1 = GEMM 吃 int8 激活；0 = 吃 F16 激活 */
    int gu_fused;   /* 1 = gate/up 段走库内部分段入口；0 = 逐段发射（A/B 对照） */
    int gu_fused_kind;  /* 库内实际选择：1 = 一次融合发射，0 = 四段链路 */
    long gu_launch;     /* 本趟前向里 gate/up 段的发射次数（= 层数） */
    long gu_tile;       /* 本趟前向按 128 行切出来的 tile 总数 */
    long dn_tile;       /* down 段同样口径的 tile 总数 */
    ace_dtype_t wfmt;   /* 专家权重格式：只有 Q4_K 原始块（模型布局，不做展开） */
    int prof;
    double t0;
    double ms[S_N];

    /* 激活（M 行）：投影走稠密 F16 GEMM，激活直接是 F16；只有 MoE 的路由专家
     * 分组 GEMM 需要 int8 量化激活（见下面的 m_sxq/m_sq）。 */
    ace_buffer_t x, x2, xn, mixer, moe, sh, norm_w;
    ace_buffer_t xn_last;               /* 最后一行（LM head 只吃它） */

    /* GDN：融合投影 [q;k;v;z;ab] 一个张量；g_q/g_k/g_v 是它的基址切片视图 */
    ace_buffer_t g_wf, g_sf, g_yf, g_wout, g_sout;
    ace_buffer_t g_q, g_k, g_v, g_z, g_ab, g_gate, g_beta, g_state, g_o;

    /* QSA：q/k/v 三个独立张量（rope 与 kv_quantize 都要求每行连续） */
    ace_buffer_t q_wq, q_sq, q_wk, q_sk, q_wv, q_sv, q_wout, q_sout;
    ace_buffer_t q_q, q_k, q_v, q_o, q_cos, q_sin;
    ace_buffer_t kv_kq, kv_vq, kv_ksc, kv_vsc;

    /* MoE 路由与分组 GEMM 的工作区 */
    ace_buffer_t r_w, r_s, r_logits, r_idx, r_wt;
    ace_buffer_t m_off, m_slot, m_te, m_tr, m_nt;
    ace_buffer_t m_sx, m_sw;            /* 分组激活（F16）与路由权重 */
    ace_buffer_t m_sxq, m_sxsc;         /* 分组激活（int8，afmt=int8 时） */
    ace_buffer_t m_sq, m_ssc;           /* down 的 int8 分组激活 */
    ace_buffer_t m_sg, m_su, m_sa, m_sy;
    ace_buffer_t ex_gw, ex_gsc, ex_uw, ex_usc, ex_dw, ex_dsc;
    /* C6：QWEN4_PREFILL_WFMT。wfmt 是"这一段用哪个格式"的默认值；mixed 时按层从
     * seg_fmt 取，专家权重按格式分开放（mw[格式][段]，段 0=gate 1=up 2=down）。 */
    int wfmt_mixed;
    ace_dtype_t seg_fmt[NLAYER * 3];
    ace_buffer_t mw[KQ_NFMT][3];

    /* 共享专家（单专家稠密 FFN，走 GEMM） */
    ace_buffer_t sh_wg, sh_sg, sh_wu, sh_su, sh_wd, sh_sd;
    ace_buffer_t sh_gate, sh_up, sh_act;

    /* LM head 与采样 */
    ace_buffer_t h_w, h_s, h_logits, h_idx, h_wt;

    size_t weight_bytes;   /* 一次前向读到的权重总字节 */
    size_t gdn_bytes;      /* 其中 GDN 层（融合投影 + out）一层 */
    size_t qsa_bytes;      /* 其中 QSA 层（q/k/v + out）一层 */
    size_t router_bytes;   /* 每层的 router 投影 */
    size_t moe_bytes;      /* 其中 MoE 一层（全部专家 + 共享专家） */
} pf_t;

/* 计时包装：prof 时在调用前后各同步一次（含同步开销，只用于看单次量级） */
#define ST(q, idx, call, what)                                                 \
    do {                                                                       \
        ace_error_t _rc = ACE_OK;                                              \
        if (!g_skip[idx]) {                                                    \
            if ((q)->prof) { ace_finish((q)->dev); (q)->t0 = ace_bench_ms(); }  \
            _rc = (call);                                                      \
            if ((q)->prof) {                                                   \
                ace_finish((q)->dev);                                          \
                (q)->ms[idx] += ace_bench_ms() - (q)->t0;                      \
            }                                                                  \
        }                                                                      \
        CK(_rc == ACE_OK, what);                                               \
    } while (0)

/* ---------------------------------------------------------------- */
/* 分配与填充                                                        */
/* ---------------------------------------------------------------- */
static ace_error_t make_fill(ace_device_t dev, size_t bytes, int seed,
                             ace_buffer_t* out, size_t* pbytes) {
    ace_error_t rc = ace_buffer_alloc(dev, bytes, out);
    if (rc != ACE_OK) return rc;
    unsigned char* h = (unsigned char*)malloc(bytes);
    if (!h) return ACE_ERROR_MEM;
    unsigned int r = 0x9e3779b9u ^ (unsigned int)seed;
    for (size_t i = 0; i < bytes; i++) {
        r = r * 1664525u + 1013904223u;
        h[i] = (unsigned char)(r >> 24);
    }
    rc = ace_buffer_write(*out, h, bytes);
    free(h);
    if (pbytes) *pbytes = bytes;
    return rc;
}

/* 有限值填充（F16）：随机字节的激活会含 NaN/Inf，rmsnorm 之后整条链路都是
 * NaN，router 的 logits 也会全 NaN，topk 的兜底会把专家退化成 0..7，MoE 就
 * 只读到一个专家矩阵，计时不再代表真实 top-8 负载。这里按 dtype 写有限值，
 * 字节数与访存模式完全不变。 */
static ace_error_t make_fill_f16(ace_device_t dev, size_t nelem, int seed,
                                 ace_buffer_t* out) {
    ace_error_t rc = ace_buffer_alloc(dev, nelem * 2, out);
    if (rc != ACE_OK) return rc;
    unsigned short* h = (unsigned short*)malloc(nelem * 2);
    if (!h) return ACE_ERROR_MEM;
    unsigned int r = 0x9e3779b9u ^ (unsigned int)seed;
    for (size_t i = 0; i < nelem; i++) {
        r = r * 1664525u + 1013904223u;
        h[i] = (unsigned short)(0x3800u + ((r >> 16) & 0x3FFu));   /* 0.5 ~ 1.5 */
    }
    rc = ace_buffer_write(*out, h, nelem * 2);
    free(h);
    return rc;
}

static ace_error_t make_fill_f32(ace_device_t dev, size_t nelem, int seed,
                                 ace_buffer_t* out) {
    ace_error_t rc = ace_buffer_alloc(dev, nelem * 4, out);
    if (rc != ACE_OK) return rc;
    float* h = (float*)malloc(nelem * 4);
    if (!h) return ACE_ERROR_MEM;
    unsigned int r = 0x9e3779b9u ^ (unsigned int)seed;
    for (size_t i = 0; i < nelem; i++) {
        r = r * 1664525u + 1013904223u;
        h[i] = 0.5f + (float)((r >> 16) & 0x3FFu) / 1024.0f;       /* 0.5 ~ 1.5 */
    }
    rc = ace_buffer_write(*out, h, nelem * 4);
    free(h);
    return rc;
}

/* Q8_PACKED 权重：w[N][K] int8 打包成 unsigned int，缩放 float[N][K/32]。 */
static ace_error_t make_q8p(ace_device_t dev, int N, int K, int seed,
                            ace_buffer_t* w, ace_buffer_t* sc, size_t* pbytes) {
    int kw = (K + 3) / 4;
    int scw = (K + 31) / 32;
    size_t wb = (size_t)N * (size_t)kw * sizeof(unsigned int);
    size_t sb = (size_t)N * (size_t)scw * sizeof(float);
    ace_error_t rc = make_fill(dev, wb, seed, w, NULL);
    if (rc != ACE_OK) return rc;
    float* hs = (float*)malloc(sb);
    if (!hs) return ACE_ERROR_MEM;
    for (size_t i = 0; i < sb / sizeof(float); i++) hs[i] = 0.0078125f; /* 1/128 */
    rc = ace_buffer_alloc(dev, sb, sc);
    if (rc == ACE_OK) rc = ace_buffer_write(*sc, hs, sb);
    free(hs);
    if (pbytes) *pbytes = wb + sb;
    return rc;
}

/* Q4_K 原始块权重：w[N][K] 按 GGUF 的 144 字节块排（每块 256 个值），
 * 布局见 docs/WEIGHT_LAYOUT_SPEC.md §2.1：
 *   d fp16 @0、dmin fp16 @2、8 组 6 位 sc/mn @4..15（sc 与 mn 各 8 字节交错）、
 *   4 位码 128 B @16（字节 j 的低半字节是子块 2g 的值 j，高半字节是 2g+1 的值 j）
 * 合成的块内容：d/dmin 取固定的有限值（0.005 / 0.004），sc/mn 用 0..63 的伪随机，
 * 码用 0..15 的伪随机——这样反量化后的值在 ±4.7 量级，不会溢出也不会全零。
 * 与 Strata 的权重布局逐字段一致（它就是同一份 GGUF 的块）。 */
#define Q4K_BLK 144
#define Q4K_VALS 256
static unsigned short f2h_bits(float v) {   /* float -> fp16 位型（截断，够合成用） */
    unsigned int u;
    memcpy(&u, &v, 4);
    const unsigned int sign = (u >> 16) & 0x8000u, e = (u >> 23) & 0xFFu;
    const unsigned int m = u & 0x7FFFFFu;
    if (e == 0) return (unsigned short)sign;
    const int ee = (int)e - 127 + 15;
    if (ee <= 0) return (unsigned short)sign;
    if (ee >= 31) return (unsigned short)(sign | 0x7C00u);
    return (unsigned short)(sign | ((unsigned int)ee << 10) | (m >> 13));
}
static ace_dtype_t kq_fmt_at(int i) {
    return (i == 0) ? ACE_DTYPE_Q4_K : (i == 1) ? ACE_DTYPE_Q5_K
         : (i == 2) ? ACE_DTYPE_Q6_K : ACE_DTYPE_IQ4_XS;
}
static int kq_fmt_idx(ace_dtype_t f) {
    switch (f) {
        case ACE_DTYPE_Q4_K: return 0;
        case ACE_DTYPE_Q5_K: return 1;
        case ACE_DTYPE_Q6_K: return 2;
        case ACE_DTYPE_IQ4_XS: return 3;
        default: return -1;
    }
}
static size_t kq_fmt_blk(ace_dtype_t f) {
    switch (f) {
        case ACE_DTYPE_Q4_K: return 144;
        case ACE_DTYPE_Q5_K: return 176;
        case ACE_DTYPE_Q6_K: return 210;
        case ACE_DTYPE_IQ4_XS: return 136;
        default: return 0;
    }
}

static ace_error_t make_q4k(ace_device_t dev, int N, int K, int seed,
                            ace_buffer_t* w, size_t* pbytes) {
    const int nb = K / Q4K_VALS;
    const size_t bytes = (size_t)N * (size_t)nb * Q4K_BLK;
    unsigned char* h = (unsigned char*)malloc(bytes);
    if (!h) return ACE_ERROR_MEM;
    const unsigned short d_bits = f2h_bits(0.005f), m_bits = f2h_bits(0.004f);
    unsigned int r = 0x9e3779b9u ^ (unsigned int)seed;
    for (size_t b = 0; b < bytes / Q4K_BLK; b++) {
        unsigned char* p = h + b * Q4K_BLK;
        p[0] = (unsigned char)(d_bits & 0xFF);
        p[1] = (unsigned char)(d_bits >> 8);
        p[2] = (unsigned char)(m_bits & 0xFF);
        p[3] = (unsigned char)(m_bits >> 8);
        /* 12 字节的 6 位 sc/mn：字节 0..3 = 子块 0..3 的 sc、4..7 = 同 4 个的 mn、
         * 8..11 = 子块 4..7 的（sc 低 4 位 | mn 低 4 位 << 4），高 2 位在 0..7 的字节里。 */
        for (int i = 0; i < 12; i++) {
            r = r * 1664525u + 1013904223u;
            if (i < 8) p[4 + i] = (unsigned char)((r >> 16) & 63u);
            else p[4 + i] = (unsigned char)(((r >> 16) & 15u) | (((r >> 20) & 15u) << 4));
        }
        for (int i = 0; i < 128; i++) {
            r = r * 1664525u + 1013904223u;
            const unsigned int lo = (r >> 16) & 15u, hi = (r >> 20) & 15u;
            p[16 + i] = (unsigned char)(lo | (hi << 4));
        }
    }
    ace_error_t rc = ace_buffer_alloc(dev, bytes, w);
    if (rc == ACE_OK) rc = ace_buffer_write(*w, h, bytes);
    free(h);
    if (pbytes) *pbytes = bytes;
    return rc;
}

/* 合成专家权重：fmt 指定的块格式（Q4_K 走 make_q4k，其余三种按 GGUF 原样布局
 * 填随机码，只求 d/缩放是正规数，避免 inf/nan）。字节数按块长算。 */
static ace_error_t make_kq(ace_device_t dev, int N, int K, int seed, ace_dtype_t fmt,
                           ace_buffer_t* w, size_t* pbytes) {
    if (fmt == ACE_DTYPE_Q4_K) return make_q4k(dev, N, K, seed, w, pbytes);
    const size_t blk = kq_fmt_blk(fmt);
    const int nb = K / Q4K_VALS;
    if (blk == 0 || nb * Q4K_VALS != K) return ACE_ERROR_INVALID;
    const size_t bytes = (size_t)N * (size_t)nb * blk;
    unsigned char* h = (unsigned char*)malloc(bytes);
    if (!h) return ACE_ERROR_MEM;
    const unsigned short d_bits = f2h_bits(0.005f), m_bits = f2h_bits(0.004f);
    unsigned int r = 0x9e3779b9u ^ (unsigned int)seed;
    for (size_t b = 0; b < bytes / blk; b++) {
        unsigned char* p = h + b * blk;
        if (fmt == ACE_DTYPE_IQ4_XS) {                  /* d@0、scales_h@2、scales_l@4、码@8 */
            p[0] = (unsigned char)(d_bits & 0xFF);
            p[1] = (unsigned char)(d_bits >> 8);
            for (int i = 0; i < 6; i++) {
                r = r * 1664525u + 1013904223u;
                p[2 + i] = (unsigned char)((r >> 16) & 0xFFu);
            }
            for (int i = 0; i < 128; i++) {
                r = r * 1664525u + 1013904223u;
                p[8 + i] = (unsigned char)((r >> 16) & 0xFFu);
            }
            continue;
        }
        if (fmt == ACE_DTYPE_Q6_K) {                    /* ql@0、qh@128、缩放@192、d@208 */
            for (int i = 0; i < 128; i++) {
                r = r * 1664525u + 1013904223u;
                p[i] = (unsigned char)((r >> 16) & 0xFFu);
            }
            for (int i = 0; i < 64; i++) {
                r = r * 1664525u + 1013904223u;
                p[128 + i] = (unsigned char)((r >> 16) & 0xFFu);
            }
            for (int i = 0; i < 16; i++) {
                r = r * 1664525u + 1013904223u;
                p[192 + i] = (unsigned char)(signed char)((int)((r >> 16) % 31u) - 15);
            }
            p[208] = (unsigned char)(d_bits & 0xFF);
            p[209] = (unsigned char)(d_bits >> 8);
            continue;
        }
        /* Q5_K：d/dmin@0、6 位 sc/mn 12 B@4、qh 32 B@16、qs 128 B@48 */
        p[0] = (unsigned char)(d_bits & 0xFF);
        p[1] = (unsigned char)(d_bits >> 8);
        p[2] = (unsigned char)(m_bits & 0xFF);
        p[3] = (unsigned char)(m_bits >> 8);
        for (int i = 0; i < 12; i++) {
            r = r * 1664525u + 1013904223u;
            if (i < 8) p[4 + i] = (unsigned char)((r >> 16) & 63u);
            else p[4 + i] = (unsigned char)(((r >> 16) & 15u) | (((r >> 20) & 15u) << 4));
        }
        for (int i = 0; i < 32; i++) {
            r = r * 1664525u + 1013904223u;
            p[16 + i] = (unsigned char)((r >> 16) & 0xFFu);
        }
        for (int i = 0; i < 128; i++) {
            r = r * 1664525u + 1013904223u;
            p[48 + i] = (unsigned char)(((r >> 16) & 15u) | (((r >> 20) & 15u) << 4));
        }
    }
    ace_error_t rc = ace_buffer_alloc(dev, bytes, w);
    if (rc == ACE_OK) rc = ace_buffer_write(*w, h, bytes);
    free(h);
    if (pbytes) *pbytes = bytes;
    return rc;
}

/* 投影 / 共享专家 / router 的稠密权重：w[N, K] 类型 T（与 dtype 同类型）。
 *
 * 为什么不用 Q8_PACKED：prefill 是算力受限，而 HIP 的 Q8_PACKED 稠密 GEMM
 * （src/moe_device.h 的 ace_gemm_i8_body / ace_gemm_i8_a8_body）是"一个线程管
 * 4 行输出、逐元素解包 + 逐字节取激活"的标量循环，本机实测只有 0.14 TFLOPS
 * （M=256、N=12352、K=2048 的 GDN 投影 92 ms），比分组 GEMM 慢一个数量级以上。
 * 真实引擎（含 Strata）在 prefill 前把 K-quant 权重解表成 F16 再交给稠密 GEMM，
 * 这里用同一做法：字节数翻倍，但一次前向多读约 1.5 GB，算力却从 0.14 提到
 * 10 TFLOPS 量级。Q8_PACKED 留给 decode 的 GEMV 与 MoE 分组 GEMM。 */
static ace_error_t make_dense_f16(ace_device_t dev, int N, int K, int seed,
                                  ace_buffer_t* w, size_t* pbytes) {
    ace_error_t rc = make_fill_f16(dev, (size_t)N * (size_t)K, seed, w);
    if (rc == ACE_OK && pbytes) *pbytes = (size_t)N * (size_t)K * 2;
    return rc;
}

/* 一次稠密 GEMM：y[M, N] = x[M, K] * w[N, K]^T（w 为 F16 行主序）。 */
static ace_error_t pf_gemm(pf_t* q, int M, int N, int K,
                           ace_buffer_t x, ace_buffer_t w, ace_buffer_t y) {
    return ace_builtin_gemm(q->dev, q->dt, ACE_DTYPE_FLOAT16, ACE_ACT_FMT_T,
                            M, N, K, x, NULL, w, NULL, y);
}

/* 分组 GEMM：同样的 afmt 选择（分组激活 xq/xsc 由调用方预量化）。 */
static ace_error_t pf_moe_gemm(pf_t* q, ace_dtype_t wfmt, int N, int K,
                               ace_buffer_t x, ace_buffer_t xq, ace_buffer_t xsc,
                               ace_buffer_t w, ace_buffer_t sc, ace_buffer_t y) {
    ace_act_fmt_t af = q->int8_act ? ACE_ACT_FMT_INT8 : ACE_ACT_FMT_T;
    return ace_builtin_moe_gemm(q->dev, q->dt, wfmt, af,
                                NEXP, N, K, q->TM, q->cap,
                                q->m_te, q->m_tr, q->m_off, q->m_nt,
                                q->int8_act ? xq : x,
                                q->int8_act ? xsc : NULL,
                                w, sc, y);
}

/* ---------------------------------------------------------------- */
/* 初始化                                                            */
/* ---------------------------------------------------------------- */
/* mixed 的排布：真实 UD-Q4_K_M 的专家张量格式分布是 48/49/8/16（Q4_K/Q5_K/
 * Q6_K/IQ4_XS，共 121 个张量 = 40 层 × gate/up/down + 1）。本 bench 的 MoE 段
 * 只有 120 个（第 121 个是共享专家，这里走 dense F16、不在这一段计时），所以按
 * 最大余数法归一到 120：48/49/8/15（各计数与真实值差 ≤1）。
 * 摊法（gate 与 up 必须同格式，融合内核一次吃两个）：
 *   GU  层 0..15 → Q4_K（32 张量）、16..31 → Q5_K（32）、32..35 → Q6_K（8）、
 *       36..39 → IQ4_XS（8）；
 *   down 层 0..15 → Q4_K（16）、16..32 → Q5_K（17）、33..39 → IQ4_XS（7）。
 * 合计：Q4_K 48、Q5_K 49、Q6_K 8、IQ4_XS 15 = 120。 */
static void wfmt_plan(pf_t* q) {
    for (int L = 0; L < NLAYER; L++) {
        ace_dtype_t gu = (L < 16) ? ACE_DTYPE_Q4_K
                       : (L < 32) ? ACE_DTYPE_Q5_K
                       : (L < 36) ? ACE_DTYPE_Q6_K : ACE_DTYPE_IQ4_XS;
        ace_dtype_t dn = (L < 16) ? ACE_DTYPE_Q4_K
                       : (L < 33) ? ACE_DTYPE_Q5_K : ACE_DTYPE_IQ4_XS;
        q->seg_fmt[L * 3 + 0] = gu;
        q->seg_fmt[L * 3 + 1] = gu;
        q->seg_fmt[L * 3 + 2] = dn;
    }
}

static int pf_init(pf_t* q, ace_device_t dev, ace_dtype_t dt, int M) {
    memset(q, 0, sizeof(*q));
    q->dev = dev;
    q->dt = dt;
    q->es = (dt == ACE_DTYPE_FLOAT32) ? 4u : 2u;
    q->M = M;
    const size_t es = q->es;

    /* 默认 128：ace_moe_gu_stage 在原始块格式（kq）下会把 tile 列表**原地**按 128
     * 行重建（src/core/engine_moe.c:162-168），down 段必须用同一份几何，否则每个
     * tile 只会被 down 算头 TM 行——TM<128 时输出是错的（docs/KERNEL_BENCH.md
     * §9.14.2）。QWEN4_PREFILL_TM 仍可覆盖，仅用于单变量 A/B。 */
    q->TM = 128;
    {
        const char* e = getenv("QWEN4_PREFILL_TM");
        if (e && atoi(e) > 0) q->TM = atoi(e);
    }
    q->int8_act = 1;
    {
        const char* e = getenv("QWEN4_PREFILL_AFMT");
        if (e && (strcmp(e, "t") == 0 || strcmp(e, "T") == 0 || strcmp(e, "f16") == 0))
            q->int8_act = 0;
    }
    /* 专家 gate/up 段：默认走 B —— 移植自 Strata i8b_kernel 的融合内核
     * （builtin_moe_gu_sw / Q4_K 表项走 builtin_moe_gu_kq，tile 128 行）。
     * QWEN4_PREFILL_GU=0 是显式对照：逐段发射"gate GEMM + up GEMM + swiglu +
     * 量化 H"的四段链路（A），已冻结，只用于差分归因。 */
    q->gu_fused = 1;
    {
        const char* e = getenv("QWEN4_PREFILL_GU");
        if (e && e[0] == '0') q->gu_fused = 0;
    }
    {
        int TK = M * KTOP;
        q->cap = NEXP + (TK + q->TM - 1) / q->TM + 4;
    }

    CK(make_fill_f16(dev, (size_t)M * NW, 1, &q->x) == ACE_OK, "x");
    CK(make_fill_f16(dev, (size_t)M * NW, 2, &q->x2) == ACE_OK, "x2");
    CK(make_fill_f16(dev, (size_t)M * NW, 3, &q->xn) == ACE_OK, "xn");
    CK(make_fill_f16(dev, (size_t)M * NW, 4, &q->mixer) == ACE_OK, "mixer");
    CK(make_fill_f16(dev, (size_t)M * NW, 5, &q->moe) == ACE_OK, "moe");
    CK(make_fill_f16(dev, (size_t)M * NW, 6, &q->sh) == ACE_OK, "sh");
    CK(make_fill_f16(dev, NW, 7, &q->norm_w) == ACE_OK, "norm_w");

    CK(ace_buffer_slice(q->xn, (size_t)(M - 1) * NW * es, (size_t)NW * es,
                        &q->xn_last) == ACE_OK, "xn last");

    /* GDN 投影：真实 checkpoint 的 qkv(+z, decay/beta) 是一个 [12352, H] 张量。
     * 这里拼成一个张量一次 GEMM 出 M 行，再用基址切片 + qkv_stride 交给
     * gdn_scan（每 token 的 q/k/v 段在融合张量里跨 GDN_ROWS 行）。 */
    {
        size_t tb = 0;
        CK(make_dense_f16(dev, GDN_ROWS, NW, 21, &q->g_wf, &tb) == ACE_OK, "g fused w");
        q->gdn_bytes += tb;
        CK(make_fill(dev, (size_t)M * GDN_ROWS * es, 22, &q->g_yf, NULL) == ACE_OK, "g yf");
        CK(ace_buffer_slice(q->g_yf, 0, es, &q->g_q) == ACE_OK, "g_q view");
        CK(ace_buffer_slice(q->g_yf, (size_t)GDN_QK * es, es, &q->g_k) == ACE_OK, "g_k view");
        CK(ace_buffer_slice(q->g_yf, (size_t)(2 * GDN_QK) * es, es, &q->g_v) == ACE_OK,
           "g_v view");
        CK(make_dense_f16(dev, NW, GDN_V, 23, &q->g_wout, &tb) == ACE_OK, "g wout");
        q->gdn_bytes += tb;
        CK(make_fill_f32(dev, (size_t)M * HV, 24, &q->g_gate) == ACE_OK, "g gate");
        CK(make_fill_f32(dev, (size_t)M * HV, 25, &q->g_beta) == ACE_OK, "g beta");
        CK(make_fill_f32(dev, (size_t)GDN_S * HV * GDN_S, 26, &q->g_state) == ACE_OK,
           "g state");
        CK(make_fill(dev, (size_t)M * GDN_V * es, 27, &q->g_o, NULL) == ACE_OK, "g o");
    }

    /* QSA：q/k/v 三个张量（每行连续，rope 与 kv_quantize 都要求） */
    {
        size_t tb = 0;
        CK(make_dense_f16(dev, QSA_Q, NW, 31, &q->q_wq, &tb) == ACE_OK, "q wq");
        q->qsa_bytes += tb;
        CK(make_dense_f16(dev, QSA_KV, NW, 32, &q->q_wk, &tb) == ACE_OK, "q wk");
        q->qsa_bytes += tb;
        CK(make_dense_f16(dev, QSA_KV, NW, 33, &q->q_wv, &tb) == ACE_OK, "q wv");
        q->qsa_bytes += tb;
        CK(make_dense_f16(dev, NW, QSA_Q, 34, &q->q_wout, &tb) == ACE_OK, "q wout");
        q->qsa_bytes += tb;
        CK(make_fill_f16(dev, (size_t)M * QSA_Q, 41, &q->q_q) == ACE_OK, "q_q");
        CK(make_fill_f16(dev, (size_t)M * QSA_KV, 42, &q->q_k) == ACE_OK, "q_k");
        CK(make_fill_f16(dev, (size_t)M * QSA_KV, 43, &q->q_v) == ACE_OK, "q_v");
        CK(make_fill(dev, (size_t)M * QSA_Q * es, 44, &q->q_o, NULL) == ACE_OK, "q_o");
        /* rope 表按 q 的行数（M*QH 行 × D/2 个角）分配，k 用同一份表 */
        CK(make_fill_f32(dev, (size_t)M * QH * (QD / 2), 45, &q->q_cos) == ACE_OK, "cos");
        CK(make_fill_f32(dev, (size_t)M * QH * (QD / 2), 46, &q->q_sin) == ACE_OK, "sin");
        /* int8 KV cache 覆盖整段 prefill：N = M */
        CK(make_fill(dev, (size_t)M * QKVH * QD, 47, &q->kv_kq, NULL) == ACE_OK, "kv kq");
        CK(make_fill(dev, (size_t)M * QKVH * QD, 48, &q->kv_vq, NULL) == ACE_OK, "kv vq");
        CK(make_fill_f32(dev, (size_t)M * QKVH, 49, &q->kv_ksc) == ACE_OK, "kv ksc");
        CK(make_fill_f32(dev, (size_t)M * QKVH, 50, &q->kv_vsc) == ACE_OK, "kv vsc");
    }

    /* MoE：router + 分组 GEMM 工作区 + 专家权重 */
    {
        size_t tb = 0;
        const int TK = M * KTOP;
        CK(make_dense_f16(dev, NEXP, NW, 61, &q->r_w, &tb) == ACE_OK, "router w");
        q->router_bytes += tb;
        CK(make_fill_f32(dev, (size_t)M * NEXP, 62, &q->r_logits) == ACE_OK, "logits");
        CK(make_fill(dev, (size_t)TK * sizeof(int), 63, &q->r_idx, NULL) == ACE_OK, "idx");
        CK(make_fill(dev, (size_t)TK * sizeof(float), 64, &q->r_wt, NULL) == ACE_OK, "wt");
        CK(make_fill(dev, (size_t)(NEXP + 1) * sizeof(int), 65, &q->m_off, NULL) == ACE_OK,
           "offsets");
        CK(make_fill(dev, (size_t)TK * sizeof(int), 66, &q->m_slot, NULL) == ACE_OK,
           "slot_map");
        CK(make_fill(dev, (size_t)q->cap * sizeof(int), 67, &q->m_te, NULL) == ACE_OK,
           "tile_expert");
        CK(make_fill(dev, (size_t)q->cap * sizeof(int), 68, &q->m_tr, NULL) == ACE_OK,
           "tile_row0");
        CK(make_fill(dev, sizeof(int), 69, &q->m_nt, NULL) == ACE_OK, "num_tiles");
        CK(make_fill_f16(dev, (size_t)TK * NW, 70, &q->m_sx) == ACE_OK, "sorted x");
        CK(make_fill_f32(dev, (size_t)TK, 71, &q->m_sw) == ACE_OK, "sorted w");
        CK(make_fill(dev, (size_t)TK * NW, 72, &q->m_sxq, NULL) == ACE_OK, "sorted xq");
        CK(make_fill_f32(dev, (size_t)TK * SCWH, 73, &q->m_sxsc) == ACE_OK, "sorted xsc");
        CK(make_fill(dev, (size_t)TK * IFF, 74, &q->m_sq, NULL) == ACE_OK, "sorted sq");
        CK(make_fill_f32(dev, (size_t)TK * SCWI, 75, &q->m_ssc) == ACE_OK, "sorted ssc");
        CK(make_fill_f16(dev, (size_t)TK * IFF, 76, &q->m_sg) == ACE_OK, "sorted gate");
        CK(make_fill_f16(dev, (size_t)TK * IFF, 77, &q->m_su) == ACE_OK, "sorted up");
        CK(make_fill_f16(dev, (size_t)TK * IFF, 78, &q->m_sa) == ACE_OK, "sorted act");
        CK(make_fill_f16(dev, (size_t)TK * NW, 79, &q->m_sy) == ACE_OK, "sorted y");

        /* 专家权重：只用模型的原样布局（Q4_K 原始块，144 B / 256 值，0.5625 B/值）。
         * 不提供"先展开成 int8 打包 + 旁路缩放"的选项：那种布局是内部形态，
         * 展开后的数字不能代表模型。读不了原始块的后端在这里直接报不支持，
         * 不回退到转换后的数据参与计时。 */
        /* 默认用模型的原样 Q4_K 块。QWEN4_PREFILL_WQ8=1 是**唯一**允许的
         * 例外：A（四段链路）只吃 Q8_PACKED，门槛要在共同布局上判 B 对 A，
         * 所以这个布局只在 A/B 对照时打开，数字标注为"共同布局对照"，不代表
         * 模型（见 docs/BACKEND_CONTRACT.md §1）。 */
        q->wfmt = ACE_DTYPE_Q4_K;
        {
            const char* e = getenv("QWEN4_PREFILL_WQ8");
            if (e && e[0] == '1') q->wfmt = ACE_DTYPE_Q8_PACKED;
        }
        {
            const char* e = getenv("QWEN4_PREFILL_WFMT");
            if (e && e[0]) {
                if (!strcmp(e, "q4k")) q->wfmt = ACE_DTYPE_Q4_K;
                else if (!strcmp(e, "q5k")) q->wfmt = ACE_DTYPE_Q5_K;
                else if (!strcmp(e, "q6k")) q->wfmt = ACE_DTYPE_Q6_K;
                else if (!strcmp(e, "iq4xs")) q->wfmt = ACE_DTYPE_IQ4_XS;
                else if (!strcmp(e, "mixed")) {
                    q->wfmt_mixed = 1;
                    q->wfmt = ACE_DTYPE_Q4_K;
                } else {
                    printf("[PREFILL] 未知 WFMT=%s（q4k|q5k|q6k|iq4xs|mixed）\n", e);
                    return -1;
                }
            }
        }
        if (!q->int8_act) {
            printf("[PREFILL] 专家段内核只吃 int8 激活，AFMT 改回 INT8\n");
            q->int8_act = 1;
        }
        if (q->wfmt == ACE_DTYPE_Q8_PACKED) {
            CK(make_q8p(dev, NEXP * IFF, NW, 81, &q->ex_gw, &q->ex_gsc, &tb) == ACE_OK,
               "ex gate w8");
            CK(make_q8p(dev, NEXP * IFF, NW, 82, &q->ex_uw, &q->ex_usc, &tb) == ACE_OK,
               "ex up w8");
            CK(make_q8p(dev, NEXP * NW, IFF, 83, &q->ex_dw, &q->ex_dsc, &tb) == ACE_OK,
               "ex down w8");
        } else if (q->wfmt_mixed) {
            /* 每种用到的格式一套（gate/up/down 三段），按层切换。 */
            wfmt_plan(q);
            for (int f = 0; f < KQ_NFMT; f++) {
                const ace_dtype_t fm = kq_fmt_at(f);
                CK(make_kq(dev, NEXP * IFF, NW, 81 + f, fm, &q->mw[f][0], &tb) == ACE_OK,
                   "ex gate mixed");
                CK(make_kq(dev, NEXP * IFF, NW, 85 + f, fm, &q->mw[f][1], &tb) == ACE_OK,
                   "ex up mixed");
                CK(make_kq(dev, NEXP * NW, IFF, 89 + f, fm, &q->mw[f][2], &tb) == ACE_OK,
                   "ex down mixed");
            }
            q->ex_gw = q->mw[kq_fmt_idx(q->seg_fmt[0])][0];
            q->ex_uw = q->mw[kq_fmt_idx(q->seg_fmt[1])][1];
            q->ex_dw = q->mw[kq_fmt_idx(q->seg_fmt[2])][2];
            q->ex_gsc = q->ex_usc = q->ex_dsc = NULL;
        } else {
            CK(make_kq(dev, NEXP * IFF, NW, 81, q->wfmt, &q->ex_gw, &tb) == ACE_OK,
               "ex gate kq");
            CK(make_kq(dev, NEXP * IFF, NW, 82, q->wfmt, &q->ex_uw, &tb) == ACE_OK,
               "ex up kq");
            CK(make_kq(dev, NEXP * NW, IFF, 83, q->wfmt, &q->ex_dw, &tb) == ACE_OK,
               "ex down kq");
            q->ex_gsc = q->ex_usc = q->ex_dsc = NULL;
        }

        /* 共享专家（独立张量）：一次前向 M 行全算 */
        CK(make_dense_f16(dev, IFF, NW, 84, &q->sh_wg, &tb) == ACE_OK, "sh wg");
        CK(make_dense_f16(dev, IFF, NW, 85, &q->sh_wu, &tb) == ACE_OK, "sh wu");
        CK(make_dense_f16(dev, NW, IFF, 86, &q->sh_wd, &tb) == ACE_OK, "sh wd");
        CK(make_fill_f16(dev, (size_t)M * IFF, 87, &q->sh_gate) == ACE_OK, "sh gate");
        CK(make_fill_f16(dev, (size_t)M * IFF, 88, &q->sh_up) == ACE_OK, "sh up");
        CK(make_fill_f16(dev, (size_t)M * IFF, 89, &q->sh_act) == ACE_OK, "sh act");

        /* 一层 MoE 读到的**物理**权重字节。M 足够大时 256 个专家全被读到，内核按
         * 128 行的 tile 整块读，所以这里按三个张量的整份大小算，而不是"每个 slot
         * 一行的逻辑行字节"（后者只有 27.5 MB/层，比物理读取小 16 倍，会把有效
         * 带宽印成假值）。共享专家是 F16 稠密、整份读一次。 */
        {
            double bpe = 0.5625;              /* Q4_K 原始块 */
            if (q->wfmt_mixed) {              /* 按 wfmt_plan 的 48/49/8/15 加权 */
                const double wsum = 48 * 0.5625 + 49 * 0.6875 + 8 * 0.8203125 + 15 * 0.53125;
                bpe = wsum / 120.0;
            } else if (q->wfmt == ACE_DTYPE_Q5_K) {
                bpe = 0.6875;
            } else if (q->wfmt == ACE_DTYPE_Q6_K) {
                bpe = 0.8203125;
            } else if (q->wfmt == ACE_DTYPE_IQ4_XS) {
                bpe = 0.53125;
            } else if (q->wfmt == ACE_DTYPE_Q8_PACKED) {
                bpe = 1.125;
            }
            q->moe_bytes = (size_t)((double)(2 * NEXP * IFF * NW + NEXP * NW * IFF) * bpe)
                         + (size_t)((double)(2 * IFF * NW + NW * IFF) * 2.0);
        }
    }

    /* LM head 与采样：只对最后一个位置（真实 prefill 只需要一个 next token） */
    {
        size_t tb = 0;
        CK(make_q8p(dev, VOCAB, NW, 95, &q->h_w, &q->h_s, &tb) == ACE_OK, "head w");
        CK(make_fill_f32(dev, VOCAB, 96, &q->h_logits) == ACE_OK, "logits");
        CK(make_fill(dev, sizeof(int), 97, &q->h_idx, NULL) == ACE_OK, "sample idx");
        CK(make_fill_f32(dev, 1, 98, &q->h_wt) == ACE_OK, "sample wt");
        q->weight_bytes = tb;
    }

    /* 一次前向读到的权重：(40-10) 个 GDN 层 + 10 个 QSA 层 + 每层一份 router 与
     * MoE（prefill 时 M 足够大，256 个专家全被读到，所以按全部专家计）*/
    q->weight_bytes += (size_t)(NLAYER - NQSA_LAYER) * q->gdn_bytes +
                       (size_t)NQSA_LAYER * q->qsa_bytes +
                       (size_t)NLAYER * q->router_bytes +
                       (size_t)NLAYER * q->moe_bytes;
    q->prof = (getenv("QWEN4_PREFILL_PROFILE") != NULL);
    return 0;
}

/* 一次前向的 FLOPs（2 * MAC；只计真实计算，便于与 tok/s 一起算有效 TFLOPS）：
 *   投影 2*M*N*K；MoE 专家按每 token KTOP 个（gate/up/down）；共享专家按 1 个；
 *   注意力按 causal 的一半；GDN 的 state 递推按 3*S*S*v_heads 一组 MAC。 */
static double pf_flops(const pf_t* q) {
    const double M = (double)q->M;
    /* 投影：一次前向每个 GDN 层做 [q;k;v;z;ab] + out，每个 QSA 层做 q/k/v + out */
    double gdn_proj = 2.0 * M * (double)(GDN_ROWS * NW + NW * GDN_V);
    double qsa_proj = 2.0 * M * (double)((QSA_Q + 2 * QSA_KV) * NW + NW * QSA_Q);
    double proj = (double)(NLAYER - NQSA_LAYER) * gdn_proj
                + (double)NQSA_LAYER * qsa_proj
                + (double)NLAYER * 2.0 * M * (double)NEXP * NW;   /* router */
    /* MoE：每 token KTOP 个路由专家 + 1 个共享专家，每个专家 gate/up/down 各一次 */
    double per_expert = 2.0 * (double)(2 * IFF * NW + NW * IFF);
    double moe = (double)NLAYER * M * ((double)KTOP + 1.0) * per_expert;
    /* 注意力：causal 下平均看一半位置，每个 (query,key) 对是 QK + PV 两次 D 维点积 */
    double attn = (double)NQSA_LAYER * M * (M + 1.0) / 2.0
                * 2.0 * (double)(2 * QH * QD);
    /* GDN：每个 v head 每 token 三遍 S×S 的乘加（sk / state / ov） */
    double gdn = (double)(NLAYER - NQSA_LAYER) * M * (double)HV * 3.0
               * (double)GDN_S * GDN_S * 2.0;
    return proj + moe + attn + gdn + 2.0 * (double)VOCAB * NW;
}

/* ---------------------------------------------------------------- */
/* 一层 prefill（M 个 token）                                        */
/* ---------------------------------------------------------------- */
static int pf_layer(pf_t* q, int layer, int norm_ready) {
    ace_device_t dev = q->dev;
    const ace_dtype_t dt = q->dt;
    const int M = q->M;
    const int is_qsa = ((layer % QSA_EVERY) == (QSA_EVERY - 1));
    const int TK = M * KTOP;
    /* 专家权重的格式与缓冲区：mixed 时按层取（gate/up 由 wfmt_plan 保证同格式） */
    const ace_dtype_t f_gu = q->wfmt_mixed ? q->seg_fmt[layer * 3 + 0] : q->wfmt;
    const ace_dtype_t f_dn = q->wfmt_mixed ? q->seg_fmt[layer * 3 + 2] : q->wfmt;
    ace_buffer_t gw = q->ex_gw, uw = q->ex_uw, dw = q->ex_dw;
    if (q->wfmt_mixed) {
        gw = q->mw[kq_fmt_idx(f_gu)][0];
        uw = q->mw[kq_fmt_idx(f_gu)][1];
        dw = q->mw[kq_fmt_idx(f_dn)][2];
    }

    if (!norm_ready) {
        ST(q, S_NORM, ace_llm_rmsnorm(dev, dt, M, NW, 1e-5f, q->x, q->norm_w, q->xn),
           "rmsnorm");
    }

    if (!is_qsa) {
        ST(q, S_PROJ, pf_gemm(q, M, GDN_ROWS, NW, q->xn, q->g_wf, q->g_yf),
           "gdn qkvz+ab");
        /* gdn_scan：一次推进 M 个 token（等价于顺序 M 次 step）。q/k/v 是同一个
         * 融合张量的三段，所以用基址切片 + qkv_stride=GDN_ROWS。 */
        ST(q, S_GDN, ace_builtin_gdn_scan(dev, dt, GDN_S, HK, HV, 0, M,
                                          q->g_q, q->g_k, q->g_v, q->g_gate, q->g_beta,
                                          q->g_state, q->g_o, GDN_ROWS), "gdn scan");
        ST(q, S_PROJ, pf_gemm(q, M, NW, GDN_V, q->g_o, q->g_wout, q->mixer), "gdn out");
    } else {
        ST(q, S_PROJ, pf_gemm(q, M, QSA_Q, NW, q->xn, q->q_wq, q->q_q), "qsa q");
        ST(q, S_PROJ, pf_gemm(q, M, QSA_KV, NW, q->xn, q->q_wk, q->q_k), "qsa k");
        ST(q, S_PROJ, pf_gemm(q, M, QSA_KV, NW, q->xn, q->q_wv, q->q_v), "qsa v");
        ST(q, S_ROPEKV, ace_llm_rope(dev, dt, M * QH, QD, 0, q->q_q, q->q_cos,
                                     q->q_sin, q->q_q), "q rope");
        ST(q, S_ROPEKV, ace_llm_rope(dev, dt, M * QKVH, QD, 0, q->q_k, q->q_cos,
                                     q->q_sin, q->q_k), "k rope");
        ST(q, S_ROPEKV, ace_llm_kv_quantize(dev, dt, M, QKVH, QD, q->q_k, q->q_v,
                                            q->kv_kq, q->kv_vq, q->kv_ksc, q->kv_vsc),
           "kv quant");
        /* causal prefill：M 个查询看 0..m 的位置（N = M） */
        ST(q, S_ATTN, ace_builtin_attention(dev, dt, M, M, QH, QKVH, QD,
                                            1.0f / sqrtf((float)QD), 1, 0,
                                            q->q_q, q->kv_kq, q->kv_vq, q->kv_ksc,
                                            q->kv_vsc, q->q_o), "qsa attn");
        ST(q, S_PROJ, pf_gemm(q, M, NW, QSA_Q, q->q_o, q->q_wout, q->mixer), "qsa out");
    }

    /* 残差与紧跟其后的归一化融合：x2 = x + mixer、xn = rmsnorm(x2) */
    ST(q, S_RESID, ace_llm_resid_rmsnorm(dev, dt, M, NW, 1e-5f, q->x, q->mixer, NULL,
                                         q->norm_w, q->x2, q->xn), "resid1+norm2");

    /* router：M 行一次 GEMM，随后按行 top-K */
    ST(q, S_ROUTER, pf_gemm(q, M, NEXP, NW, q->xn, q->r_w, q->r_logits), "router");
    ST(q, S_ROUTER, ace_builtin_topk_softmax(dev, M, NEXP, KTOP, 1, q->r_logits,
                                             q->r_idx, q->r_wt), "topk");

    /* 路由专家的分组 GEMM 链路：route -> tile_alloc -> gather -> gu -> swiglu
     * -> down -> combine（每层各一次发射，与真实引擎同一条链） */
    ST(q, S_MOEGU, ace_builtin_moe_route(dev, M, KTOP, NEXP, q->r_idx, q->m_off, q->m_slot),
       "moe route");
    ST(q, S_MOEGU, ace_builtin_moe_tile_alloc(dev, NEXP, q->TM, q->m_off, q->m_te, q->m_tr,
                                              q->m_nt), "tile alloc");
    /* 路由分布实测（只在逐阶段模式下、且只看首层与中间层）：活跃专家数与各 tile
     * 行数下的 tile 数决定了专家权重被读几遍，是 MoE 段有效带宽的唯一依据。 */
    if (q->prof) {
        int offs[NEXP + 1];
        if (ace_buffer_read(q->m_off, offs, sizeof(offs)) == ACE_OK) {
            int act = 0, mx = 0, t16 = 0, t64 = 0, t128 = 0;
            for (int e = 0; e < NEXP; e++) {
                int n = offs[e + 1] - offs[e];
                if (n > 0) act++;
                if (n > mx) mx = n;
                t16 += (n + 15) / 16;
                t64 += (n + 63) / 64;
                t128 += (n + 127) / 128;
            }
            /* 每一层都累计（不是采样外推）：归一化要用的是全 40 层的和。 */
            q->gu_launch += 1;
            q->gu_tile += t128;
            q->dn_tile += t128;
            if (layer == 0 || layer == 20) {
                printf("      层 %2d 路由：活跃专家 %d/%d，每专家最多 %d 行；tile 数 "
                       "TM16=%d TM64=%d TM128=%d\n", layer, act, NEXP, mx, t16, t64, t128);
            }
        }
    }
    ST(q, S_MOEGU, ace_builtin_moe_gather(dev, dt, M, KTOP, NW, q->xn, q->m_slot, q->r_wt,
                                          q->m_sx, q->m_sw), "moe gather");
    if (q->int8_act) {
        ST(q, S_MOEGU, ace_llm_quantize_q8(dev, dt, TK, NW, q->m_sx, q->m_sxq, q->m_sxsc),
           "actq sorted x");
    }
    /* gate/up 段：走库内部分段入口（它自己按形状与后端能力决定用一次融合发射
     * 还是四段链路，见 src/core/engine_moe.c）。QWEN4_PREFILL_GU=0 时退回逐段
     * 发射的公开 builtin 链路，作为 A/B 对照。 */
    int gu_done = 0;
    if (q->gu_fused) {
        ace_error_t rc = ACE_OK;
        const int prof = q->prof;
        if (prof) { ace_finish(dev); q->t0 = ace_bench_ms(); }
        rc = ace_moe_gu_stage(dev, dt, f_gu, TK, NEXP, IFF, NW, q->TM, q->cap,
                              q->m_te, q->m_tr, q->m_off, q->m_nt,
                              q->m_sxq, q->m_sxsc,
                              gw, q->ex_gsc, uw, q->ex_usc,
                              q->m_sq, q->m_ssc, &q->gu_fused_kind);
        if (prof && rc == ACE_OK) {
            ace_finish(dev);
            q->ms[S_MOEGU] += ace_bench_ms() - q->t0;
        }
        if (rc == ACE_OK) {
            gu_done = 1;
        } else {
            printf("[PREFILL] moe gate/up 段失败：%s\n", ace_error_string(rc));
            return -1;
        }
    }
    if (!gu_done) {
        ST(q, S_MOEGU, pf_moe_gemm(q, f_gu, IFF, NW, q->m_sx, q->m_sxq, q->m_sxsc,
                                   gw, q->ex_gsc, q->m_sg), "moe gate");
        ST(q, S_MOEGU, pf_moe_gemm(q, f_gu, IFF, NW, q->m_sx, q->m_sxq, q->m_sxsc,
                                   uw, q->ex_usc, q->m_su), "moe up");
        ST(q, S_MOEGU, ace_llm_swiglu(dev, dt, TK * IFF, q->m_sg, q->m_su, q->m_sa), "swiglu");
        if (q->int8_act) {
            ST(q, S_MOED, ace_llm_quantize_q8(dev, dt, TK, IFF, q->m_sa, q->m_sq, q->m_ssc),
               "actq sorted act");
        }
    }
    /* down 段：Q4_K 表项按 128 个 entry 一块（与 gate/up 同一 tile 形态），
     * 走库内分段入口让它在需要时按 128 行重建 tile 列表；其它格式走公开链路。 */
    if (f_dn == ACE_DTYPE_Q4_K) {
        ST(q, S_MOED, ace_moe_down_stage(dev, dt, f_dn, TK, NEXP, NW, IFF,
                                         q->TM, q->cap,
                                         q->m_te, q->m_tr, q->m_off, q->m_nt,
                                         q->m_sq, q->m_ssc, dw, NULL,
                                         q->m_sy), "moe down kq");
    } else {
        ST(q, S_MOED, pf_moe_gemm(q, f_dn, NW, IFF, q->m_sa, q->m_sq, q->m_ssc,
                                  dw, q->ex_dsc, q->m_sy), "moe down");
    }
    ST(q, S_MOED, ace_builtin_moe_combine(dev, dt, M, KTOP, NW, q->m_sy, q->m_slot,
                                          q->r_wt, q->moe), "moe combine");

    /* 共享专家（单专家稠密 FFN）：M 行一次 GEMM，SwiGLU 走元素级内核 */
    ST(q, S_SH, pf_gemm(q, M, IFF, NW, q->xn, q->sh_wg, q->sh_gate), "sh gate");
    ST(q, S_SH, pf_gemm(q, M, IFF, NW, q->xn, q->sh_wu, q->sh_up), "sh up");
    ST(q, S_SH, ace_llm_swiglu(dev, dt, M * IFF, q->sh_gate, q->sh_up, q->sh_act),
       "sh swiglu");
    ST(q, S_SH, pf_gemm(q, M, NW, IFF, q->sh_act, q->sh_wd, q->sh), "sh down");

    /* 三路残差 + 归一化融合：x = x2 + moe + sh、xn = rmsnorm(x) */
    ST(q, S_RESID, ace_llm_resid_rmsnorm(dev, dt, M, NW, 1e-5f, q->x2, q->moe, q->sh,
                                         q->norm_w, q->x, q->xn), "resid3+norm");
    return 0;
}

/* 一次前向：48 层 + LM head（只算最后一个位置）+ 采样 */
static int pf_pass(pf_t* q) {
    for (int l = 0; l < NLAYER; l++) {
        if (pf_layer(q, l, l > 0) != 0) return -1;
    }
    /* LM head 只有 1 行，走 GEMV（gemm 的 M=1 会落到 rocBLAS 的 GEMV 形状，
     * 实测 0.12 TFLOPS，比自研单列 GEMV 慢一个量级） */
    ST(q, S_HEAD, ace_builtin_gemv(q->dev, q->dt, ACE_DTYPE_Q8_PACKED, q->xn_last,
                                   q->h_w, q->h_s, q->h_logits, VOCAB, NW), "head");
    ST(q, S_HEAD, ace_builtin_topk_softmax(q->dev, 1, VOCAB, 1, 1, q->h_logits,
                                           q->h_idx, q->h_wt), "sample");
    return 0;
}

/* 跑 iters 次前向的墙钟均值（prof 必须为 0，否则每次调用都同步） */
static double pf_run(pf_t* q, int iters) {
    if (pf_pass(q) != 0) return -1.0;   /* 预热（模块加载、attention scratch 分配） */
    ace_finish(q->dev);
    double t0 = ace_bench_ms();
    for (int it = 0; it < iters; it++) {
        if (pf_pass(q) != 0) return -1.0;
    }
    ace_finish(q->dev);
    return (ace_bench_ms() - t0) / (double)iters;
}

/* QWEN4_PREFILL_SKIP=actq,proj：解析阶段名到开关 */
static void parse_skip(const char* s) {
    memset(g_skip, 0, sizeof(g_skip));
    if (!s) return;
    char buf[128];
    size_t n = strlen(s);
    if (n >= sizeof(buf)) n = sizeof(buf) - 1;
    memcpy(buf, s, n);
    buf[n] = '\0';
    for (char* p = strtok(buf, ","); p; p = strtok(NULL, ",")) {
        for (int i = 0; i < S_N; i++) {
            if (strcmp(p, S_NAME[i]) == 0) g_skip[i] = 1;
        }
    }
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int M = (argc > 2) ? atoi(argv[2]) : 4096;
    int iters = (argc > 3) ? atoi(argv[3]) : 2;
    if (M < 64) M = 4096;
    if (iters < 1) iters = 1;
    parse_skip(getenv("QWEN4_PREFILL_SKIP"));
    const int ablate = (getenv("QWEN4_PREFILL_ABLATE") != NULL);

    int count = 0;
    ace_device_count(ACE_DEVICE_ALL, &count);
    for (int i = 0; i < count; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        ace_device_props_t props;
        ace_device_props(dev, &props);
        const char* dn = (props.type == ACE_DEVICE_CPU)      ? "CPU"
                         : (props.type == ACE_DEVICE_CUDA)   ? "CUDA"
                         : (props.type == ACE_DEVICE_OPENCL) ? "OPENCL"
                         : (props.type == ACE_DEVICE_VULKAN) ? "VULKAN"
                         : (props.type == ACE_DEVICE_HIP)    ? "HIP"
                                                             : "GPU";
        if (filter && strcmp(filter, dn) != 0) {
            ace_device_release(dev);
            continue;
        }
        if (props.type == ACE_DEVICE_CPU) {   /* CPU 为等价模拟，不测吞吐 */
            ace_device_release(dev);
            continue;
        }

        printf("\n[PREFILL] %s %s：%d 层（%d GDN + %d QSA）× MoE(%d 专家 top%d, n_ff=%d)，"
               "M=%d\n", dn, props.name, NLAYER, NLAYER - NQSA_LAYER, NQSA_LAYER, NEXP, KTOP,
               IFF, M);
        pf_t q;
        if (pf_init(&q, dev, ACE_DTYPE_FLOAT16, M) != 0) {
            printf("[PREFILL] 初始化失败（显存不足？）\n");
            ace_device_release(dev);
            continue;
        }
        const int want_prof = q.prof;
        q.prof = 0;
        /* 流式发射：一次前向有约 1000 次内核调用，逐次同步的 10 us/次会白白
         * 加 10 ms；设活动流后只在整次前向的边界同步一次。 */
        ace_stream_t st = NULL;
        int streamed = 0;
        if (ace_stream_create(dev, &st) == ACE_OK) {
            streamed = (ace_set_active_stream(dev, st) == ACE_OK);
        }
        double ms = pf_run(&q, iters);
        if (ms < 0.0) {
            printf("[PREFILL] 前向失败\n");
            ace_device_release(dev);
            continue;
        }
        const double flops = pf_flops(&q);
        printf("  %-7s %6d token 前向 %10.1f ms  ->  %8.2f tok/s\n",
               dn, M, ms, 1000.0 * (double)M / ms);
        printf("  %-7s 计算量 %6.2f TFLOP  ->  %6.2f TFLOPS（2*MAC）\n",
               dn, flops / 1e12, flops / 1e12 / (ms / 1000.0));
        printf("  %-7s 权重往返 %6.2f GB  ->  %6.1f GB/s（每次前向读一遍全部权重）\n",
               dn, (double)q.weight_bytes / 1e9,
               (double)q.weight_bytes / 1e9 / (ms / 1000.0));
        printf("  %-7s 投影权重 F16 稠密（gemm），MoE 专家 %s（afmt=%s），TM=%d"
               "（cap=%d tiles），每层专家权重 %.1f MB，专家 GU=%s\n",
               dn, q.wfmt_mixed ? "mixed（48/49/8/15，四种块格式按层混）"
                                : wfmt_label(q.wfmt),
               q.int8_act ? "INT8" : "T", q.TM, q.cap,
               (double)q.moe_bytes / 1e6,
               q.gu_fused_kind ? "B 融合内核（builtin_moe_gu_sw/kq，128 行 tile）"
                               : (q.gu_fused ? "四段（B 不可用：后端/形状不满足）"
                                             : "四段（A，QWEN4_PREFILL_GU=0 冻结对照）"));
        if (q.wfmt_mixed) {
            printf("  %-7s mixed 的摊法（QWEN4_PREFILL_WFMT=mixed）：真实模型该档是\n"
                   "           48/49/8/16 共 121 个专家张量；本段只有 120 个（第 121 个是\n"
                   "           共享专家，走 dense F16），按最大余数法归一到 48/49/8/15。\n"
                   "           gate/up：层 0..15 Q4_K、16..31 Q5_K、32..35 Q6_K、36..39 IQ4_XS；\n"
                   "           down：层 0..15 Q4_K、16..32 Q5_K、33..39 IQ4_XS。\n", dn);
        }
        if (q.wfmt == ACE_DTYPE_Q4_K && !q.wfmt_mixed) {
            printf("  %-7s 【微基准 / kernel microbench】合成权重、合成路由。只回答\n"
                   "           某个 shape、某种块格式下这个内核多快；不得作为模型性能结论，\n"
                   "           不得与任何端到端（真实模型）数字同表比较。\n"
                   "           专家权重是模型的原样 Q4_K 块；投影/head 是 F16 稠密与 Q8_PACKED\n"
                   "           （库原生格式，不是该模型的量化张量类型）。\n", dn);
        } else {
            printf("  %-7s 【微基准 / kernel microbench】合成权重、合成路由。只回答\n"
                   "           某个 shape、某种块格式下这个内核多快；不得作为模型性能结论，\n"
                   "           不得与任何端到端（真实模型）数字同表比较。\n"
                   "           专家权重格式见上面的 MoE 专家字段；投影/head 仍是 F16 稠密与\n"
                   "           Q8_PACKED（库原生格式，不是该模型的量化张量类型）。\n", dn);
        }
        if (ablate) {
            printf("  -- 消融（关掉一类阶段后重跑整次前向，差值=该阶段实际代价）--\n");
            printf("     %-10s %10s %8s %12s\n", "阶段", "ms", "占比", "去掉后 tok/s");
            for (int s = 0; s < S_N; s++) {
                memset(g_skip, 0, sizeof(g_skip));
                g_skip[s] = 1;
                double mi = pf_run(&q, iters);
                if (mi < 0.0) {
                    printf("     %-10s       失败\n", S_NAME[s]);
                    continue;
                }
                double d = ms - mi;
                printf("     %-10s %10.1f %7.1f%% %12.2f\n", S_NAME[s], d, 100.0 * d / ms,
                       1000.0 * (double)M / mi);
            }
            memset(g_skip, 0, sizeof(g_skip));
        }
        if (want_prof) {
            ace_set_active_stream(dev, NULL);
            memset(q.ms, 0, sizeof(q.ms));
            q.prof = 1;
            if (pf_pass(&q) != 0) {
                printf("[PREFILL] 前向失败\n");
                ace_device_release(dev);
                continue;
            }
            q.prof = 0;
            printf("  -- 逐阶段（每次调用前后同步，含同步开销，仅供定位）--\n");
            for (int s = 0; s < S_N; s++) {
                printf("     %-10s %10.1f ms\n", S_NAME[s], q.ms[s]);
            }
            if (q.gu_launch > 0) {
                const long blk = q.gu_tile * (IFF / 64);
                const double gu = q.ms[S_MOEGU];
                const double dn_ms = q.ms[S_MOED];
                printf("  -- 归一（全 %ld 层累计，不采样）--\n", q.gu_launch);
                printf("     gate/up：发射 %ld 次、tile %ld 个（128 行/tile）、"
                       "特征 tile %d 个 -> block %ld 个\n",
                       q.gu_launch, q.gu_tile, IFF / 64, blk);
                printf("              每发射 %.2f ms、每 tile %.4f ms、每 block %.3f us\n",
                       gu / (double)q.gu_launch, gu / (double)q.gu_tile,
                       gu * 1000.0 / (double)blk);
                printf("     down：tile %ld 个（同一份 tile 列表，128 entry/tile）-> block %ld 个；"
                       "每 tile %.4f ms、每 block %.3f us\n",
                       q.dn_tile, q.dn_tile * (NW / 128),
                       dn_ms / (double)q.dn_tile, dn_ms * 1000.0 / (double)(q.dn_tile * (NW / 128)));
            }
        }
        printf("  说明：M 行一次前向，投影/共享专家走 GEMM、路由专家走分组 GEMM；\n");
        printf("        权重为合成数据（只对时间/字节/FLOPs 负责），LM head 只算最后一个位置。\n");
        printf("        **合成权重：这里的性能数字不可引用**，只用于格式/容量/相对差；\n");
        printf("        MoE 性能数字的唯一权威来源是 tests/bench_moe_gguf（真实 GGUF 字节 + "
               "原样块布局）。\n");
        printf("        Strata-gfx906 同日 prefill 基线（UD-Q4_K_M）："
               "1132 / 1458 / 1513 tok/s @1K/4K/16K。\n");
        printf("        %s\n", streamed ? "内核在一条流上异步入队，只在整次前向边界同步一次。"
                                      : "后端不支持异步入队，内核逐次同步（含约 10 us/次固定开销）。");
        if (st) {
            ace_set_active_stream(dev, NULL);
            ace_stream_destroy(st);
        }
        ace_device_release(dev);
    }
    return 0;
}
