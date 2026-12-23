/**
 * @file bench_qwen4_decode.c
 * @brief Qwen4-35B-A3B 端到端 decode 单 token 链路（ace 公开接口拼装）
 *
 * 目的：此前只有单算子基准（bench_gemv / bench_moe_gemm / bench_attention /
 * bench_gdn_step），没有"整层 + 整模型"的实测数字。本文件把一层 decode 需要的
 * 全部算子按真实数据流串起来（上一步的输出是下一步的输入，中间只有真实存在的
 * 归一化/残差），跑 40 层 + LM head，给出 ms/token 与 tok/s。
 *
 * 模型几何（与 docs/QWEN4_ROOFLINE_2026-12.md §0、bench_strata.c 记录的一致）：
 *   n_embd = 2048，40 层，其中 10 层 QSA（每 4 层一个）＋ 30 层 GDN（3:1 混合）
 *   GDN：S=128、h_k=16、h_v=32、pair_mode=0（Qwen4 grouped）
 *   QSA：H=16、Hkv=2、D=256、int8 KV、ctx=4096、causal
 *   MoE：E=256 专家、K_top=8、n_ff=512；另有共享专家（用 E=1/K_top=1 的同一条
 *        ace_llm_moe_ffn_i8 链路表示，权重独立）
 *   词表 248320（LM head 2048 -> 248320）
 *
 * 一层 decode 的调用序列：
 *   GDN 层：qkv(2048->8192 拆成 q/k/v 三个 gemv) -> gdn_step -> out(4096->2048)
 *   QSA 层：q/k/v -> RoPE -> int8 KV 量化 -> builtin_attention -> out(4096->2048)
 *   两层都有：x2 = x + mixer(xn)，xn = rmsnorm(x2)（一次融合内核）；router(2048->256)；
 *             moe_ffn_i8(256 专家 top8) + 共享专家；x = x2 + moe + sh、xn = rmsnorm(x)
 *             （同样一次融合内核）。只有第 0 层单独做一次归一化。
 * 最后：head(2048->248320) -> topk_softmax 采样（归一化已由最后一层算好）。
 *
 * 权重是**合成数据**（随机填充，不是真实 checkpoint）：本文件只对时间、字节数
 * 负责，不对模型质量负责。权重格式用 decode 实际会用的量化格式：投影走
 * Q8_PACKED（int8 + 每 32 元素 float 缩放），专家走 ace_llm_moe_ffn_i8 的
 * int8 打包布局。
 *
 * 已知简化（输出里也注明）：
 *   - 每层复用同一份权重缓冲区（每层读的字节数与真实模型相同）；
 *   - embedding 查表不在计时内（每 token 只有 4 KB）；
 *   - KV cache 预填一次；每 token 的新 K/V 量化写到第 0 个槽位（位置无关，
 *     只计每 token 的量化开销）；
 *   - GDN 的 decay/beta 两个数直接预置（真实引擎来自 2048->64 的小投影，
 *     该投影仍然计时，只是结果不参与递推）；
 *   - 不做投机解码：本文件是 1 token 前向；Strata 公开的 115.9 tok/s 含
 *     DFlash2 投机（一次前向验证 2~3 token），不是等价工况。
 *
 * Usage: bench_qwen4_decode [device_type] [iters]   e.g. bench_qwen4_decode HIP 3
 *   QWEN4_ABLATE=1   逐个关掉一类阶段重跑整 token，打印差值（该阶段的真实代价）
 *   QWEN4_SKIP=a,b   手动关掉指定阶段（norm/proj/gdn/attn/ropekv/router/moe/sh/resid）
 *   QWEN4_PROFILE=1  打印单次调用耗时（每次同步，含同步开销，仅供定位量级）
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace.h"
#include "ace_llm.h"
#include "ace_runtime.h"
#include "lib/ace_bench.h"

/* ---- 模型几何 ---- */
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
#define VOCAB 248320   /* 词表 */
#define CTX 4096       /* KV 上下文长度 */
#define NQSA_LAYER (NLAYER / QSA_EVERY)

#define QSA_Q (QH * QD)  /* 4096 */
#define QSA_KV (QKVH * QD) /* 512 */
/* 融合投影的行数：[q; k; v; z; ab] 与 [q; k; v] */
#define GDN_ROWS (2 * HK * GDN_S + 2 * HV * GDN_S + 2 * HV)  /* 12352 */
#define QSA_ROWS (QSA_Q + 2 * QSA_KV)                        /* 5120 */
#define KWH ((NW + 3) / 4)
#define SCWH ((NW + 31) / 32)
#define KWI ((IFF + 3) / 4)
#define SCWI ((IFF + 31) / 32)

#define CK(cond, what)                                                      \
    do {                                                                    \
        if (!(cond)) {                                                      \
            printf("[QWEN4] 失败：%s (%s:%d)\n", what, __FILE__, __LINE__);  \
            return -1;                                                      \
        }                                                                   \
    } while (0)

typedef struct {
    ace_device_t dev;
    ace_dtype_t dt;
    size_t es;
    /* 激活 */
    ace_buffer_t x, x2, xn, attn_out, moe_out, shared_out;
    /* GDN */
    ace_buffer_t g_wq, g_sq, g_wk, g_sk, g_wv, g_sv;    /* 2048->2048/2048/4096 */
    ace_buffer_t g_wz, g_sz, g_wout, g_sout, g_wab, g_sab;
    /* 上面 5 个投影的融合张量与输出（下面各段是它的切片，不单独分配） */
    ace_buffer_t g_wf, g_sf, g_yf;
    ace_buffer_t g_q, g_k, g_v, g_z, g_ab, g_gate, g_beta, g_state, g_o;
    /* QSA */
    ace_buffer_t q_wq, q_sq, q_wk, q_sk, q_wv, q_sv, q_wout, q_sout;
    ace_buffer_t q_wf, q_sf, q_yf;   /* q/k/v 的融合张量与输出 */
    ace_buffer_t q_q, q_k, q_v, q_o, q_cos, q_sin;
    ace_buffer_t kv_kq, kv_vq, kv_ksc, kv_vsc;
    /* MoE */
    ace_buffer_t r_w, r_s, r_logits, r_logits1;
    /* T=1 专家 FFN 快路径的 top-k 结果与 act 暂存（ace_llm_moe_decode_i8） */
    ace_buffer_t r_idx, r_wt, mo_act;
    ace_buffer_t ex_gw, ex_gsc, ex_uw, ex_usc, ex_dw, ex_dsc;  /* NEXP+1 个专家槽 */
    /* 共享专家：gate/up 已在上面第 NEXP 个槽，down 单独一份；sh_act 是
     * mo_act 里第 KTOP 个槽的切片。 */
    ace_buffer_t sh_dw, sh_dsc, sh_act;
    /* v1.40.0：专家权重换成 GGUF 原始 K-quant 块（QWEN4_EXP_FMT=q4k/q5k/q6k）。
     * 真实 Qwen4-35B-A3B 的 UD-Q4_K_M 里专家就是 Q4_K/Q5_K/Q6_K，字节数是
     * Q8_PACKED 的 0.49~0.71，decode 是纯权重带宽题，这一项直接决定 tok/s。 */
    ace_dtype_t ex_fmt;          /* ACE_DTYPE_Q8_PACKED 或 Q4_K/Q5_K/Q6_K */
    ace_buffer_t ex_gw_kq, ex_uw_kq, ex_dw_kq, sh_dw_kq;
    size_t ex_kq_grow;           /* gate/up 一行字节数 */
    size_t ex_kq_drow;           /* down 一行字节数 */
    /* head */
    ace_buffer_t h_w, h_s, h_logits, h_idx, h_wt;
    ace_buffer_t norm_w;
    size_t gdn_bytes;      /* 一个 GDN 层读的权重字节 */
    size_t qsa_bytes;      /* 一个 QSA 层读的权重字节 */
    size_t moe_bytes;      /* 一层 MoE（专家 top8 + 共享专家）的字节 */
    size_t expert_bytes;   /* 其中路由专家部分 */
    size_t head_bytes;     /* LM head 的字节 */
    size_t token_bytes;    /* 每 token 合计（上面三类按层数展开） */
    /* 逐阶段 profiling（QWEN4_PROFILE=1） */
    int prof;
    int fuse_topk;   /* v1.39.0：router GEMV 与 top-K 融合成一次发射（QWEN4_FUSE=0 关） */
    double st_t0;
    double st_ms[9];
} q4_t;

/* 阶段编号（与输出表一致） */
enum { ST_NORM, ST_PROJ, ST_GDN, ST_ATTN, ST_ROPEKV, ST_ROUTER, ST_MOE, ST_SH, ST_RESID, ST_N };

static const char* const ST_NAME[ST_N] = {"norm", "proj", "gdn", "attn", "ropekv",
                                          "router", "moe", "sh", "resid+norm"};

/* 阶段开关：消融测量用（QWEN4_SKIP=norm,ropekv）。关掉的阶段整段不提交，
 * 与基线相比的差值就是该阶段在整 token 链路里的真实代价——不受单次调用
 * 同步开销干扰（一次 token 有 776 次调用，逐次同步会把总时间放大 2.5 倍）。 */
static int g_skip[ST_N];

/* 计时包装：prof 时在调用前后各同步一次（含同步开销，只用于看单次量级） */
#define ST(q, idx, call, what)                                    \
    do {                                                          \
        ace_error_t _rc = ACE_OK;                                 \
        if (!g_skip[idx]) {                                       \
            if ((q)->prof) { ace_finish((q)->dev); (q)->st_t0 = ace_bench_ms(); } \
            _rc = (call);                                         \
            if ((q)->prof) { ace_finish((q)->dev); (q)->st_ms[idx] += ace_bench_ms() - (q)->st_t0; } \
        }                                                         \
        CK(_rc == ACE_OK, what);                                  \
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

/* 有限值填充（F16 / F32）：随机**字节**填充的激活/权重会含 NaN 与 Inf，
 * rmsnorm 之后整条链路都是 NaN，router 的 logits 也全是 NaN——topk 的 NaN
 * 兜底会把 logits 压成同一个值、选出的专家退化成 0..7，MoE 于是只读到一个
 * 专家矩阵，计时就不再代表真实的 top-8 负载。这里按 dtype 写有限值，
 * 字节数与访存模式完全不变。 */
static ace_error_t make_fill_f16(ace_device_t dev, int nelem, int seed,
                                 ace_buffer_t* out) {
    ace_error_t rc = ace_buffer_alloc(dev, (size_t)nelem * 2, out);
    if (rc != ACE_OK) return rc;
    unsigned short* h = (unsigned short*)malloc((size_t)nelem * 2);
    if (!h) return ACE_ERROR_MEM;
    unsigned int r = 0x9e3779b9u ^ (unsigned int)seed;
    for (int i = 0; i < nelem; i++) {
        r = r * 1664525u + 1013904223u;
        h[i] = (unsigned short)(0x3800u + ((r >> 16) & 0x3FFu));   /* 0.5 ~ 1.5 */
    }
    rc = ace_buffer_write(*out, h, (size_t)nelem * 2);
    free(h);
    return rc;
}

static ace_error_t make_fill_f32(ace_device_t dev, int nelem, int seed,
                                 ace_buffer_t* out) {
    ace_error_t rc = ace_buffer_alloc(dev, (size_t)nelem * 4, out);
    if (rc != ACE_OK) return rc;
    float* h = (float*)malloc((size_t)nelem * 4);
    if (!h) return ACE_ERROR_MEM;
    unsigned int r = 0x9e3779b9u ^ (unsigned int)seed;
    for (int i = 0; i < nelem; i++) {
        r = r * 1664525u + 1013904223u;
        h[i] = 0.5f + (float)((r >> 16) & 0x3FFu) / 1024.0f;       /* 0.5 ~ 1.5 */
    }
    rc = ace_buffer_write(*out, h, (size_t)nelem * 4);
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

/* ---------------------------------------------------------------- */
/* 初始化：分配全部缓冲区（一层 + head 的权重，NLAYER 层复用）            */
/* ---------------------------------------------------------------- */
static int q4_init(q4_t* q, ace_device_t dev, ace_dtype_t dt) {
    memset(q, 0, sizeof(*q));
    q->dev = dev;
    q->dt = dt;
    q->es = (dt == ACE_DTYPE_FLOAT32) ? 4u : 2u;
    const size_t es = q->es;
    size_t tb = 0;

    /* 激活 */
    CK(make_fill_f16(dev, NW, 1, &q->x) == ACE_OK, "激活 x");
    CK(make_fill_f16(dev, NW, 2, &q->x2) == ACE_OK, "激活 x2");
    CK(make_fill_f16(dev, NW, 3, &q->xn) == ACE_OK, "激活 xn");
    CK(make_fill_f16(dev, NW, 4, &q->attn_out) == ACE_OK, "attn_out");
    CK(make_fill_f16(dev, NW, 5, &q->moe_out) == ACE_OK, "moe_out");
    CK(make_fill_f16(dev, NW, 7, &q->shared_out) == ACE_OK, "shared_out");
    CK(make_fill_f16(dev, NW, 8, &q->norm_w) == ACE_OK, "norm_w");

    /* GDN 投影。真实 checkpoint 的 qkv 就是一个 2048->8192 的权重张量，
     * 输出门控与 decay/beta 也常常拼在一起；这里把 [q; k; v; z; ab] 拼成一个
     * 张量、用 ace_buffer_slice 切出各段的句柄，一次 GEMV 出全部（少发 4 次
     * 内核，也让 12352 行的权重流一次排满）。 */
    CK(make_q8p(dev, GDN_ROWS, NW, 11, &q->g_wf, &q->g_sf, &tb) == ACE_OK, "g fused w");
    q->gdn_bytes += tb;
    CK(make_fill(dev, (size_t)GDN_ROWS * es, 21, &q->g_yf, NULL) == ACE_OK, "g fused y");
    {
        int r = 0;
        const int rows[5] = {HK * GDN_S, HK * GDN_S, HV * GDN_S, HV * GDN_S, 2 * HV};
        ace_buffer_t* wp[5] = {&q->g_wq, &q->g_wk, &q->g_wv, &q->g_wz, &q->g_wab};
        ace_buffer_t* sp[5] = {&q->g_sq, &q->g_sk, &q->g_sv, &q->g_sz, &q->g_sab};
        ace_buffer_t* yp[5] = {&q->g_q, &q->g_k, &q->g_v, &q->g_z, &q->g_ab};
        for (int i = 0; i < 5; i++) {
            CK(ace_buffer_slice(q->g_wf, (size_t)r * KWH * sizeof(unsigned int),
                                (size_t)rows[i] * KWH * sizeof(unsigned int), wp[i]) == ACE_OK,
               "g fused w slice");
            CK(ace_buffer_slice(q->g_sf, (size_t)r * SCWH * sizeof(float),
                                (size_t)rows[i] * SCWH * sizeof(float), sp[i]) == ACE_OK,
               "g fused sc slice");
            CK(ace_buffer_slice(q->g_yf, (size_t)r * es, (size_t)rows[i] * es, yp[i]) == ACE_OK,
               "g fused y slice");
            r += rows[i];
        }
    }
    CK(make_q8p(dev, NW, HV * GDN_S, 15, &q->g_wout, &q->g_sout, &tb) == ACE_OK, "g wout");
    q->gdn_bytes += tb;
    CK(make_fill_f32(dev, HV, 26, &q->g_gate) == ACE_OK, "g gate");
    CK(make_fill_f32(dev, HV, 27, &q->g_beta) == ACE_OK, "g beta");
    CK(make_fill_f32(dev, GDN_S * HV * GDN_S, 28, &q->g_state) == ACE_OK, "g state");
    CK(make_fill(dev, (size_t)HV * GDN_S * es, 29, &q->g_o, NULL) == ACE_OK, "g o");

    /* QSA 投影：同样是 q/k/v 一个张量 */
    CK(make_q8p(dev, QSA_ROWS, NW, 31, &q->q_wf, &q->q_sf, &tb) == ACE_OK, "q fused w");
    q->qsa_bytes += tb;
    CK(make_fill(dev, (size_t)QSA_ROWS * es, 41, &q->q_yf, NULL) == ACE_OK, "q fused y");
    {
        int r = 0;
        const int rows[3] = {QSA_Q, QSA_KV, QSA_KV};
        ace_buffer_t* wp[3] = {&q->q_wq, &q->q_wk, &q->q_wv};
        ace_buffer_t* sp[3] = {&q->q_sq, &q->q_sk, &q->q_sv};
        ace_buffer_t* yp[3] = {&q->q_q, &q->q_k, &q->q_v};
        for (int i = 0; i < 3; i++) {
            CK(ace_buffer_slice(q->q_wf, (size_t)r * KWH * sizeof(unsigned int),
                                (size_t)rows[i] * KWH * sizeof(unsigned int), wp[i]) == ACE_OK,
               "q fused w slice");
            CK(ace_buffer_slice(q->q_sf, (size_t)r * SCWH * sizeof(float),
                                (size_t)rows[i] * SCWH * sizeof(float), sp[i]) == ACE_OK,
               "q fused sc slice");
            CK(ace_buffer_slice(q->q_yf, (size_t)r * es, (size_t)rows[i] * es, yp[i]) == ACE_OK,
               "q fused y slice");
            r += rows[i];
        }
    }
    CK(make_q8p(dev, NW, QSA_Q, 34, &q->q_wout, &q->q_sout, &tb) == ACE_OK, "q wout");
    q->qsa_bytes += tb;
    CK(make_fill(dev, (size_t)QSA_Q * es, 44, &q->q_o, NULL) == ACE_OK, "q o buf");
    CK(make_fill_f32(dev, QD / 2, 45, &q->q_cos) == ACE_OK, "cos");
    CK(make_fill_f32(dev, QD / 2, 46, &q->q_sin) == ACE_OK, "sin");
    CK(make_fill(dev, (size_t)CTX * QKVH * QD, 51, &q->kv_kq, NULL) == ACE_OK, "kv kq");
    CK(make_fill(dev, (size_t)CTX * QKVH * QD, 52, &q->kv_vq, NULL) == ACE_OK, "kv vq");
    CK(make_fill_f32(dev, (int)(CTX * QKVH), 53, &q->kv_ksc) == ACE_OK, "kv ksc");
    CK(make_fill_f32(dev, (int)(CTX * QKVH), 54, &q->kv_vsc) == ACE_OK, "kv vsc");

    /* MoE 路由与专家 */
    CK(make_q8p(dev, NEXP, NW, 61, &q->r_w, &q->r_s, &tb) == ACE_OK, "router");
    q->moe_bytes += tb;
    CK(make_fill(dev, (size_t)NEXP * sizeof(float), 62, &q->r_logits, NULL) == ACE_OK, "router 256");
    CK(make_fill(dev, sizeof(float), 63, &q->r_logits1, NULL) == ACE_OK, "router 1");
    CK(make_fill(dev, (size_t)(KTOP + 1) * sizeof(int), 631, &q->r_idx, NULL) == ACE_OK, "moe idx");
    CK(make_fill(dev, (size_t)(KTOP + 1) * sizeof(float), 632, &q->r_wt, NULL) == ACE_OK, "moe wt");
    CK(make_fill(dev, (size_t)(KTOP + 1) * IFF * es, 633, &q->mo_act, NULL) == ACE_OK, "moe act");
    {
        /* 专家权重多留一个槽给共享专家（下标 NEXP）：topk 只写 KTOP 个路由
         * 专家，第 KTOP 个槽在下面写死一次，于是共享专家的 gate/up 可以并进
         * 同一次 gu 内核——省一次发射，也不再让它单独付小形状的带宽代价。 */
        size_t gw1 = (size_t)IFF * KWH * sizeof(unsigned int);
        size_t gs1 = (size_t)IFF * SCWH * sizeof(float);
        size_t dw1 = (size_t)NW * KWI * sizeof(unsigned int);
        size_t ds1 = (size_t)NW * SCWI * sizeof(float);
        size_t gw = (size_t)(NEXP + 1) * gw1;
        size_t gs = (size_t)(NEXP + 1) * gs1;
        size_t dw = (size_t)NEXP * dw1;
        size_t ds = (size_t)NEXP * ds1;
        CK(make_fill(dev, gw, 64, &q->ex_gw, NULL) == ACE_OK, "ex gate w");
        CK(make_fill(dev, gs, 65, &q->ex_gsc, NULL) == ACE_OK, "ex gate sc");
        CK(make_fill(dev, gw, 66, &q->ex_uw, NULL) == ACE_OK, "ex up w");
        CK(make_fill(dev, gs, 67, &q->ex_usc, NULL) == ACE_OK, "ex up sc");
        CK(make_fill(dev, dw, 68, &q->ex_dw, NULL) == ACE_OK, "ex down w");
        CK(make_fill(dev, ds, 69, &q->ex_dsc, NULL) == ACE_OK, "ex down sc");
        /* 每 token 读 KTOP 个路由专家 + 1 个共享专家的整行权重 */
        q->expert_bytes = (size_t)(KTOP + 1) * (gw1 + gs1) * 2 +
                          (size_t)KTOP * (dw1 + ds1);
        q->moe_bytes += q->expert_bytes;
        /* 共享专家的 down（2048->512 的转置形状）单独一份 */
        size_t sdw = (size_t)NW * KWI * sizeof(unsigned int);
        size_t sds = (size_t)NW * SCWI * sizeof(float);
        CK(make_fill(dev, sdw, 75, &q->sh_dw, NULL) == ACE_OK, "sh down w");
        CK(make_fill(dev, sds, 76, &q->sh_dsc, NULL) == ACE_OK, "sh down sc");
        q->moe_bytes += sdw + sds;
        q->expert_bytes += sdw + sds;
        /* 第 KTOP 个槽固定是共享专家：idx[KTOP] = NEXP、wt[KTOP] 不用 */
        {
            int hidx[KTOP + 1];
            for (int i = 0; i < KTOP + 1; i++) hidx[i] = 0;
            hidx[KTOP] = NEXP;
            ace_buffer_write(q->r_idx, hidx, sizeof(hidx));
        }
        /* act 的第 KTOP 槽：共享专家的 gate/up 输出（供 down 直接读） */
        CK(ace_buffer_slice(q->mo_act, (size_t)KTOP * IFF * es, (size_t)IFF * es,
                            &q->sh_act) == ACE_OK, "sh act slice");
    }

    /* v1.40.0：专家权重改成 GGUF 原始 K-quant 块（QWEN4_EXP_FMT=q4k/q5k/q6k）。
     * 只换专家权重，投影仍走 Q8_PACKED（与真实模型里其他张量的量级一致）。 */
    q->ex_fmt = ACE_DTYPE_Q8_PACKED;
    {
        const char* f = getenv("QWEN4_EXP_FMT");
        if (f && f[0]) {
            if (strcmp(f, "q4k") == 0) q->ex_fmt = ACE_DTYPE_Q4_K;
            else if (strcmp(f, "q5k") == 0) q->ex_fmt = ACE_DTYPE_Q5_K;
            else if (strcmp(f, "q6k") == 0) q->ex_fmt = ACE_DTYPE_Q6_K;
            else if (strcmp(f, "q8") != 0) {
                printf("[QWEN4] 未知 QWEN4_EXP_FMT=%s（q4k/q5k/q6k/q8）\n", f);
                return -1;
            }
        }
    }
    if (q->ex_fmt != ACE_DTYPE_Q8_PACKED) {
        const ace_dtype_pack_t pk = ace_dtype_pack_info(q->ex_fmt);
        const int nbH = NW / pk.elems, nbI = IFF / pk.elems;
        q->ex_kq_grow = (size_t)nbH * pk.bytes;      /* gate/up 一行（K = 2048） */
        q->ex_kq_drow = (size_t)nbI * pk.bytes;      /* down 一行（K = 512） */
        const size_t gw1 = (size_t)IFF * q->ex_kq_grow;
        const size_t dw1 = (size_t)NW * q->ex_kq_drow;
        /* 权重随机填充（只对时间与字节数负责），但块首的 d/dmin 写成正规数：
         * 随机字节会让超块缩放变成 inf/nan，整条链路的激活随之失真。 */
        unsigned char* tmp = NULL;
        const size_t gsz = (size_t)(NEXP + 1) * gw1;
        const size_t dsz = (size_t)(NEXP + 1) * dw1;
        tmp = (unsigned char*)malloc(gsz > dsz ? gsz : dsz);
        CK(tmp != NULL, "kq tmp");
        for (size_t b = 0; b < gsz; b += pk.bytes) {
            for (int i = 0; i < (int)pk.bytes; i++) tmp[b + (size_t)i] = (unsigned char)(b + (size_t)i * 7u);
            if (q->ex_fmt == ACE_DTYPE_Q6_K) {
                tmp[b + 208] = 0x00; tmp[b + 209] = 0x0A;   /* d = 2^-13，GGUF 原样在块尾 */
            } else {
                tmp[b] = 0x00; tmp[b + 1] = 0x0A;           /* d = 2^-13 */
                tmp[b + 2] = 0x00; tmp[b + 3] = 0x08;       /* dmin = 2^-14 */
            }
        }
        CK(ace_buffer_alloc(dev, gsz, &q->ex_gw_kq) == ACE_OK, "ex gw kq");
        CK(ace_buffer_alloc(dev, gsz, &q->ex_uw_kq) == ACE_OK, "ex uw kq");
        CK(ace_buffer_write(q->ex_gw_kq, tmp, gsz) == ACE_OK, "ex gw kq w");
        CK(ace_buffer_write(q->ex_uw_kq, tmp, gsz) == ACE_OK, "ex uw kq w");
        for (size_t b = 0; b < dsz; b += pk.bytes) {
            for (int i = 0; i < (int)pk.bytes; i++) tmp[b + (size_t)i] = (unsigned char)(b + (size_t)i * 11u);
            if (q->ex_fmt == ACE_DTYPE_Q6_K) {
                tmp[b + 208] = 0x00; tmp[b + 209] = 0x0A;   /* d 在块尾 */
            } else {
                tmp[b] = 0x00; tmp[b + 1] = 0x0A;
                tmp[b + 2] = 0x00; tmp[b + 3] = 0x08;
            }
        }
        CK(ace_buffer_alloc(dev, dsz, &q->ex_dw_kq) == ACE_OK, "ex dw kq");
        CK(ace_buffer_write(q->ex_dw_kq, tmp, dsz) == ACE_OK, "ex dw kq w");
        /* 共享专家的 down 单独一份（第 NEXP 个槽） */
        for (size_t b = 0; b < dw1; b += pk.bytes) {
            for (int i = 0; i < (int)pk.bytes; i++) tmp[b + (size_t)i] = (unsigned char)(b + (size_t)i * 13u);
            if (q->ex_fmt == ACE_DTYPE_Q6_K) {
                tmp[b + 208] = 0x00; tmp[b + 209] = 0x0A;   /* d 在块尾 */
            } else {
                tmp[b] = 0x00; tmp[b + 1] = 0x0A;
                tmp[b + 2] = 0x00; tmp[b + 3] = 0x08;
            }
        }
        CK(ace_buffer_alloc(dev, dw1, &q->sh_dw_kq) == ACE_OK, "sh dw kq");
        CK(ace_buffer_write(q->sh_dw_kq, tmp, dw1) == ACE_OK, "sh dw kq w");
        free(tmp);
        /* 每 token 的专家字节数（真实口径：K-quant 原始块） */
        q->expert_bytes = (size_t)(KTOP + 1) * gw1 * 2 + (size_t)KTOP * dw1 + dw1;
        q->moe_bytes = q->expert_bytes;
    }

    /* LM head 2048 -> VOCAB */
    CK(make_q8p(dev, VOCAB, NW, 81, &q->h_w, &q->h_s, &tb) == ACE_OK, "head");
    q->head_bytes = tb;
    CK(make_fill(dev, (size_t)VOCAB * sizeof(float), 82, &q->h_logits, NULL) == ACE_OK, "logits");
    CK(make_fill(dev, sizeof(int), 83, &q->h_idx, NULL) == ACE_OK, "sample idx");
    CK(make_fill(dev, sizeof(float), 84, &q->h_wt, NULL) == ACE_OK, "sample wt");

    q->token_bytes = (size_t)(NLAYER - NQSA_LAYER) * q->gdn_bytes +
                     (size_t)NQSA_LAYER * q->qsa_bytes +
                     (size_t)NLAYER * q->moe_bytes + q->head_bytes;
    q->prof = (getenv("QWEN4_PROFILE") != NULL);
    {
        const char* e = getenv("QWEN4_FUSE");
        q->fuse_topk = (e && atoi(e) == 0) ? 0 : 1;
    }
    return 0;
}

/* ---------------------------------------------------------------- */
/* 一层 decode                                                       */
/* ---------------------------------------------------------------- */
/* norm_ready：上一层末尾的融合内核已经把 xn 算好（v1.24.0 起层间只有
 * 第 0 层单独做一次归一化）。 */
static int q4_layer(q4_t* q, int layer, int norm_ready) {
    ace_device_t dev = q->dev;
    const ace_dtype_t dt = q->dt;
    const int is_qsa = ((layer % QSA_EVERY) == (QSA_EVERY - 1));

    if (!norm_ready) {
        ST(q, ST_NORM, ace_llm_rmsnorm(dev, dt, 1, NW, 1e-5f, q->x, q->norm_w, q->xn),
           "rmsnorm");
    }

    if (!is_qsa) {
        /* q/k/v/z/ab 一个张量、一次 GEMV（输出落在 g_yf 的对应切片上） */
        ST(q, ST_PROJ, ace_builtin_gemv(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->g_wf, q->g_sf,
                                        q->g_yf, GDN_ROWS, NW), "gdn qkvz+ab");
        ST(q, ST_GDN, ace_builtin_gdn_step(dev, dt, GDN_S, HK, HV, 0, q->g_q, q->g_k, q->g_v,
                                           q->g_gate, q->g_beta, q->g_state, q->g_o),
           "gdn step");
        ST(q, ST_PROJ, ace_builtin_gemv(dev, dt, ACE_DTYPE_Q8_PACKED, q->g_o, q->g_wout,
                                        q->g_sout, q->attn_out, NW, HV * GDN_S), "gdn out");
    } else {
        ST(q, ST_PROJ, ace_builtin_gemv(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->q_wf, q->q_sf,
                                        q->q_yf, QSA_ROWS, NW), "qsa qkv");
        ST(q, ST_ROPEKV, ace_llm_rope(dev, dt, 1, QD, 0, q->q_q, q->q_cos, q->q_sin, q->q_q),
           "qsa rope");
        /* 新 token 的 K/V 量化进 cache 第 0 槽（位置无关，只计每 token 开销） */
        ST(q, ST_ROPEKV, ace_llm_kv_quantize(dev, dt, 1, QKVH, QD, q->q_k, q->q_v,
                                             q->kv_kq, q->kv_vq, q->kv_ksc, q->kv_vsc),
           "kv quant");
        ST(q, ST_ATTN, ace_builtin_attention(dev, dt, 1, CTX, QH, QKVH, QD,
                                            1.0f / sqrtf((float)QD), 1, 0,
                                            q->q_q, q->kv_kq, q->kv_vq, q->kv_ksc,
                                            q->kv_vsc, q->q_o), "qsa attn");
        ST(q, ST_PROJ, ace_builtin_gemv(dev, dt, ACE_DTYPE_Q8_PACKED, q->q_o, q->q_wout,
                                        q->q_sout, q->attn_out, NW, QSA_Q), "qsa out");
    }

    /* 残差与紧跟其后的归一化融合成一次发射：x2 = x + mixer(xn)、xn = rmsnorm(x2) */
    ST(q, ST_RESID, ace_llm_resid_rmsnorm(dev, dt, 1, NW, 1e-5f, q->x, q->attn_out, NULL,
                                          q->norm_w, q->x2, q->xn), "resid1+norm2");

    /* MoE FFN：router -> 256 专家 top8 + 共享专家（第 NEXP 个槽，权重 1）。
     * gate/up 一次内核算 9 个专家（8 路由 + 共享），down 仍按 8 个路由专家
     * 累加（KTOP=8 有专门的展开入口），共享专家的 down 是一次单列 GEMV。
     * v1.39.0：router 的 GEMV 与 top-K softmax 合成一次发射
     * （builtin_gemv_topk；QWEN4_FUSE=0 退回两次调用做同日 A/B）。 */
    if (q->fuse_topk) {
        ST(q, ST_ROUTER, ace_builtin_gemv_topk(dev, dt, q->xn, q->r_w, q->r_s,
                                               q->r_logits, NEXP, NW, KTOP, 1,
                                               q->r_idx, q->r_wt), "router+topk");
    } else {        ST(q, ST_ROUTER, ace_builtin_gemv(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->r_w,
                                          q->r_s, q->r_logits, NEXP, NW), "router");
        ST(q, ST_MOE, ace_builtin_topk_softmax(dev, 1, NEXP, KTOP, 1, q->r_logits,
                                               q->r_idx, q->r_wt), "topk");
    }
    if (q->ex_fmt == ACE_DTYPE_Q8_PACKED) {
    {
        int ak = KTOP + 1, ah = NW, ai = IFF;
        void* args[] = {&ak, &ah, &ai, q->xn, q->r_idx, q->ex_gw, q->ex_gsc,
                        q->ex_uw, q->ex_usc, q->mo_act};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
        ST(q, ST_MOE, ace_kernel_invoke(dev, _ace_get_ace_llm_moe_gu(), dt,
                                        (size_t)(KTOP + 1) * IFF, args, sizes, 10),
           "moe gu x9");
    }
    {
        int ak = KTOP, ah = NW, ai = IFF;
        void* args[] = {&ak, &ah, &ai, q->mo_act, q->r_idx, q->r_wt,
                        q->ex_dw, q->ex_dsc, q->moe_out};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
        ST(q, ST_MOE, ace_kernel_invoke(dev, _ace_get_ace_llm_moe_down(), dt,
                                        (size_t)NW, args, sizes, 9), "moe down");
    }
    ST(q, ST_SH, ace_builtin_gemv(dev, dt, ACE_DTYPE_Q8_PACKED, q->sh_act, q->sh_dw,
                                  q->sh_dsc, q->shared_out, NW, IFF), "sh down");
    } else {
        /* v1.40.0：专家权重是 GGUF 原始 K-quant 块（Q4_K/Q5_K/Q6_K） */
        ST(q, ST_MOE, ace_llm_moe_gu_kq(dev, dt, q->ex_fmt, KTOP + 1, NW, IFF,
                                        q->xn, q->r_idx, q->ex_gw_kq, q->ex_uw_kq,
                                        q->mo_act), "moe gu kq x9");
        ST(q, ST_MOE, ace_llm_moe_down_kq(dev, dt, q->ex_fmt, KTOP, NW, IFF,
                                          q->mo_act, q->r_idx, q->r_wt, q->ex_dw_kq,
                                          q->moe_out), "moe down kq");
        ST(q, ST_SH, ace_builtin_gemv(dev, dt, q->ex_fmt, q->sh_act, q->sh_dw_kq,
                                      NULL, q->shared_out, NW, IFF), "sh down kq");
    }
    /* 三路残差 + 归一化融合：x = x2 + moe_out + shared_out（原先是两次残差），
     * xn = rmsnorm(x) 直接供下一层（或 LM head）使用。 */
    ST(q, ST_RESID, ace_llm_resid_rmsnorm(dev, dt, 1, NW, 1e-5f, q->x2, q->moe_out,
                                          q->shared_out, q->norm_w, q->x, q->xn),
       "resid3+norm");
    return 0;
}

static int q4_token(q4_t* q) {
    for (int l = 0; l < NLAYER; l++) {
        if (q4_layer(q, l, l > 0) != 0) return -1;
    }
    /* 最后一层的 resid3+norm 已经写好 xn，这里不再单独做 final norm */
    CK(ace_builtin_gemv(q->dev, q->dt, ACE_DTYPE_Q8_PACKED, q->xn, q->h_w, q->h_s,
                        q->h_logits, VOCAB, NW) == ACE_OK, "head");
    CK(ace_builtin_topk_softmax(q->dev, 1, VOCAB, 1, 1, q->h_logits, q->h_idx,
                                q->h_wt) == ACE_OK, "sample");
    return 0;
}

/* 跑 iters 个 token 的墙钟均值（prof 必须为 0，否则每次调用都同步） */
static double q4_run(q4_t* q, int iters) {
    if (q4_token(q) != 0) return -1.0;   /* 预热 */
    ace_finish(q->dev);
    double t0 = ace_bench_ms();
    for (int it = 0; it < iters; it++) {
        if (q4_token(q) != 0) return -1.0;
    }
    ace_finish(q->dev);
    return (ace_bench_ms() - t0) / (double)iters;
}

/* QWEN4_SKIP=norm,ropekv：解析阶段名到开关 */
static void parse_skip(const char* s) {
    memset(g_skip, 0, sizeof(g_skip));
    if (!s) return;
    char buf[128];
    size_t n = strlen(s);
    if (n >= sizeof(buf)) n = sizeof(buf) - 1;
    memcpy(buf, s, n);
    buf[n] = '\0';
    for (char* p = strtok(buf, ","); p; p = strtok(NULL, ",")) {
        for (int i = 0; i < ST_N; i++) {
            if (strcmp(p, ST_NAME[i]) == 0) g_skip[i] = 1;
        }
    }
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int iters = (argc > 2) ? atoi(argv[2]) : 3;
    if (iters < 1) iters = 1;
    parse_skip(getenv("QWEN4_SKIP"));
    const int ablate = (getenv("QWEN4_ABLATE") != NULL);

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
        if (props.type == ACE_DEVICE_CPU) { /* CPU 为等价模拟，不测吞吐 */
            ace_device_release(dev);
            continue;
        }

        printf("\n[QWEN4] %s %s：%d 层（%d GDN + %d QSA）× MoE(%d 专家 top%d, n_ff=%d)\n",
               dn, props.name, NLAYER, NLAYER - NQSA_LAYER, NQSA_LAYER, NEXP, KTOP, IFF);
        q4_t q;
        if (q4_init(&q, dev, ACE_DTYPE_FLOAT16) != 0) {
            printf("[QWEN4] 初始化失败（显存不足？）\n");
            ace_device_release(dev);
            continue;
        }
        const int want_prof = q.prof;
        q.prof = 0;   /* 计时阶段绝不能逐次同步 */
        /* 流式发射：逐次同步每次约 10 us（与内核大小无关），一个 token 有七百
         * 多次内核调用。设活动流后内核异步入队，只在 token 边界同步一次。
         * 后端不支持异步发射时自动保持逐次同步的旧路径。 */
        ace_stream_t st = NULL;
        int streamed = 0;
        if (ace_stream_create(dev, &st) == ACE_OK) {
            streamed = (ace_set_active_stream(dev, st) == ACE_OK);
        }
        double ms = q4_run(&q, iters);
        if (ms < 0.0) {
            printf("[QWEN4] 前向失败\n");
            ace_device_release(dev);
            continue;
        }
        /* QWEN4_GRAPH=1：把整个 token 的 776 次发射捕获成一张图，之后每次
         * token 只重放一次。前面 q4_run 已经预热过，所有模块函数都已加载、
         * attention 的 scratch 也已分配，捕获期间不会再做 host 侧分配。 */
        double gms = -1.0;
        ace_graph_t gr = NULL;
        void* gexec = NULL;
        if (st && getenv("QWEN4_GRAPH")) {
            if (ace_graph_begin_capture(st) == ACE_OK) {
                int ok = (q4_token(&q) == 0);
                if (ok && ace_graph_end_capture(st, &gr) == ACE_OK && gr &&
                    ace_graph_instantiate(gr, &gexec) == ACE_OK && gexec) {
                    ace_graph_launch(st, gexec);
                    ace_finish(dev);
                    double gt0 = ace_bench_ms();
                    for (int it = 0; it < iters; it++) ace_graph_launch(st, gexec);
                    ace_finish(dev);
                    gms = (ace_bench_ms() - gt0) / (double)iters;
                } else {
                    printf("  [QWEN4] 图捕获失败，跳过重放测量\n");
                }
            }
        }

        double kvmb = (double)((size_t)NQSA_LAYER * CTX * QKVH * QD * 2 +
                               (size_t)NQSA_LAYER * CTX * QKVH * sizeof(float) * 2) / 1e6;
        printf("  %-7s 单 token 前向 %8.3f ms  ->  %7.2f tok/s\n", dn, ms, 1000.0 / ms);
        if (gms > 0.0) {
            printf("  %-7s 图重放（整 token 一次发射） %8.3f ms  ->  %7.2f tok/s"
                   "（相对逐次发射 %+.1f%%）\n", dn, gms, 1000.0 / gms,
                   100.0 * (gms - ms) / ms);
        }
        printf("  %-7s 每 token 权重 %6.2f GB（head %5.2f GB、MoE 专家 %5.2f GB），"               "有效权重带宽 %6.1f GB/s\n",
               dn, (double)q.token_bytes / 1e9, (double)q.head_bytes / 1e9,
               (double)q.expert_bytes * (double)NLAYER / 1e9,
               (double)q.token_bytes / 1e9 / (ms / 1000.0));
        printf("  %-7s 每层权重：GDN %5.1f MB × %d + QSA %5.1f MB × %d + MoE %5.1f MB × %d"
               "（其中专家 %5.1f MB = 8 路由 + 1 共享）\n",
               dn, (double)q.gdn_bytes / 1e6, NLAYER - NQSA_LAYER,
               (double)q.qsa_bytes / 1e6, NQSA_LAYER,
               (double)q.moe_bytes / 1e6, NLAYER, (double)q.expert_bytes / 1e6);
        printf("  %-7s KV（ctx=%d，%d 层 QSA，int8）：%5.2f MB；每层平均 %6.3f ms\n",
               dn, CTX, NQSA_LAYER, kvmb, ms / (double)NLAYER);
        /* 消融：逐个关掉一类阶段，与基线之差即该阶段在整 token 链路里的真实代价
         * （不含逐次同步开销，也不含被跳过调用之间的重叠）。 */
        if (ablate) {
            printf("  -- 消融（QWEN4_ABLATE：关掉一类阶段后重跑整 token，差值=该阶段实际代价）--\n");
            printf("     %-10s %9s %9s %9s\n", "阶段", "ms/token", "占比", "去掉后 tok/s");
            for (int i = 0; i < ST_N; i++) {
                memset(g_skip, 0, sizeof(g_skip));
                g_skip[i] = 1;
                double mi = q4_run(&q, iters);
                if (mi < 0.0) {
                    printf("     %-10s      失败\n", ST_NAME[i]);
                    continue;
                }
                double d = ms - mi;
                printf("     %-10s %9.3f %8.1f%% %9.2f\n", ST_NAME[i], d, 100.0 * d / ms,
                       1000.0 / mi);
            }
            memset(g_skip, 0, sizeof(g_skip));
        }
        if (want_prof) {
            /* 逐次同步能看出单次调用的量级，但会放大总时间，只作定位参考 */
            ace_set_active_stream(dev, NULL);
            memset(q.st_ms, 0, sizeof(q.st_ms));
            q.prof = 1;
            if (q4_token(&q) != 0) {
                printf("[QWEN4] 前向失败\n");
                ace_device_release(dev);
                continue;
            }
            q.prof = 0;
            printf("  -- 单次调用耗时（每次调用前后同步，含同步开销，仅供定位）--\n");
            for (int i = 0; i < ST_N; i++) {
                int ncalls = (i == ST_NORM)                        ? 1
                             : (i == ST_PROJ)                      ? (NLAYER - NQSA_LAYER) * 7 + NQSA_LAYER * 4
                             : (i == ST_ROPEKV)                    ? NQSA_LAYER * 2
                             : (i == ST_RESID)                     ? NLAYER * 2
                                                                   : NLAYER;
                printf("     %-10s %2d 次调用, 每次 %7.1f us\n", ST_NAME[i], ncalls,
                       q.st_ms[i] * 1000.0 / (double)ncalls);
            }
        }
        printf("  说明：1 token 前向，不含投机解码与 embedding 查表；权重为合成数据。\n");
        printf("        router 一项不可加：跳过它时 topk 读到的是初始填充值，"
               "选中的专家集合会变，\n        该项真实代价见微基准（2048->256 GEMV "
               "约 4~5 us/次，NLAYER 次约 0.2 ms）。\n");
        printf("        %s\n", streamed ? "内核在一条流上异步入队，只在 token 边界同步一次。"
                                      : "后端不支持异步入队，内核逐次同步（含约 10 us/次固定开销）。");
        printf("        Strata-gfx906 公开的 decode 中位 115.9 tok/s 是 DFlash2 投机\n"
               "        （一次前向验证 2~3 token）的窗口结果，不是等价工况。\n");
        if (st) {
            ace_set_active_stream(dev, NULL);
            if (gexec) ace_graph_exec_destroy(gexec);
            if (gr) ace_graph_destroy(gr);
            ace_stream_destroy(st);
        }
        ace_device_release(dev);
    }
    return 0;
}
