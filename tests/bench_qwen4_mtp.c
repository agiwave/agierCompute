/**
 * @file bench_qwen4_mtp.c
 * @brief Qwen4 MTP（多 token 预测 / 投机解码）验证窗口的端到端实测
 *
 * 目的：Strata 公开的 115.9 tok/s 含 DFlash2 投机（一次前向验证 2~3 个草稿
 * token），而 bench_qwen4_decode 只测 1 token 前向，两者不是等价工况。本文件
 * 把"投机验证"这条链真正跑起来：
 *
 *   一次前向吃 M = 1 + Ndraft 个 token（同一份权重），算出每个位置的输出，
 *   再用 MTP head（enorm/hnorm -> eh_proj -> 一层 -> lm head）给出下一个草稿。
 *   M 个 token 的 MoE 专家集合通常不同，权重字节按 token 线性增长——这一点
 *   不会被 batch 摊掉，所以本文件把 MoE 单独按 token 计，不做假的合并。
 *
 * 与 bench_qwen4_decode 的区别：
 *   - 投影 / head / 共享专家 / router 走 v1.25.0 的 ace_builtin_gemv_batch
 *     （fmt = Q8_PACKED 的 small-M 路径，一次发射吃 M 行激活）；
 *   - GDN 层用 builtin_gdn_scan 一次推进 M 个 token（等价于顺序 M 次 step）；
 *   - QSA 层用 builtin_attention 的 M 查询路径（cur = N - M + m，连续位置）；
 *   - 残差 + 归一化用 ace_llm_resid_rmsnorm(rows=M)；
 *   - MoE 的 gu/down 仍是每 token 一次（专家集合不同，合并没有收益）。
 *
 * 几何与 bench_qwen4_decode 完全一致（同一份 Qwen4-35B-A3B 形状），权重是
 * 合成数据：本文件只对时间与字节数负责，不对模型质量负责。
 *
 * Usage: bench_qwen4_mtp [device_type] [iters] [max_draft]
 *   iters      每个 M 的重复次数（默认 5）
 *   max_draft  最大草稿数（默认 2 -> M 取 2,3）
 *   QWEN4_MTP_PROFILE=1  打印逐阶段耗时（每次同步，仅供定位）
 *   QWEN4_MTP_ACCEPT     接受率列表，逗号分隔（默认 0.4,0.6,0.8,1.0）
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

/* ---- 模型几何（与 bench_qwen4_decode.c 一致） ---- */
#define NW 2048
#define NLAYER 48
#define QSA_EVERY 4
#define HK 16
#define HV 32
#define GDN_S 128
#define QH 16
#define QKVH 2
#define QD 256
#define NEXP 256
#define KTOP 8
#define IFF 512
#define VOCAB 248320
#define CTX 4096
#define NQSA_LAYER (NLAYER / QSA_EVERY)

#define QSA_Q (QH * QD)
#define QSA_KV (QKVH * QD)
#define GDN_QK (HK * GDN_S)
#define GDN_V (HV * GDN_S)
#define KWH ((NW + 3) / 4)
#define SCWH ((NW + 31) / 32)
#define KWI ((IFF + 3) / 4)
#define SCWI ((IFF + 31) / 32)

#define MAXM 8

#define CK(cond, what)                                                      \
    do {                                                                    \
        if (!(cond)) {                                                      \
            printf("[MTP] 失败：%s (%s:%d)\n", what, __FILE__, __LINE__);    \
            return -1;                                                      \
        }                                                                   \
    } while (0)

/* 阶段编号 */
enum { S_NORM, S_PROJ, S_GDN, S_ATTN, S_ROPEKV, S_ROUTER, S_MOE, S_SH, S_RESID, S_HEAD, S_N };

static const char* const S_NAME[S_N] = {"norm", "proj", "gdn", "attn", "ropekv",
                                        "router", "moe", "sh", "resid+norm", "head"};

typedef struct {
    ace_device_t dev;
    ace_dtype_t dt;
    size_t es;
    int prof;
    double t0;
    double ms[S_N];

    /* 激活（M 行） */
    ace_buffer_t x;          /* [M][NW] */
    ace_buffer_t x2;
    ace_buffer_t xn;
    ace_buffer_t mixer;      /* 层内 mixer 输出 [M][NW] */
    ace_buffer_t moe;        /* MoE 路由专家输出 [M][NW] */
    ace_buffer_t sh;         /* 共享专家输出 [M][NW] */
    ace_buffer_t norm_w;

    /* GDN（[M][seg] 布局，gdn_scan 要求每 token 段连续） */
    ace_buffer_t g_wq, g_sq, g_wk, g_sk, g_wv, g_sv, g_wz, g_sz, g_wab, g_sab;
    ace_buffer_t g_wout, g_sout;
    ace_buffer_t g_q, g_k, g_v, g_z, g_ab, g_gate, g_beta, g_state, g_o;

    /* QSA */
    ace_buffer_t q_wq, q_sq, q_wk, q_sk, q_wv, q_sv, q_wout, q_sout;
    ace_buffer_t q_q, q_k, q_v, q_o, q_cos, q_sin;
    ace_buffer_t kv_kq, kv_vq, kv_ksc, kv_vsc;

    /* MoE */
    ace_buffer_t r_w, r_s, r_logits, r_idx, r_wt;
    ace_buffer_t ex_gw, ex_gsc, ex_uw, ex_usc, ex_dw, ex_dsc;
    ace_buffer_t mo_act;
    ace_buffer_t sh_wg, sh_sg, sh_wu, sh_su, sh_wd, sh_sd;   /* 共享专家 */
    ace_buffer_t sh_gate, sh_up, sh_act;
    size_t sh_bytes;
    /* 每 token 的切片视图（buf 句柄不能自己做指针算术，统一用 ace_buffer_slice） */
    ace_buffer_t xn_s[MAXM], moe_s[MAXM], act_s[MAXM], idx_s[MAXM], wt_s[MAXM];

    /* head（[M][VOCAB] logits 太大，只给 2 行：head 的耗时与 M 有关，但输出
     * 只需要前几个位置就能验时间；这里按 M 行分配） */
    ace_buffer_t h_w, h_s, h_logits, h_idx, h_wt;

    /* MTP head */
    ace_buffer_t m_eh_w, m_eh_s;     /* eh_proj: 2H -> H */
    ace_buffer_t m_cat;              /* [2H] enorm(e) || hnorm(h) */
    ace_buffer_t m_cat_hi;           /* m_cat 的后半（切片） */
    ace_buffer_t m_emb;              /* 草稿 token 的 embedding */

    size_t token_bytes;      /* 每 token 权重字节 */
    size_t gdn_bytes, qsa_bytes, moe_bytes, expert_bytes, head_bytes;
} q4m_t;

/* 计时包装（prof=1 时前后各同步一次） */
#define ST(q, idx, call, what)                                              \
    do {                                                                    \
        ace_error_t _rc = ACE_OK;                                           \
        if ((q)->prof) { ace_finish((q)->dev); (q)->t0 = ace_bench_ms(); }   \
        _rc = (call);                                                       \
        if ((q)->prof) { ace_finish((q)->dev); (q)->ms[idx] += ace_bench_ms() - (q)->t0; } \
        CK(_rc == ACE_OK, what);                                            \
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
    for (size_t i = 0; i < sb / sizeof(float); i++) hs[i] = 0.0078125f;
    rc = ace_buffer_alloc(dev, sb, sc);
    if (rc == ACE_OK) rc = ace_buffer_write(*sc, hs, sb);
    free(hs);
    if (pbytes) *pbytes = wb + sb;
    return rc;
}

/* ---------------------------------------------------------------- */
/* 初始化                                                            */
/* ---------------------------------------------------------------- */
static int mtp_init(q4m_t* q, ace_device_t dev, ace_dtype_t dt) {
    memset(q, 0, sizeof(*q));
    q->dev = dev;
    q->dt = dt;
    q->es = (dt == ACE_DTYPE_FLOAT32) ? 4u : 2u;
    const size_t es = q->es;
    size_t tb = 0;
    const size_t mb = (size_t)MAXM * NW * es;   /* M 行激活 */

    CK(make_fill(dev, mb, 1, &q->x, NULL) == ACE_OK, "x");
    CK(make_fill(dev, mb, 2, &q->x2, NULL) == ACE_OK, "x2");
    CK(make_fill(dev, mb, 3, &q->xn, NULL) == ACE_OK, "xn");
    CK(make_fill(dev, mb, 4, &q->mixer, NULL) == ACE_OK, "mixer");
    CK(make_fill(dev, mb, 5, &q->moe, NULL) == ACE_OK, "moe");
    CK(make_fill(dev, mb, 6, &q->sh, NULL) == ACE_OK, "sh");
    CK(make_fill(dev, NW * es, 7, &q->norm_w, NULL) == ACE_OK, "norm_w");

    /* GDN 投影（每段单独一个张量：gdn_scan 要每 token 的 q/k/v 段连续） */
    CK(make_q8p(dev, GDN_QK, NW, 11, &q->g_wq, &q->g_sq, &tb) == ACE_OK, "g wq");
    q->gdn_bytes += tb;
    CK(make_q8p(dev, GDN_QK, NW, 12, &q->g_wk, &q->g_sk, &tb) == ACE_OK, "g wk");
    q->gdn_bytes += tb;
    CK(make_q8p(dev, GDN_V, NW, 13, &q->g_wv, &q->g_sv, &tb) == ACE_OK, "g wv");
    q->gdn_bytes += tb;
    CK(make_q8p(dev, GDN_V, NW, 14, &q->g_wz, &q->g_sz, &tb) == ACE_OK, "g wz");
    q->gdn_bytes += tb;
    CK(make_q8p(dev, 2 * HV, NW, 15, &q->g_wab, &q->g_sab, &tb) == ACE_OK, "g wab");
    q->gdn_bytes += tb;
    CK(make_q8p(dev, NW, GDN_V, 16, &q->g_wout, &q->g_sout, &tb) == ACE_OK, "g wout");
    q->gdn_bytes += tb;
    CK(make_fill(dev, (size_t)MAXM * GDN_QK * es, 21, &q->g_q, NULL) == ACE_OK, "g_q");
    CK(make_fill(dev, (size_t)MAXM * GDN_QK * es, 22, &q->g_k, NULL) == ACE_OK, "g_k");
    CK(make_fill(dev, (size_t)MAXM * GDN_V * es, 23, &q->g_v, NULL) == ACE_OK, "g_v");
    CK(make_fill(dev, (size_t)MAXM * GDN_V * es, 24, &q->g_z, NULL) == ACE_OK, "g_z");
    CK(make_fill(dev, (size_t)MAXM * 2 * HV * sizeof(float), 25, &q->g_ab, NULL) == ACE_OK, "g_ab");
    CK(make_fill(dev, (size_t)MAXM * HV * sizeof(float), 26, &q->g_gate, NULL) == ACE_OK, "g_gate");
    CK(make_fill(dev, (size_t)MAXM * HV * sizeof(float), 27, &q->g_beta, NULL) == ACE_OK, "g_beta");
    CK(make_fill(dev, (size_t)GDN_S * HV * GDN_S * sizeof(float), 28, &q->g_state, NULL) == ACE_OK, "g_state");
    CK(make_fill(dev, (size_t)MAXM * GDN_V * es, 29, &q->g_o, NULL) == ACE_OK, "g_o");

    /* QSA */
    CK(make_q8p(dev, QSA_Q, NW, 31, &q->q_wq, &q->q_sq, &tb) == ACE_OK, "q wq");
    q->qsa_bytes += tb;
    CK(make_q8p(dev, QSA_KV, NW, 32, &q->q_wk, &q->q_sk, &tb) == ACE_OK, "q wk");
    q->qsa_bytes += tb;
    CK(make_q8p(dev, QSA_KV, NW, 33, &q->q_wv, &q->q_sv, &tb) == ACE_OK, "q wv");
    q->qsa_bytes += tb;
    CK(make_q8p(dev, NW, QSA_Q, 34, &q->q_wout, &q->q_sout, &tb) == ACE_OK, "q wout");
    q->qsa_bytes += tb;
    CK(make_fill(dev, (size_t)MAXM * QSA_Q * es, 41, &q->q_q, NULL) == ACE_OK, "q_q");
    CK(make_fill(dev, (size_t)MAXM * QSA_KV * es, 42, &q->q_k, NULL) == ACE_OK, "q_k");
    CK(make_fill(dev, (size_t)MAXM * QSA_KV * es, 43, &q->q_v, NULL) == ACE_OK, "q_v");
    CK(make_fill(dev, (size_t)MAXM * QSA_Q * es, 44, &q->q_o, NULL) == ACE_OK, "q_o");
    CK(make_fill(dev, (size_t)MAXM * QD * sizeof(float), 45, &q->q_cos, NULL) == ACE_OK, "cos");
    CK(make_fill(dev, (size_t)MAXM * QD * sizeof(float), 46, &q->q_sin, NULL) == ACE_OK, "sin");
    CK(make_fill(dev, (size_t)CTX * QKVH * QD, 47, &q->kv_kq, NULL) == ACE_OK, "kv_kq");
    CK(make_fill(dev, (size_t)CTX * QKVH * QD, 48, &q->kv_vq, NULL) == ACE_OK, "kv_vq");
    CK(make_fill(dev, (size_t)CTX * QKVH * sizeof(float), 49, &q->kv_ksc, NULL) == ACE_OK, "kv_ksc");
    CK(make_fill(dev, (size_t)CTX * QKVH * sizeof(float), 50, &q->kv_vsc, NULL) == ACE_OK, "kv_vsc");

    /* MoE */
    CK(make_q8p(dev, NEXP, NW, 51, &q->r_w, &q->r_s, &tb) == ACE_OK, "router w");
    CK(make_fill(dev, (size_t)MAXM * NEXP * sizeof(float), 52, &q->r_logits, NULL) == ACE_OK, "logits");
    CK(make_fill(dev, (size_t)MAXM * KTOP * sizeof(int), 53, &q->r_idx, NULL) == ACE_OK, "idx");
    CK(make_fill(dev, (size_t)MAXM * KTOP * sizeof(float), 54, &q->r_wt, NULL) == ACE_OK, "wt");
    {
        int rows = NEXP;
        CK(make_q8p(dev, rows * IFF, NW, 55, &q->ex_gw, &q->ex_gsc, &tb) == ACE_OK, "ex gw");
        q->expert_bytes += tb;
        CK(make_q8p(dev, rows * IFF, NW, 56, &q->ex_uw, &q->ex_usc, &tb) == ACE_OK, "ex uw");
        q->expert_bytes += tb;
        CK(make_q8p(dev, rows * NW, IFF, 57, &q->ex_dw, &q->ex_dsc, &tb) == ACE_OK, "ex dw");
        q->expert_bytes += tb;
    }
    CK(make_fill(dev, (size_t)MAXM * KTOP * IFF * es, 58, &q->mo_act, NULL) == ACE_OK, "mo_act");
    /* 共享专家：gate/up 与 down 各一份权重（真实 checkpoint 里是独立的
     * shared_expert 张量）。这里走 batch GEMV + swiglu，与路由专家解耦，
     * 好处是不必给 gu 的 topk 槽留哨兵、也不用按 token 单独发射。 */
    CK(make_q8p(dev, IFF, NW, 59, &q->sh_wg, &q->sh_sg, &tb) == ACE_OK, "sh wg");
    q->sh_bytes += tb;
    CK(make_q8p(dev, IFF, NW, 68, &q->sh_wu, &q->sh_su, &tb) == ACE_OK, "sh wu");
    q->sh_bytes += tb;
    CK(make_q8p(dev, NW, IFF, 60, &q->sh_wd, &q->sh_sd, &tb) == ACE_OK, "sh wd");
    q->sh_bytes += tb;
    CK(make_fill(dev, (size_t)MAXM * IFF * es, 65, &q->sh_gate, NULL) == ACE_OK, "sh gate");
    CK(make_fill(dev, (size_t)MAXM * IFF * es, 66, &q->sh_up, NULL) == ACE_OK, "sh up");
    CK(make_fill(dev, (size_t)MAXM * IFF * es, 67, &q->sh_act, NULL) == ACE_OK, "sh act");
    /* 一层 MoE 读的字节：top-K 个路由专家 + 1 个共享专家 */
    q->moe_bytes = (size_t)KTOP * q->expert_bytes / (size_t)NEXP + q->sh_bytes;

    /* 每 token 的视图切片：MoE 的 gu/down 仍按单 token 调用，x/idx/wt/act/out
     * 都要落到第 m 个 token 自己的那一块上。 */
    for (int m = 0; m < MAXM; m++) {
        CK(ace_buffer_slice(q->xn, (size_t)m * NW * es, (size_t)NW * es,
                            &q->xn_s[m]) == ACE_OK, "xn slice");
        CK(ace_buffer_slice(q->moe, (size_t)m * NW * es, (size_t)NW * es,
                            &q->moe_s[m]) == ACE_OK, "moe slice");
        CK(ace_buffer_slice(q->mo_act, (size_t)m * KTOP * IFF * es,
                            (size_t)KTOP * IFF * es, &q->act_s[m]) == ACE_OK,
           "act slice");
        CK(ace_buffer_slice(q->r_idx, (size_t)m * KTOP * sizeof(int),
                            (size_t)KTOP * sizeof(int), &q->idx_s[m]) == ACE_OK,
           "idx slice");
        CK(ace_buffer_slice(q->r_wt, (size_t)m * KTOP * sizeof(float),
                            (size_t)KTOP * sizeof(float), &q->wt_s[m]) == ACE_OK,
           "wt slice");
    }

    /* head */
    CK(make_q8p(dev, VOCAB, NW, 61, &q->h_w, &q->h_s, &tb) == ACE_OK, "head w");
    q->head_bytes = tb;
    CK(make_fill(dev, (size_t)MAXM * VOCAB * sizeof(float), 62, &q->h_logits, NULL) == ACE_OK, "h_logits");
    CK(make_fill(dev, (size_t)MAXM * sizeof(int), 63, &q->h_idx, NULL) == ACE_OK, "h_idx");
    CK(make_fill(dev, (size_t)MAXM * sizeof(float), 64, &q->h_wt, NULL) == ACE_OK, "h_wt");

    /* MTP head：eh_proj(2H -> H)、concat 缓冲、草稿 embedding */
    CK(make_q8p(dev, NW, 2 * NW, 71, &q->m_eh_w, &q->m_eh_s, &tb) == ACE_OK, "eh_proj");
    CK(make_fill(dev, (size_t)2 * NW * es, 72, &q->m_cat, NULL) == ACE_OK, "cat");
    CK(ace_buffer_slice(q->m_cat, (size_t)NW * es, (size_t)NW * es, &q->m_cat_hi) == ACE_OK,
       "cat hi");
    CK(make_fill(dev, (size_t)NW * es, 73, &q->m_emb, NULL) == ACE_OK, "emb");

    q->token_bytes = (size_t)(NLAYER - NQSA_LAYER) * q->gdn_bytes +
                     (size_t)NQSA_LAYER * q->qsa_bytes +
                     (size_t)NLAYER * q->moe_bytes + q->head_bytes;
    q->prof = (getenv("QWEN4_MTP_PROFILE") != NULL);
    return 0;
}

/* ---------------------------------------------------------------- */
/* 一层（M 个 token）                                                 */
/* ---------------------------------------------------------------- */
static int mtp_layer(q4m_t* q, int layer, int M) {
    ace_device_t dev = q->dev;
    const ace_dtype_t dt = q->dt;
    const int is_qsa = ((layer % QSA_EVERY) == (QSA_EVERY - 1));
    const size_t es = q->es;

    if (layer == 0) {
        ST(q, S_NORM, ace_llm_rmsnorm(dev, dt, M, NW, 1e-5f, q->x, q->norm_w, q->xn),
           "rmsnorm");
    }

    if (!is_qsa) {
        ST(q, S_PROJ, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->g_wq, q->g_sq, q->g_q,
                                                GDN_QK, NW, M), "gdn q");
        ST(q, S_PROJ, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->g_wk, q->g_sk, q->g_k,
                                                GDN_QK, NW, M), "gdn k");
        ST(q, S_PROJ, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->g_wv, q->g_sv, q->g_v,
                                                GDN_V, NW, M), "gdn v");
        ST(q, S_PROJ, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->g_wab, q->g_sab, q->g_ab,
                                                2 * HV, NW, M), "gdn ab");
        /* gdn_scan：一次推进 M 个 token，等价于顺序 M 次 step（同一 state 递推）。
         * gate/beta 正常来自 ab 的投影，这里直接预置（与 decode 基准同一简化，
         * 该投影仍计入 proj）。 */
        ST(q, S_GDN, ace_builtin_gdn_scan(dev, dt, GDN_S, HK, HV, 0, M,
                                          q->g_q, q->g_k, q->g_v, q->g_gate, q->g_beta,
                                          q->g_state, q->g_o), "gdn scan");
        ST(q, S_PROJ, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->g_o, q->g_wout, q->g_sout,
                                                q->mixer, NW, GDN_V, M), "gdn out");
    } else {
        ST(q, S_PROJ, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->q_wq, q->q_sq, q->q_q,
                                                QSA_Q, NW, M), "qsa q");
        ST(q, S_PROJ, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->q_wk, q->q_sk, q->q_k,
                                                QSA_KV, NW, M), "qsa k");
        ST(q, S_PROJ, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->q_wv, q->q_sv, q->q_v,
                                                QSA_KV, NW, M), "qsa v");
        ST(q, S_ROPEKV, ace_llm_rope(dev, dt, M, QD, 0, q->q_q, q->q_cos, q->q_sin, q->q_q),
           "qsa rope");
        ST(q, S_ROPEKV, ace_llm_kv_quantize(dev, dt, M, QKVH, QD, q->q_k, q->q_v,
                                            q->kv_kq, q->kv_vq, q->kv_ksc, q->kv_vsc),
           "kv quant");
        /* M 个查询打同一个 KV cache（连续位置：cur = N - M + m） */
        ST(q, S_ATTN, ace_builtin_attention(dev, dt, M, CTX, QH, QKVH, QD,
                                            1.0f / sqrtf((float)QD), 1, 0,
                                            q->q_q, q->kv_kq, q->kv_vq, q->kv_ksc,
                                            q->kv_vsc, q->q_o), "qsa attn");
        ST(q, S_PROJ, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->q_o, q->q_wout, q->q_sout,
                                                q->mixer, NW, QSA_Q, M), "qsa out");
    }

    ST(q, S_RESID, ace_llm_resid_rmsnorm(dev, dt, M, NW, 1e-5f, q->x, q->mixer, NULL,
                                         q->norm_w, q->x2, q->xn), "resid1+norm2");

    /* MoE：router 与共享专家按 M 行一次发射；路由专家的 gu/down 每 token 一次
     * （两个 token 选中的专家集合几乎不重叠，合并只会多算）。 */
    ST(q, S_ROUTER, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->r_w,
                                           q->r_s, q->r_logits, NEXP, NW, M), "router");
    ST(q, S_ROUTER, ace_builtin_topk_softmax(dev, M, NEXP, KTOP, 1, q->r_logits, q->r_idx,
                                             q->r_wt), "topk");
    for (int m = 0; m < M; m++) {
        int ak = KTOP, ah = NW, ai = IFF;
        void* args[] = {&ak, &ah, &ai, q->xn_s[m], q->idx_s[m],
                        q->ex_gw, q->ex_gsc, q->ex_uw, q->ex_usc, q->act_s[m]};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
        ST(q, S_MOE, ace_kernel_invoke(dev, _ace_get_ace_llm_moe_gu(), dt,
                                       (size_t)KTOP * IFF, args, sizes, 10), "moe gu");
        void* dargs[] = {&ak, &ah, &ai, q->act_s[m], q->idx_s[m], q->wt_s[m],
                         q->ex_dw, q->ex_dsc, q->moe_s[m]};
        int dsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
        ST(q, S_MOE, ace_kernel_invoke(dev, _ace_get_ace_llm_moe_down(), dt,
                                       (size_t)NW, dargs, dsizes, 9), "moe down");
    }
    ST(q, S_SH, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->sh_wg,
                                       q->sh_sg, q->sh_gate, IFF, NW, M), "sh gate");
    ST(q, S_SH, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->sh_wu,
                                       q->sh_su, q->sh_up, IFF, NW, M), "sh up");
    ST(q, S_SH, ace_llm_swiglu(dev, dt, M * IFF, q->sh_gate, q->sh_up, q->sh_act), "swiglu");
    ST(q, S_SH, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->sh_act, q->sh_wd,
                                       q->sh_sd, q->sh, NW, IFF, M), "sh down");
    ST(q, S_RESID, ace_llm_resid_rmsnorm(dev, dt, M, NW, 1e-5f, q->x2, q->moe, q->sh,
                                         q->norm_w, q->x, q->xn), "resid3+norm");
    return 0;
}

/* 一次前向（M 个 token） */
static int mtp_pass(q4m_t* q, int M) {
    for (int l = 0; l < NLAYER; l++) {
        if (mtp_layer(q, l, M) != 0) return -1;
    }
    ST(q, S_HEAD, ace_builtin_gemv_batch(q->dev, q->dt, ACE_DTYPE_Q8_PACKED, q->xn, q->h_w, q->h_s,
                                            q->h_logits, VOCAB, NW, M), "head");
    ST(q, S_HEAD, ace_builtin_topk_softmax(q->dev, M, VOCAB, 1, 1, q->h_logits, q->h_idx,
                                           q->h_wt), "sample");
    return 0;
}

/* MTP head 的一次前向（一个草稿 token）：
 *   cat = [enorm(emb) ; hnorm(h)]  ->  eh_proj(2H -> H)  ->  一层 QSA  ->  lm head
 * 两段归一化各写 cat 的一半（后半用 ace_buffer_slice 的视图）。 */
static int mtp_draft(q4m_t* q) {
    ace_device_t dev = q->dev;
    const ace_dtype_t dt = q->dt;
    const size_t es = q->es;
    ST(q, S_NORM, ace_llm_rmsnorm(dev, dt, 1, NW, 1e-5f, q->m_emb, q->norm_w, q->m_cat),
       "enorm");
    ST(q, S_NORM, ace_llm_rmsnorm(dev, dt, 1, NW, 1e-5f, q->xn, q->norm_w, q->m_cat_hi),
       "hnorm");
    /* eh_proj 是单行（2H -> H），走单列 GEMV；x 就是 cat 的 2H 连续缓冲 */
    ST(q, S_PROJ, ace_builtin_gemv(dev, dt, ACE_DTYPE_Q8_PACKED, q->m_cat, q->m_eh_w,
                                   q->m_eh_s, q->x, NW, 2 * NW), "eh_proj");
    /* 一层（草稿位置当作 T=1 前向，权重与主模型同形状） */
    if (mtp_layer(q, NLAYER - 1, 1) != 0) return -1;
    ST(q, S_HEAD, ace_builtin_gemv_batch(dev, dt, ACE_DTYPE_Q8_PACKED, q->xn, q->h_w, q->h_s, q->h_logits,
                                            VOCAB, NW, 1), "draft head");
    ST(q, S_HEAD, ace_builtin_topk_softmax(dev, 1, VOCAB, 1, 1, q->h_logits, q->h_idx,
                                           q->h_wt), "draft sample");
    return 0;
}

/* 计时：M 个 token 一次前向的墙钟均值 */
static double mtp_run(q4m_t* q, int M, int iters) {
    if (mtp_pass(q, M) != 0) return -1.0;
    ace_finish(q->dev);
    double t0 = ace_bench_ms();
    for (int it = 0; it < iters; it++) {
        if (mtp_pass(q, M) != 0) return -1.0;
    }
    ace_finish(q->dev);
    return (ace_bench_ms() - t0) / (double)iters;
}

static double mtp_run_draft(q4m_t* q, int iters) {
    if (mtp_draft(q) != 0) return -1.0;
    ace_finish(q->dev);
    double t0 = ace_bench_ms();
    for (int it = 0; it < iters; it++) {
        if (mtp_draft(q) != 0) return -1.0;
    }
    ace_finish(q->dev);
    return (ace_bench_ms() - t0) / (double)iters;
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int iters = (argc > 2) ? atoi(argv[2]) : 5;
    int maxdraft = (argc > 3) ? atoi(argv[3]) : 2;
    if (iters < 1) iters = 1;
    if (maxdraft < 1) maxdraft = 1;
    if (maxdraft > MAXM - 1) maxdraft = MAXM - 1;

    double acc[8];
    int nacc = 0;
    {
        const char* s = getenv("QWEN4_MTP_ACCEPT");
        if (!s) s = "0.4,0.6,0.8,1.0";
        char buf[128];
        size_t n = strlen(s);
        if (n >= sizeof(buf)) n = sizeof(buf) - 1;
        memcpy(buf, s, n);
        buf[n] = '\0';
        for (char* p = strtok(buf, ","); p && nacc < 8; p = strtok(NULL, ",")) {
            double v = atof(p);
            if (v >= 0.0 && v <= 1.0) acc[nacc++] = v;
        }
    }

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
        if (props.type == ACE_DEVICE_CPU) {
            ace_device_release(dev);
            continue;
        }

        printf("\n[MTP] %s %s：48 层（%d GDN + %d QSA）× MoE(%d 专家 top%d, n_ff=%d)\n",
               dn, props.name, NLAYER - NQSA_LAYER, NQSA_LAYER, NEXP, KTOP, IFF);
        q4m_t q;
        if (mtp_init(&q, dev, ACE_DTYPE_FLOAT16) != 0) {
            printf("[MTP] 初始化失败（显存不足？）\n");
            ace_device_release(dev);
            continue;
        }
        const int want_prof = q.prof;
        q.prof = 0;
        ace_stream_t st = NULL;
        if (ace_stream_create(dev, &st) == ACE_OK) ace_set_active_stream(dev, st);

        /* 基线：M=1 的一次前向 */
        double base = mtp_run(&q, 1, iters);
        if (base < 0.0) {
            printf("[MTP] 前向失败\n");
            ace_device_release(dev);
            continue;
        }
        printf("  %-7s 基线（1 token 前向）        %8.3f ms  ->  %7.2f tok/s\n",
               dn, base, 1000.0 / base);

        /* 验证窗口：M = 2 .. 1+maxdraft */
        double pass[MAXM + 1];
        double draft = 0.0;
        memset(pass, 0, sizeof(pass));
        for (int M = 2; M <= 1 + maxdraft; M++) {
            pass[M] = mtp_run(&q, M, iters);
            if (pass[M] < 0.0) {
                printf("  %-7s M=%d 前向失败\n", dn, M);
                continue;
            }
            printf("  %-7s 验证 %d token 一次前向        %8.3f ms  "
                   "（每 token %6.3f ms，单 token 的 %.2fx）\n",
                   dn, M, pass[M], pass[M] / (double)M, pass[M] / base);
        }
        draft = mtp_run_draft(&q, iters);
        if (draft < 0.0) draft = 0.0;
        printf("  %-7s MTP head（一次草稿：enorm/hnorm + eh_proj + 一层 + lm head）"
               " %8.3f ms\n", dn, draft);

        /* 有效吞吐：Ndraft 个草稿里接受 a*Ndraft 个（a 为接受率），
         * 每次窗口 = 一次 M token 验证 + Ndraft 次草稿前向 */
        printf("  -- 有效吞吐（tok/s）--\n");
        printf("     %-8s", "接受率");
        for (int M = 2; M <= 1 + maxdraft; M++) printf("  %d 草稿(%d token)", M - 1, M);
        printf("\n");
        for (int a = 0; a < nacc; a++) {
            printf("     %-8.2f", acc[a]);
            for (int M = 2; M <= 1 + maxdraft; M++) {
                if (pass[M] <= 0.0) { printf("  %14s", "-"); continue; }
                double nd = (double)(M - 1);
                double tokens = 1.0 + acc[a] * nd;
                double t = pass[M] + nd * draft;
                printf("  %14.2f", 1000.0 * tokens / t);
            }
            printf("\n");
        }
        printf("     （基线 %.2f tok/s；盈亏平衡的接受率写在下面）\n", 1000.0 / base);
        for (int M = 2; M <= 1 + maxdraft; M++) {
            if (pass[M] <= 0.0) continue;
            double nd = (double)(M - 1);
            /* 1 + a*nd 个 token 与基线同速时的 a */
            double a_break = ((pass[M] + nd * draft) / base - 1.0) / nd;
            double a_max = 1.0;
            printf("     %d 草稿：拿到基线的 tok/s 需要接受率 >= %.2f"
                   "（理想上限 %.2f tok/s，接受率 %.2f）\n",
                   M - 1, a_break, 1000.0 * (1.0 + a_max * nd) / (pass[M] + nd * draft),
                   a_max);
        }

        printf("  %-7s 每 token 权重 %5.2f GB（head %5.2f GB、MoE 专家 %5.2f GB）\n",
               dn, (double)q.token_bytes / 1e9, (double)q.head_bytes / 1e9,
               (double)q.expert_bytes * (double)NLAYER / 1e9);
        printf("        MoE 的专家字节数随 token 数线性增长（每 token 选 8 个专家），"
               "batch 摊不掉这部分；\n");
        printf("        投影 / head / 共享专家 / router / 残差归一化 / GDN 扫描 / "
               "注意力按 M 行一次发射。\n");

        if (want_prof) {
            ace_set_active_stream(dev, NULL);
            memset(q.ms, 0, sizeof(q.ms));
            q.prof = 1;
            int Mp = (1 + maxdraft <= MAXM) ? 1 + maxdraft : MAXM;
            if (mtp_pass(&q, Mp) == 0) {
                printf("  -- M=%d 逐阶段（每次调用前后同步，仅供定位）--\n", Mp);
                for (int s = 0; s < S_N; s++)
                    printf("     %-10s %8.3f ms\n", S_NAME[s], q.ms[s]);
            }
            q.prof = 0;
        }
        printf("  说明：权重为合成数据；不含 embedding 查表；KV cache 预填一次，"
               "M 个新 token 写第 0..M-1 槽（位置无关，只计量化开销）。\n");
        printf("        草稿数为 %d，即 M 取 2..%d（M = 1 + 草稿数）。\n",
               maxdraft, 1 + maxdraft);
        if (st) {
            ace_set_active_stream(dev, NULL);
            ace_stream_destroy(st);
        }
        ace_device_release(dev);
    }
    return 0;
}
