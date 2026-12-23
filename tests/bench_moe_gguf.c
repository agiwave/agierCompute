/**
 * @file bench_moe_gguf.c
 * @brief 用**真实 GGUF 专家张量**与 Strata 的路由 trace 跑我们的 MoE 段
 *
 * 与 `bench_qwen4_prefill` 的区别只有两处，其余（同一套分组 GEMM 链路、同一组
 * 内核、同一份 tile 机制）完全一样：
 *   1. 专家权重不是合成的，而是从 GGUF 里按 tensor 表逐张 mmap 读出来原样上传
 *      （块布局不改、不 repack、不转格式、不造中间副本）；
 *   2. 路由不是 router GEMM + topk，而是由 `--dump-routing` 的 trace 直接给定
 *      （prefill 没有 trace，用均匀扫描，见下）。
 *
 * 为什么需要它：`bench_qwen4_prefill` 的数字是合成权重 + 合成路由的微基准，不能
 * 和 Strata 的真实模型数字同表。本文件把权重换成真实字节、把 decode 的路由换成
 * Strata 自己跑出来的那份，才谈得上"同一份工况"。
 *
 * 两种工况：
 *   prefill  M 行激活（默认 1044，与 Strata 在同 prompt 上的 prefill 计数一致），
 *            每层把 256 个专家各读一遍（M*KTOP/NEXP ≈ 32 行/专家，与真实路由的
 *            字节数、聚合形状相同）；
 *   decode   T=1，逐个 routing 位置、逐层按 trace 给的 8 个专家跑一遍，报每个
 *            位置的墙钟与 GB/s。
 *
 * Usage: bench_moe_gguf [device] [prefill|decode|both] [M]
 *   device  HIP / CUDA / …（默认第一个非 CPU 设备）
 *   M       prefill 的 token 数（默认 1044；<64 视为默认）
 *
 * 环境变量（都必填，没有默认路径）：
 *   MOE_GGUF    真实权重 GGUF 的路径（只读 mmap）
 *   MOE_ROUTING routing_positions.txt（parse_routing.py 的产物；decode 用）
 *   MOE_TM      tile 行数（默认 16）
 *   MOE_ITERS   prefill 重复次数（默认 3，报中位）
 *
 * 口径（写进 docs/KERNEL_BENCH.md §9.13，表格必须带这些限定）：
 *   - 只算 MoE 段（route/tile_alloc/gather/actq/GU/down/combine），不含注意力、
 *     投影、LM head、PLE、分词；"折算 tok/s" = M / MoE 段墙钟，**不是**端到端。
 *   - 专家权重全驻留显存（与 Strata 那次满驻留的 18.77 GiB arena 同量级），
 *     上传时间不计入。
 *   - decode 走的是同一条 tile 分组 GEMM；引擎在 T=1 时另有一条 Q8_PACKED 的
 *     GEMV 快路径，那条要先把 K 块转成 int8 打包布局（本轮禁止 repack），所以
 *     不在这张表里。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace.h"
#include "ace_llm.h"
#include "../src/core/engine_moe_internal.h"
#include "ace_runtime.h"
#include "lib/ace_bench.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/* 模型几何（与 bench_qwen4_prefill 一致，取自 GGUF 的元数据）：
 * n_embd 2048、40 层、256 专家 top8、专家中间维 512。 */
#define NW 2048
#define NLAYER 40
#define NEXP 256
#define KTOP 8
#define IFF 512
#define MAXPOS 128        /* routing 位置上限（本轮 trace 是 68 个） */

/* ---------------------------------------------------------------- */
/* GGUF：只读表头 + mmap 张量区                                       */
/* ---------------------------------------------------------------- */

typedef struct {
    char name[96];
    unsigned type;            /* ggml 张量类型 */
    unsigned long long off;   /* 相对张量数据区起点的字节偏移 */
    unsigned long long nbytes;
    unsigned long long per_expert;   /* 单个专家的字节数（ne2 = 256 时的 1/256） */
    int layer;
    int seg;                  /* 0 = gate, 1 = up, 2 = down, -1 = 不是路由专家 */
} gtensor_t;

static gtensor_t g_t[1200];
static int g_nt = 0;
static size_t g_data_start = 0;
static const unsigned char* g_map = NULL;
static size_t g_map_bytes = 0;

/* 一个块（256 个值）的字节数，只列本模型用到的四种。 */
static size_t ggml_blk_bytes(unsigned type) {
    switch (type) {
        case 12: return 144;   /* Q4_K */
        case 13: return 176;   /* Q5_K */
        case 14: return 210;   /* Q6_K */
        case 23: return 136;   /* IQ4_XS */
        default: return 0;
    }
}

static const char* ggml_type_name(unsigned t) {
    switch (t) {
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 23: return "IQ4_XS";
        default: return "?";
    }
}

static ace_dtype_t ggml_to_ace(unsigned t) {
    switch (t) {
        case 12: return ACE_DTYPE_Q4_K;
        case 13: return ACE_DTYPE_Q5_K;
        case 14: return ACE_DTYPE_Q6_K;
        case 23: return ACE_DTYPE_IQ4_XS;
        default: return ACE_DTYPE_FLOAT32;   /* 调用方先判 0 字节再报错 */
    }
}

static const char* ace_fmt_name(ace_dtype_t f) {
    switch (f) {
        case ACE_DTYPE_Q4_K: return "Q4_K";
        case ACE_DTYPE_Q5_K: return "Q5_K";
        case ACE_DTYPE_Q6_K: return "Q6_K";
        case ACE_DTYPE_IQ4_XS: return "IQ4XS";
        default: return "?";
    }
}

typedef struct {
    const unsigned char* p;
    size_t n;
    size_t at;
} rd_t;

static int rd_need(rd_t* r, size_t k) { return r->at + k <= r->n; }

static int rd_u32(rd_t* r, unsigned* v) {
    if (!rd_need(r, 4)) return -1;
    memcpy(v, r->p + r->at, 4);
    r->at += 4;
    return 0;
}

static int rd_u64(rd_t* r, unsigned long long* v) {
    if (!rd_need(r, 8)) return -1;
    memcpy(v, r->p + r->at, 8);
    r->at += 8;
    return 0;
}

static int rd_str(rd_t* r, char* out, size_t cap) {
    unsigned long long n = 0;
    if (rd_u64(r, &n) != 0 || !rd_need(r, (size_t)n)) return -1;
    const size_t c = (n < cap - 1) ? (size_t)n : cap - 1;
    memcpy(out, r->p + r->at, c);
    out[c] = 0;
    r->at += (size_t)n;
    return 0;
}

/* 跳过一个 GGUF 元数据值（类型号同 GGUF 规范）。 */
static int rd_value(rd_t* r, unsigned type) {
    switch (type) {
        case 0: case 1: case 7: r->at += 1; return rd_need(r, 0) ? 0 : -1;
        case 2: case 3: r->at += 2; return rd_need(r, 0) ? 0 : -1;
        case 4: case 5: case 6: r->at += 4; return rd_need(r, 0) ? 0 : -1;
        case 10: case 11: case 12: r->at += 8; return rd_need(r, 0) ? 0 : -1;
        case 8: {
            char tmp[256];
            return rd_str(r, tmp, sizeof(tmp));
        }
        case 9: {
            unsigned at = 0;
            unsigned long long n = 0;
            if (rd_u32(r, &at) != 0 || rd_u64(r, &n) != 0) return -1;
            for (unsigned long long i = 0; i < n; i++)
                if (rd_value(r, at) != 0) return -1;
            return 0;
        }
        default: return -1;
    }
}

/* 只读映射整个 GGUF。POSIX 走 mmap（页面直接交给 ace_buffer_write，不造副本）；
 * Windows 没有 mmap，退回一次 read（字节相同，只是多一份页缓存副本）。 */
static int map_ro(const char* path, const unsigned char** out, size_t* out_bytes) {
#if defined(_WIN32)
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    const long n = ftell(f);
    rewind(f);
    if (n <= 0) {
        fclose(f);
        return -1;
    }
    unsigned char* buf = (unsigned char*)malloc((size_t)n);
    if (!buf) {
        fclose(f);
        return -1;
    }
    const size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) {
        free(buf);
        return -1;
    }
    *out = buf;
    *out_bytes = (size_t)n;
    return 0;
#else
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -1;
    }
    void* m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -1;
    *out = (const unsigned char*)m;
    *out_bytes = (size_t)st.st_size;
    return 0;
#endif
}

static int gguf_open(const char* path) {
    if (map_ro(path, &g_map, &g_map_bytes) != 0) {
        printf("[MOE] 打不开或映射不了 %s\n", path);
        return -1;
    }

    rd_t r = {g_map, g_map_bytes, 0};
    char magic[4];
    if (!rd_need(&r, 4)) return -1;
    memcpy(magic, r.p, 4);
    r.at += 4;
    if (memcmp(magic, "GGUF", 4) != 0) {
        printf("[MOE] 不是 GGUF\n");
        return -1;
    }
    unsigned ver = 0;
    unsigned long long nt = 0, nkv = 0;
    if (rd_u32(&r, &ver) != 0 || rd_u64(&r, &nt) != 0 || rd_u64(&r, &nkv) != 0) return -1;
    for (unsigned long long i = 0; i < nkv; i++) {
        char key[256];
        unsigned type = 0;
        if (rd_str(&r, key, sizeof(key)) != 0 || rd_u32(&r, &type) != 0 ||
            rd_value(&r, type) != 0)
            return -1;
    }
    for (unsigned long long i = 0; i < nt && g_nt < (int)(sizeof(g_t) / sizeof(g_t[0])); i++) {
        gtensor_t t;
        memset(&t, 0, sizeof(t));
        unsigned nd = 0;
        unsigned long long dims[4] = {0, 0, 0, 0};
        if (rd_str(&r, t.name, sizeof(t.name)) != 0 || rd_u32(&r, &nd) != 0) return -1;
        if (nd < 1 || nd > 4) return -1;
        for (unsigned d = 0; d < nd; d++)
            if (rd_u64(&r, &dims[d]) != 0) return -1;
        if (rd_u32(&r, &t.type) != 0 || rd_u64(&r, &t.off) != 0) return -1;
        t.layer = -1;
        t.seg = -1;
        /* 只认路由专家张量：blk.N.ffn_{gate,up,down}_exps.weight（3 维 [K,N,E]） */
        int blk = -1;
        char kind[32];
        if (sscanf(t.name, "blk.%d.ffn_%31[^_]_exps.weight", &blk, kind) == 2 && blk >= 0 &&
            blk < NLAYER && nd == 3) {
            const size_t blk_b = ggml_blk_bytes(t.type);
            if (blk_b == 0 || (dims[0] % 256) != 0) {
                printf("[MOE] %s：类型 %u 或 K=%llu 不是 256 的倍数，本工具不认\n", t.name, t.type,
                       (unsigned long long)dims[0]);
                return -1;
            }
            const unsigned long long row_bytes = (dims[0] / 256) * blk_b;
            t.per_expert = row_bytes * dims[1];
            t.nbytes = t.per_expert * dims[2];
            t.layer = blk;
            t.seg = (strcmp(kind, "gate") == 0) ? 0 : (strcmp(kind, "up") == 0) ? 1 : 2;
        }
        g_t[g_nt++] = t;
    }
    /* 张量数据区起点：表头之后按 32 字节对齐（GGUF 规范） */
    g_data_start = (r.at + 31) / 32 * 32;
    return 0;
}

static const gtensor_t* gguf_find(int layer, int seg) {
    for (int i = 0; i < g_nt; i++)
        if (g_t[i].layer == layer && g_t[i].seg == seg) return &g_t[i];
    return NULL;
}

/* ---------------------------------------------------------------- */
/* routing trace                                                     */
/* ---------------------------------------------------------------- */

static int g_npos = 0;
static int g_route[MAXPOS][NLAYER][KTOP];

static int routing_open(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) {
        printf("[MOE] 打不开 %s\n", path);
        return -1;
    }
    int p = 0, l = -1;
    int v[KTOP];
    while (fscanf(f, "%d %d", &p, &l) == 2) {
        if (p < 0 || p >= MAXPOS || l < 0 || l >= NLAYER) {
            printf("[MOE] routing 越界：位置 %d 层 %d\n", p, l);
            fclose(f);
            return -1;
        }
        for (int i = 0; i < KTOP; i++) {
            if (fscanf(f, "%d", &v[i]) != 1) {
                printf("[MOE] routing 第 %d 行不足 %d 个专家\n", p, KTOP);
                fclose(f);
                return -1;
            }
            if (v[i] < 0 || v[i] >= NEXP) {
                printf("[MOE] routing 专家号越界：%d\n", v[i]);
                fclose(f);
                return -1;
            }
            g_route[p][l][i] = v[i];
        }
        if (p + 1 > g_npos) g_npos = p + 1;
    }
    fclose(f);
    if (g_npos == 0) {
        printf("[MOE] %s 里没有记录\n", path);
        return -1;
    }
    return 0;
}

/* ---------------------------------------------------------------- */
/* MoE 段                                                            */
/* ---------------------------------------------------------------- */

typedef struct {
    int M;
    int TM;
    int cap;
    ace_buffer_t w[NLAYER][3];      /* 真实 GGUF 专家张量（每层 gate/up/down 各一份） */
    ace_dtype_t f[NLAYER][3];
    size_t wb[NLAYER][3];           /* 每张张量的物理字节 */
    size_t wb_layer[NLAYER];        /* 一层三个张量之和 */
    size_t wb_expert[NLAYER];       /* 一层里单个专家三个矩阵之和 */
    size_t wb_all;

    /* 激活与分组 GEMM 工作区（与 bench_qwen4_prefill 同形） */
    ace_buffer_t x, out, idx, wt, idxpos;
    ace_buffer_t off, slot, te, tr, nt;
    ace_buffer_t sx, sw, sxq, sxsc, sq, ssc, sg, su, sa, sy;

    long gu_fused_kind;
} moe_t;

static int moe_alloc(moe_t* q, ace_device_t dev, int M) {
    memset(q, 0, sizeof(*q));
    q->M = M;
    /* tile 行数必须与内核的 128 行形态一致：GU 段与 down 段共用同一份 tile 列表，
     * GU 那边会把 TM<128 的列表按 128 行重排（engine_moe.c:157），down 段若仍按
     * 16 行理解同一份列表，就只会算每个 128 行 tile 的头 16 行——输出里 15/16 的
     * 行根本没算（实测：两次运行的输出有 51% 元素不同、出现 inf）。所以这里固定
     * 128，两段同几何。 */
    q->TM = 128;
    {
        const char* e = getenv("MOE_TM");
        if (e && atoi(e) > 0) q->TM = atoi(e);
    }
    const int TK = M * KTOP;
    q->cap = NEXP + (TK + q->TM - 1) / q->TM + 4;
    /* MOE_CAP 覆盖 tile 列表容量（只给 A/B 用）：grid.x 随 cap 走，所以这个旋钮能
     * 单独放大/缩小"死 block"的数量，而权重、路由、tile 内容都不变。 */
    {
        const char* cv = getenv("MOE_CAP");
        if (cv && atoi(cv) > 0) q->cap = atoi(cv);
    }

    /* 激活：有限值，避免 NaN 把 int8 量化打成全 0 */
    {
        const size_t n = (size_t)M * NW;
        unsigned short* h = (unsigned short*)malloc(n * 2);
        if (!h) return -1;
        unsigned int r = 0x9e3779b9u;
        for (size_t i = 0; i < n; i++) {
            r = r * 1664525u + 1013904223u;
            h[i] = (unsigned short)(0x3800u + ((r >> 16) & 0x3FFu));   /* 0.5 ~ 1.5 */
        }
        if (ace_buffer_alloc(dev, n * 2, &q->x) != ACE_OK ||
            ace_buffer_write(q->x, h, n * 2) != ACE_OK) {
            free(h);
            return -1;
        }
        free(h);
        if (ace_buffer_alloc(dev, n * 2, &q->out) != ACE_OK) return -1;
    }
    if (ace_buffer_alloc(dev, (size_t)TK * sizeof(int), &q->idx) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * sizeof(float), &q->wt) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)NLAYER * KTOP * sizeof(int), &q->idxpos) != ACE_OK)
        return -1;
    if (ace_buffer_alloc(dev, (size_t)(NEXP + 1) * sizeof(int), &q->off) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * sizeof(int), &q->slot) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)q->cap * sizeof(int), &q->te) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)q->cap * sizeof(int), &q->tr) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, sizeof(int), &q->nt) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * NW * 2, &q->sx) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * sizeof(float), &q->sw) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * NW, &q->sxq) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * (NW / 32) * sizeof(float), &q->sxsc) != ACE_OK)
        return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * IFF, &q->sq) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * (IFF / 32) * sizeof(float), &q->ssc) != ACE_OK)
        return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * IFF * 2, &q->sg) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * IFF * 2, &q->su) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * IFF * 2, &q->sa) != ACE_OK) return -1;
    if (ace_buffer_alloc(dev, (size_t)TK * NW * 2, &q->sy) != ACE_OK) return -1;
    return 0;
}

/* 把 120 个张量原样搬到显存：读的是 mmap 的页，不经过任何中间副本。 */
static int moe_upload(moe_t* q, ace_device_t dev) {
    for (int l = 0; l < NLAYER; l++) {
        for (int s = 0; s < 3; s++) {
            const gtensor_t* t = gguf_find(l, s);
            if (!t) {
                printf("[MOE] GGUF 里没有 blk.%d 的第 %d 个专家张量\n", l, s);
                return -1;
            }
            q->f[l][s] = ggml_to_ace(t->type);
            q->wb[l][s] = (size_t)t->nbytes;
            if (ace_buffer_alloc(dev, (size_t)t->nbytes, &q->w[l][s]) != ACE_OK ||
                ace_buffer_write(q->w[l][s], g_map + g_data_start + t->off, (size_t)t->nbytes) !=
                    ACE_OK) {
                printf("[MOE] 上传 blk.%d 第 %d 段失败（%.1f MB）\n", l, s,
                       (double)t->nbytes / 1e6);
                return -1;
            }
            q->wb_layer[l] += (size_t)t->nbytes;
            q->wb_expert[l] += (size_t)t->per_expert;
            q->wb_all += (size_t)t->nbytes;
        }
    }
    return 0;
}

/* 一层 MoE 段：与真实引擎同一条链（route -> tile_alloc -> gather -> actq ->
 * GU -> down -> combine），只有路由来源不同。 */
static ace_error_t moe_layer(moe_t* q, ace_device_t dev, ace_dtype_t dt, int layer,
                             ace_buffer_t idx, int M) {
    const int TK = M * KTOP;
    ace_error_t rc;
    rc = ace_builtin_moe_route(dev, M, KTOP, NEXP, idx, q->off, q->slot);
    if (rc != ACE_OK) return rc;
    rc = ace_builtin_moe_tile_alloc(dev, NEXP, q->TM, q->off, q->te, q->tr, q->nt);
    if (rc != ACE_OK) return rc;
    rc = ace_builtin_moe_gather(dev, dt, M, KTOP, NW, q->x, q->slot, q->wt, q->sx, q->sw);
    if (rc != ACE_OK) return rc;
    rc = ace_llm_quantize_q8(dev, dt, TK, NW, q->sx, q->sxq, q->sxsc);
    if (rc != ACE_OK) return rc;
    int fused = 0;
    rc = ace_moe_gu_stage(dev, dt, q->f[layer][0], TK, NEXP, IFF, NW, q->TM, q->cap, q->te,
                          q->tr, q->off, q->nt, q->sxq, q->sxsc, q->w[layer][0], NULL,
                          q->w[layer][1], NULL, q->sq, q->ssc, &fused);
    if (rc != ACE_OK) return rc;
    q->gu_fused_kind = fused;
    if (q->f[layer][2] == ACE_DTYPE_Q4_K) {
        rc = ace_moe_down_stage(dev, dt, q->f[layer][2], TK, NEXP, NW, IFF, q->TM, q->cap, q->te,
                                q->tr, q->off, q->nt, q->sq, q->ssc, q->w[layer][2], NULL, q->sy);
    } else {
        rc = ace_builtin_moe_gemm(dev, dt, q->f[layer][2], ACE_ACT_FMT_INT8, NEXP, NW, IFF,
                                  q->TM, q->cap, q->te, q->tr, q->off, q->nt, q->sq, q->ssc,
                                  q->w[layer][2], NULL, q->sy);
    }
    if (rc != ACE_OK) return rc;
    return ace_builtin_moe_combine(dev, dt, M, KTOP, NW, q->sy, q->slot, q->wt, q->out);
}

static size_t moe_bytes_for(const moe_t* q, int active) {
    /* active 个专家被读到；每个专家三个矩阵整份读（分组 GEMM 按输出行整块取）。 */
    size_t b = 0;
    for (int l = 0; l < NLAYER; l++) b += q->wb_expert[l] * (size_t)active;
    return b;
}

/* 输出指纹：把 out（M x NW，F16）读回来做 FNV-1a 64。改了内核路径之后逐字节
 * 比对这一个数就够了（输入是固定种子，路由固定，权重是真实字节）。 */
static int snap_out(moe_t* q, int M, unsigned char* dst) {
    return (ace_buffer_read(q->out, dst, (size_t)M * NW * 2) == ACE_OK) ? 0 : -1;
}

static int bitwise_same(const unsigned char* a, const unsigned char* b, size_t n) {
    return memcmp(a, b, n) == 0;
}

static unsigned long long moe_out_hash(moe_t* q, int M) {
    const size_t bytes = (size_t)M * NW * 2;
    unsigned char* h = (unsigned char*)malloc(bytes);
    if (!h) return 0;
    if (ace_buffer_read(q->out, h, bytes) != ACE_OK) {
        free(h);
        return 0;
    }
    /* MOE_DUMP_OUT：把 out 原样写盘，供两次运行/两个构建逐字节比 */
    const char* dp = getenv("MOE_DUMP_OUT");
    if (dp && dp[0]) {
        FILE* f = fopen(dp, "wb");
        if (f) {
            fwrite(h, 1, bytes, f);
            fclose(f);
        }
    }
    unsigned long long x = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; i++) {
        x ^= h[i];
        x *= 1099511628211ull;
    }
    free(h);
    return x;
}

/* 一整个 prefill 前向（40 层），不含同步与计时 */
static int prefill_pass(moe_t* q, ace_device_t dev, ace_dtype_t dt, int M) {
    for (int l = 0; l < NLAYER; l++) {
        ace_error_t rc = moe_layer(q, dev, dt, l, q->idx, M);
        if (rc != ACE_OK) {
            printf("[MOE] prefill 第 %d 层失败：%s\n", l, ace_error_string(rc));
            return -1;
        }
    }
    return 0;
}

/* 一次 decode sweep：逐位置、逐层按 trace。snap 非空时顺便把每个位置的 out
 * （M=1 行）拍下来，供自校验逐位比对。 */
static int decode_sweep(moe_t* q, ace_device_t dev, ace_dtype_t dt, double* ms_out,
                        unsigned char* snap) {
    const size_t row = (size_t)NW * 2;
    for (int p = 0; p < g_npos; p++) {
        if (ace_buffer_write(q->idxpos, g_route[p], (size_t)NLAYER * KTOP * sizeof(int)) != ACE_OK) {
            printf("[MOE] 上传位置 %d 的路由失败\n", p);
            return -1;
        }
        ace_finish(dev);
        const double t0 = ace_bench_ms();
        for (int l = 0; l < NLAYER; l++) {
            ace_buffer_t idx = NULL;
            ace_error_t rc =
                ace_buffer_slice(q->idxpos, (size_t)l * KTOP * sizeof(int),
                                 (size_t)KTOP * sizeof(int), &idx);
            if (rc == ACE_OK) rc = moe_layer(q, dev, dt, l, idx, 1);
            if (rc != ACE_OK) {
                printf("[MOE] decode 位置 %d 第 %d 层失败：%s\n", p, l, ace_error_string(rc));
                return -1;
            }
        }
        ace_finish(dev);
        const double t = ace_bench_ms() - t0;
        if (ms_out) ms_out[p] = t;
        if (snap && snap_out(q, 1, snap + (size_t)p * row) != 0) return -1;
    }
    return 0;
}

/* 常设护栏：会印性能数字的测具，跑之前先同构建连跑两次，输出必须逐位相同。
 * 不同就报错退出、一个数字都不印（`bench` 静默 repack、测具 tile 几何不一致
 * 这两类问题都是靠“先比输出”才暴露的）。 */
#define MOE_SELFCHECK_FAIL()                                                     \
    do {                                                                         \
        printf("[MOE] 自校验失败：同构建两次运行输出不逐位相同，拒绝印任何性能数字。\n"); \
        printf("[MOE] 先查测具的 tile 几何/工作区是否自洽，不要把这次的数当结论。\n");   \
        return -1;                                                               \
    } while (0)

/* prefill：均匀扫描（每层 256 个专家各 M*KTOP/NEXP 行），与真实路由同字节同形状。 */
static int run_prefill(moe_t* q, ace_device_t dev, ace_dtype_t dt, int iters) {
    const int M = q->M;
    const int TK = M * KTOP;
    int* idx = (int*)malloc((size_t)TK * sizeof(int));
    float* wt = (float*)malloc((size_t)TK * sizeof(float));
    if (!idx || !wt) return -1;
    for (int i = 0; i < TK; i++) {
        idx[i] = i % NEXP;      /* 均匀：每个专家 ⌊M*KTOP/NEXP⌋ 行 */
        wt[i] = 1.0f / (float)KTOP;
    }
    if (ace_buffer_write(q->idx, idx, (size_t)TK * sizeof(int)) != ACE_OK ||
        ace_buffer_write(q->wt, wt, (size_t)TK * sizeof(float)) != ACE_OK) {
        free(idx);
        free(wt);
        return -1;
    }
    free(idx);
    free(wt);

    /* 每个专家分到多少行（决定 tile 数，进而决定权重被读几遍）。均匀扫描下是
     * 确定的：⌊TK/256⌋ 或 +1。真实路由拿不到（Strata 只导 decode），所以这里
     * 印的是本段实际用的分布，不是猜的。 */
    {
        int cnt[NEXP];
        memset(cnt, 0, sizeof(cnt));
        for (int i = 0; i < TK; i++) cnt[i % NEXP]++;
        int mn = cnt[0], mx = cnt[0];
        double sum = 0;
        for (int e = 0; e < NEXP; e++) {
            if (cnt[e] < mn) mn = cnt[e];
            if (cnt[e] > mx) mx = cnt[e];
            sum += cnt[e];
        }
        printf("           每专家行数：min %d  均值 %.1f  max %d（%d 行 slot / %d 专家）；"
               "按 128 行 tile 重排后每专家 %d 个 tile\n",
               mn, sum / NEXP, mx, TK, NEXP, (mx + 127) / 128);
    }

    /* 自校验：同构建连跑两次，输出逐位相同才允许印数 */
    {
        const size_t nb = (size_t)M * NW * 2;
        unsigned char* a = (unsigned char*)malloc(nb);
        unsigned char* b = (unsigned char*)malloc(nb);
        if (!a || !b) {
            free(a);
            free(b);
            return -1;
        }
        if (prefill_pass(q, dev, dt, M) != 0 || snap_out(q, M, a) != 0 ||
            prefill_pass(q, dev, dt, M) != 0 || snap_out(q, M, b) != 0) {
            free(a);
            free(b);
            return -1;
        }
        const int same = bitwise_same(a, b, nb);
        free(a);
        free(b);
        if (!same) MOE_SELFCHECK_FAIL();
        printf("           自校验：两次前向输出逐位相同（%zu 字节）\n", nb);
    }

    /* 预热一次，再计时；报中位 */
    double best[16];
    double ms_best = 1e30;
    for (int it = 0; it < iters + 1; it++) {
        ace_finish(dev);
        const double t0 = ace_bench_ms();
        if (prefill_pass(q, dev, dt, M) != 0) return -1;
        ace_finish(dev);
        const double ms = ace_bench_ms() - t0;
        if (it > 0) {
            if (it - 1 < 16) best[it - 1] = ms;
            if (ms < ms_best) ms_best = ms;
        }
    }
    const int n = (iters < 16) ? iters : 16;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (best[j] < best[i]) {
                const double t = best[i];
                best[i] = best[j];
                best[j] = t;
            }
    const double min_ms = best[0];
    const double med_ms = best[n / 2];
    const size_t bytes = moe_bytes_for(q, NEXP);   /* 全专家都被读到 */
    printf("  prefill  M=%d（%d 行 slot）  40 层 MoE 段  %8.1f ms（中位，n=%d，最小 %.1f）"
           "  -> %7.2f tok/s 折算\n",
           M, TK, med_ms, n, min_ms, 1000.0 * (double)M / med_ms);
    printf("           物理权重字节 %.3f GB  ->  %.1f GB/s（中位）\n",
           (double)bytes / 1e9, (double)bytes / 1e9 / (med_ms / 1000.0));
    printf("           输出指纹 %016llx（M x NW 的 F16，FNV-1a 64）\n", moe_out_hash(q, M));
    return 0;
}

/* decode：T=1，逐位置、逐层按 trace 的 8 个专家。 */
static int run_decode(moe_t* q, ace_device_t dev, ace_dtype_t dt, int iters) {
    const int M = 1;
    const size_t bytes = moe_bytes_for(q, KTOP);
    double* ms = (double*)malloc(sizeof(double) * (size_t)g_npos);
    if (!ms) return -1;

    printf("  decode   逐位置：T=1，%d 个位置 x 40 层，每层 8 个专家（trace 给定）\n", g_npos);
    /* 真实路由的偏斜：把 68 个位置的 8 个专家摊到 256 个专家上，看每层每专家
     * 拿到多少个 token。strata 那份 trace 的实际分布，不是估算。 */
    {
        int all[256];
        int tot = 0;
        memset(all, 0, sizeof(all));
        for (int l = 0; l < NLAYER; l++) {
            int cnt[256];
            memset(cnt, 0, sizeof(cnt));
            for (int p = 0; p < g_npos; p++)
                for (int i = 0; i < KTOP; i++) cnt[g_route[p][l][i]]++;
            for (int e = 0; e < 256; e++) all[e] += cnt[e];
            tot += g_npos * KTOP;
        }
        int mn = all[0], mx = all[0];
        double sum = 0;
        int used = 0;
        for (int e = 0; e < 256; e++) {
            if (all[e] < mn) mn = all[e];
            if (all[e] > mx) mx = all[e];
            sum += all[e];
            if (all[e]) used++;
        }
        printf("           真实路由的偏斜（40 层合计）：每专家 min %d  均值 %.2f  max %d，"
               "用到 %d/256；折算到每层每专家 %.2f 个 token\n",
               mn, sum / 256.0, mx, used, (double)tot / (double)NLAYER / 256.0);
    }
    printf("           字节口径 = 8 个专家 x gate/up/down 三个矩阵整份（算 512/2048 个输出行\n"
           "           必须读完整份权重，与 token 数无关）\n");
    printf("           %4s %10s %10s %10s\n", "位置", "ms", "GB", "GB/s");
    /* 自校验：两次 sweep 的输出逐位相同才允许印数 */
    {
        const size_t row = (size_t)NW * 2, nb = row * (size_t)g_npos;
        unsigned char* a = (unsigned char*)malloc(nb);
        unsigned char* b = (unsigned char*)malloc(nb);
        if (!a || !b) {
            free(a);
            free(b);
            free(ms);
            return -1;
        }
        if (decode_sweep(q, dev, dt, NULL, a) != 0 || decode_sweep(q, dev, dt, NULL, b) != 0) {
            free(a);
            free(b);
            free(ms);
            return -1;
        }
        const int same = bitwise_same(a, b, nb);
        free(a);
        free(b);
        if (!same) {
            free(ms);
            MOE_SELFCHECK_FAIL();
        }
        printf("           自校验：两次 sweep 输出逐位相同（%zu 字节/位置，%d 个位置）\n", row,
               g_npos);
    }
    (void)iters;

    double total = 0.0;
    if (decode_sweep(q, dev, dt, ms, NULL) != 0) {
        free(ms);
        return -1;
    }
    for (int p = 0; p < g_npos; p++) {
        total += ms[p];
        if (p < 8 || p == g_npos - 1) {
            printf("           %4d %10.3f %10.4f %10.1f\n", p, ms[p], (double)bytes / 1e9,
                   (double)bytes / 1e9 / (ms[p] / 1000.0));
        } else if (p == 8) {
            printf("           ...（其余略）\n");
        }
    }
    double* sorted = (double*)malloc(sizeof(double) * (size_t)g_npos);
    if (!sorted) {
        free(ms);
        return -1;
    }
    memcpy(sorted, ms, sizeof(double) * (size_t)g_npos);
    for (int i = 0; i < g_npos; i++)
        for (int j = i + 1; j < g_npos; j++)
            if (sorted[j] < sorted[i]) {
                const double t = sorted[i];
                sorted[i] = sorted[j];
                sorted[j] = t;
            }
    const double med = sorted[g_npos / 2];
    printf("           合计 %d 个位置 %8.1f ms（平均 %.3f ms/位置，中位 %.3f）  -> %6.2f tok/s"
           " 折算\n",
           g_npos, total, total / (double)g_npos, med, 1000.0 * (double)g_npos / total);
    printf("           物理权重字节 %.4f GB/位置（8 个专家 x 3 个矩阵 x 40 层）  ->  %.1f GB/s"
           "（中位 %.3f ms）\n",
           (double)bytes / 1e9, (double)bytes / 1e9 / (med / 1000.0), med);
    printf("           注意：这是**同一条分组 GEMM（prefill 形状）在 T=1 的代价**——GU 内核的\n"
           "           寄存器 tile 是 4 个权重行 x 16 个激活行，1 行有效等于 16 倍空转；\n"
           "           引擎真正的 T=1 分派（ace_llm_moe_decode_i8）只吃 Q8_PACKED，要先 repack。\n");
    (void)M;
    free(sorted);
    free(ms);
    return 0;
}

int main(int argc, char** argv) {
    const char* dev_filter = (argc > 1) ? argv[1] : NULL;
    const char* mode = (argc > 2) ? argv[2] : "both";
    int M = (argc > 3) ? atoi(argv[3]) : 1044;
    if (M < 64) M = 1044;
    int iters = 3;
    {
        const char* e = getenv("MOE_ITERS");
        if (e && atoi(e) > 0) iters = atoi(e);
    }
    const char* gpath = getenv("MOE_GGUF");
    if (!gpath || !gpath[0]) {
        printf("[MOE] 需要 MOE_GGUF=<GGUF 路径>（只读 mmap 真实专家张量）\n");
        return 2;
    }
    if (gguf_open(gpath) != 0) return 2;

    /* 张量表：先印出来，证明用的是真实分布，不是估算 */
    {
        int cnt[32];
        size_t byt[32];
        memset(cnt, 0, sizeof(cnt));
        memset(byt, 0, sizeof(byt));
        int found = 0;
        size_t all = 0;
        for (int i = 0; i < g_nt; i++) {
            if (g_t[i].layer < 0) continue;
            cnt[g_t[i].type & 31]++;
            byt[g_t[i].type & 31] += (size_t)g_t[i].nbytes;
            all += (size_t)g_t[i].nbytes;
            found++;
        }
        printf("[MOE] %s\n", gpath);
        printf("[MOE] 路由专家张量 %d 个（%d 个非专家张量忽略），张量数据区起点 %zu\n", found,
               g_nt - found, g_data_start);
        for (int t = 0; t < 32; t++) {
            if (!cnt[t]) continue;
            printf("[MOE]   %-7s %3d 个  %.3f GB\n", ggml_type_name((unsigned)t), cnt[t],
                   (double)byt[t] / 1e9);
        }
        printf("[MOE] 合计 %.3f GB（物理字节，与文件里的一致）\n", (double)all / 1e9);
    }

    const int want_decode = (strcmp(mode, "decode") == 0 || strcmp(mode, "both") == 0);
    if (want_decode) {
        const char* rpath = getenv("MOE_ROUTING");
        if (!rpath || !rpath[0]) {
            printf("[MOE] decode 需要 MOE_ROUTING=routing_positions.txt\n");
            return 2;
        }
        if (routing_open(rpath) != 0) return 2;
        printf("[MOE] %s：%d 个位置，k=%d\n", rpath, g_npos, KTOP);
    }

    int count = 0;
    ace_device_count(ACE_DEVICE_ALL, &count);
    int rc = 2;
    for (int i = 0; i < count; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        ace_device_props_t props;
        ace_device_props(dev, &props);
        const char* dn = (props.type == ACE_DEVICE_CUDA)   ? "CUDA"
                         : (props.type == ACE_DEVICE_OPENCL) ? "OPENCL"
                         : (props.type == ACE_DEVICE_VULKAN) ? "VULKAN"
                         : (props.type == ACE_DEVICE_HIP)    ? "HIP"
                                                             : "CPU";
        if (props.type == ACE_DEVICE_CPU || (dev_filter && strcmp(dev_filter, dn) != 0)) {
            ace_device_release(dev);
            continue;
        }
        printf("\n[MOE] %s %s：真实 GGUF 专家张量 + Strata 路由，只跑 MoE 段\n", dn, props.name);
        /* prefill 需要 M 行的工作区；decode 只用 1 行。按大的那份分配一次。 */
        moe_t q;
        const int Malloc = (strcmp(mode, "decode") == 0) ? 1 : M;
        if (moe_alloc(&q, dev, Malloc) != 0) {
            printf("[MOE] 工作区分配失败\n");
            ace_device_release(dev);
            continue;
        }
        if (moe_upload(&q, dev) != 0) {
            ace_device_release(dev);
            continue;
        }
        printf("[MOE] 专家权重 %.3f GB 已在显存（上传不计时）；每层 %.1f MB，每专家 %.2f MB\n",
               (double)q.wb_all / 1e9, (double)q.wb_layer[0] / 1e6,
               (double)q.wb_expert[0] / 1e6);
        printf("[MOE] 逐层格式（gate/up/down，来自 GGUF tensor 表）：\n");
        for (int l = 0; l < NLAYER; l++) {
            if (l % 4 == 0) printf("[MOE]   ");
            printf("%2d:%s/%s/%s  ", l, ace_fmt_name(q.f[l][0]), ace_fmt_name(q.f[l][1]),
                   ace_fmt_name(q.f[l][2]));
            if (l % 4 == 3) printf("\n");
        }

        ace_stream_t st = NULL;
        if (ace_stream_create(dev, &st) == ACE_OK) (void)ace_set_active_stream(dev, st);

        int bad = 0;
        if (strcmp(mode, "decode") != 0) {
            if (run_prefill(&q, dev, ACE_DTYPE_FLOAT16, iters) != 0) bad = 1;
        }
        if (want_decode && !bad) {
            if (run_decode(&q, dev, ACE_DTYPE_FLOAT16, 1) != 0) bad = 1;
        }
        if (!bad) rc = 0;
        ace_device_release(dev);
        break;   /* 只跑一个设备 */
    }
    return rc;
}
