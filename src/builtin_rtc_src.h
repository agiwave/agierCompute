/**
 * @file builtin_rtc_src.h
 * @brief 各后端共用的内置内核 RTC 源码（一份定义）
 *
 * HIP / CUDA / OpenCL / Vulkan 四个后端原本各自抄了一份 *_BUILTIN_<NAME>_SRC，
 * 其中下面这些源码逐字相同（v1.16.0 前 ATTENTION 的 acc[] 上界是 128，
 * D=256 会写穿私有栈，当时要四处手改、漏一处就错）。现在只在这里定义一次，
 * 后端用 ACE_BUILTIN_<NAME>_SRC 引用。
 *
 * 注意：GEMM / MOE_GEMM / MOE_ROUTE / MOE_GATHER / MOE_TILE_ALLOC / GDN_STEP
 * 各后端按自己的 wave 宽度与线程模型特化，内容不同，仍留在各后端文件里。
 */
#ifndef ACE_BUILTIN_RTC_SRC_H
#define ACE_BUILTIN_RTC_SRC_H

/* ATTENTION */
#define ACE_BUILTIN_ATTENTION_SRC \
    "void builtin_attention(int M, int N, int H, int Hkv, int D, \n" \
    "                       float scale, int causal, int winsz, \n" \
    "                       T* Q, signed char* Kq, signed char* Vq, \n" \
    "                       float* Ksc, float* Vsc, T* O) { \n" \
    "    int idx = GID; \n" \
    "    if (idx >= M * H) return; \n" \
    "    int m = idx / H; \n" \
    "    int h = idx - m * H; \n" \
    "    int gq = H / Hkv; \n" \
    "    int hk = h / gq; \n" \
    "    float acc[256]; \n" \
    "    float mx = -1e30f; \n" \
    "    float den = 0.0f; \n" \
    "    for (int d = 0; d < 256; d++) acc[d] = 0.0f; \n" \
    "    int qbase = idx * D; \n" \
    "    int cur = N - M + m; \n" \
    "    int lo = 0; \n" \
    "    int hi = N; \n" \
    "    if (causal != 0 && hi > cur + 1) hi = cur + 1; \n" \
    "    if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; } \n" \
    "    if (lo < 0) lo = 0; \n" \
    "    for (int n = lo; n < hi; n++) { \n" \
    "        int kvbase = (n * Hkv + hk) * D; \n" \
    "        float ks = Ksc[n * Hkv + hk]; \n" \
    "        float vs = Vsc[n * Hkv + hk]; \n" \
    "        float score = 0.0f; \n" \
    "        for (int d = 0; d < D; d++) \n" \
    "            score += k_to_float(Q[qbase + d]) * (float)Kq[kvbase + d] * ks; \n" \
    "        score = score * scale; \n" \
    "        float nmx = kmax(score, mx); \n" \
    "        float alpha = kexp(mx - nmx); \n" \
    "        float p = kexp(score - nmx); \n" \
    "        for (int d = 0; d < D; d++) { \n" \
    "            float v = (float)Vq[kvbase + d] * vs; \n" \
    "            acc[d] = acc[d] * alpha + p * v; \n" \
    "        } \n" \
    "        den = den * alpha + p; \n" \
    "        mx = nmx; \n" \
    "    } \n" \
    "    float inv = (den > 0.0f) ? (1.0f / den) : 0.0f; \n" \
    "    for (int d = 0; d < D; d++) \n" \
    "        O[qbase + d] = k_from_float(acc[d] * inv); \n" \
    "} \n"

/* ATTENTION_SEL（v1.30.0，Qwen4 QSA 稀疏注意力）
 *
 * 与 builtin_attention 相同的在线 softmax，但 KV 位置来自每行的选择列表：
 *   cells 形状 [M, sel_stride]（升序绝对位置），ncells[m] 是该行有效个数；
 *   ncells[m] < 0 表示这一行不稀疏，按因果区间 [lo, hi) 全量算。
 * 一个工作项负责一个 (m, h)，串行遍历列表；这是各后端的等价实现，
 * 高性能版本在各后端的静态内核里。 */
#define ACE_BUILTIN_ATTENTION_SEL_SRC \
    "void builtin_attention_sel(int M, int N, int H, int Hkv, int D, \n" \
    "                           float scale, int causal, int winsz, \n" \
    "                           T* Q, signed char* Kq, signed char* Vq, \n" \
    "                           float* Ksc, float* Vsc, \n" \
    "                           int* cells, int* ncells, int sel_stride, T* O) { \n" \
    "    int idx = GID; \n" \
    "    if (idx >= M * H) return; \n" \
    "    int m = idx / H; \n" \
    "    int h = idx - m * H; \n" \
    "    int gq = H / Hkv; \n" \
    "    int hk = h / gq; \n" \
    "    float acc[256]; \n" \
    "    float mx = -1e30f; \n" \
    "    float den = 0.0f; \n" \
    "    for (int d = 0; d < 256; d++) acc[d] = 0.0f; \n" \
    "    int qbase = idx * D; \n" \
    "    int cur = N - M + m; \n" \
    "    int lo = 0; \n" \
    "    int hi = N; \n" \
    "    if (causal != 0 && hi > cur + 1) hi = cur + 1; \n" \
    "    if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; } \n" \
    "    if (lo < 0) lo = 0; \n" \
    "    int nc = ncells[m]; \n" \
    "    int nvis = (nc < 0) ? (hi - lo) : nc; \n" \
    "    for (int i = 0; i < nvis; i++) { \n" \
    "        int n = (nc < 0) ? (lo + i) : cells[m * sel_stride + i]; \n" \
    "        int kvbase = (n * Hkv + hk) * D; \n" \
    "        float ks = Ksc[n * Hkv + hk]; \n" \
    "        float vs = Vsc[n * Hkv + hk]; \n" \
    "        float score = 0.0f; \n" \
    "        for (int d = 0; d < D; d++) \n" \
    "            score += k_to_float(Q[qbase + d]) * (float)Kq[kvbase + d] * ks; \n" \
    "        score = score * scale; \n" \
    "        float nmx = kmax(score, mx); \n" \
    "        float alpha = kexp(mx - nmx); \n" \
    "        float p = kexp(score - nmx); \n" \
    "        for (int d = 0; d < D; d++) { \n" \
    "            float v = (float)Vq[kvbase + d] * vs; \n" \
    "            acc[d] = acc[d] * alpha + p * v; \n" \
    "        } \n" \
    "        den = den * alpha + p; \n" \
    "        mx = nmx; \n" \
    "    } \n" \
    "    float inv = (den > 0.0f) ? (1.0f / den) : 0.0f; \n" \
    "    for (int d = 0; d < D; d++) \n" \
    "        O[qbase + d] = k_from_float(acc[d] * inv); \n" \
    "} \n"

/* GEMV */
#define ACE_BUILTIN_GEMV_SRC \
    "void builtin_gemv(T* x, unsigned int* w, float* sc, T* y, int N, int K, int fmt) {\n" \
    "    ACE_SHARED(float, work, 256);\n" \
    "    if (fmt == 10) { k_gemv_q8(x, w, sc, y, N, K, work); }\n" \
    "    else { k_gemv_quant(x, w, fmt, y, N, K, work); }\n" \
    "}\n"

/* GEMV_BATCH */
#define ACE_BUILTIN_GEMV_BATCH_SRC \
    "void builtin_gemv_batch(T* x, unsigned int* w, T* y, int N, int K, int M, int fmt) {\n" \
    "    ACE_SHARED(float, work, 256);\n" \
    "    k_gemv_quant_batch(x, w, fmt, y, N, K, M, work);\n" \
    "}\n"

/* GEMV_BATCH_Q8（v1.25.0：Q8_PACKED 的 small-M，投机解码验证窗口）。
 * 与 builtin_gemv_batch 分开是因为 batch ABI 里没有 sc；这一条自带缩放。 */
#define ACE_BUILTIN_GEMV_BATCH_Q8_SRC \
    "void builtin_gemv_batch_q8(T* x, unsigned int* w, float* sc, T* y, int N, int K, int M) {\n" \
    "    ACE_SHARED(float, work, 256);\n" \
    "    k_gemv_q8_batch(x, w, sc, y, N, K, M, work);\n" \
    "}\n"

/* TOPK_SOFTMAX */
#define ACE_BUILTIN_TOPK_SOFTMAX_SRC \
    "void builtin_topk_softmax(int nt, int ne, int nk, int normalize, \n" \
    "                          float* logits, int* idx, float* weights) { \n" \
    "    int t = GID; \n" \
    "    if (t >= nt) return; \n" \
    "    int base = t * ne; \n" \
    "    float mx = -1e30f; \n" \
    "    for (int e = 0; e < ne; e++) { float v = logits[base + e]; if (v > mx) mx = v; } \n" \
    "    float den = 0.0f; \n" \
    "    for (int e = 0; e < ne; e++) den += kexp(logits[base + e] - mx); \n" \
    "    float inv = (den > 0.0f) ? (1.0f / den) : 0.0f; \n" \
    "    float prev_v = 1e30f; int prev_e = -1; \n" \
    "    float wsum = 0.0f; \n" \
    "    for (int k = 0; k < nk; k++) { \n" \
    "        float bv = -1e30f; int be = 0; \n" \
    "        for (int e = 0; e < ne; e++) { \n" \
    "            float v = logits[base + e]; \n" \
    "            if (!(v < prev_v || (v == prev_v && e > prev_e))) continue; \n" \
    "            if (v > bv) { bv = v; be = e; } \n" \
    "        } \n" \
    "        idx[t * nk + k] = be; \n" \
    "        float w = kexp(bv - mx) * inv; \n" \
    "        weights[t * nk + k] = w; \n" \
    "        wsum += w; \n" \
    "        prev_v = bv; prev_e = be; \n" \
    "    } \n" \
    "    if (normalize != 0 && wsum > 0.0f) { \n" \
    "        float wi = 1.0f / wsum; \n" \
    "        for (int k = 0; k < nk; k++) weights[t * nk + k] *= wi; \n" \
    "    } \n" \
    "} \n"

/* MOE_COMBINE */
#define ACE_BUILTIN_MOE_COMBINE_SRC \
    "void builtin_moe_combine(int Tn, int K, int D, T* sorted_y, int* slot_map, \n" \
    "                         float* weights, T* out) { \n" \
    "    int idx = GID; \n" \
    "    int total = Tn * D; \n" \
    "    if (idx >= total) return; \n" \
    "    int t = idx / D; \n" \
    "    int d = idx - t * D; \n" \
    "    float acc = 0.0f; \n" \
    "    for (int k = 0; k < K; k++) { \n" \
    "        int pos = t * K + k; \n" \
    "        int slot = slot_map[pos]; \n" \
    "        acc += weights[pos] * k_to_float(sorted_y[slot * D + d]); \n" \
    "    } \n" \
    "    out[idx] = k_from_float(acc); \n" \
    "} \n"

/* GDN_STEP_ROWGROUP */
#define ACE_BUILTIN_GDN_STEP_ROWGROUP_SRC \
    "void builtin_gdn_step(int S, int h_k, int h_v, int pair_mode, \n" \
    "                      T* q, T* k, T* v, \n" \
    "                      float* gate, float* beta, \n" \
    "                      float* state, T* o) { \n" \
    "    ACE_SHARED(float, work, 256); \n" \
    "    int head = BID_X; \n" \
    "    int col = BID_Y * 32 + LID_X; \n" \
    "    int rg = LID_Y; \n" \
    "    int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k); \n" \
    "    int rpg = (S + 7) / 8; \n" \
    "    float s[16]; \n" \
    "    for (int r = 0; r < 16; r++) { \n" \
    "        int i = rg * rpg + r; \n" \
    "        s[r] = (r < rpg && col < S && i < S) \n" \
    "            ? state[((i * h_v) + head) * S + col] : 0.0f; \n" \
    "    } \n" \
    "    float g = kexp(gate[head]); \n" \
    "    float b = beta[head]; \n" \
    "    float sk = 0.0f; \n" \
    "    for (int r = 0; r < rpg; r++) { \n" \
    "        int i = rg * rpg + r; \n" \
    "        if (col < S && i < S) \n" \
    "            sk += (s[r] * g) * k_to_float(k[qh * S + i]); \n" \
    "    } \n" \
    "    work[rg * 32 + LID_X] = sk; \n" \
    "    BARRIER(); \n" \
    "    float tot = 0.0f; \n" \
    "    for (int grp = 0; grp < 8; grp++) tot += work[grp * 32 + LID_X]; \n" \
    "    float d = (col < S) ? (k_to_float(v[head * S + col]) - tot) * b : 0.0f; \n" \
    "    float ov = 0.0f; \n" \
    "    for (int r = 0; r < rpg; r++) { \n" \
    "        int i = rg * rpg + r; \n" \
    "        if (col < S && i < S) { \n" \
    "            float kk = k_to_float(k[qh * S + i]); \n" \
    "            float si = s[r] * g + kk * d; \n" \
    "            state[((i * h_v) + head) * S + col] = si; \n" \
    "            ov += si * k_to_float(q[qh * S + i]); \n" \
    "        } \n" \
    "    } \n" \
    "    work[rg * 32 + LID_X] = ov; \n" \
    "    BARRIER(); \n" \
    "    if (rg == 0 && col < S) { \n" \
    "        float tot_o = 0.0f; \n" \
    "        for (int grp = 0; grp < 8; grp++) tot_o += work[grp * 32 + LID_X]; \n" \
    "        o[head * S + col] = k_from_float(tot_o * krsqrt((float)S)); \n" \
    "    } \n" \
    "} \n"

/* GDN_STEP_SERIAL */
#define ACE_BUILTIN_GDN_STEP_SERIAL_SRC \
    "void builtin_gdn_step(int S, int h_k, int h_v, int pair_mode, \n" \
    "                      T* q, T* k, T* v, \n" \
    "                      float* gate, float* beta, \n" \
    "                      float* state, T* o) { \n" \
    "    int idx = GID; \n" \
    "    int cols = h_v * S; \n" \
    "    if (idx >= cols) return; \n" \
    "    int h = idx / S; \n" \
    "    int j = idx - h * S; \n" \
    "    int qh = (pair_mode == 0) ? (h / (h_v / h_k)) : (h % h_k); \n" \
    "    float g = kexp(gate[h]); \n" \
    "    float b = beta[h]; \n" \
    "    float sk = 0.0f; \n" \
    "    for (int i = 0; i < S; i++) \n" \
    "        sk += (state[((i * h_v) + h) * S + j] * g) * k_to_float(k[qh * S + i]); \n" \
    "    float d = (k_to_float(v[h * S + j]) - sk) * b; \n" \
    "    float ov = 0.0f; \n" \
    "    for (int i = 0; i < S; i++) { \n" \
    "        float kk = k_to_float(k[qh * S + i]); \n" \
    "        int off = ((i * h_v) + h) * S + j; \n" \
    "        float si = state[off] * g + kk * d; \n" \
    "        state[off] = si; \n" \
    "        ov += si * k_to_float(q[qh * S + i]); \n" \
    "    } \n" \
    "    o[h * S + j] = k_from_float(ov * krsqrt((float)S)); \n" \
    "} \n"

/* GDN 多 token 扫描的通用落地实现（一份源码五个后端通用）：
 * 语义等价于按 token 顺序调用 builtin_gdn_step T 次。没有跨 token 的访存
 * 摊薄（每个 token 仍读写 state），只用于没有专用分块内核的后端。 */
#define ACE_BUILTIN_GDN_SCAN_SRC \
    "void builtin_gdn_scan(int S, int h_k, int h_v, int pair_mode, int n_tok, \n" \
    "                      int qkv_stride, T* q, T* k, T* v, \n" \
    "                      float* gate, float* beta, \n" \
    "                      float* state, T* o) { \n" \
    "    int idx = GID; \n" \
    "    int cols = h_v * S; \n" \
    "    if (idx >= cols) return; \n" \
    "    int h = idx / S; \n" \
    "    int j = idx - h * S; \n" \
    "    int qh = (pair_mode == 0) ? (h / (h_v / h_k)) : (h % h_k); \n" \
    "    int qs = (qkv_stride > 0) ? qkv_stride : (h_k * S); \n" \
    "    int vs = (qkv_stride > 0) ? qkv_stride : (h_v * S); \n" \
    "    int os = h_v * S; \n" \
    "    for (int t = 0; t < n_tok; t++) { \n" \
    "        float g = kexp(gate[t * h_v + h]); \n" \
    "        float b = beta[t * h_v + h]; \n" \
    "        float sk = 0.0f; \n" \
    "        for (int i = 0; i < S; i++) \n" \
    "            sk += (state[((i * h_v) + h) * S + j] * g) \n" \
    "                * k_to_float(k[t * qs + qh * S + i]); \n" \
    "        float d = (k_to_float(v[t * vs + h * S + j]) - sk) * b; \n" \
    "        float ov = 0.0f; \n" \
    "        for (int i = 0; i < S; i++) { \n" \
    "            float kk = k_to_float(k[t * qs + qh * S + i]); \n" \
    "            int off = ((i * h_v) + h) * S + j; \n" \
    "            float si = state[off] * g + kk * d; \n" \
    "            state[off] = si; \n" \
    "            ov += si * k_to_float(q[t * qs + qh * S + i]); \n" \
    "        } \n" \
    "        o[t * os + h * S + j] = k_from_float(ov * krsqrt((float)S)); \n" \
    "    } \n" \
    "} \n"

/* RMSNorm：一个线程块处理一行（块内按 LID 分块累加，wave 内 shuffle 归约，
 * 每个 wave 的部分和进 shared，最后每个线程读同一份得到整行总和）。
 *
 * 为什么需要它：DSL 版是"一工作项一行"，decode（rows=1）时整行两遍循环只有
 * 单 lane 在跑，每次加载都要等满内存延迟。MI50 实测 dim=2048 一次 754 us，
 * 每 token 97 次 = 73 ms（端到端 118 ms 的 62%）。本内核同样 2048 维由 256
 * 个线程分摊（每线程 8 个元素，一轮加载），实测见 docs/BACKEND_STATUS.md。
 *
 * 只用 GPU 后端可靠的 wave 原语；Vulkan 的 k_wave_size()/shuffle 不保证与硬件
 * lane 一致，所以那份仍走 DSL 的可移植实现（ace_llm_rmsnorm）。
 *
 * v1.23.0：dim == BSIZE*8（decode 的 2048 = 256×8）时走寄存器快路径：x 与
 * weight 都在第一遍读进寄存器（weight 的加载与归约重叠），第二遍完全不再读
 * 内存。MI50 实测（rows=1、dim=2048、f16，单块，2000 次×5 轮）
 * 6.63 → **3.46 us**（解码一个 token 有 97 次这样的调用）。其它 dim 仍走原来
 * 的两遍扫描，语义不变。 */
/* 对称 int8 量化（内置版，同名覆盖 ace_llm_quantize_q8）。
 *
 * 为什么需要：DSL 版是"一工作项一个 32 元素块、块内标量循环"，prefill 时一次
 * 调用要处理 M*K_top 行（Qwen4 在 M=4096 时是 32768 行 × 2048），MI50 实测只有
 * 19 GB/s：一次调用 10.4 ms，每层两次、48 层合计约 1.0 s，占 4K prefill 的 15%。
 *
 * 几何：4 个相邻 lane 管一个 32 元素块（每 lane 8 个元素），块内 amax 用两次
 * k_shuffle_xor(1/2) 归约——正好落在 wave 内，不需要屏障，也没有 LDS。读是
 * 每 lane 8 个元素的连续段（对 F16 是一次 16 B 读），写是 8 个 int8。
 * 一个 block = BSIZE/4 个块，grid 按总量铺开，尾部用 stride 循环收。
 * 语义与 DSL 版逐位一致（scale = amax/127，q = round(x*127/amax) 截断到 [-127,127]）。 */
#define ACE_BUILTIN_QUANTQ8_SRC \
    "void ace_llm_quantize_q8(int rows, int K, T* x, signed char* xq, float* xsc) { \n" \
    "    int lid = LID; \n" \
    "    int grp = lid >> 2; \n" \
    "    int sub = lid & 3; \n" \
    "    int gstride = BSIZE >> 2; \n" \
    "    int gsteps = (int)gridDim.x * gstride; \n" \
    "    int scw = (K + 31) >> 5; \n" \
    "    int total = rows * scw; \n" \
    "    int e0 = sub << 3; \n" \
    "    for (int blk = BID * gstride + grp; blk < total; blk += gsteps) { \n" \
    "        int row = blk / scw; \n" \
    "        int kb = blk - row * scw; \n" \
    "        int k0 = kb << 5; \n" \
    "        int base = row * K + k0; \n" \
    "        int cnt = K - k0; \n" \
    "        if (cnt > 32) cnt = 32; \n" \
    "        float v[8]; \n" \
    "        float amax = 0.0f; \n" \
    "        for (int i = 0; i < 8; i++) { \n" \
    "            int k = e0 + i; \n" \
    "            v[i] = (k < cnt) ? k_to_float(x[base + k]) : 0.0f; \n" \
    "            float a = v[i] < 0.0f ? -v[i] : v[i]; \n" \
    "            if (a > amax) amax = a; \n" \
    "        } \n" \
    "        float t1 = k_shuffle_xor(amax, 1); \n" \
    "        if (t1 > amax) amax = t1; \n" \
    "        float t2 = k_shuffle_xor(amax, 2); \n" \
    "        if (t2 > amax) amax = t2; \n" \
    "        float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f; \n" \
    "        float inv = 1.0f / scale; \n" \
    "        if (sub == 0) xsc[blk] = scale; \n" \
    "        for (int i = 0; i < 8; i++) { \n" \
    "            int k = e0 + i; \n" \
    "            if (k >= cnt) break; \n" \
    "            float q = v[i] * inv; \n" \
    "            int qi = (int)(q >= 0.0f ? (q + 0.5f) : (q - 0.5f)); \n" \
    "            if (qi > 127) qi = 127; \n" \
    "            if (qi < -127) qi = -127; \n" \
    "            xq[base + k] = (signed char)qi; \n" \
    "        } \n" \
    "    } \n" \
    "} \n"

/* MoE 路由重排的并行版（同名覆盖 builtin_moe_route，E <= 1024 时启用）。
 *
 * 原实现是**单块**：每个线程负责若干专家，对每个专家把 total=T*K 个位置整个
 * 扫一遍（复杂度 E*total，且只有一个 CU 在跑）。Qwen4 prefill 在 M=1024 时
 * total=8192、E=256，实测一次 3.9 ms；M=4096 时 7.4 ms，48 层合计约 0.74 s，
 * 占 4K prefill 的 11%。
 *
 * 拆成两个内核：
 *   _cnt：单块做直方图（LDS 原子加）与前缀和，写 offsets[E+1]。total 个位置由
 *         256 个线程分摊，复杂度 O(total/256 + E)。
 *   _map：一个 wave 管一个专家，每个 lane 负责 total/ws 个**连续**位置；先各算
 *         本段命中数、在块内前缀出本段起点，再写 slot_map。组内顺序仍是
 *         (t,k) 扫描顺序，与 CPU 参考和原先的单块版本逐位一致
 *         （靠"连续分段 + 段内顺序写"，不是原子竞争的顺序）。
 *
 * E > 1024 时 LDS 放不下直方图，调用方仍走原来的单块实现。 */
#define ACE_BUILTIN_MOE_ROUTE_CNT_SRC \
    "void builtin_moe_route_cnt(int ntok, int K, int E, const int* idx, int* offsets, \n" \
    "                           int* slot_map) { \n" \
    "    __shared__ int cnt[1024]; \n" \
    "    int lid = LID; \n" \
    "    int total = ntok * K; \n" \
    "    (void)slot_map; \n" \
    "    for (int e = lid; e < E; e += BSIZE) cnt[e] = 0; \n" \
    "    BARRIER(); \n" \
    "    for (int p = lid; p < total; p += BSIZE) { \n" \
    "        int e = idx[p]; \n" \
    "        if (e >= 0 && e < E) atomicAdd(&cnt[e], 1); \n" \
    "    } \n" \
    "    BARRIER(); \n" \
    "    if (lid == 0) { \n" \
    "        int acc = 0; \n" \
    "        for (int e = 0; e < E; e++) { offsets[e] = acc; acc += cnt[e]; } \n" \
    "        offsets[E] = acc; \n" \
    "    } \n" \
    "} \n"

#define ACE_BUILTIN_MOE_ROUTE_MAP_SRC \
    "void builtin_moe_route_map(int ntok, int K, int E, const int* idx, const int* offsets, \n" \
    "                           int* slot_map) { \n" \
    "    __shared__ int scnt[256]; \n" \
    "    int ws = k_wave_size(); \n" \
    "    int lid = LID; \n" \
    "    int lane = lid & (ws - 1); \n" \
    "    int wid = lid / ws; \n" \
    "    int nw = BSIZE / ws; \n" \
    "    int total = ntok * K; \n" \
    "    int e = BID * nw + wid; \n" \
    "    int per = (total + ws - 1) / ws; \n" \
    "    int lo = lane * per; \n" \
    "    int hi = lo + per; \n" \
    "    if (hi > total) hi = total; \n" \
    "    if (lo > total) lo = total; \n" \
    "    if (e < E) { \n" \
    "        int c = 0; \n" \
    "        for (int p = lo; p < hi; p++) if (idx[p] == e) c++; \n" \
    "        scnt[lid] = c; \n" \
    "    } else { \n" \
    "        scnt[lid] = 0; \n" \
    "    } \n" \
    "    BARRIER(); \n" \
    "    if (e < E) { \n" \
    "        int base = offsets[e]; \n" \
    "        int l0 = lid - lane; \n" \
    "        for (int i = 0; i < lane; i++) base += scnt[l0 + i]; \n" \
    "        for (int p = lo; p < hi; p++) if (idx[p] == e) slot_map[p] = base++; \n" \
    "    } \n" \
    "} \n"

#define ACE_BUILTIN_RMSNORM_SRC \
    "void ace_llm_rmsnorm(int rows, int dim, float eps, T* x, T* weight, T* out) { \n" \
    "    __shared__ float red[32]; \n" \
    "    int row = BID; \n" \
    "    if (row >= rows) return; \n" \
    "    int ws = k_wave_size(); \n" \
    "    int lid = LID; \n" \
    "    int lane = lid & (ws - 1); \n" \
    "    int wid = lid / ws; \n" \
    "    int nw = BSIZE / ws; \n" \
    "    if (nw > 32) nw = 32; \n" \
    "    int base = row * dim; \n" \
    "    float s = 0.0f; \n" \
    "    int fast = (dim == BSIZE * 8); \n" \
    "    float xv[8]; \n" \
    "    float wv[8]; \n" \
    "    if (fast) { \n" \
    "        _Pragma(\"unroll\") \n" \
    "        for (int r = 0; r < 8; r++) { \n" \
    "            int j = lid + r * BSIZE; \n" \
    "            xv[r] = k_to_float(x[base + j]); \n" \
    "            wv[r] = k_to_float(weight[j]); \n" \
    "            s += xv[r] * xv[r]; \n" \
    "        } \n" \
    "    } else { \n" \
    "        for (int j = lid; j < dim; j += BSIZE) { \n" \
    "            float v = k_to_float(x[base + j]); \n" \
    "            s += v * v; \n" \
    "        } \n" \
    "    } \n" \
    "    for (int off = ws / 2; off > 0; off >>= 1) s += k_shuffle_down(s, off); \n" \
    "    if (lane == 0) red[wid] = s; \n" \
    "    BARRIER(); \n" \
    "    float tot = 0.0f; \n" \
    "    for (int i = 0; i < nw; i++) tot += red[i]; \n" \
    "    float inv = krsqrt(tot / (float)dim + eps); \n" \
    "    if (fast) { \n" \
    "        _Pragma(\"unroll\") \n" \
    "        for (int r = 0; r < 8; r++) \n" \
    "            out[base + lid + r * BSIZE] = k_from_float(xv[r] * inv * wv[r]); \n" \
    "    } else { \n" \
    "        for (int j = lid; j < dim; j += BSIZE) \n" \
    "            out[base + j] = k_from_float(k_to_float(x[base + j]) * inv * k_to_float(weight[j])); \n" \
    "    } \n" \
    "} \n"

/* 残差 + RMSNorm 融合（v1.24.0）。
 *
 * decode 的每个 Transformer 层都是 "x = x + mixer(xn)" 紧跟 "xn = rmsnorm(x)"，
 * 两次独立发射在 MI50 上各要 2.3 / 4.0 us，其中大部分是内核启动与延迟地板：
 * 2048 维一行只有 4 KB 数据。融成一次发射后，残差的三个输入（a、b、可选的 c）
 * 读进寄存器就算出平方和，残差输出与归一化输出从同一批寄存器写出，只多两次
 * 4 KB 写。args 布局：
 *   rows, dim, eps, a, b, c, weight, out_res, out_norm
 *   out_res = a + b + (c ? c : 0)；out_norm = rmsnorm(out_res) * weight
 * c 传 NULL 即两路残差（out_res / out_norm 任一传 NULL 表示不写该输出）。 */
#define ACE_BUILTIN_RESID_RMSNORM_SRC \
    "void ace_llm_resid_rmsnorm(int rows, int dim, float eps, \n" \
    "                           T* a, T* b, T* c, T* weight, \n" \
    "                           T* out_res, T* out_norm) { \n" \
    "    __shared__ float red[32]; \n" \
    "    int row = BID; \n" \
    "    if (row >= rows) return; \n" \
    "    int ws = k_wave_size(); \n" \
    "    int lid = LID; \n" \
    "    int lane = lid & (ws - 1); \n" \
    "    int wid = lid / ws; \n" \
    "    int nw = BSIZE / ws; \n" \
    "    if (nw > 32) nw = 32; \n" \
    "    int base = row * dim; \n" \
    "    float s = 0.0f; \n" \
    "    int fast = (dim == BSIZE * 8); \n" \
    "    float rv[8]; \n" \
    "    float wv[8]; \n" \
    "    if (fast) { \n" \
    "        _Pragma(\"unroll\") \n" \
    "        for (int r = 0; r < 8; r++) { \n" \
    "            int j = lid + r * BSIZE; \n" \
    "            float v = k_to_float(a[base + j]) + k_to_float(b[base + j]); \n" \
    "            if (c) v += k_to_float(c[base + j]); \n" \
    "            rv[r] = v; \n" \
    "            wv[r] = k_to_float(weight[j]); \n" \
    "            s += v * v; \n" \
    "        } \n" \
    "        if (out_res) { \n" \
    "            _Pragma(\"unroll\") \n" \
    "            for (int r = 0; r < 8; r++) \n" \
    "                out_res[base + lid + r * BSIZE] = k_from_float(rv[r]); \n" \
    "        } \n" \
    "    } else { \n" \
    "        for (int j = lid; j < dim; j += BSIZE) { \n" \
    "            float v = k_to_float(a[base + j]) + k_to_float(b[base + j]); \n" \
    "            if (c) v += k_to_float(c[base + j]); \n" \
    "            if (out_res) out_res[base + j] = k_from_float(v); \n" \
    "            s += v * v; \n" \
    "        } \n" \
    "    } \n" \
    "    for (int off = ws / 2; off > 0; off >>= 1) s += k_shuffle_down(s, off); \n" \
    "    if (lane == 0) red[wid] = s; \n" \
    "    BARRIER(); \n" \
    "    float tot = 0.0f; \n" \
    "    for (int i = 0; i < nw; i++) tot += red[i]; \n" \
    "    float inv = krsqrt(tot / (float)dim + eps); \n" \
    "    if (!out_norm) return; \n" \
    "    if (fast) { \n" \
    "        _Pragma(\"unroll\") \n" \
    "        for (int r = 0; r < 8; r++) \n" \
    "            out_norm[base + lid + r * BSIZE] = k_from_float(rv[r] * inv * wv[r]); \n" \
    "    } else { \n" \
    "        for (int j = lid; j < dim; j += BSIZE) { \n" \
    "            float v = k_to_float(a[base + j]) + k_to_float(b[base + j]); \n" \
    "            if (c) v += k_to_float(c[base + j]); \n" \
    "            out_norm[base + j] = k_from_float(v * inv * k_to_float(weight[j])); \n" \
    "        } \n" \
    "    } \n" \
    "} \n"

/* MoE decode 的 gate/up + SwiGLU（T=1）。
 *
 * 为什么需要它：T=1 时 DSL 版是"一工作项一行"，一个 2048 元素点积只有单 lane
 * 在跑；`ace_llm_moe_ffn_i8` 的分组 GEMM 在每专家只有 1 行有效时也接近这个
 * 形态（MI50 实测一层 543 us）。这里每个 wavefront 处理同一个专家的 2 行输出，
 * lane 内 16 元素（4 个打包字），wavefront 内 shuffle 归约，lane 0 写 2 个 act 值。
 *
 * 权重按 Q8_PACKED 的字节布局当 int8 行主序读（每行 K 字节，32 元素一个 float
 * 缩放），所以同一份权重与 ace_llm_moe_ffn_i8 通用。 */
#define ACE_BUILTIN_MOE_GU_SRC \
    "void ace_llm_moe_gu(int Ktop, int H, int I, T* x, int* idx, \n" \
    "                    unsigned int* gate_w, float* gate_sc, \n" \
    "                    unsigned int* up_w, float* up_sc, T* act) { \n" \
    "    int ws = k_wave_size(); \n" \
    "    int lane = LID & (ws - 1); \n" \
    "    int wid = LID / ws; \n" \
    "    int nw = BSIZE / ws; \n" \
    "    int kw = (H + 3) >> 2; \n" \
    "    int scw = (H + 31) >> 5; \n" \
    "    int ih = (I + 1) >> 1; \n" \
    "    int gtotal = Ktop * ih; \n" \
    "    int gstride = NBLOCKS * nw; \n" \
    "    int nqi = H >> 4; \n" \
    "    for (int g = BID * nw + wid; g < gtotal; g += gstride) { \n" \
    "        int slot = g / ih; \n" \
    "        int row = (g - slot * ih) << 1; \n" \
    "        int row1 = (row + 1 < I) ? (row + 1) : row; \n" \
    "        int e = idx ? idx[slot] : 0; \n" \
    "        if (e < 0) continue; \n" \
    "        int r0 = e * I + row; \n" \
    "        int r1 = e * I + row1; \n" \
    "        const unsigned int* g0 = gate_w + r0 * kw; \n" \
    "        const unsigned int* g1 = gate_w + r1 * kw; \n" \
    "        const unsigned int* u0 = up_w + r0 * kw; \n" \
    "        const unsigned int* u1 = up_w + r1 * kw; \n" \
    "        const float* fg0 = gate_sc + r0 * scw; \n" \
    "        const float* fg1 = gate_sc + r1 * scw; \n" \
    "        const float* fu0 = up_sc + r0 * scw; \n" \
    "        const float* fu1 = up_sc + r1 * scw; \n" \
    "        float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f; \n" \
    "        for (int qi = lane; qi < nqi; qi += ws) { \n" \
    "            int k0 = qi << 4; \n" \
    "            int sb = k0 >> 5; \n" \
    "            int wi = k0 >> 2; \n" \
    "            float xv[16]; \n" \
    "            for (int t = 0; t < 16; t++) xv[t] = k_to_float(x[k0 + t]); \n" \
    "            float mg0 = fg0[sb], mg1 = fg1[sb], mu0 = fu0[sb], mu1 = fu1[sb]; \n" \
    "            float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f; \n" \
    "            const unsigned int* p = g0 + wi; \n" \
    "            for (int t = 0; t < 4; t++) { \n" \
    "                unsigned int w0 = p[t]; \n" \
    "                for (int j = 0; j < 4; j++) { \n" \
    "                    int q0 = (int)((w0 >> (j << 3)) & 255u); if (q0 > 127) q0 -= 256; \n" \
    "                    a0 += xv[(t << 2) + j] * (float)q0; \n" \
    "                } \n" \
    "            } \n" \
    "            p = g1 + wi; \n" \
    "            for (int t = 0; t < 4; t++) { \n" \
    "                unsigned int w0 = p[t]; \n" \
    "                for (int j = 0; j < 4; j++) { \n" \
    "                    int q0 = (int)((w0 >> (j << 3)) & 255u); if (q0 > 127) q0 -= 256; \n" \
    "                    a1 += xv[(t << 2) + j] * (float)q0; \n" \
    "                } \n" \
    "            } \n" \
    "            p = u0 + wi; \n" \
    "            for (int t = 0; t < 4; t++) { \n" \
    "                unsigned int w0 = p[t]; \n" \
    "                for (int j = 0; j < 4; j++) { \n" \
    "                    int q0 = (int)((w0 >> (j << 3)) & 255u); if (q0 > 127) q0 -= 256; \n" \
    "                    b0 += xv[(t << 2) + j] * (float)q0; \n" \
    "                } \n" \
    "            } \n" \
    "            p = u1 + wi; \n" \
    "            for (int t = 0; t < 4; t++) { \n" \
    "                unsigned int w0 = p[t]; \n" \
    "                for (int j = 0; j < 4; j++) { \n" \
    "                    int q0 = (int)((w0 >> (j << 3)) & 255u); if (q0 > 127) q0 -= 256; \n" \
    "                    b1 += xv[(t << 2) + j] * (float)q0; \n" \
    "                } \n" \
    "            } \n" \
    "            sg0 += a0 * mg0; sg1 += a1 * mg1; \n" \
    "            su0 += b0 * mu0; su1 += b1 * mu1; \n" \
    "        } \n" \
    "        for (int k = (nqi << 4) + lane; k < H; k += ws) { \n" \
    "            int sb = k >> 5; \n" \
    "            int sh = (k & 3) << 3; \n" \
    "            int q0 = (int)((g0[k >> 2] >> sh) & 255u); if (q0 > 127) q0 -= 256; \n" \
    "            int q1 = (int)((g1[k >> 2] >> sh) & 255u); if (q1 > 127) q1 -= 256; \n" \
    "            int v0 = (int)((u0[k >> 2] >> sh) & 255u); if (v0 > 127) v0 -= 256; \n" \
    "            int v1 = (int)((u1[k >> 2] >> sh) & 255u); if (v1 > 127) v1 -= 256; \n" \
    "            float xq = k_to_float(x[k]); \n" \
    "            sg0 += xq * (float)q0 * fg0[sb]; sg1 += xq * (float)q1 * fg1[sb]; \n" \
    "            su0 += xq * (float)v0 * fu0[sb]; su1 += xq * (float)v1 * fu1[sb]; \n" \
    "        } \n" \
    "        for (int off = ws >> 1; off > 0; off >>= 1) { \n" \
    "            sg0 += k_shuffle_down(sg0, off); sg1 += k_shuffle_down(sg1, off); \n" \
    "            su0 += k_shuffle_down(su0, off); su1 += k_shuffle_down(su1, off); \n" \
    "        } \n" \
    "        if (lane == 0) { \n" \
    "            act[slot * I + row] = k_from_float(sg0 / (1.0f + kexp(-sg0)) * su0); \n" \
    "            if (row + 1 < I) \n" \
    "                act[slot * I + row + 1] = k_from_float(sg1 / (1.0f + kexp(-sg1)) * su1); \n" \
    "        } \n" \
    "    } \n" \
    "} \n"

/* MoE decode 的 down + combine（T=1）：每个 wavefront 处理一行输出，
 * K_top 个专家的 down 行逐个与各自 slot 的 act 做点积并按路由权重累加。
 * 归约是线性的，所以权重提前乘进 lane 局部和、全部 slot 累加完只做一次
 * wavefront 归约，combine 因此不需要单独启动。 */
#define ACE_BUILTIN_MOE_DOWN_SRC \
    "void ace_llm_moe_down(int Ktop, int H, int I, T* act, int* idx, float* wt, \n" \
    "                      unsigned int* down_w, float* down_sc, T* out) { \n" \
    "    int ws = k_wave_size(); \n" \
    "    int lane = LID & (ws - 1); \n" \
    "    int wid = LID / ws; \n" \
    "    int nw = BSIZE / ws; \n" \
    "    int kw = (I + 3) >> 2; \n" \
    "    int scw = (I + 31) >> 5; \n" \
    "    int hstride = NBLOCKS * nw; \n" \
    "    int nfull = (I >> 3) << 3; \n" \
    "    for (int h = BID * nw + wid; h < H; h += hstride) { \n" \
    "        float dsum = 0.0f; \n" \
    "        for (int s = 0; s < Ktop; s++) { \n" \
    "            int e = idx ? idx[s] : 0; \n" \
    "            if (e < 0) continue; \n" \
    "            int wrow = e * H + h; \n" \
    "            const unsigned int* p = down_w + wrow * kw; \n" \
    "            const float* sc = down_sc + wrow * scw; \n" \
    "            const T* av = act + s * I; \n" \
    "            float d = 0.0f; \n" \
    "            for (int k0 = lane << 3; k0 < nfull; k0 += ws << 3) { \n" \
    "                int wi = k0 >> 2; \n" \
    "                float f = sc[k0 >> 5]; \n" \
    "                unsigned int w0 = p[wi], w1 = p[wi + 1]; \n" \
    "                float xv[8]; \n" \
    "                for (int t = 0; t < 8; t++) xv[t] = k_to_float(av[k0 + t]); \n" \
    "                float d0 = 0.0f, d1 = 0.0f; \n" \
    "                for (int j = 0; j < 4; j++) { \n" \
    "                    int q0 = (int)((w0 >> (j << 3)) & 255u); if (q0 > 127) q0 -= 256; \n" \
    "                    int q1 = (int)((w1 >> (j << 3)) & 255u); if (q1 > 127) q1 -= 256; \n" \
    "                    d0 += xv[j] * (float)q0; \n" \
    "                    d1 += xv[4 + j] * (float)q1; \n" \
    "                } \n" \
    "                d += (d0 + d1) * f; \n" \
    "            } \n" \
    "            for (int k = nfull + lane; k < I; k += ws) { \n" \
    "                int sh = (k & 3) << 3; \n" \
    "                int q0 = (int)((p[k >> 2] >> sh) & 255u); if (q0 > 127) q0 -= 256; \n" \
    "                d += k_to_float(av[k]) * (float)q0 * sc[k >> 5]; \n" \
    "            } \n" \
    "            dsum += (wt ? wt[s] : 1.0f) * d; \n" \
    "        } \n" \
    "        for (int off = ws >> 1; off > 0; off >>= 1) dsum += k_shuffle_down(dsum, off); \n" \
    "        if (lane == 0) out[h] = k_from_float(dsum); \n" \
    "    } \n" \
    "} \n"

/* int8 KV 量化（块并行，同名覆盖 DSL 版 ace_llm_kv_quantize）。
 *
 * 为什么需要它：DSL 版是"一工作项一个 (token, head)"，一个 (token,head) 的
 * D=256 个元素由单线程两遍扫描；decode 时 N=1、H=2，整个 GPU 只有 2 个线程
 * 在跑，MI50 实测一次 50 us（每 token 24 次 = 1.2 ms）。这里一个线程块处理
 * 一个 (token,head)：256 个线程各扫 D/256 个元素，wave 内 shuffle 求 amax，
 * 每个 wave 的部分和进 shared 广播。量化语义与 DSL 版逐位一致
 * （scale = amax/127、四舍五入、clamp 到 ±127）。 */
#define ACE_BUILTIN_KVQ_SRC \
    "void ace_llm_kv_quantize(int N, int H, int D, T* K, T* V, \n" \
    "                         signed char* Kq, signed char* Vq, \n" \
    "                         float* Ksc, float* Vsc) { \n" \
    "    __shared__ float red[64]; \n" \
    "    int idx = BID; \n" \
    "    if (idx >= N * H) return; \n" \
    "    int ws = k_wave_size(); \n" \
    "    int lid = LID; \n" \
    "    int lane = lid & (ws - 1); \n" \
    "    int wid = lid / ws; \n" \
    "    int nw = BSIZE / ws; \n" \
    "    if (nw > 32) nw = 32; \n" \
    "    int base = idx * D; \n" \
    "    float ak = 0.0f; \n" \
    "    float av = 0.0f; \n" \
    "    for (int d = lid; d < D; d += BSIZE) { \n" \
    "        ak = kmax(ak, kabs(k_to_float(K[base + d]))); \n" \
    "        av = kmax(av, kabs(k_to_float(V[base + d]))); \n" \
    "    } \n" \
    "    for (int off = ws / 2; off > 0; off >>= 1) { \n" \
    "        ak = kmax(ak, k_shuffle_down(ak, off)); \n" \
    "        av = kmax(av, k_shuffle_down(av, off)); \n" \
    "    } \n" \
    "    if (lane == 0) { red[wid] = ak; red[32 + wid] = av; } \n" \
    "    BARRIER(); \n" \
    "    float mk = red[0]; \n" \
    "    float mv = red[32]; \n" \
    "    for (int i = 1; i < nw; i++) { mk = kmax(mk, red[i]); mv = kmax(mv, red[32 + i]); } \n" \
    "    float sk = (mk > 0.0f) ? (mk / 127.0f) : 1.0f; \n" \
    "    float sv = (mv > 0.0f) ? (mv / 127.0f) : 1.0f; \n" \
    "    if (lid == 0) { Ksc[idx] = sk; Vsc[idx] = sv; } \n" \
    "    float ik = 1.0f / sk; \n" \
    "    float iv = 1.0f / sv; \n" \
    "    for (int d = lid; d < D; d += BSIZE) { \n" \
    "        float kv = k_to_float(K[base + d]) * ik; \n" \
    "        float vv = k_to_float(V[base + d]) * iv; \n" \
    "        int qk = (int)(kv >= 0.0f ? (kv + 0.5f) : (kv - 0.5f)); \n" \
    "        int qv = (int)(vv >= 0.0f ? (vv + 0.5f) : (vv - 0.5f)); \n" \
    "        if (qk > 127) qk = 127; \n" \
    "        if (qk < -127) qk = -127; \n" \
    "        if (qv > 127) qv = 127; \n" \
    "        if (qv < -127) qv = -127; \n" \
    "        Kq[base + d] = (signed char)qk; \n" \
    "        Vq[base + d] = (signed char)qv; \n" \
    "    } \n" \
    "} \n"

/* QSA indexer 块打分（v1.32.0，Qwen4 QSA 的选择端第一步）。
 *
 * score[m][b] = Σ_h relu(dot(K[b], Q[m,h]))，一个工作项算一个 (m, b)，串行
 * 遍历 Hq×D 个乘加。这是各后端的等价实现；高性能版本（一个 wave 一个
 * (m, b)、wave 内 shuffle 归约）在各后端的静态内核里。
 * 参数 ABI：(int M, int nblk, int Hq, int D, float* Q, float* K,
 *           float* S, int sstride)。Q 为 [M, Hq, D]，K 为 [nblk, D]，
 * S 为 [M, sstride]（只写前 nblk 列）。全部 FP32（indexer key 不做量化）。 */
#define ACE_BUILTIN_QSA_SCORE_SRC \
    "void builtin_qsa_block_score(int M, int nblk, int Hq, int D, \n" \
    "                             float* Q, float* K, float* S, int sstride) { \n" \
    "    int idx = GID; \n" \
    "    if (idx >= M * nblk) return; \n" \
    "    int m = idx / nblk; \n" \
    "    int b = idx - m * nblk; \n" \
    "    float tot = 0.0f; \n" \
    "    for (int h = 0; h < Hq; h++) { \n" \
    "        int qb = (m * Hq + h) * D; \n" \
    "        int kb = b * D; \n" \
    "        float acc = 0.0f; \n" \
    "        for (int d = 0; d < D; d++) acc += Q[qb + d] * K[kb + d]; \n" \
    "        tot += (acc > 0.0f) ? acc : 0.0f; \n" \
    "    } \n" \
    "    S[m * sstride + b] = tot; \n" \
    "} \n"

/* QSA indexer 块选择（v1.32.0）：宽度 width = min(n_kv, top_k + block - 1)，
 * 取分数最大的 width 个 cell，同分按下标升序，输出升序绝对位置。
 *
 * 一个工作项一行，串行完成：float 二分找第 kb 大的块分数（不把 float 位重解释
 * 成整数，OpenCL / Vulkan / HIPRTC 共用同一份源码），再按下标升序输出整块、
 * 边界块前 rem 个 cell、尾部残余 cell（尾部按 source 语义永远入选）。
 * 这是等价实现；高性能版本（4 级 8 位基数选择 + 块内并行扫描）在各后端的
 * 静态内核里，输出与这里逐字节相同。
 *
 * 写法上不出现「局部指针变量」和「裸指针做条件」：Vulkan 的 RTC 把 buffer
 * 参数转成 SSBO 数组（#define S d0），局部指针与 if(ptr) 都编译不过，因此
 * 全部用 base + 下标访问，ncells 也是必填参数。
 *
 * 参数 ABI：(int M, int N, int block, int top_k, int nblk, int sstride,
 *           float* S, int* cells, int* ncells, int sel_stride)。
 * n_kv = N - M + 1 + row（与 builtin_attention_sel 的 cur+1 同口径）。 */
#define ACE_BUILTIN_QSA_TOPK_SRC \
    "void builtin_qsa_block_topk(int M, int N, int block, int top_k, int nblk, \n" \
    "                            int sstride, float* S, int* cells, int* ncells, \n" \
    "                            int sel_stride) { \n" \
    "    int row = GID; \n" \
    "    if (row >= M) return; \n" \
    "    int sbase = row * sstride; \n" \
    "    int cbase = row * sel_stride; \n" \
    "    int nkv = N - M + 1 + row; \n" \
    "    if (nkv <= 0) { ncells[row] = 0; return; } \n" \
    "    int nbid = nkv / block; \n" \
    "    int tail = nkv - nbid * block; \n" \
    "    int width = nkv; \n" \
    "    int wmax = top_k + block - 1; \n" \
    "    if (width > wmax) width = wmax; \n" \
    "    if (width > sel_stride) width = sel_stride; \n" \
    "    int fromb = width - tail; \n" \
    "    if (fromb < 0) fromb = 0; \n" \
    "    int kb = fromb / block; \n" \
    "    int rem = fromb - kb * block; \n" \
    "    ncells[row] = width; \n" \
    "    if (kb >= nbid) { \n" \
    "        for (int i = 0; i < width; i++) cells[cbase + i] = i; \n" \
    "        return; \n" \
    "    } \n" \
    "    float mx = 0.0f; \n" \
    "    for (int b = 0; b < nbid; b++) if (S[sbase + b] > mx) mx = S[sbase + b]; \n" \
    "    float thr = 0.0f; \n" \
    "    if (mx > 0.0f) { \n" \
    "        int flo = 0; \n" \
    "        for (int b = 0; b < nbid; b++) if (S[sbase + b] > 0.0f) flo++; \n" \
    "        if (flo >= kb) { \n" \
    "            float lo = 0.0f; \n" \
    "            float hi = mx; \n" \
    "            for (int it = 0; it < 256; it++) { \n" \
    "                float mid = 0.5f * (lo + hi); \n" \
    "                if (!(mid > lo) || !(mid < hi)) break; \n" \
    "                int f = 0; \n" \
    "                for (int b = 0; b < nbid; b++) if (S[sbase + b] > mid) f++; \n" \
    "                if (f >= kb) lo = mid; else hi = mid; \n" \
    "            } \n" \
    "            thr = hi; \n" \
    "        } \n" \
    "    } \n" \
    "    int gt = 0; \n" \
    "    int eqn = 0; \n" \
    "    for (int b = 0; b < nbid; b++) { \n" \
    "        float v = S[sbase + b]; \n" \
    "        if (v > thr) gt++; else if (v == thr) eqn++; \n" \
    "    } \n" \
    "    int eq_keep = kb - gt; \n" \
    "    if (eq_keep < 0) eq_keep = 0; \n" \
    "    int bnd = -1; \n" \
    "    if (rem > 0) { \n" \
    "        if (eq_keep < eqn) { \n" \
    "            int seen = 0; \n" \
    "            for (int b = 0; b < nbid; b++) { \n" \
    "                if (S[sbase + b] != thr) continue; \n" \
    "                if (seen == eq_keep) { bnd = b; break; } \n" \
    "                seen++; \n" \
    "            } \n" \
    "        } else { \n" \
    "            float best = -1.0f; \n" \
    "            for (int b = 0; b < nbid; b++) { \n" \
    "                float v = S[sbase + b]; \n" \
    "                if (v < thr && v > best) best = v; \n" \
    "            } \n" \
    "            if (best >= 0.0f) { \n" \
    "                for (int b = 0; b < nbid; b++) { \n" \
    "                    if (S[sbase + b] == best && S[sbase + b] < thr) { bnd = b; break; } \n" \
    "                } \n" \
    "            } \n" \
    "        } \n" \
    "    } \n" \
    "    int gt_seen = 0; \n" \
    "    int eq_seen = 0; \n" \
    "    for (int b = 0; b < nbid; b++) { \n" \
    "        float v = S[sbase + b]; \n" \
    "        int shift = (rem > 0 && bnd >= 0 && b > bnd) ? rem : 0; \n" \
    "        if (v > thr) { \n" \
    "            int ke = (eq_seen < eq_keep) ? eq_seen : eq_keep; \n" \
    "            int pos = cbase + (gt_seen + ke) * block + shift; \n" \
    "            for (int j = 0; j < block; j++) cells[pos + j] = b * block + j; \n" \
    "            gt_seen++; \n" \
    "        } else if (v == thr) { \n" \
    "            if (eq_seen < eq_keep) { \n" \
    "                int pos = cbase + (gt_seen + eq_seen) * block + shift; \n" \
    "                for (int j = 0; j < block; j++) cells[pos + j] = b * block + j; \n" \
    "            } else if (b == bnd) { \n" \
    "                int pos = cbase + (gt_seen + eq_keep) * block; \n" \
    "                for (int j = 0; j < rem; j++) cells[pos + j] = b * block + j; \n" \
    "            } \n" \
    "            eq_seen++; \n" \
    "        } else if (b == bnd) { \n" \
    "            int ke = (eq_seen < eq_keep) ? eq_seen : eq_keep; \n" \
    "            int pos = cbase + (gt_seen + ke) * block; \n" \
    "            for (int j = 0; j < rem; j++) cells[pos + j] = b * block + j; \n" \
    "        } \n" \
    "    } \n" \
    "    int tpos = cbase + kb * block + rem; \n" \
    "    for (int i = 0; i < tail; i++) cells[tpos + i] = nbid * block + i; \n" \
    "} \n"

#endif /* ACE_BUILTIN_RTC_SRC_H */
