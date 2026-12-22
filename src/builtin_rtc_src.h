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
    "                      T* q, T* k, T* v, \n" \
    "                      float* gate, float* beta, \n" \
    "                      float* state, T* o) { \n" \
    "    int idx = GID; \n" \
    "    int cols = h_v * S; \n" \
    "    if (idx >= cols) return; \n" \
    "    int h = idx / S; \n" \
    "    int j = idx - h * S; \n" \
    "    int qh = (pair_mode == 0) ? (h / (h_v / h_k)) : (h % h_k); \n" \
    "    int qs = h_k * S; \n" \
    "    int vs = h_v * S; \n" \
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
    "        o[t * vs + h * S + j] = k_from_float(ov * krsqrt((float)S)); \n" \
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
 * lane 一致，所以那份仍走 DSL 的可移植实现（ace_llm_rmsnorm）。 */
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
    "    for (int j = lid; j < dim; j += BSIZE) { \n" \
    "        float v = k_to_float(x[base + j]); \n" \
    "        s += v * v; \n" \
    "    } \n" \
    "    for (int off = ws / 2; off > 0; off >>= 1) s += k_shuffle_down(s, off); \n" \
    "    if (lane == 0) red[wid] = s; \n" \
    "    BARRIER(); \n" \
    "    float tot = 0.0f; \n" \
    "    for (int i = 0; i < nw; i++) tot += red[i]; \n" \
    "    float inv = krsqrt(tot / (float)dim + eps); \n" \
    "    for (int j = lid; j < dim; j += BSIZE) \n" \
    "        out[base + j] = k_from_float(k_to_float(x[base + j]) * inv * k_to_float(weight[j])); \n" \
    "} \n"

#endif /* ACE_BUILTIN_RTC_SRC_H */
