/**
 * @file vulkan_builtin_kernels.c
 * @brief Vulkan 后端内置高性能内核
 *
 * 内置内核由后端持有源码并注册，调用方通过同一 ACE_INVOKE / inline 封装使用，
 * 不区分设备。S<=128 走自包含的 row-group 共享内存归约路径（软件渲染器自动
 * 切换为无屏障串行变体）；S>128 走一线程一列的通用路径，任意形状都有实现。
 */
#include "vulkan_backend.h"

#include <string.h>

#ifdef VULKAN_AVAILABLE

static const char* VK_BUILTIN_GDN_STEP_ROWGROUP_SRC =
    "void builtin_gdn_step(int S, int h_k, int h_v, int pair_mode, \n"
    "                      T* q, T* k, T* v, \n"
    "                      float* gate, float* beta, \n"
    "                      float* state, T* o) { \n"
    "    ACE_SHARED(float, work, 256); \n"
    "    int head = BID_X; \n"
    "    int col = BID_Y * 32 + LID_X; \n"
    "    int rg = LID_Y; \n"
    "    int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k); \n"
    "    int rpg = (S + 7) / 8; \n"
    "    float s[16]; \n"
    "    for (int r = 0; r < 16; r++) { \n"
    "        int i = rg * rpg + r; \n"
    "        s[r] = (r < rpg && col < S && i < S) \n"
    "            ? state[((i * h_v) + head) * S + col] : 0.0f; \n"
    "    } \n"
    "    float g = kexp(gate[head]); \n"
    "    float b = beta[head]; \n"
    "    float sk = 0.0f; \n"
    "    for (int r = 0; r < rpg; r++) { \n"
    "        int i = rg * rpg + r; \n"
    "        if (col < S && i < S) \n"
    "            sk += (s[r] * g) * k_to_float(k[qh * S + i]); \n"
    "    } \n"
    "    work[rg * 32 + LID_X] = sk; \n"
    "    BARRIER(); \n"
    "    float tot = 0.0f; \n"
    "    for (int grp = 0; grp < 8; grp++) tot += work[grp * 32 + LID_X]; \n"
    "    float d = (col < S) ? (k_to_float(v[head * S + col]) - tot) * b : 0.0f; \n"
    "    float ov = 0.0f; \n"
    "    for (int r = 0; r < rpg; r++) { \n"
    "        int i = rg * rpg + r; \n"
    "        if (col < S && i < S) { \n"
    "            float kk = k_to_float(k[qh * S + i]); \n"
    "            float si = s[r] * g + kk * d; \n"
    "            state[((i * h_v) + head) * S + col] = si; \n"
    "            ov += si * k_to_float(q[qh * S + i]); \n"
    "        } \n"
    "    } \n"
    "    work[rg * 32 + LID_X] = ov; \n"
    "    BARRIER(); \n"
    "    if (rg == 0 && col < S) { \n"
    "        float tot_o = 0.0f; \n"
    "        for (int grp = 0; grp < 8; grp++) tot_o += work[grp * 32 + LID_X]; \n"
    "        o[head * S + col] = k_from_float(tot_o * krsqrt((float)S)); \n"
    "    } \n"
    "} \n";

static const char* VK_BUILTIN_GDN_STEP_SERIAL_SRC =
    "void builtin_gdn_step(int S, int h_k, int h_v, int pair_mode, \n"
    "                      T* q, T* k, T* v, \n"
    "                      float* gate, float* beta, \n"
    "                      float* state, T* o) { \n"
    "    int idx = GID; \n"
    "    int cols = h_v * S; \n"
    "    if (idx >= cols) return; \n"
    "    int h = idx / S; \n"
    "    int j = idx - h * S; \n"
    "    int qh = (pair_mode == 0) ? (h / (h_v / h_k)) : (h % h_k); \n"
    "    float g = kexp(gate[h]); \n"
    "    float b = beta[h]; \n"
    "    float sk = 0.0f; \n"
    "    for (int i = 0; i < S; i++) \n"
    "        sk += (state[((i * h_v) + h) * S + j] * g) * k_to_float(k[qh * S + i]); \n"
    "    float d = (k_to_float(v[h * S + j]) - sk) * b; \n"
    "    float ov = 0.0f; \n"
    "    for (int i = 0; i < S; i++) { \n"
    "        float kk = k_to_float(k[qh * S + i]); \n"
    "        int off = ((i * h_v) + h) * S + j; \n"
    "        float si = state[off] * g + kk * d; \n"
    "        state[off] = si; \n"
    "        ov += si * k_to_float(q[qh * S + i]); \n"
    "    } \n"
    "    o[h * S + j] = k_from_float(ov * krsqrt((float)S)); \n"
    "} \n";

/* 提交封装：Vulkan 内置路径为同步提交；若传入流，先等待流上先前工作完成
 * （保证与流内先前操作顺序一致；无异步重叠，语义正确）。 */
static ace_error_t vk_builtin_submit(void* dev, ace_kernel_def_t* def,
                                     ace_launch_config_t* c,
                                     void** args, int* sizes, int nargs, void* stream) {
    if (stream) {
        ace_error_t se = vk_runtime_stream_sync(stream);
        if (se != ACE_OK) return se;
    }
    size_t arg_sizes[32];
    for (int i = 0; i < nargs; i++) arg_sizes[i] = (size_t)sizes[i];
    return vk_kernel_launch(dev, def, c, args, arg_sizes, nargs);
}

ace_error_t vk_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream) {
    (void)cfg;
    if (!dev || nargs != 11 || !args || !sizes) return ACE_ERROR_INVALID;

    int S = *(const int*)args[0];
    int h_v = *(const int*)args[2];
    if (S <= 0 || h_v <= 0) return ACE_ERROR_INVALID;

    int fast = (S <= 128);
    /* 软件渲染器的共享内存归约不可靠：直接走无屏障串行通用路径。 */
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    const char* dname = (d && d->dev) ? d->dev->props.deviceName : "";
    if (strstr(dname, "llvmpipe") || strstr(dname, "softpipe") ||
        strstr(dname, "SwiftShader") || strstr(dname, "lavapipe")) {
        fast = 0;
    }
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = fast ? -3001 : -3002;
    def.name = "builtin_gdn_step";
    def.src = fast ? VK_BUILTIN_GDN_STEP_ROWGROUP_SRC : VK_BUILTIN_GDN_STEP_SERIAL_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c;
    if (fast) {
        c = (ace_launch_config_t){
            {(size_t)h_v, (size_t)((S + 31) / 32), 1},
            {32, 8, 1},
            0
        };
    } else {
        c = ace_launch_1d((size_t)h_v * (size_t)S, 256);
    }

    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置量化 GEMV（builtin_gemv / builtin_gemv_batch）
 *
 * Vulkan 后端以自包含源码实现（GLSL 翻译器注入后端内部量化解码 DSL）：
 *   builtin_gemv      (T* x, unsigned int* w, float* sc, T* y, int N, int K, int fmt)
 *   builtin_gemv_batch(T* x, unsigned int* w, T* y, int N, int K, int M, int fmt)
 * ---------------------------------------------------------------------------- */

static const char* VK_BUILTIN_GEMV_SRC =
    "void builtin_gemv(T* x, unsigned int* w, float* sc, T* y, int N, int K, int fmt) {\n"
    "    ACE_SHARED(float, work, 256);\n"
    "    if (fmt == 10) { k_gemv_q8(x, w, sc, y, N, K, work); }\n"
    "    else { k_gemv_quant(x, w, fmt, y, N, K, work); }\n"
    "}\n";

static const char* VK_BUILTIN_GEMV_BATCH_SRC =
    "void builtin_gemv_batch(T* x, unsigned int* w, T* y, int N, int K, int M, int fmt) {\n"
    "    ACE_SHARED(float, work, 256);\n"
    "    k_gemv_quant_batch(x, w, fmt, y, N, K, M, work);\n"
    "}\n";

ace_error_t vk_builtin_gemv_launch(void* dev, ace_dtype_t dtype,
                                   const ace_launch_config_t* cfg,
                                   void** args, int* sizes, int nargs,
                                   void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int N = *(const int*)args[4];
    int K = *(const int*)args[5];
    int fmt = *(const int*)args[6];
    if (N <= 0 || K <= 0) return ACE_ERROR_INVALID;

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3003;
    def.name = "builtin_gemv";
    def.src = VK_BUILTIN_GEMV_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c;
    if (fmt == (int)ACE_DTYPE_Q8_PACKED) {
        c = (ace_launch_config_t){{(size_t)N, 1, 1}, {256, 1, 1}, 0};
    } else {
        c = (ace_launch_config_t){{(size_t)((N + 15) / 16), 1, 1}, {256, 1, 1}, 0};
    }
    void* arg_ptrs[32];
    for (int i = 0; i < nargs; i++) arg_ptrs[i] = args[i];
    /* 非 Q8_PACKED 格式内核不会访问 sc；绑定一个有效缓冲区以通过参数校验。 */
    if (sizes[2] <= 0 && !arg_ptrs[2]) arg_ptrs[2] = arg_ptrs[1];
    return vk_builtin_submit(dev, &def, &c, arg_ptrs, sizes, nargs, stream);
}

ace_error_t vk_builtin_gemv_batch_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int N = *(const int*)args[3];
    int K = *(const int*)args[4];
    int M = *(const int*)args[5];
    int fmt = *(const int*)args[6];
    if (N <= 0 || K <= 0 || M <= 0) return ACE_ERROR_INVALID;
    if (fmt == (int)ACE_DTYPE_Q8_PACKED) return ACE_ERROR_INVALID;  /* batch ABI 无 sc */

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3004;
    def.name = "builtin_gemv_batch";
    def.src = VK_BUILTIN_GEMV_BATCH_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {
        {(size_t)((N + 15) / 16), 1, 1},
        {256, 1, 1},
        0
    };
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 GQA+int8-KV 注意力（builtin_attention）
 *
 * Vulkan 后端以自包含源码实现（一个工作项处理一个 (m, h)，流式遍历可见
 * KV，寄存器 online softmax）。参数 ABI：
 *   (int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
 *    T* Q, signed char* Kq, signed char* Vq, float* Ksc, float* Vsc, T* O)
 * ---------------------------------------------------------------------------- */

/* v1.16.0：acc 上界 256（原来只有 128），D=256（Qwen4 head_dim=256）
 * 时不再写穿私有栈；D<=128 的行为与之前一致。 */
static const char* VK_BUILTIN_ATTENTION_SRC =
    "void builtin_attention(int M, int N, int H, int Hkv, int D, \n"
    "                       float scale, int causal, int winsz, \n"
    "                       T* Q, signed char* Kq, signed char* Vq, \n"
    "                       float* Ksc, float* Vsc, T* O) { \n"
    "    int idx = GID; \n"
    "    if (idx >= M * H) return; \n"
    "    int m = idx / H; \n"
    "    int h = idx - m * H; \n"
    "    int gq = H / Hkv; \n"
    "    int hk = h / gq; \n"
    "    float acc[256]; \n"
    "    float mx = -1e30f; \n"
    "    float den = 0.0f; \n"
    "    for (int d = 0; d < 256; d++) acc[d] = 0.0f; \n"
    "    int qbase = idx * D; \n"
    "    int cur = N - M + m; \n"
    "    int lo = 0; \n"
    "    int hi = N; \n"
    "    if (causal != 0 && hi > cur + 1) hi = cur + 1; \n"
    "    if (winsz > 0) { int wl = cur - winsz + 1; if (wl > lo) lo = wl; } \n"
    "    if (lo < 0) lo = 0; \n"
    "    for (int n = lo; n < hi; n++) { \n"
    "        int kvbase = (n * Hkv + hk) * D; \n"
    "        float ks = Ksc[n * Hkv + hk]; \n"
    "        float vs = Vsc[n * Hkv + hk]; \n"
    "        float score = 0.0f; \n"
    "        for (int d = 0; d < D; d++) \n"
    "            score += k_to_float(Q[qbase + d]) * (float)Kq[kvbase + d] * ks; \n"
    "        score = score * scale; \n"
    "        float nmx = kmax(score, mx); \n"
    "        float alpha = kexp(mx - nmx); \n"
    "        float p = kexp(score - nmx); \n"
    "        for (int d = 0; d < D; d++) { \n"
    "            float v = (float)Vq[kvbase + d] * vs; \n"
    "            acc[d] = acc[d] * alpha + p * v; \n"
    "        } \n"
    "        den = den * alpha + p; \n"
    "        mx = nmx; \n"
    "    } \n"
    "    float inv = (den > 0.0f) ? (1.0f / den) : 0.0f; \n"
    "    for (int d = 0; d < D; d++) \n"
    "        O[qbase + d] = k_from_float(acc[d] * inv); \n"
    "} \n";

ace_error_t vk_builtin_attention_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream) {
    (void)cfg;
    if (!dev || nargs != 14 || !args || !sizes) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int N = *(const int*)args[1];
    int H = *(const int*)args[2];
    int Hkv = *(const int*)args[3];
    int D = *(const int*)args[4];
    if (M <= 0 || N <= 0 || H <= 0 || Hkv <= 0 || D <= 0 || D > 256) {
        return ACE_ERROR_INVALID;
    }
    if (Hkv > H || (H % Hkv) != 0) return ACE_ERROR_INVALID;

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3005;
    def.name = "builtin_attention";
    def.src = VK_BUILTIN_ATTENTION_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)H, 64);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 MoE 路由 top-k softmax（builtin_topk_softmax）
 *
 * 自包含源码：一工作项处理一个 token（串行扫描 E 个专家 + K 轮 argmax）。
 * 参数 ABI：
 *   (int T, int E, int K, int normalize,
 *    float* logits, int* idx, float* weights)
 * ---------------------------------------------------------------------------- */

static const char* VK_BUILTIN_TOPK_SOFTMAX_SRC =
    "void builtin_topk_softmax(int nt, int ne, int nk, int normalize, \n"
    "                          float* logits, int* idx, float* weights) { \n"
    "    int t = GID; \n"
    "    if (t >= nt) return; \n"
    "    int base = t * ne; \n"
    "    float mx = -1e30f; \n"
    "    for (int e = 0; e < ne; e++) { float v = logits[base + e]; if (v > mx) mx = v; } \n"
    "    float den = 0.0f; \n"
    "    for (int e = 0; e < ne; e++) den += kexp(logits[base + e] - mx); \n"
    "    float inv = (den > 0.0f) ? (1.0f / den) : 0.0f; \n"
    "    float prev_v = 1e30f; int prev_e = -1; \n"
    "    float wsum = 0.0f; \n"
    "    for (int k = 0; k < nk; k++) { \n"
    "        float bv = -1e30f; int be = 0; \n"
    "        for (int e = 0; e < ne; e++) { \n"
    "            float v = logits[base + e]; \n"
    "            if (!(v < prev_v || (v == prev_v && e > prev_e))) continue; \n"
    "            if (v > bv) { bv = v; be = e; } \n"
    "        } \n"
    "        idx[t * nk + k] = be; \n"
    "        float w = kexp(bv - mx) * inv; \n"
    "        weights[t * nk + k] = w; \n"
    "        wsum += w; \n"
    "        prev_v = bv; prev_e = be; \n"
    "    } \n"
    "    if (normalize != 0 && wsum > 0.0f) { \n"
    "        float wi = 1.0f / wsum; \n"
    "        for (int k = 0; k < nk; k++) weights[t * nk + k] *= wi; \n"
    "    } \n"
    "} \n";

ace_error_t vk_builtin_topk_softmax_launch(void* dev, ace_dtype_t dtype,
                                           const ace_launch_config_t* cfg,
                                           void** args, int* sizes, int nargs,
                                           void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int E = *(const int*)args[1];
    int K = *(const int*)args[2];
    if (T <= 0 || E <= 0 || K <= 0 || K > E) return ACE_ERROR_INVALID;

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3006;
    def.name = "builtin_topk_softmax";
    def.src = VK_BUILTIN_TOPK_SOFTMAX_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)T, 64);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 MoE 路由重排 / 专家 tile 分配 / gather / combine 与 INT8 GEMM
 *
 * 自包含源码（与 CUDA/HIP 语义一致）：
 *   builtin_moe_route     单工作项串行（offsets + slot_map，组内按 (t,k) 顺序）
 *   builtin_moe_tile_alloc 单工作项串行（专家 tile 列表）
 *   builtin_moe_gather    一工作项一个 (t,k) 行，循环 D 复制
 *   builtin_moe_combine   一工作项一个输出元素 (t,d)，循环 K 加权聚合
 *   builtin_gemm          一工作项一个输出元素 (m,n)，按 fmt/afmt 反量化累加
 * ---------------------------------------------------------------------------- */

static const char* VK_BUILTIN_MOE_ROUTE_SRC =
    "void builtin_moe_route(int Tn, int K, int E, int* idx, int* offsets, int* slot_map) { \n"
    "    if (GID != 0) return; \n"
    "    int total = Tn * K; \n"
    "    int cur = 0; \n"
    "    for (int e = 0; e < E; e++) { \n"
    "        offsets[e] = cur; \n"
    "        for (int pos = 0; pos < total; pos++) \n"
    "            if (idx[pos] == e) slot_map[pos] = cur++; \n"
    "    } \n"
    "    offsets[E] = cur; \n"
    "} \n";

static const char* VK_BUILTIN_MOE_TILE_ALLOC_SRC =
    "void builtin_moe_tile_alloc(int E, int TM, int* offsets, \n"
    "                            int* tile_expert, int* tile_row0, int* num_tiles) { \n"
    "    if (GID != 0) return; \n"
    "    int t = 0; \n"
    "    for (int e = 0; e < E; e++) { \n"
    "        int row0 = offsets[e]; \n"
    "        int n = offsets[e + 1] - row0; \n"
    "        int nt = (n + TM - 1) / TM; \n"
    "        for (int j = 0; j < nt; j++) { \n"
    "            tile_expert[t] = e; \n"
    "            tile_row0[t] = row0 + j * TM; \n"
    "            t++; \n"
    "        } \n"
    "    } \n"
    "    num_tiles[0] = t; \n"
    "} \n";

static const char* VK_BUILTIN_MOE_GATHER_SRC =
    "void builtin_moe_gather(int Tn, int K, int D, T* x, int* slot_map, float* weights, \n"
    "                        T* sorted_x, float* sorted_weights) { \n"
    "    int pos = GID; \n"
    "    int total = Tn * K; \n"
    "    if (pos >= total) return; \n"
    "    int t = pos / K; \n"
    "    int slot = slot_map[pos]; \n"
    "    sorted_weights[slot] = weights[pos]; \n"
    "    for (int d = 0; d < D; d++) \n"
    "        sorted_x[slot * D + d] = k_from_float(k_to_float(x[t * D + d])); \n"
    "} \n";

static const char* VK_BUILTIN_MOE_COMBINE_SRC =
    "void builtin_moe_combine(int Tn, int K, int D, T* sorted_y, int* slot_map, \n"
    "                         float* weights, T* out) { \n"
    "    int idx = GID; \n"
    "    int total = Tn * D; \n"
    "    if (idx >= total) return; \n"
    "    int t = idx / D; \n"
    "    int d = idx - t * D; \n"
    "    float acc = 0.0f; \n"
    "    for (int k = 0; k < K; k++) { \n"
    "        int pos = t * K + k; \n"
    "        int slot = slot_map[pos]; \n"
    "        acc += weights[pos] * k_to_float(sorted_y[slot * D + d]); \n"
    "    } \n"
    "    out[idx] = k_from_float(acc); \n"
    "} \n";

static const char* VK_BUILTIN_GEMM_SRC =
    "void builtin_gemm(int M, int N, int K, int fmt, int afmt, \n"
    "    T* x, signed char* xq, float* xsc, unsigned int* w, float* sc, T* y) { \n"
    "    if (fmt != 10) return; \n"
    "    int idx = GID; \n"
    "    int total = M * N; \n"
    "    if (idx >= total) return; \n"
    "    int m = idx / N; \n"
    "    int n = idx - m * N; \n"
    "    int kw = (K + 3) >> 2; \n"
    "    int scw = (K + 31) >> 5; \n"
    "    float acc = 0.0f; \n"
    "    if (afmt == 1) { \n"
    "        for (int kb = 0; kb < scw; kb++) { \n"
    "            int k0 = kb << 5; \n"
    "            int k1 = k0 + 32; if (k1 > K) k1 = K; \n"
    "            int isum = 0; \n"
    "            for (int k = k0; k < k1; k++) { \n"
    "                uint word = w[n * kw + (k >> 2)]; \n"
    "                int q = (int)((word >> ((k & 3) * 8)) & 0xFFu); \n"
    "                if (q >= 128) q -= 256; \n"
    "                isum += (int)xq[m * K + k] * q; \n"
    "            } \n"
    "            acc += (float)isum * xsc[m * scw + kb] * sc[n * scw + kb]; \n"
    "        } \n"
    "    } else { \n"
    "        for (int k = 0; k < K; k++) { \n"
    "            uint word = w[n * kw + (k >> 2)]; \n"
    "            int q = (int)((word >> ((k & 3) * 8)) & 0xFFu); \n"
    "            if (q >= 128) q -= 256; \n"
    "            acc += k_to_float(x[m * K + k]) * (float)q * sc[n * scw + (k >> 5)]; \n"
    "        } \n"
    "    } \n"
    "    y[idx] = k_from_float(acc); \n"
    "} \n";

static const char* VK_BUILTIN_MOE_GEMM_SRC =
    "void builtin_moe_gemm(int E, int N, int K, int TM, int cap, int fmt, int afmt, \n"
    "    int* tile_expert, int* tile_row0, int* offsets, int* num_tiles, \n"
    "    T* sorted_x, signed char* sorted_xq, float* sorted_xsc, \n"
    "    unsigned int* w, float* sc, T* sorted_y) { \n"
    "    if (fmt != 10) return; \n"
    "    int idx = GID; \n"
    "    int total = cap * N; \n"
    "    if (idx >= total) return; \n"
    "    int tile = idx / N; \n"
    "    int n = idx - tile * N; \n"
    "    if (tile >= num_tiles[0]) return; \n"
    "    int e = tile_expert[tile]; \n"
    "    int row0 = tile_row0[tile]; \n"
    "    int row_end = row0 + TM; \n"
    "    int lim = offsets[e + 1]; \n"
    "    if (row_end > lim) row_end = lim; \n"
    "    int kw = (K + 3) >> 2; \n"
    "    int scw = (K + 31) >> 5; \n"
    "    int roww = e * N + n; \n"
    "    int wbase = roww * kw; \n"
    "    int sbase = roww * scw; \n"
    "    for (int r = row0; r < row_end; r++) { \n"
    "        float acc = 0.0f; \n"
    "        if (afmt == 1) { \n"
    "            for (int kb = 0; kb < scw; kb++) { \n"
    "                int k0 = kb << 5; \n"
    "                int k1 = k0 + 32; if (k1 > K) k1 = K; \n"
    "                int isum = 0; \n"
    "                for (int k = k0; k < k1; k++) { \n"
    "                    uint word = w[wbase + (k >> 2)]; \n"
    "                    int q = (int)((word >> ((k & 3) * 8)) & 0xFFu); \n"
    "                    if (q >= 128) q -= 256; \n"
    "                    isum += (int)sorted_xq[r * K + k] * q; \n"
    "                } \n"
    "                acc += (float)isum * sorted_xsc[r * scw + kb] * sc[sbase + kb]; \n"
    "            } \n"
    "        } else { \n"
    "            for (int kb = 0; kb < scw; kb++) { \n"
    "                int k0 = kb << 5; \n"
    "                int k1 = k0 + 32; if (k1 > K) k1 = K; \n"
    "                float amax = 0.0f; \n"
    "                for (int k = k0; k < k1; k++) { \n"
    "                    float v = k_to_float(sorted_x[r * K + k]); \n"
    "                    float av = v < 0.0f ? -v : v; \n"
    "                    if (av > amax) amax = av; \n"
    "                } \n"
    "                float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f; \n"
    "                float inv = 1.0f / scale; \n"
    "                int isum = 0; \n"
    "                for (int k = k0; k < k1; k++) { \n"
    "                    uint word = w[wbase + (k >> 2)]; \n"
    "                    int q = (int)((word >> ((k & 3) * 8)) & 0xFFu); \n"
    "                    if (q >= 128) q -= 256; \n"
    "                    float xv = k_to_float(sorted_x[r * K + k]) * inv; \n"
    "                    int qx = (int)(xv >= 0.0f ? (xv + 0.5f) : (xv - 0.5f)); \n"
    "                    if (qx > 127) qx = 127; \n"
    "                    if (qx < -127) qx = -127; \n"
    "                    isum += qx * q; \n"
    "                } \n"
    "                acc += (float)isum * scale * sc[sbase + kb]; \n"
    "            } \n"
    "        } \n"
    "        sorted_y[r * N + n] = k_from_float(acc); \n"
    "    } \n"
    "} \n";

ace_error_t vk_builtin_moe_route_launch(void* dev, ace_dtype_t dtype,
                                                 const ace_launch_config_t* cfg,
                                                 void** args, int* sizes, int nargs,
                                                 void* stream) {
    (void)cfg; (void)dtype;
    if (!dev || nargs != 6 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int E = *(const int*)args[2];
    if (T <= 0 || K <= 0 || E <= 0) return ACE_ERROR_INVALID;
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3007;
    def.name = "builtin_moe_route";
    def.src = VK_BUILTIN_MOE_ROUTE_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d(1, 1);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t vk_builtin_moe_tile_alloc_launch(void* dev, ace_dtype_t dtype,
                                                      const ace_launch_config_t* cfg,
                                                      void** args, int* sizes, int nargs,
                                                      void* stream) {
    (void)cfg; (void)dtype;
    if (!dev || nargs != 6 || !args || !sizes) return ACE_ERROR_INVALID;
    int E = *(const int*)args[0];
    int TM = *(const int*)args[1];
    if (E <= 0 || TM <= 0) return ACE_ERROR_INVALID;
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3008;
    def.name = "builtin_moe_tile_alloc";
    def.src = VK_BUILTIN_MOE_TILE_ALLOC_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d(1, 1);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t vk_builtin_moe_gather_launch(void* dev, ace_dtype_t dtype,
                                                  const ace_launch_config_t* cfg,
                                                  void** args, int* sizes, int nargs,
                                                  void* stream) {
    (void)cfg;
    if (!dev || nargs != 8 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int D = *(const int*)args[2];
    if (T <= 0 || K <= 0 || D <= 0) return ACE_ERROR_INVALID;
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) return ACE_ERROR_INVALID;
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3009;
    def.name = "builtin_moe_gather";
    def.src = VK_BUILTIN_MOE_GATHER_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)T * (size_t)K, 64);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t vk_builtin_moe_combine_launch(void* dev, ace_dtype_t dtype,
                                                   const ace_launch_config_t* cfg,
                                                   void** args, int* sizes, int nargs,
                                                   void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int D = *(const int*)args[2];
    if (T <= 0 || K <= 0 || D <= 0) return ACE_ERROR_INVALID;
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) return ACE_ERROR_INVALID;
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3010;
    def.name = "builtin_moe_combine";
    def.src = VK_BUILTIN_MOE_COMBINE_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)T * (size_t)D, 64);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t vk_builtin_gemm_launch(void* dev, ace_dtype_t dtype,
                                  const ace_launch_config_t* cfg,
                                  void** args, int* sizes, int nargs,
                                  void* stream) {
    (void)cfg;
    if (!dev || nargs != 11 || !args || !sizes) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int N = *(const int*)args[1];
    int K = *(const int*)args[2];
    int fmt = *(const int*)args[3];
    int afmt = *(const int*)args[4];
    if (M <= 0 || N <= 0 || K <= 0) return ACE_ERROR_INVALID;
    if (fmt != (int)ACE_DTYPE_Q8_PACKED) return ACE_ERROR_INVALID;
    if (afmt != (int)ACE_ACT_FMT_T && afmt != (int)ACE_ACT_FMT_INT8)
        return ACE_ERROR_INVALID;
    if (afmt == (int)ACE_ACT_FMT_INT8 && !args[7]) return ACE_ERROR_INVALID;
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) return ACE_ERROR_INVALID;

    void* arg_ptrs[32];
    for (int i = 0; i < nargs; i++) arg_ptrs[i] = args[i];
    if (afmt == (int)ACE_ACT_FMT_T && !arg_ptrs[7]) arg_ptrs[7] = arg_ptrs[8];

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3011;
    def.name = "builtin_gemm";
    def.src = VK_BUILTIN_GEMM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)N, 64);
    return vk_builtin_submit(dev, &def, &c, arg_ptrs, sizes, nargs, stream);
}

ace_error_t vk_builtin_moe_gemm_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream) {
    (void)cfg;
    if (!dev || nargs != 17 || !args || !sizes) return ACE_ERROR_INVALID;
    int E = *(const int*)args[0];
    int N = *(const int*)args[1];
    int K = *(const int*)args[2];
    int TM = *(const int*)args[3];
    int cap = *(const int*)args[4];
    int fmt = *(const int*)args[5];
    int afmt = *(const int*)args[6];
    if (E <= 0 || N <= 0 || K <= 0 || TM <= 0 || cap <= 0) return ACE_ERROR_INVALID;
    if (fmt != (int)ACE_DTYPE_Q8_PACKED) return ACE_ERROR_INVALID;
    if (afmt != (int)ACE_ACT_FMT_T && afmt != (int)ACE_ACT_FMT_INT8)
        return ACE_ERROR_INVALID;
    if (afmt == (int)ACE_ACT_FMT_INT8 && !args[13]) return ACE_ERROR_INVALID;
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) return ACE_ERROR_INVALID;

    void* arg_ptrs[32];
    for (int i = 0; i < nargs; i++) arg_ptrs[i] = args[i];
    if (afmt == (int)ACE_ACT_FMT_T && !arg_ptrs[13]) arg_ptrs[13] = arg_ptrs[14];

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3012;
    def.name = "builtin_moe_gemm";
    def.src = VK_BUILTIN_MOE_GEMM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)cap * (size_t)N, 64);
    return vk_builtin_submit(dev, &def, &c, arg_ptrs, sizes, nargs, stream);
}

#endif /* VULKAN_AVAILABLE */
