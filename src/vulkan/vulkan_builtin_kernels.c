/**
 * @file vulkan_builtin_kernels.c
 * @brief Vulkan 后端内置高性能内核
 *
 * 内置内核由后端持有源码并注册，调用方通过同一 ACE_INVOKE / inline 封装使用，
 * 不区分设备。S<=128 走自包含的 row-group 共享内存归约路径（软件渲染器自动
 * 切换为无屏障串行变体）；S>128 走一线程一列的通用路径，任意形状都有实现。
 */
#include "vulkan_backend.h"
#include "../builtin_rtc_src.h"

#include <string.h>

#ifdef VULKAN_AVAILABLE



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
    def.src = fast ? ACE_BUILTIN_GDN_STEP_ROWGROUP_SRC : ACE_BUILTIN_GDN_STEP_SERIAL_SRC;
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

/* 内置 GDN 多 token 扫描：通用源码落地（每 token 仍读写 state），语义等价于
 * 按 token 顺序调用 builtin_gdn_step T 次。
 * args 布局：S,h_k,h_v,pair_mode,T,q,k,v,gate,beta,state,o */
ace_error_t vk_builtin_gdn_scan_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream) {
    (void)cfg;
    if (!dev || nargs != 13 || !args || !sizes) return ACE_ERROR_INVALID;

    int S = *(const int*)args[0];
    int h_v = *(const int*)args[2];
    int T = *(const int*)args[4];
    if (S <= 0 || h_v <= 0 || T <= 0) return ACE_ERROR_INVALID;

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3003;
    def.name = "builtin_gdn_scan";
    def.src = ACE_BUILTIN_GDN_SCAN_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)h_v * (size_t)S, 256);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置量化 GEMV（builtin_gemv / builtin_gemv_batch）
 *
 * Vulkan 后端以自包含源码实现（GLSL 翻译器注入后端内部量化解码 DSL）：
 *   builtin_gemv      (T* x, unsigned int* w, float* sc, T* y, int N, int K, int fmt)
 *   builtin_gemv_batch(T* x, unsigned int* w, T* y, int N, int K, int M, int fmt)
 * ---------------------------------------------------------------------------- */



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
    def.id = -3014;   /* 与 builtin_gdn_scan 区分开（模块按 id 缓存） */
    def.name = "builtin_gemv";
    def.src = ACE_BUILTIN_GEMV_SRC;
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
    if (!dev || nargs != 8 || !args || !sizes) return ACE_ERROR_INVALID;
    int N = *(const int*)args[4];
    int K = *(const int*)args[5];
    int M = *(const int*)args[6];
    int fmt = *(const int*)args[7];
    if (N <= 0 || K <= 0 || M <= 0) return ACE_ERROR_INVALID;

    /* Q8_PACKED 要行缩放，走带 sc 的源码；其余格式的内核没有 sc 参数，
     * 把参数表压回 7 项后走原路径。 */
    if (fmt == (int)ACE_DTYPE_Q8_PACKED) {
        ace_kernel_def_t qdef;
        memset(&qdef, 0, sizeof(qdef));
        qdef.id = -3013;   /* 不与其它内核共用 id：Vulkan 按 id 缓存模块 */
        qdef.name = "builtin_gemv_batch_q8";
        qdef.src = ACE_BUILTIN_GEMV_BATCH_Q8_SRC;
        qdef.dtype = (int)dtype;
        qdef.config = NULL;
        ace_launch_config_t qc = {
            {(size_t)N, 1, 1},
            {256, 1, 1},
            0
        };
        return vk_builtin_submit(dev, &qdef, &qc, args, sizes, nargs, stream);
    }

    void* a7[8];
    int s7[8];
    int n7 = 0;
    for (int i = 0; i < nargs; i++) {
        if (i == 2) continue;   /* 跳过 sc */
        a7[n7] = args[i];
        s7[n7] = sizes[i];
        n7++;
    }

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3004;
    def.name = "builtin_gemv_batch";
    def.src = ACE_BUILTIN_GEMV_BATCH_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {
        {(size_t)((N + 15) / 16), 1, 1},
        {256, 1, 1},
        0
    };
    return vk_builtin_submit(dev, &def, &c, a7, s7, n7, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 GQA+int8-KV 注意力（builtin_attention）
 *
 * Vulkan 后端以自包含源码实现（一个工作项处理一个 (m, h)，流式遍历可见
 * KV，寄存器 online softmax）。参数 ABI：
 *   (int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
 *    T* Q, signed char* Kq, signed char* Vq, float* Ksc, float* Vsc, T* O)
 * ---------------------------------------------------------------------------- */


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
    def.src = ACE_BUILTIN_ATTENTION_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)H, 64);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置稀疏选择注意力（builtin_attention_sel，v1.30.0，Qwen4 QSA）
 *
 * 自包含源码：一工作项处理一个 (m, h)，串行遍历该行的选择列表（ncells[m] < 0
 * 时按因果窗口全量算），在线 softmax 写回。参数 ABI：
 *   (int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
 *    T* Q, signed char* Kq, signed char* Vq, float* Ksc, float* Vsc,
 *    int* cells, int* ncells, int sel_stride, T* O)
 * ---------------------------------------------------------------------------- */

ace_error_t vk_builtin_attention_sel_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream) {
    (void)cfg;
    if (!dev || nargs != 17 || !args || !sizes) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int N = *(const int*)args[1];
    int H = *(const int*)args[2];
    int Hkv = *(const int*)args[3];
    int D = *(const int*)args[4];
    int sel_stride = *(const int*)args[15];
    if (M <= 0 || N <= 0 || H <= 0 || Hkv <= 0 || D <= 0 || D > 256) {
        return ACE_ERROR_INVALID;
    }
    if (Hkv > H || (H % Hkv) != 0 || sel_stride <= 0) return ACE_ERROR_INVALID;

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3015;
    def.name = "builtin_attention_sel";
    def.src = ACE_BUILTIN_ATTENTION_SEL_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)H, 64);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 QSA indexer（builtin_qsa_block_score / builtin_qsa_block_topk，v1.32.0）
 *
 * 自包含源码（与 OpenCL / HIPRTC 共用一份，见 src/builtin_rtc_src.h）：
 *   score：一工作项算一个 (m, b)，串行 Hq×D 点积；
 *   topk ：一工作项一行，float 二分找阈值后按下标升序输出 cells。
 * 全部 FP32（indexer key 在 Strata 里就是 FP32）。参数 ABI：
 *   score：(int M, int nblk, int Hq, int D, float* Q, float* K, float* S, int sstride)
 *   topk ：(int M, int N, int block, int top_k, int nblk, int sstride,
 *           float* S, int* cells, int* ncells, int sel_stride)
 * ---------------------------------------------------------------------------- */

ace_error_t vk_builtin_qsa_block_score_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream) {
    (void)cfg;
    if (!dev || nargs != 8 || !args || !sizes) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int nblk = *(const int*)args[1];
    int Hq = *(const int*)args[2];
    int D = *(const int*)args[3];
    int sstride = *(const int*)args[7];
    if (M <= 0 || nblk <= 0 || Hq <= 0 || D <= 0 || sstride < nblk) {
        return ACE_ERROR_INVALID;
    }

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3016;
    def.name = "builtin_qsa_block_score";
    def.src = ACE_BUILTIN_QSA_SCORE_SRC;
    def.dtype = (int)ACE_DTYPE_FLOAT32;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)nblk, 64);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t vk_builtin_qsa_block_topk_launch(void* dev, ace_dtype_t dtype,
                                             const ace_launch_config_t* cfg,
                                             void** args, int* sizes, int nargs,
                                             void* stream) {
    (void)cfg;
    if (!dev || nargs != 10 || !args || !sizes) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int N = *(const int*)args[1];
    int block = *(const int*)args[2];
    int top_k = *(const int*)args[3];
    int nblk = *(const int*)args[4];
    int sstride = *(const int*)args[5];
    int sel_stride = *(const int*)args[9];
    if (M <= 0 || N <= 0 || block <= 0 || block > 64 || top_k <= 0 || nblk <= 0) {
        return ACE_ERROR_INVALID;
    }
    /* cells / ncells 必填：RTC 版本（OpenCL / Vulkan）无法接受空 buffer */
    if (sstride < nblk || sel_stride <= 0) return ACE_ERROR_INVALID;
    if (!args[7] || !args[8]) return ACE_ERROR_INVALID;

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -3017;
    def.name = "builtin_qsa_block_topk";
    def.src = ACE_BUILTIN_QSA_TOPK_SRC;
    def.dtype = (int)ACE_DTYPE_FLOAT32;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)M, 1);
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
    def.src = ACE_BUILTIN_TOPK_SOFTMAX_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)T, 64);
    return vk_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* GEMV + top-K softmax 融合（v1.39.0）：Vulkan 端以等价的两步实现。 */
ace_error_t vk_builtin_gemv_topk_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream) {
    if (!dev || nargs != 10 || !args || !sizes) return ACE_ERROR_INVALID;
    int fmt = (int)ACE_DTYPE_Q8_PACKED;
    void* g[7] = {args[0], args[1], args[2], args[3], args[4], args[5], &fmt};
    int gs[7] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int)};
    ace_error_t rc = vk_builtin_gemv_launch(dev, dtype, cfg, g, gs, 7, stream);
    if (rc != ACE_OK) return rc;
    int T = 1;
    void* t[7] = {&T, args[4], args[6], args[7], args[3], args[8], args[9]};
    int ts[7] = {(int)sizeof(int), (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                 0, 0, 0};
    return vk_builtin_topk_softmax_launch(dev, dtype, cfg, t, ts, 7, stream);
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
    def.src = ACE_BUILTIN_MOE_COMBINE_SRC;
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
    /* 256 值一块的原始块格式是"形状类"，本后端的仿射解码面没实现它们：能力缺失
     * 返回 NOT_SUPPORTED（调用方可回退），不是调用方参数错
     * （docs/CAPABILITY_OWNERSHIP_DESIGN.md §2.3）。 */
    if (ace_dtype_pack_info((ace_dtype_t)fmt).elems == 256)
        return ACE_ERROR_NOT_SUPPORTED;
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
