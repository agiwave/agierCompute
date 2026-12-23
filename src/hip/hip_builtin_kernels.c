/**
 * @file hip_builtin_kernels.c
 * @brief HIP 后端内置高性能内核
 *
 * 与 CUDA 同名内置内核走同一调用接口，按 AMD wave 宽度自适应：一个 wave
 * (gfx906 为 64 lane，其他为 32 lane) 处理一个 value 列，lane 通过
 * __shfl_down 在 wave 内归约，无共享内存与块内屏障。调用方仍只写一份
 * ACE_INVOKE / inline 封装，不区分设备。
 */
#include "hip_backend.h"
#include "../builtin_rtc_src.h"

#include <string.h>

#ifdef HIP_AVAILABLE

/*
 * GDN step：每个 block 处理 128 列（warps * warpSize = 128）。
 * S<=128 且 wave64 时每 lane 持 2 行 state 寄存器（快速路径）；其余情况
 * （S>128 或 wave32）走两遍扫描的通用路径，任意 S 都有实现、无形状例外。
 * 参数 ABI 与 ACE_KERNEL(builtin_gdn_step, ...) 完全一致。
 */
/* 回退路径提交：stream == NULL 同步，stream != NULL 异步提交到流。 */
static ace_error_t hip_builtin_submit(void* dev, ace_kernel_def_t* def,
                                      ace_launch_config_t* c,
                                      void** args, int* sizes, int nargs, void* stream) {
    size_t arg_sizes[32];
    for (int i = 0; i < nargs; i++) arg_sizes[i] = (size_t)sizes[i];
    if (stream)
        return hip_kernel_launch_async(dev, def, c, args, arg_sizes, nargs, stream);
    return hip_kernel_launch(dev, def, c, args, arg_sizes, nargs);
}

static const char* HIP_BUILTIN_GDN_STEP_SRC =
    "void builtin_gdn_step(int S, int h_k, int h_v, int pair_mode, \n"
    "                      T* q, T* k, T* v, \n"
    "                      float* gate, float* beta, \n"
    "                      float* state, T* o) { \n"
    "    int head = blockIdx.x; \n"
    "    int lane = threadIdx.x; \n"
    "    int warp = threadIdx.y; \n"
    "    int ws = warpSize; \n"
    "    int warps = blockDim.y; \n"
    "    int col = blockIdx.y * warps + warp; \n"
    "    if (head >= h_v) return; \n"
    "    int valid = col < S; \n"
    "    int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k); \n"
    "    float g = kexp(gate[head]); \n"
    "    float b = beta[head]; \n"
    "    float sk = 0.0f; \n"
    "    float ov = 0.0f; \n"
    "    if (ws == 64 && S <= 128) { \n"
    "        float s[2]; \n"
    "        #pragma unroll \n"
    "        for (int r = 0; r < 2; r++) { \n"
    "            int i = lane + r * 64; \n"
    "            s[r] = (valid && i < S) ? state[((i * h_v) + head) * S + col] : 0.0f; \n"
    "        } \n"
    "        #pragma unroll \n"
    "        for (int r = 0; r < 2; r++) { \n"
    "            int i = lane + r * 64; \n"
    "            if (valid && i < S) sk += (s[r] * g) * k_to_float(k[qh * S + i]); \n"
    "        } \n"
    "        #pragma unroll \n"
    "        for (int off = 32; off > 0; off >>= 1) sk += __shfl_down(sk, off); \n"
    "        sk = __shfl(sk, 0); \n"
    "        float d = ((valid ? k_to_float(v[head * S + col]) : 0.0f) - sk) * b; \n"
    "        #pragma unroll \n"
    "        for (int r = 0; r < 2; r++) { \n"
    "            int i = lane + r * 64; \n"
    "            if (valid && i < S) { \n"
    "                float kk = k_to_float(k[qh * S + i]); \n"
    "                float si = s[r] * g + kk * d; \n"
    "                state[((i * h_v) + head) * S + col] = si; \n"
    "                ov += si * k_to_float(q[qh * S + i]); \n"
    "            } \n"
    "        } \n"
    "    } else { \n"
    "        for (int i = lane; i < S; i += ws) { \n"
    "            if (valid) \n"
    "                sk += (state[((i * h_v) + head) * S + col] * g) \n"
    "                    * k_to_float(k[qh * S + i]); \n"
    "        } \n"
    "        for (int off = ws / 2; off > 0; off >>= 1) sk += __shfl_down(sk, off); \n"
    "        sk = __shfl(sk, 0); \n"
    "        float d = ((valid ? k_to_float(v[head * S + col]) : 0.0f) - sk) * b; \n"
    "        for (int i = lane; i < S; i += ws) { \n"
    "            if (valid) { \n"
    "                float kk = k_to_float(k[qh * S + i]); \n"
    "                int off = ((i * h_v) + head) * S + col; \n"
    "                float si = state[off] * g + kk * d; \n"
    "                state[off] = si; \n"
    "                ov += si * k_to_float(q[qh * S + i]); \n"
    "            } \n"
    "        } \n"
    "    } \n"
    "    for (int off = ws / 2; off > 0; off >>= 1) ov += __shfl_down(ov, off); \n"
    "    if (lane == 0 && valid) \n"
    "        o[head * S + col] = k_from_float(ov * krsqrt((float)S)); \n"
    "} \n";

#ifdef ACE_HIP_STATIC_BUILTIN
#include "hip_builtin_gdn_step_hsaco.h"
#include "hip_builtin_gdn_scan_hsaco.h"

/* 静态编译的 hsaco 按设备缓存模块与函数句柄（hipModule_t 属于创建它的 context）。 */
typedef struct {
    void* dev;
    hipModule_t module;
    hipFunction_t f32, f16, bf16;
    hipFunction_t s128_f32, s128_f16, s128_bf16;   /* S==128 快路径 */
} hip_static_gdn_t;

#define MAX_HIP_STATIC_DEVS 16
static hip_static_gdn_t g_hip_static_gdn[MAX_HIP_STATIC_DEVS];
static int g_hip_static_gdn_count = 0;

static hip_static_gdn_t* hip_static_gdn_entry(void* dev, hip_device_t* d) {
    hip_static_gdn_t* e = NULL;
    for (int i = 0; i < g_hip_static_gdn_count; i++) {
        if (g_hip_static_gdn[i].dev == dev) { e = &g_hip_static_gdn[i]; break; }
    }
    if (!e) {
        if (g_hip_static_gdn_count >= MAX_HIP_STATIC_DEVS) return NULL;
        hipSetDevice(d->device_id);
        e = &g_hip_static_gdn[g_hip_static_gdn_count];
        memset(e, 0, sizeof(*e));
        if (hipModuleLoadData(&e->module, g_hip_builtin_gdn_step_hsaco) != hipSuccess) {
            printf("[HIP] static builtin GDN module load failed\n");
            return NULL;
        }
        hipModuleGetFunction(&e->f32, e->module, "builtin_gdn_step_f32");
        hipModuleGetFunction(&e->f16, e->module, "builtin_gdn_step_f16");
        hipModuleGetFunction(&e->bf16, e->module, "builtin_gdn_step_bf16");
        hipModuleGetFunction(&e->s128_f32, e->module, "builtin_gdn_step_s128_f32");
        hipModuleGetFunction(&e->s128_f16, e->module, "builtin_gdn_step_s128_f16");
        hipModuleGetFunction(&e->s128_bf16, e->module, "builtin_gdn_step_s128_bf16");
        e->dev = dev;
        g_hip_static_gdn_count++;
    }
    return e;
}

/* S==128 多 token 扫描单独一个 module（单独 TU 编译，见 CMakeLists 注释）。 */
typedef struct {
    void* dev;
    hipModule_t module;
    hipFunction_t f32, f16, bf16;
} hip_static_gdn_scan_t;

static hip_static_gdn_scan_t g_hip_static_gdn_scan[MAX_HIP_STATIC_DEVS];
static int g_hip_static_gdn_scan_count = 0;

static hipFunction_t hip_static_gdn_scan_func(void* dev, hip_device_t* d, ace_dtype_t dtype) {
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) {
        return NULL;
    }
    hip_static_gdn_scan_t* e = NULL;
    for (int i = 0; i < g_hip_static_gdn_scan_count; i++) {
        if (g_hip_static_gdn_scan[i].dev == dev) { e = &g_hip_static_gdn_scan[i]; break; }
    }
    if (!e) {
        if (g_hip_static_gdn_scan_count >= MAX_HIP_STATIC_DEVS) return NULL;
        hipSetDevice(d->device_id);
        e = &g_hip_static_gdn_scan[g_hip_static_gdn_scan_count];
        memset(e, 0, sizeof(*e));
        if (hipModuleLoadData(&e->module, g_hip_builtin_gdn_scan_hsaco) != hipSuccess) {
            printf("[HIP] static builtin GDN scan module load failed\n");
            return NULL;
        }
        hipModuleGetFunction(&e->f32, e->module, "builtin_gdn_scan_s128_f32");
        hipModuleGetFunction(&e->f16, e->module, "builtin_gdn_scan_s128_f16");
        hipModuleGetFunction(&e->bf16, e->module, "builtin_gdn_scan_s128_bf16");
        e->dev = dev;
        g_hip_static_gdn_scan_count++;
    }
    if (dtype == ACE_DTYPE_FLOAT32) return e->f32;
    if (dtype == ACE_DTYPE_FLOAT16) return e->f16;
    return e->bf16;
}

static hipFunction_t hip_static_gdn_func(void* dev, hip_device_t* d, ace_dtype_t dtype,
                                         int fast) {
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) {
        return NULL;  /* 其他 dtype 走 HIPRTC 源码路径 */
    }
    hip_static_gdn_t* e = hip_static_gdn_entry(dev, d);
    if (!e) return NULL;
    if (fast) {
        if (dtype == ACE_DTYPE_FLOAT32) return e->s128_f32;
        if (dtype == ACE_DTYPE_FLOAT16) return e->s128_f16;
        return e->s128_bf16;
    }
    if (dtype == ACE_DTYPE_FLOAT32) return e->f32;
    if (dtype == ACE_DTYPE_FLOAT16) return e->f16;
    return e->bf16;
}
#endif /* ACE_HIP_STATIC_BUILTIN */

/* RMSNorm：一个线程块处理一行，block=256。decode 时 rows 通常为 1，
 * 256 个线程把整行（dim=2048 时每线程 8 个元素）一次读完，wave 内 shuffle
 * 归约后每个线程都能拿到整行平方和。比 DSL 版"一工作项一行"快两个数量级：
 * 后者在 rows=1 时整行两遍循环只有单 lane 在跑，每次加载都等满内存延迟
 * （MI50 上 2048 维一次 754 us）。源码见 ACE_BUILTIN_RMSNORM_SRC。 */
ace_error_t hip_builtin_rmsnorm_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream) {
    (void)cfg;
    if (!dev || nargs != 6 || !args || !sizes) return ACE_ERROR_INVALID;
    int rows = *(const int*)args[0];
    int dim = *(const int*)args[1];
    if (rows <= 0 || dim <= 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1010;
    def.name = "ace_llm_rmsnorm";
    def.src = ACE_BUILTIN_RMSNORM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {{(size_t)rows, 1, 1}, {256, 1, 1}, 0};
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* 残差 + RMSNorm 融合（同名覆盖 ace_llm_resid_rmsnorm）
 * 一个 block 一行，几何与上面完全一致；args 布局：
 *   rows, dim, eps, a, b, c, weight, out_res, out_norm（c / 输出可传 NULL） */
ace_error_t hip_builtin_resid_rmsnorm_launch(void* dev, ace_dtype_t dtype,
                                             const ace_launch_config_t* cfg,
                                             void** args, int* sizes, int nargs,
                                             void* stream) {
    (void)cfg;
    if (!dev || nargs != 9 || !args || !sizes) return ACE_ERROR_INVALID;
    int rows = *(const int*)args[0];
    int dim = *(const int*)args[1];
    if (rows <= 0 || dim <= 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1030;
    def.name = "ace_llm_resid_rmsnorm";
    def.src = ACE_BUILTIN_RESID_RMSNORM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {{(size_t)rows, 1, 1}, {256, 1, 1}, 0};
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* MoE decode 快路径（同名覆盖 DSL 版 ace_llm_moe_gu / ace_llm_moe_down）
 *
 * T=1 时专家 FFN 的本质是"8 个不同权重矩阵、同一个激活向量"的 GEMV 链：
 *   gu  ：每 wavefront 处理同一专家的 2 行输出（gate/up 各 2 行），lane 内
 *         16 元素，wavefront 归约后 lane 0 做 SwiGLU 写 act；
 *   down：每 wavefront 处理一行输出，8 个专家行逐个累加并乘路由权重，
 *         最后只做一次归约（combine 融进来）。
 * 两者都是"行数"驱动的持久 grid，不依赖 batch。
 *
 * v1.21.0：grid 上限从每 CU 2 个 block 提到 gu 4 / down 8。原来的 2 是在
 * "每 wavefront 每次只发 8~16 字节、内层还有串行累加链"的前提下定的，实测
 * 每个 wavefront 的在途读太少、等满延迟：MI50（Ktop=8、H=2048、I=512）
 *   gu  51.7 us（183 GB/s）→ 40.6 us（233 GB/s）@4/CU（6/CU 反而 43.4）；
 *   down 40.4 us（234 GB/s）→ 23.8 us（396 GB/s）@≥5/CU（5~24 都在 396）。
 * 两个内核的最优点不同，所以分开给。block 大小 128/256 无差别。
 *
 * args 布局：
 *   gu  ：Ktop, H, I, x, idx, gate_w, gate_sc, up_w, up_sc, act
 *   down：Ktop, H, I, act, idx, wt, down_w, down_sc, out */
#define ACE_MOE_GU_GRID_MULT 4
#define ACE_MOE_DOWN_GRID_MULT 8
#ifdef ACE_HIP_STATIC_BUILTIN
/* 实现在文件末尾（静态 MoE 内核表之后）：尝试用构建期 hsaco 执行 T=1 专家
 * FFN 的两段之一；不可用时返回 ACE_ERROR_NOT_SUPPORTED 由调用方走 RTC。 */
static ace_error_t hip_try_static_moe_dec(void* dev, ace_dtype_t dtype, int is_down,
                                          unsigned blocks, void** args, int* sizes,
                                          int nargs, void* stream, int ktop);
#endif

static ace_error_t hip_moe_dec_launch(void* dev, ace_dtype_t dtype,
                                      void** args, int* sizes, int nargs,
                                      void* stream, const char* name,
                                      const char* src, int id, size_t rows,
                                      size_t per_block, int grid_mult) {
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = id;
    def.name = name;
    def.src = src;
    def.dtype = (int)dtype;
    def.config = NULL;

    hip_device_t* d = (hip_device_t*)dev;
    int ncu = (d->compute_units > 0) ? d->compute_units : 60;
    size_t blocks = (rows + per_block - 1) / per_block;
    if (blocks > (size_t)(grid_mult * ncu)) blocks = (size_t)(grid_mult * ncu);
    if (blocks < 1) blocks = 1;

    ace_launch_config_t c = {{blocks, 1, 1}, {256, 1, 1}, 0};
#ifdef ACE_HIP_STATIC_BUILTIN
    {
        /* "ace_llm_moe_down" vs "ace_llm_moe_gu"：第 12 个字符区分 */
        int is_down = (name[12] == 'd');
        int ktop_arg = *(const int*)args[0];
        ace_error_t rc = hip_try_static_moe_dec(dev, dtype, is_down, (unsigned)blocks,
                                                args, sizes, nargs, stream, ktop_arg);
        if (rc != ACE_ERROR_NOT_SUPPORTED) return rc;
    }
#endif
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t hip_builtin_moe_gu_launch(void* dev, ace_dtype_t dtype,
                                      const ace_launch_config_t* cfg,
                                      void** args, int* sizes, int nargs,
                                      void* stream) {
    (void)cfg;
    if (!dev || nargs != 10 || !args || !sizes) return ACE_ERROR_INVALID;
    int Ktop = *(const int*)args[0];
    int H = *(const int*)args[1];
    int I = *(const int*)args[2];
    if (Ktop <= 0 || H <= 0 || I <= 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
    int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
    /* 迭代数是 Ktop*I（每个 wavefront 一次迭代产出 1 个 act），grid 由它定，
     * 上限是每 CU 4 个 block（v1.21.0 扫描结果，见 hip_moe_dec_launch）。 */
    size_t rows = (size_t)Ktop * (size_t)I;
    return hip_moe_dec_launch(dev, dtype, args, sizes, nargs, stream,
                              "ace_llm_moe_gu", ACE_BUILTIN_MOE_GU_SRC, -1020,
                              rows, (size_t)(256 / ws), ACE_MOE_GU_GRID_MULT);
}

ace_error_t hip_builtin_moe_down_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream) {
    (void)cfg;
    if (!dev || nargs != 9 || !args || !sizes) return ACE_ERROR_INVALID;
    int Ktop = *(const int*)args[0];
    int H = *(const int*)args[1];
    int I = *(const int*)args[2];
    if (Ktop <= 0 || H <= 0 || I <= 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
    int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
    return hip_moe_dec_launch(dev, dtype, args, sizes, nargs, stream,
                              "ace_llm_moe_down", ACE_BUILTIN_MOE_DOWN_SRC, -1021,
                              (size_t)H, (size_t)(256 / ws), ACE_MOE_DOWN_GRID_MULT);
}

/* v1.40.0：K-quant（Q4_K/Q5_K/Q6_K）专家 decode 两段。权重是 GGUF 原始块，
 * 行字节数 = (K/256)*块字节数，没有单独的缩放数组（args 里也就没有 sc）。
 * args 布局：
 *   gu  ：fmt, Ktop, H, I, x, idx, gate_w, up_w, act
 *   down：fmt, Ktop, H, I, act, idx, wt, down_w, out
 * fmt 只认 ACE_DTYPE_Q4_K / Q5_K / Q6_K（其它返回值交给调用方处理），
 * 形状要求 gu 的 H % 256 == 0、down 的 I % 256 == 0 且 I/32 <= wave。 */
static int hip_moe_kq_fmt_index(int fmt) {
    switch (fmt) {
        case ACE_DTYPE_Q4_K: return 0;
        case ACE_DTYPE_Q5_K: return 1;
        case ACE_DTYPE_Q6_K: return 2;
        default: return -1;
    }
}

#ifdef ACE_HIP_STATIC_BUILTIN
/* 实现在文件末尾（静态 MoE 内核表之后）。 */
static ace_error_t hip_try_static_moe_kq(void* dev, ace_dtype_t dtype, int is_down,
                                         int fmt, unsigned blocks, void** args,
                                         int* sizes, int nargs, void* stream,
                                         unsigned shmem);
#endif

static ace_error_t hip_moe_kq_launch(void* dev, ace_dtype_t dtype, int is_down,
                                     void** args, int* sizes, int nargs, void* stream) {
    if (!dev || nargs != 9 || !args || !sizes) return ACE_ERROR_INVALID;
    int fmt = *(const int*)args[0];
    int Ktop = *(const int*)args[1];
    int H = *(const int*)args[2];
    int I = *(const int*)args[3];
    if (Ktop <= 0 || H <= 0 || I <= 0) return ACE_ERROR_INVALID;
    if (hip_moe_kq_fmt_index(fmt) < 0) return ACE_ERROR_INVALID;
    if ((H & 255) != 0 || (I & 255) != 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
    int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
    int nw = 256 / ws;
    size_t rows, per_block;
    unsigned shmem = 0;
    if (is_down) {
        int lpr = I / 32;                 /* 每行 lane 数（一个子块一个 lane） */
        int gpr = (lpr > 0) ? ws / lpr : 0;
        if (gpr < 1) return ACE_ERROR_INVALID;
        rows = (size_t)H;
        per_block = (size_t)(nw * gpr * 2);   /* 行组一次推进 2 行（与 moe_device.h 一致） */
        /* 激活整块搬进 LDS：Ktop × I × sizeof(T)，Qwen4 是 8 KB（F16） */
        {
            const unsigned es = (dtype == ACE_DTYPE_FLOAT32) ? 4u : 2u;
            shmem = (unsigned)((size_t)Ktop * (size_t)I * (size_t)es);
            if (shmem > 48u * 1024u) return ACE_ERROR_INVALID;
        }
    } else {
        rows = (size_t)(Ktop * I);            /* 一次迭代产出 1 个 act 值 */
        per_block = (size_t)nw;
    }
    int ncu = (d->compute_units > 0) ? d->compute_units : 60;
    size_t blocks = (rows + per_block - 1) / per_block;
    int mult = is_down ? ACE_MOE_DOWN_GRID_MULT : ACE_MOE_GU_GRID_MULT;
    if (blocks > (size_t)(mult * ncu)) blocks = (size_t)(mult * ncu);
    if (blocks < 1) blocks = 1;
#ifdef ACE_HIP_STATIC_BUILTIN
    {
        ace_error_t rc = hip_try_static_moe_kq(dev, dtype, is_down, fmt, (unsigned)blocks,
                                               args, sizes, nargs, stream, shmem);
        if (rc != ACE_ERROR_NOT_SUPPORTED) return rc;
    }
#endif
    (void)dtype;
    return ACE_ERROR_NOT_SUPPORTED;
}

ace_error_t hip_builtin_moe_gu_kq_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)cfg;
    return hip_moe_kq_launch(dev, dtype, 0, args, sizes, nargs, stream);
}

ace_error_t hip_builtin_moe_down_kq_launch(void* dev, ace_dtype_t dtype,
                                           const ace_launch_config_t* cfg,
                                           void** args, int* sizes, int nargs,
                                           void* stream) {
    (void)cfg;
    return hip_moe_kq_launch(dev, dtype, 1, args, sizes, nargs, stream);
}

/* 对称 int8 量化（同名覆盖 DSL 版 ace_llm_quantize_q8）：4 个相邻 lane 管一个
 * 32 元素块（每 lane 8 个元素），块内 amax 用两次 k_shuffle_xor 归约，无屏障、
 * 无 LDS。DSL 版在 prefill 的 M*K_top 行上只有 19 GB/s（一次 10.4 ms，每层两次），
 * 这里按"块"铺满 grid。
 * args: rows, K, x, xq, xsc */
ace_error_t hip_builtin_quantq8_launch(void* dev, ace_dtype_t dtype,
                                      const ace_launch_config_t* cfg,
                                      void** args, int* sizes, int nargs,
                                      void* stream) {
    (void)cfg;
    if (!dev || nargs != 5 || !args || !sizes) return ACE_ERROR_INVALID;
    int rows = *(const int*)args[0];
    int K = *(const int*)args[1];
    if (rows <= 0 || K <= 0) return ACE_ERROR_INVALID;

    hipSetDevice(((hip_device_t*)dev)->device_id);

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1023;
    def.name = "ace_llm_quantize_q8";
    def.src = ACE_BUILTIN_QUANTQ8_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    /* 一个 block 出 64 个 32 元素块（BSIZE=256），grid 铺到 4096 封顶 */
    int scw = (K + 31) >> 5;
    long total = (long)rows * (long)scw;
    long nb = (total + 63) / 64;
    if (nb > 4096) nb = 4096;
    if (nb < 1) nb = 1;
    ace_launch_config_t c = {{(size_t)nb, 1, 1}, {256, 1, 1}, 0};
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* int8 KV 量化（同名覆盖 DSL 版 ace_llm_kv_quantize）：一个线程块处理一个
 * (token, head)，256 线程分摊 D 个元素、wave 内 shuffle 求 amax。
 * args: N, H, D, K, V, Kq, Vq, Ksc, Vsc */
ace_error_t hip_builtin_kvq_launch(void* dev, ace_dtype_t dtype,
                                   const ace_launch_config_t* cfg,
                                   void** args, int* sizes, int nargs,
                                   void* stream) {
    (void)cfg;
    if (!dev || nargs != 9 || !args || !sizes) return ACE_ERROR_INVALID;
    int N = *(const int*)args[0];
    int H = *(const int*)args[1];
    int D = *(const int*)args[2];
    if (N <= 0 || H <= 0 || D <= 0) return ACE_ERROR_INVALID;

    hipSetDevice(((hip_device_t*)dev)->device_id);

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1022;
    def.name = "ace_llm_kv_quantize";
    def.src = ACE_BUILTIN_KVQ_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {{(size_t)N * (size_t)H, 1, 1}, {256, 1, 1}, 0};
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t hip_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream) {
    (void)cfg;
    if (!dev || nargs != 11 || !args || !sizes) return ACE_ERROR_INVALID;

    int S = *(const int*)args[0];
    int h_v = *(const int*)args[2];
    if (S <= 0 || h_v <= 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
    int warps = 128 / ws;
    if (warps < 1) warps = 1;
    /* S==128 快路径：一个 block 就是一个 wave（16 列 x 128 行），归约依赖
     * 64 lane 的 wave，故只在 wave64 设备上启用。 */
    int fast = (S == 128 && ws == 64);
    hipSetDevice(d->device_id);

#ifdef ACE_HIP_STATIC_BUILTIN
    /* 首选：构建期 hipcc 静态编译的 hsaco（无 HIPRTC 运行时编译开销）。 */
    hipFunction_t fn = hip_static_gdn_func(dev, d, dtype, fast);
    if (fn) {

attn_legacy:;
        void* kargs[32];
        void* ptrs[32];
        for (int i = 0; i < nargs; i++) {
            if (sizes[i] <= 0) {
                hip_buffer_t* buf = (hip_buffer_t*)args[i];
                ptrs[i] = buf ? buf->ptr : NULL;
                kargs[i] = &ptrs[i];
            } else {
                kargs[i] = args[i];
            }
        }
        hipError_t r = hipModuleLaunchKernel(fn,
            (unsigned int)h_v, (unsigned int)(fast ? 8 : (S + 31) / 32), 1,
            (unsigned int)(fast ? 64 : 32), (unsigned int)(fast ? 1 : 8), 1,
            0, stream ? (hipStream_t)stream : 0, kargs, NULL);
        if (r != hipSuccess) {
            printf("[HIP] static builtin hipModuleLaunchKernel failed: %s\n",
                   hipGetErrorString(r));
            return ACE_ERROR_LAUNCH;
        }
        if (stream) return ACE_OK;   /* 异步：调用方同步流 */
        return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
    }
#endif

    /* 回退：无 hipcc 构建或非 FP32/FP16/BF16 dtype 时使用后端自有源码走 HIPRTC。 */
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1001;
    def.name = "builtin_gdn_step";
    def.src = HIP_BUILTIN_GDN_STEP_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {
        {(size_t)h_v, (size_t)((S + warps - 1) / warps), 1},
        {(size_t)ws, (size_t)warps, 1},
        0
    };
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 GDN 多 token 扫描（builtin_gdn_scan）
 *
 * 语义等价于按 token 顺序调用 builtin_gdn_step T 次：
 *   q/k 形状 (T,h_k,S)，v/o 形状 (T,h_v,S)，gate/beta 形状 (T,h_v)，
 *   state 形状 (S,h_v,S) 跨 token 共享。
 * S==128 + wave64 时整段一次内核跑完（state 列条常驻寄存器，state 读写按
 * T 摊薄）；其余情形由 host 逐 token 复用单步内核，语义一致、无跨 token 摊薄。
 * args 布局：S,h_k,h_v,pair_mode,T,q,k,v,gate,beta,state,o
 * -------------------------------------------------------------------------- */
ace_error_t hip_builtin_gdn_scan_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream) {
    (void)cfg;
    if (!dev || nargs != 13 || !args || !sizes) return ACE_ERROR_INVALID;

    int S = *(const int*)args[0];
    int h_k = *(const int*)args[1];
    int h_v = *(const int*)args[2];
    int pair_mode = *(const int*)args[3];
    int T = *(const int*)args[4];
    if (S <= 0 || h_k <= 0 || h_v <= 0 || T <= 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
    hipSetDevice(d->device_id);

#ifdef ACE_HIP_STATIC_BUILTIN
    if (S == 128 && ws == 64 &&
        (dtype == ACE_DTYPE_FLOAT32 || dtype == ACE_DTYPE_FLOAT16 ||
         dtype == ACE_DTYPE_BFLOAT16)) {
        hipFunction_t fn = hip_static_gdn_scan_func(dev, d, dtype);
        if (fn) {
            void* kargs[32];
            void* ptrs[32];
            for (int i = 0; i < nargs; i++) {
                if (sizes[i] <= 0) {
                    hip_buffer_t* buf = (hip_buffer_t*)args[i];
                    ptrs[i] = buf ? buf->ptr : NULL;
                    kargs[i] = &ptrs[i];
                } else {
                    kargs[i] = args[i];
                }
            }
            hipError_t r = hipModuleLaunchKernel(fn,
                (unsigned int)h_v, (unsigned int)(S / 8), 1, 64, 1, 1, 0,
                stream ? (hipStream_t)stream : 0, kargs, NULL);
            if (r != hipSuccess) {
                printf("[HIP] static builtin hipModuleLaunchKernel failed: %s\n",
                       hipGetErrorString(r));
                return ACE_ERROR_LAUNCH;
            }
            if (stream) return ACE_OK;
            return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
        }
    }
#else
    (void)ws;
#endif

    /* 落地点：逐 token 调用单步内核（等价语义）。qkv_stride 同样生效：
     * 投影融合后 q/k/v 是同一个张量的三段，每 token 跨 stride 个元素。 */
    size_t es = hip_dtype_info(&d->dtype_table, dtype)->size;
    if (es == 0) return ACE_ERROR_INVALID;
    int qkv_stride = *(const int*)args[5];
    size_t qs = (qkv_stride > 0) ? (size_t)qkv_stride : (size_t)h_k * S;
    size_t vs = (qkv_stride > 0) ? (size_t)qkv_stride : (size_t)h_v * S;
    hip_buffer_t* sq = (hip_buffer_t*)args[6];
    hip_buffer_t* skb = (hip_buffer_t*)args[7];
    hip_buffer_t* sv = (hip_buffer_t*)args[8];
    hip_buffer_t* sg = (hip_buffer_t*)args[9];
    hip_buffer_t* sb = (hip_buffer_t*)args[10];
    hip_buffer_t* so = (hip_buffer_t*)args[12];
    for (int t = 0; t < T; t++) {
        hip_buffer_t qv = *sq, kv = *skb, vv = *sv, gv = *sg, bv = *sb, ov = *so;
        qv.ptr = (char*)qv.ptr + (size_t)t * qs * es;
        kv.ptr = (char*)kv.ptr + (size_t)t * qs * es;
        vv.ptr = (char*)vv.ptr + (size_t)t * vs * es;
        ov.ptr = (char*)ov.ptr + (size_t)t * h_v * S * es;
        gv.ptr = (char*)gv.ptr + (size_t)t * h_v * sizeof(float);
        bv.ptr = (char*)bv.ptr + (size_t)t * h_v * sizeof(float);
        void* a2[11] = {&S, &h_k, &h_v, &pair_mode, &qv, &kv, &vv, &gv, &bv, args[11], &ov};
        int s2[11] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
        ace_error_t e = hip_builtin_gdn_step_launch(dev, dtype, cfg, a2, s2, 11, stream);
        if (e != ACE_OK) return e;
    }
    return ACE_OK;
}

/* ----------------------------------------------------------------------------
 * 内置量化 GEMV（builtin_gemv / builtin_gemv_batch）
 *
 * 首选路径：构建期 hipcc 静态编译的 hsaco（gfx906/908/90a 多架构）；
 * 回退路径：后端自有源码走 HIPRTC。几何按设备 wave 宽度自适应：
 * 每个 wave 处理 4 行输出（batch 2 行），8 元素分块共享 x，shuffle 归约。
 * ---------------------------------------------------------------------------- */



#ifdef ACE_HIP_STATIC_BUILTIN
#include "hip_builtin_gemv_hsaco.h"

typedef struct {
    void* dev;
    hipModule_t module;
    hipFunction_t gemv[3];
    hipFunction_t batch[3];
    hipFunction_t bq8[3];      /* v1.25.0：Q8_PACKED 的 small-M batch（带缩放） */
    hipFunction_t bq8s[3];    /* v1.26.0：同上，SLAB=1024（小 N 用） */
    hipFunction_t bq80[3];    /* v1.36.0：Q8_0 的 small-M batch（LDS 激活分块） */
    hipFunction_t qtopk[3];   /* v1.39.0：Q8_PACKED 单列 GEMV + top-K 融合 */
    hipFunction_t kfmt[3][3];  /* [1..2][dtype]：Q5_K / Q6_K 单列专用入口 */
} hip_static_gemv_t;

#define MAX_HIP_STATIC_GEMV_DEVS 16
static hip_static_gemv_t g_hip_static_gemv[MAX_HIP_STATIC_GEMV_DEVS];
static int g_hip_static_gemv_count = 0;

static int hip_dtype_slot(ace_dtype_t dtype) {
    if (dtype == ACE_DTYPE_FLOAT32) return 0;
    if (dtype == ACE_DTYPE_FLOAT16) return 1;
    if (dtype == ACE_DTYPE_BFLOAT16) return 2;
    return -1;
}

/* group：0 = 主入口（含 Q4_K/Q8 系列），1 = Q5_K 专用入口，2 = Q6_K 专用入口，
 * 3 = Q8_PACKED small-M batch（v1.25.0），4 = 同上 SLAB=1024（v1.26.0），
 * 5 = Q8_0 small-M batch（v1.36.0），6 = Q8_PACKED 单列 GEMV + top-K 融合（v1.39.0） */
static hipFunction_t hip_static_gemv_func(void* dev, hip_device_t* d,
                                          ace_dtype_t dtype, int batch, int group) {
    int slot = hip_dtype_slot(dtype);
    if (slot < 0) return NULL;
    hip_static_gemv_t* e = NULL;
    for (int i = 0; i < g_hip_static_gemv_count; i++) {
        if (g_hip_static_gemv[i].dev == dev) { e = &g_hip_static_gemv[i]; break; }
    }
    if (!e) {
        if (g_hip_static_gemv_count >= MAX_HIP_STATIC_GEMV_DEVS) return NULL;
        hipSetDevice(d->device_id);
        e = &g_hip_static_gemv[g_hip_static_gemv_count];
        memset(e, 0, sizeof(*e));
        if (hipModuleLoadData(&e->module, g_hip_builtin_gemv_hsaco) != hipSuccess) {
            printf("[HIP] static builtin GEMV module load failed\n");
            return NULL;
        }
        hipModuleGetFunction(&e->gemv[0], e->module, "builtin_gemv_f32");
        hipModuleGetFunction(&e->gemv[1], e->module, "builtin_gemv_f16");
        hipModuleGetFunction(&e->gemv[2], e->module, "builtin_gemv_bf16");
        hipModuleGetFunction(&e->batch[0], e->module, "builtin_gemv_batch_f32");
        hipModuleGetFunction(&e->batch[1], e->module, "builtin_gemv_batch_f16");
        hipModuleGetFunction(&e->batch[2], e->module, "builtin_gemv_batch_bf16");
        hipModuleGetFunction(&e->bq8[0], e->module, "builtin_gemv_batch_q8_f32");
        hipModuleGetFunction(&e->bq8[1], e->module, "builtin_gemv_batch_q8_f16");
        hipModuleGetFunction(&e->bq8[2], e->module, "builtin_gemv_batch_q8_bf16");
        hipModuleGetFunction(&e->bq8s[0], e->module, "builtin_gemv_batch_q8s_f32");
        hipModuleGetFunction(&e->bq8s[1], e->module, "builtin_gemv_batch_q8s_f16");
        hipModuleGetFunction(&e->bq8s[2], e->module, "builtin_gemv_batch_q8s_bf16");
        hipModuleGetFunction(&e->bq80[0], e->module, "builtin_gemv_batch_q80_f32");
        hipModuleGetFunction(&e->bq80[1], e->module, "builtin_gemv_batch_q80_f16");
        hipModuleGetFunction(&e->bq80[2], e->module, "builtin_gemv_batch_q80_bf16");
        hipModuleGetFunction(&e->qtopk[0], e->module, "builtin_gemv_q8_topk_f32");
        hipModuleGetFunction(&e->qtopk[1], e->module, "builtin_gemv_q8_topk_f16");
        hipModuleGetFunction(&e->qtopk[2], e->module, "builtin_gemv_q8_topk_bf16");
        hipModuleGetFunction(&e->kfmt[0][0], e->module, "builtin_gemv_q5k_f32");
        hipModuleGetFunction(&e->kfmt[0][1], e->module, "builtin_gemv_q5k_f16");
        hipModuleGetFunction(&e->kfmt[0][2], e->module, "builtin_gemv_q5k_bf16");
        hipModuleGetFunction(&e->kfmt[1][0], e->module, "builtin_gemv_q6k_f32");
        hipModuleGetFunction(&e->kfmt[1][1], e->module, "builtin_gemv_q6k_f16");
        hipModuleGetFunction(&e->kfmt[1][2], e->module, "builtin_gemv_q6k_bf16");
        e->dev = dev;
        g_hip_static_gemv_count++;
    }
    if (group == 6) return e->qtopk[slot];
    if (group == 5) return e->bq80[slot];
    if (group == 4) return e->bq8s[slot];
    if (group == 3) return e->bq8[slot];
    if (batch) return e->batch[slot];
    if (group > 0) return e->kfmt[group - 1][slot];
    return e->gemv[slot];
}
#endif /* ACE_HIP_STATIC_BUILTIN */

static ace_error_t hip_static_launch_gemv(hipFunction_t fn, int N, int K, int fmt,
                                          int ws, int cu, void** args, int* sizes, int nargs,
                                          void* stream, int batch) {
    void* kargs[32];
    void* ptrs[32];
    for (int i = 0; i < nargs; i++) {
        if (sizes[i] <= 0) {
            hip_buffer_t* buf = (hip_buffer_t*)args[i];
            ptrs[i] = buf ? buf->ptr : NULL;
            kargs[i] = &ptrs[i];
        } else {
            kargs[i] = args[i];
        }
    }
    unsigned int grid;
    if (fmt == (int)ACE_DTYPE_Q8_PACKED || fmt == (int)ACE_DTYPE_Q8_0) {
        /* 每 wavefront 处理 RQ 行（Q8_PACKED 与 Q8_0 共用同一套行数规则，
         * 见 ace_gemv_q8_rows_per_wave），block=256 时 gfx906 4 个 wavefront。
         * 两者的内核都是 row group grid-stride，所以 grid 同样限制成持久块。
         * v1.16.0：上限从 512 收到每 CU 2 个 block（与 K 量化的持久块一致）。
         * 512 块时 120 个驻留块要跑 4.27 批，最后一批只剩 32 块；同进程交替
         * 实测（MI50 单列 M=1，GB/s，512 -> 120）：F16 8192x2048 473 -> 500、
         * 2048x4096 355 -> 420、4096x4096 506 -> 559、4096x2048 410 -> 464；
         * BF16 458 -> 479、344 -> 407、491 -> 528；F32 379 -> 388、
         * 370 -> 392（F32 各形状在 120/240/360 之间差异落在噪声内，取 120）。 */
        int rq = ((K & 15) != 0) ? 1 : ((N >= 4096 && (N & 1) == 0) ? 2 : ((N >= 2048 && (N & 1) == 0 && K <= 1024) ? 2 : 1));
        int rows_per_block = (256 / ws) * rq;
        grid = (unsigned int)((N + rows_per_block - 1) / rows_per_block);
        int ncu = (cu > 0) ? cu : 60;
        /* v1.22.0 复测：每 CU 2 块仍是最优（4/6/8/12 块在 2048x2048 上 330 ->
         * 324/316/286/281 GB/s，2048x4096 上 407 -> 366/363/366/341），保持不变。
         * v1.23.0 解包改移位、寄存器下降后再扫一遍（2/3/4 块/CU，bench_strata
         * 两轮均值）：2048->8192 440/433/452、2048->4096 367/335/347、
         * 4096->2048 303/279/267、head 776/687/746 GB/s——只有 8192 宽这一档
         * 4 块略好（+2.9%），其余都更差，仍然保持 2。 */
        if (grid > (unsigned int)(2 * ncu)) grid = (unsigned int)(2 * ncu);
    } else if (!batch && (fmt == (int)ACE_DTYPE_Q4_K ||
                          fmt == (int)ACE_DTYPE_Q5_K ||
                          fmt == (int)ACE_DTYPE_Q6_K)) {
        /* v1.14.0/v1.15.0：K 量化单列快路径每 wavefront 处理 RQ 行（行数规则
         * 与设备端 ace_gemv_kquant_rows_per_wave 一致），内核两条路径都是
         * 行组 grid-stride，grid 限制成持久块即可。 */
        int rq = (K < 1024 || (K & 255) != 0)
                     ? 1
                     : ((N >= 4096 && (N & 3) == 0)
                            ? 4
                            : ((N >= 512 && (N & 1) == 0) ? 2 : 1));
        int rows_per_block = (256 / ws) * rq;
        grid = (unsigned int)((N + rows_per_block - 1) / rows_per_block);
        /* 持久 grid：每 CU 2 个 block（gfx906 上 8 个 wave/CU，整张 grid 一次
         * 驻留，wave 按行组 grid-stride），MI50 实测 N=8192/K=4096 F16 单列
         * 362 GB/s，而 512 块时 331 GB/s、每 CU 1 块时 257 GB/s。 */
        int ncu = (cu > 0) ? cu : 60;
        if (grid > (unsigned int)(2 * ncu)) grid = (unsigned int)(2 * ncu);
    } else if (batch) {
        /* v1.12.0：small-M batch（LDS 分块 + 4 行/wave，见 ACE_GEMV_BATCH_ROWS）
         * 行组 grid-stride，持久 grid 上限 1024，避免大 N（head）时几万个块。 */
        int rows_per_block = (256 / ws) * 2;
        grid = (unsigned int)((N + rows_per_block - 1) / rows_per_block);
        if (grid > 1024) grid = 1024;
    } else {
        int rows_per_block = (256 / ws) * 2;
        grid = (unsigned int)((N + rows_per_block - 1) / rows_per_block);
    }
    hipError_t r = hipModuleLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0,
                                         stream ? (hipStream_t)stream : 0,
                                         kargs, NULL);
    if (r != hipSuccess) {
        printf("[HIP] static builtin GEMV hipModuleLaunchKernel failed: %s\n",
               hipGetErrorString(r));
        return ACE_ERROR_LAUNCH;
    }
    if (stream) return ACE_OK;   /* 异步：调用方同步流 */
    return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
}

ace_error_t hip_builtin_gemv_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int N = *(const int*)args[4];
    int K = *(const int*)args[5];
    int fmt = *(const int*)args[6];
    if (N <= 0 || K <= 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
    int cu = (d->compute_units > 0) ? d->compute_units : 60;
    hipSetDevice(d->device_id);
    /* Q5_K/Q6_K 单列走各自入口，避免多条 K 量化快路径的寄存器需求叠加 */
    int grp = (fmt == (int)ACE_DTYPE_Q5_K) ? 1 : ((fmt == (int)ACE_DTYPE_Q6_K) ? 2 : 0);

#ifdef ACE_HIP_STATIC_BUILTIN
    hipFunction_t fn = hip_static_gemv_func(dev, d, dtype, 0, grp);
    if (fn) return hip_static_launch_gemv(fn, N, K, fmt, ws, cu, args, sizes, nargs, stream, 0);
#endif

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1002;
    def.name = "builtin_gemv";
    def.src = ACE_BUILTIN_GEMV_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c;
    if (fmt == (int)ACE_DTYPE_Q8_PACKED) {
        /* HIPRTC 回退源里的 k_gemv_q8 是每 block 一行（grid=N）；新几何只在
         * 静态 hsaco 快路径使用。 */
        c = (ace_launch_config_t){{(size_t)N, 1, 1}, {256, 1, 1}, 0};
    } else {
        c = (ace_launch_config_t){{(size_t)((N + 15) / 16), 1, 1}, {256, 1, 1}, 0};
    }
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t hip_builtin_gemv_batch_launch(void* dev, ace_dtype_t dtype,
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

    hip_device_t* d = (hip_device_t*)dev;
    int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
    int cu = (d->compute_units > 0) ? d->compute_units : 60;
    hipSetDevice(d->device_id);

    /* Q8_PACKED 需要行缩放，走带 sc 的静态入口（同一份 small-M 几何）；
     * 其余格式的内核没有 sc 参数，把参数表压回 7 项后走原路径。 */
    if (fmt == (int)ACE_DTYPE_Q8_PACKED) {
#ifdef ACE_HIP_STATIC_BUILTIN
        /* v1.26.0：小 N（<=4096）用 SLAB=1024 的入口（屏障次数减半），大 N 用
         * 512（32KB 的静态 LDS 会把每 CU 的 block 数压到 2，大 N 反而慢）。
         * 可用环境变量扫参，默认即上面的选择。 */
        int th = 256, small = (N <= 4096) ? 1 : 0;
        {
            const char* e = getenv("ACE_BQ8_T");
            if (e) th = atoi(e);
            e = getenv("ACE_BQ8_SMALL");
            if (e) small = atoi(e);
        }
        if (th < 64) th = 64;
        if (th > 1024) th = 1024;
        th = (th / ws) * ws;
        int rpb = (th / ws) * 2;
        hipFunction_t fn = hip_static_gemv_func(dev, d, dtype, 0, small ? 4 : 3);
        if (fn) {
            void* kargs[16];
            void* ptrs[16];
            for (int i = 0; i < nargs && i < 16; i++) {
                if (sizes[i] <= 0) {
                    hip_buffer_t* buf = (hip_buffer_t*)args[i];
                    ptrs[i] = buf ? buf->ptr : NULL;
                    kargs[i] = &ptrs[i];
                } else {
                    kargs[i] = args[i];
                }
            }
            int nblk = (N + rpb - 1) / rpb;
            if (nblk > 1024) nblk = 1024;
            if (nblk < 1) nblk = 1;
            hipError_t hr = hipModuleLaunchKernel(fn, (unsigned)nblk, 1, 1, (unsigned)th, 1, 1,
                                                  0, stream ? (hipStream_t)stream : 0,
                                                  kargs, NULL);
            if (hr != hipSuccess) return ACE_ERROR_LAUNCH;
            if (stream) return ACE_OK;
            return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
        }
#endif
        ace_kernel_def_t qdef;
        memset(&qdef, 0, sizeof(qdef));
        qdef.id = -1012;   /* 不与 builtin_attention(-1004) 共用 id */
        qdef.name = "builtin_gemv_batch_q8";
        qdef.src = ACE_BUILTIN_GEMV_BATCH_Q8_SRC;
        qdef.dtype = (int)dtype;
        qdef.config = NULL;
        ace_launch_config_t qc = {
            {(size_t)((N + 15) / 16), 1, 1},
            {256, 1, 1},
            0
        };
        return hip_builtin_submit(dev, &qdef, &qc, args, sizes, nargs, stream);
    }

    /* v1.36.0：Q8_0 的 small-M batch 走「LDS 激活分块 + lane 协作读权重」几何
     * （见 gemv_quant_device.h 的 ace_gemv_q8_0_batch_lds_body）。条件：K%32==0、
     * M<=8 且行数够；其余形状仍走下面的通用 batch 路径，语义不变。 */
    if (fmt == (int)ACE_DTYPE_Q8_0) {
#ifdef ACE_HIP_STATIC_BUILTIN
        /* block = 256（4 wave，每个 block 出 16 行）：MI50 上 2048->8192 的 6 列
         * 实测 256 线程 118.4 us，128 线程 132.7、64 线程 223.2（行数少的
         * N=512 也是 256 最好：23.3 对 25.6/24.4），所以不再按 N 自适应。
         * 上限 256 与入口的 __launch_bounds__(256) 一致。 */
        int th = 256, on = 1;
        {
            const char* e = getenv("ACE_BQ80");
            if (e) on = atoi(e);
            e = getenv("ACE_BQ80_T");
            if (e) th = atoi(e);
        }
        th = (th / ws) * ws;
        if (th < ws) th = ws;
        if (th > 256) th = 256;
        if (on && (K & 31) == 0 && M >= 1 && M <= 8 && N >= 64) {
            /* 每个 wave 出 ACE_GEMV_Q80_ROWS(4) 行，block = th 线程（默认 4 wave） */
            int rpb = (th / ws) * 4;
            if (rpb < 1) rpb = 1;
            hipFunction_t fn = hip_static_gemv_func(dev, d, dtype, 1, 5);
            if (fn) {
                void* kargs[16];
                void* ptrs[16];
                int n = 0;
                for (int i = 0; i < nargs && i < 7; i++) {   /* 新入口没有 fmt */
                    if (sizes[i] <= 0) {
                        hip_buffer_t* buf = (hip_buffer_t*)args[i];
                        ptrs[n] = buf ? buf->ptr : NULL;
                        kargs[n] = &ptrs[n];
                    } else {
                        kargs[n] = args[i];
                    }
                    n++;
                }
                int nblk = (N + rpb - 1) / rpb;
                if (nblk > 4 * cu) nblk = 4 * cu;   /* 16KB LDS/block，每 CU 最多 4 块 */
                if (nblk < 1) nblk = 1;
                hipError_t hr = hipModuleLaunchKernel(fn, (unsigned)nblk, 1, 1,
                                                      (unsigned)th, 1, 1, 0,
                                                      stream ? (hipStream_t)stream : 0,
                                                      kargs, NULL);
                if (hr != hipSuccess) return ACE_ERROR_LAUNCH;
                if (stream) return ACE_OK;
                return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
            }
        }
#endif
    }

    void* a7[8];
    int s7[8];
    int n7 = 0;
    for (int i = 0; i < nargs; i++) {
        if (i == 2) continue;   /* 跳过 sc：旧内核没有这个参数 */
        a7[n7] = args[i];
        s7[n7] = sizes[i];
        n7++;
    }

#ifdef ACE_HIP_STATIC_BUILTIN
    hipFunction_t fn = hip_static_gemv_func(dev, d, dtype, 1, 0);
    if (fn) return hip_static_launch_gemv(fn, N, K, fmt, ws, cu, a7, s7, n7, stream, 1);
#endif

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1003;
    def.name = "builtin_gemv_batch";
    def.src = ACE_BUILTIN_GEMV_BATCH_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {
        {(size_t)((N + 15) / 16), 1, 1},
        {256, 1, 1},
        0
    };
    return hip_builtin_submit(dev, &def, &c, a7, s7, n7, stream);
}

/* ----------------------------------------------------------------------------
 * 内置「量化 GEMV + top-K softmax」融合入口（builtin_gemv_topk，v1.39.0）
 *
 * MoE 路由是每层一次 "2048 -> 256 的 Q8_PACKED 单列 GEMV" 紧跟 "256 个 logit
 * 的 top-8 softmax"。图内重放实测 3.4 / 6.68 us，而两者的空内核地板就有
 * 1.3 / 2.5 us——topk 真正的工作只有 ~4 us，其余是再发一次内核的代价（整条
 * decode 链路里每次发射 2.5~3 us，48 层就是 0.3 ms 量级）。
 *
 * 静态入口 builtin_gemv_q8_topk_* 让最后一个块顺手做 topk（见 hip_builtin_gemv.cpp
 * 与 moe_device.h）。这里负责：
 *   - 每个设备一个 4 字节计数器（初值 0，收尾块写回 0，之后恒为 0）；
 *   - 只在「Q8_PACKED + K%16==0 + 16B 对齐 + ktop <= N」时走融合内核，
 *     其余形状退回 builtin_gemv + builtin_topk_softmax 两次调用（语义相同）。
 *
 * 注意：融合路径依赖"同一个流上一次只有一个该内核在跑"，所以只能在单流里用；
 * 多流并发时计数器会互相踩（回退路径没有这个限制）。
 * args 布局（10 项）：
 *   x, w, sc, y, N, K, ktop, normalize, idx, wt
 * ---------------------------------------------------------------------------- */
#define MAX_HIP_GEMV_TOPK_DEVS 16
typedef struct {
    void* dev;
    int* ctr;
} hip_gemv_topk_ctr_t;
static hip_gemv_topk_ctr_t g_hip_gemv_topk_ctr[MAX_HIP_GEMV_TOPK_DEVS];
static int g_hip_gemv_topk_ctr_count = 0;

static int* hip_gemv_topk_counter(void* dev, hip_device_t* d) {
    for (int i = 0; i < g_hip_gemv_topk_ctr_count; i++) {
        if (g_hip_gemv_topk_ctr[i].dev == dev) return g_hip_gemv_topk_ctr[i].ctr;
    }
    if (g_hip_gemv_topk_ctr_count >= MAX_HIP_GEMV_TOPK_DEVS) return NULL;
    hipSetDevice(d->device_id);
    int* p = NULL;
    if (hipMalloc((void**)&p, sizeof(int)) != hipSuccess || !p) return NULL;
    if (hipMemset(p, 0, sizeof(int)) != hipSuccess) {
        (void)hipFree(p);
        return NULL;
    }
    hip_gemv_topk_ctr_t* e = &g_hip_gemv_topk_ctr[g_hip_gemv_topk_ctr_count++];
    e->dev = dev;
    e->ctr = p;
    return p;
}

ace_error_t hip_builtin_gemv_topk_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)cfg;
    if (!dev || nargs != 10 || !args || !sizes) return ACE_ERROR_INVALID;
    int N = *(const int*)args[4];
    int K = *(const int*)args[5];
    int ktop = *(const int*)args[6];
    int normalize = *(const int*)args[7];
    if (N <= 0 || K <= 0 || ktop <= 0 || ktop > N) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
    int cu = (d->compute_units > 0) ? d->compute_units : 60;
    hipSetDevice(d->device_id);

#ifdef ACE_HIP_STATIC_BUILTIN
    {
        hipFunction_t fn = hip_static_gemv_func(dev, d, dtype, 0, 6);
        int* ctr = fn ? hip_gemv_topk_counter(dev, d) : NULL;
        const hip_buffer_t* xb = (const hip_buffer_t*)args[0];
        const hip_buffer_t* wb = (const hip_buffer_t*)args[1];
        if (fn && ctr && xb && wb && xb->ptr && wb->ptr &&
            ((((size_t)xb->ptr) & 15u) == 0u) && ((((size_t)wb->ptr) & 15u) == 0u) &&
            ((K & 15) == 0)) {
            void* a11[11];
            int s11[11];
            for (int i = 0; i < 8; i++) { a11[i] = args[i]; s11[i] = sizes[i]; }
            a11[8] = &ctr;  s11[8] = (int)sizeof(int*);
            a11[9] = args[8];  s11[9] = sizes[8];
            a11[10] = args[9]; s11[10] = sizes[9];
            ace_error_t rc = hip_static_launch_gemv(fn, N, K, (int)ACE_DTYPE_Q8_PACKED,
                                                    ws, cu, a11, s11, 11, stream, 0);
            if (rc == ACE_OK) return rc;
        }
    }
#endif

    /* 回退：GEMV + topk 两次调用（与融合路径语义相同）。 */
    {
        int fmt = (int)ACE_DTYPE_Q8_PACKED;
        void* g[7] = {args[0], args[1], args[2], args[3], args[4], args[5], &fmt};
        int gs[7] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int)};
        ace_error_t rc = hip_builtin_gemv_launch(dev, dtype, NULL, g, gs, 7, stream);
        if (rc != ACE_OK) return rc;
    }
    {
        int T = 1;
        void* t[7] = {&T, args[4], &ktop, &normalize, args[3], args[8], args[9]};
        int ts[7] = {(int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                     (int)sizeof(int), 0, 0, 0};
        return hip_builtin_topk_softmax_launch(dev, dtype, NULL, t, ts, 7, stream);
    }
}

/* ----------------------------------------------------------------------------
 * 内置 GQA+int8-KV 注意力（builtin_attention）
 *
 * 首选路径：构建期 hipcc 静态编译的 hsaco（gfx906/908/90a，wave 级 KV 并行 +
 * 寄存器 online softmax + 跨 wave 合并）；回退路径：后端自有源码走 HIPRTC。
 * 参数 ABI：
 *   (int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
 *    T* Q, signed char* Kq, signed char* Vq, float* Ksc, float* Vsc, T* O)
 * ---------------------------------------------------------------------------- */


#ifdef ACE_HIP_STATIC_BUILTIN
#include "hip_builtin_attention_hsaco.h"

typedef struct {
    void* dev;
    hipModule_t module;
    hipFunction_t fn[3];
    hipFunction_t split[3];
    hipFunction_t combine[3];
    hipFunction_t flash[3];
    hipFunction_t gqa[3];     /* v1.11.0：decode GQA 合并（gq 个 q head 共享 KV，D<=128） */
    hipFunction_t gqa256[3];  /* v1.14.0：同上，D<=256 的宽 tile 变体（Qwen4 QSA） */
    hipFunction_t gqa2[3];    /* v1.15.0：decode 第二代（D=128，M=1） */
    hipFunction_t gqa2w[3];   /* v1.15.0：decode 第二代（D=256，M=1） */
    hipFunction_t gqam[3];    /* v1.25.0：M>=2，m 在 grid.z（D<=128） */
    hipFunction_t gqam256[3]; /* v1.25.0：同上，D<=256 宽 tile */
    hipFunction_t gqm2[3];    /* v1.28.0：prefill，每 block 2 个 m（1024 线程） */
    hipFunction_t sel[3];     /* v1.30.0：稀疏选择路径（Qwen4 QSA），一行一 block */
    hipFunction_t selmh4w2[3]; /* v1.31.0：一个 wave 4 个 head，block 2 wave（gq=8） */
    hipFunction_t selmh4w3[3]; /* v1.31.0：同上，3 wave（gq=12） */
    hipFunction_t selg8[3];    /* v1.33.0：wave 内 16 lane 一组 × 4 组（D<=128） */
    hipFunction_t selg16[3];   /* v1.33.0：同上（D<=256） */
    void* scratch;
    size_t scratch_bytes;
    /* prefill 的 GEMM 式路径 */
    hipFunction_t cvtq;
    hipFunction_t deqk;
    hipFunction_t deqv;
    hipFunction_t softmax;
    hipFunction_t unpack;
    /* 宽精度（f32/bf16）变体：P/V/O 全 float */
    hipFunction_t cvtq_w[2];   /* 0 = f32, 1 = bf16 */
    hipFunction_t deqv_f;
    hipFunction_t softmax_f;
    hipFunction_t unpack_w[2]; /* 0 = f32, 1 = bf16 */
    hipFunction_t cvtq_h, deqk_h, softmax_h, prep_h;   /* ACE_ATTN_S16 变体 */
    void* gs;                 /* GEMM 路径 scratch（只增不减） */
    size_t gs_bytes;
    hipStream_t st;           /* GEMM 路径专用流：避免每个子 GEMM 内部同步 */
    int st_ok;
} hip_static_attn_t;

#define MAX_HIP_STATIC_ATTN_DEVS 16
static hip_static_attn_t g_hip_static_attn[MAX_HIP_STATIC_ATTN_DEVS];
static int g_hip_static_attn_count = 0;

static hip_static_attn_t* hip_static_attn_entry(void* dev, hip_device_t* d) {
    for (int i = 0; i < g_hip_static_attn_count; i++) {
        if (g_hip_static_attn[i].dev == dev) return &g_hip_static_attn[i];
    }
    if (g_hip_static_attn_count >= MAX_HIP_STATIC_ATTN_DEVS) return NULL;
    hipSetDevice(d->device_id);
    hip_static_attn_t* e = &g_hip_static_attn[g_hip_static_attn_count];
    memset(e, 0, sizeof(*e));
    if (hipModuleLoadData(&e->module, g_hip_builtin_attention_hsaco) != hipSuccess) {
        printf("[HIP] static builtin attention module load failed\n");
        return NULL;
    }
    hipModuleGetFunction(&e->fn[0], e->module, "builtin_attention_f32");
    hipModuleGetFunction(&e->fn[1], e->module, "builtin_attention_f16");
    hipModuleGetFunction(&e->fn[2], e->module, "builtin_attention_bf16");
    hipModuleGetFunction(&e->split[0], e->module, "builtin_attention_split_f32");
    hipModuleGetFunction(&e->split[1], e->module, "builtin_attention_split_f16");
    hipModuleGetFunction(&e->split[2], e->module, "builtin_attention_split_bf16");
    hipModuleGetFunction(&e->combine[0], e->module, "builtin_attention_combine_f32");
    hipModuleGetFunction(&e->combine[1], e->module, "builtin_attention_combine_f16");
    hipModuleGetFunction(&e->combine[2], e->module, "builtin_attention_combine_bf16");
    hipModuleGetFunction(&e->flash[0], e->module, "builtin_attention_flash_f32");
    hipModuleGetFunction(&e->flash[1], e->module, "builtin_attention_flash_f16");
    hipModuleGetFunction(&e->flash[2], e->module, "builtin_attention_flash_bf16");
    hipModuleGetFunction(&e->gqa[0], e->module, "builtin_attention_gqa_f32");
    hipModuleGetFunction(&e->gqa[1], e->module, "builtin_attention_gqa_f16");
    hipModuleGetFunction(&e->gqa[2], e->module, "builtin_attention_gqa_bf16");
    hipModuleGetFunction(&e->gqa256[0], e->module, "builtin_attention_gqa256_f32");
    hipModuleGetFunction(&e->gqa256[1], e->module, "builtin_attention_gqa256_f16");
    hipModuleGetFunction(&e->gqa256[2], e->module, "builtin_attention_gqa256_bf16");
    hipModuleGetFunction(&e->gqa2[0], e->module, "builtin_attention_gqa2_128_f32");
    hipModuleGetFunction(&e->gqa2[1], e->module, "builtin_attention_gqa2_128_f16");
    hipModuleGetFunction(&e->gqa2[2], e->module, "builtin_attention_gqa2_128_bf16");
    hipModuleGetFunction(&e->gqa2w[0], e->module, "builtin_attention_gqa2_256_f32");
    hipModuleGetFunction(&e->gqa2w[1], e->module, "builtin_attention_gqa2_256_f16");
    hipModuleGetFunction(&e->gqa2w[2], e->module, "builtin_attention_gqa2_256_bf16");
    hipModuleGetFunction(&e->gqam[0], e->module, "builtin_attention_gqam_f32");
    hipModuleGetFunction(&e->gqam[1], e->module, "builtin_attention_gqam_f16");
    hipModuleGetFunction(&e->gqam[2], e->module, "builtin_attention_gqam_bf16");
    hipModuleGetFunction(&e->gqam256[0], e->module, "builtin_attention_gqam256_f32");
    hipModuleGetFunction(&e->gqam256[1], e->module, "builtin_attention_gqam256_f16");
    hipModuleGetFunction(&e->gqam256[2], e->module, "builtin_attention_gqam256_bf16");
    hipModuleGetFunction(&e->gqm2[0], e->module, "builtin_attention_gqm2_f32");
    hipModuleGetFunction(&e->gqm2[1], e->module, "builtin_attention_gqm2_f16");
    hipModuleGetFunction(&e->gqm2[2], e->module, "builtin_attention_gqm2_bf16");
    hipModuleGetFunction(&e->sel[0], e->module, "builtin_attention_sel_f32");
    hipModuleGetFunction(&e->sel[1], e->module, "builtin_attention_sel_f16");
    hipModuleGetFunction(&e->sel[2], e->module, "builtin_attention_sel_bf16");
    hipModuleGetFunction(&e->selmh4w2[0], e->module, "builtin_attention_sel_mh4w2_f32");
    hipModuleGetFunction(&e->selmh4w2[1], e->module, "builtin_attention_sel_mh4w2_f16");
    hipModuleGetFunction(&e->selmh4w2[2], e->module, "builtin_attention_sel_mh4w2_bf16");
    hipModuleGetFunction(&e->selmh4w3[0], e->module, "builtin_attention_sel_mh4w3_f32");
    hipModuleGetFunction(&e->selmh4w3[1], e->module, "builtin_attention_sel_mh4w3_f16");
    hipModuleGetFunction(&e->selmh4w3[2], e->module, "builtin_attention_sel_mh4w3_bf16");
    hipModuleGetFunction(&e->selg8[0], e->module, "builtin_attention_sel_grp8_f32");
    hipModuleGetFunction(&e->selg8[1], e->module, "builtin_attention_sel_grp8_f16");
    hipModuleGetFunction(&e->selg8[2], e->module, "builtin_attention_sel_grp8_bf16");
    hipModuleGetFunction(&e->selg16[0], e->module, "builtin_attention_sel_grp16_f32");
    hipModuleGetFunction(&e->selg16[1], e->module, "builtin_attention_sel_grp16_f16");
    hipModuleGetFunction(&e->selg16[2], e->module, "builtin_attention_sel_grp16_bf16");
    hipModuleGetFunction(&e->cvtq, e->module, "builtin_attn_cvtq_f16");
    hipModuleGetFunction(&e->deqk, e->module, "builtin_attn_deqk_f16");
    hipModuleGetFunction(&e->deqv, e->module, "builtin_attn_deqv_f16");
    hipModuleGetFunction(&e->softmax, e->module, "builtin_attn_softmax");
    hipModuleGetFunction(&e->unpack, e->module, "builtin_attn_unpack_f16");
    hipModuleGetFunction(&e->cvtq_w[0], e->module, "builtin_attn_cvtq_f32");
    hipModuleGetFunction(&e->cvtq_w[1], e->module, "builtin_attn_cvtq_bf16");
    hipModuleGetFunction(&e->deqv_f, e->module, "builtin_attn_deqv_f32");
    hipModuleGetFunction(&e->softmax_f, e->module, "builtin_attn_softmax_f32");
    hipModuleGetFunction(&e->unpack_w[0], e->module, "builtin_attn_unpack_f32");
    hipModuleGetFunction(&e->unpack_w[1], e->module, "builtin_attn_unpack_bf16");
    hipModuleGetFunction(&e->cvtq_h, e->module, "builtin_attn_cvtq_h");
    hipModuleGetFunction(&e->deqk_h, e->module, "builtin_attn_deqk_h");
    hipModuleGetFunction(&e->softmax_h, e->module, "builtin_attn_softmax_h");
    hipModuleGetFunction(&e->prep_h, e->module, "builtin_attn_prep_h");
    e->dev = dev;
    g_hip_static_attn_count++;
    return e;
}
#endif /* ACE_HIP_STATIC_BUILTIN */

/* flash 路径的 KV 分片数：每片约 384 token，最多 16 片。 */
static int hip_attn_flash_split(int N) {
    int ns = (N + 383) / 384;
    if (ns < 1) ns = 1;
    if (ns > 16) ns = 16;
    return ns;
}

/* decode 低并行度时按 KV 切分：M*H < 64 且 N >= 256，每片约 256 token，
 * 最多 16 片（填满 GPU 同时控制 scratch 大小与 combine 开销）。 */
static int hip_attn_split_count(int M, int N, int H) {
    if (M * H >= 64 || N < 256) return 1;
    int ns = (N + 255) / 256;
    if (ns > 16) ns = 16;
    if (ns < 1) ns = 1;
    return ns;
}

/* v1.11.0 decode GQA 合并路径的分片数：wave 总数 = Hkv * nsplit * gq，
 * 目标约 8 wave/CU（MI50 60 CU -> 480 wave）够掩盖访存延迟；同时每片
 * 至少留 2 个 32-token 的 tile，避免 prologue 的未掩盖读占比过高。
 * len 是整个 block 真正可见的 KV 长度（window 形状下远小于 N）。 */
static int hip_attn_gqa_split(int len, int Hkv, int gq) {
    if (len <= 0) return 1;
    /* v1.29.0 试过让 wave 目标随 len 增长（长上下文 decode 只有 77 GB/s，怀疑
     * 并行度不足）：结果更慢，N=32768 时 0.436->0.778 ms、N=131072 时
     * 1.644->2.871 ms。每片太短后 prologue 与 scratch 的写读放大盖过了收益。
     * 固定 480 wave 是实测最优，长上下文慢的原因在内核指令效率（与 prefill
     * 同为峰值的 ~9%），不在并行度。 */
    int want = 480 / (Hkv * gq);
    if (want < 1) want = 1;
    int cap = len / 64;
    if (cap < 1) cap = 1;
    int ns = (want < cap) ? want : cap;
    if (ns > 32) ns = 32;
    return ns;
}

ace_error_t hip_builtin_attention_launch(void* dev, ace_dtype_t dtype,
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

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);

#ifdef ACE_HIP_STATIC_BUILTIN
    int slot = hip_dtype_slot(dtype);
    hip_static_attn_t* e = (slot >= 0) ? hip_static_attn_entry(dev, d) : NULL;
    if (e && e->fn[slot]) {
        hipStream_t s = stream ? (hipStream_t)stream : 0;
        /* 下方两条路径的公共判定（v1.42.0 提到 gqa 之前）：
         * gemm_first = D>128 的大 M（prefill）让 GEMM 式路径优先，gqa 系列让路。
         * gqm2 是给投机验证的小 M 设计的：Qwen4 QSA（D=256）的 1024 行前向里
         * attention 129.7 ms（0.8 TFLOPS），GEMM 式 30.9 ms（3.4 TFLOPS），整次
         * 前向 1092 -> 987 ms。D<=128 保持原顺序（flash 在 GEMM 之前，更快）。 */
        const char* leg = getenv("ACE_ATTN_LEGACY");
        int wide = (slot == 0 || slot == 2);   /* f32 / bf16：全 float 变体 */
        int have_gemm = (slot == 1)
                            ? (e->cvtq && e->deqk && e->deqv && e->softmax && e->unpack)
                            : (wide && e->cvtq_w[slot == 2 ? 1 : 0] && e->deqk &&
                               e->deqv_f && e->softmax_f && e->unpack_w[slot == 2 ? 1 : 0]);
        int gemm_first = (slot >= 0 && have_gemm && D > 128 && D <= 256 && M >= 64 &&
                          !(leg && leg[0] == '1'));
        /* ---- decode GQA 合并快路径（v1.11.0）----
         * M*H 很小时老的 split 路径让 gq 个 q head 各读一遍同一份 KV；
         * 这里改成 block = (KV head, KV 分片)，block 内一个 wave 一个 (m, h)，
         * 同组 q head 共享 LDS 里的 K/V tile，DRAM 只读一遍。
         * ACE_ATTN_GQA=0 可回退。 */
        const char* gqe = getenv("ACE_ATTN_GQA");
        int gq_on = !(gqe && gqe[0] == '0');
        int gq = (H % Hkv == 0) ? (H / Hkv) : 1;
        int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
        long bdim = (long)(M * gq) * (long)ws;
        /* v1.14.0：D<=128 用窄 tile 版本，D<=256 用宽 tile 版本（Qwen4 QSA）。
         * v1.15.0：M=1 且 D == NC*waveSize 时优先走第二代（tile 内反量化 +
         * tile 级 softmax + 无分支内循环），ACE_ATTN_GQA2=0 可回退。 */
        hipFunction_t gfn = NULL;
        const char* gq2e = getenv("ACE_ATTN_GQA2");
        int gq2_on = !(gq2e && gq2e[0] == '0');
        if (gq2_on && M == 1 && gq >= 2) {
            if (D == 2 * ws && e->gqa2[slot]) gfn = e->gqa2[slot];
            else if (D == 4 * ws && e->gqa2w[slot]) gfn = e->gqa2w[slot];
        }
        if (!gfn) {
            if (e->gqa[slot] && D <= 128) gfn = e->gqa[slot];
            else if (e->gqa256[slot] && D <= 256) gfn = e->gqa256[slot];
        }
        /* v1.25.0：投机验证（M>=2）用 m 进 grid.z 的变体：block 内只有 gq 个
         * wave，blockDim 与 M 无关（仍 <= 512），M 只放大 grid。以前 M=2 会因
         * bdim=M*gq*ws 超过 __launch_bounds__(512) 而掉回 legacy 路径。 */
        hipFunction_t gfm = NULL;
        hipFunction_t gqm = NULL;   /* v1.28.0：prefill 的 2-m block */
        int mg = 1;
        long bdim_m = (long)gq * (long)ws;
        const char* gqme = getenv("ACE_ATTN_GQAM");
        if (M >= 2 && gq >= 2 && !(gqme && gqme[0] == '0')) {
            if (e->gqam[slot] && D <= 128) gfm = e->gqam[slot];
            else if (e->gqam256[slot] && D <= 256) gfm = e->gqam256[slot];
        }
        {
            const char* emg = getenv("ACE_ATTN_MG2");
            int mg_ok = !(emg && emg[0] == '0');
            /* D=128 档实测退步 10%（543->486 GFLOPS），只在宽 tile 上启用 */
            if (mg_ok && M >= 8 && D >= 192 && D <= 256 && bdim_m * 2 <= 1024 && e->gqm2[slot])
                { gqm = e->gqm2[slot]; mg = 2; }
        }
        int use_m = (gfm != NULL) ? 1 : 0;
        hipFunction_t gsel = gqm ? gqm : (use_m ? gfm : gfn);
        long bsel = gqm ? bdim_m * 2 : (use_m ? bdim_m : bdim);
        /* v1.30.0：上限必须与各入口的 __launch_bounds__ 一致——gq* 系列是 512、
         * gqm2 与 fn/split 是 1024。原来一律按 1024 判断，H=24（Qwen4 QSA，
         * gq=12、wave64）给出 768 线程，超过 512 的声明，启动直接失败并返回
         * LAUNCH，dense 在 Qwen4 形状上整条快路径不可用。 */
        long blim = gqm ? 1024 : 512;
        if (gq_on && !gemm_first && gsel && gq >= 2 && (D % 16) == 0 &&
            bsel >= 128 && bsel <= blim) {
            void* pQ = (hip_buffer_t*)args[8] ? ((hip_buffer_t*)args[8])->ptr : NULL;
            void* pKq = (hip_buffer_t*)args[9] ? ((hip_buffer_t*)args[9])->ptr : NULL;
            void* pVq = (hip_buffer_t*)args[10] ? ((hip_buffer_t*)args[10])->ptr : NULL;
            void* pKs = (hip_buffer_t*)args[11] ? ((hip_buffer_t*)args[11])->ptr : NULL;
            void* pVs = (hip_buffer_t*)args[12] ? ((hip_buffer_t*)args[12])->ptr : NULL;
            void* pO = (hip_buffer_t*)args[13] ? ((hip_buffer_t*)args[13])->ptr : NULL;
            float sc = *(const float*)args[5];
            int kcausal = *(const int*)args[6];
            int kwinsz = *(const int*)args[7];
            const char* nse = getenv("ACE_ATTN_GQA_NS");
            /* block 内真正可见的 KV 长度（window 形状下远小于 N） */
            int vis_len;
            {
                int cur0 = N - M;
                int cur1 = N - 1;
                int lo0 = 0;
                int hi1 = N;
                if (kwinsz > 0) {
                    lo0 = cur0 - kwinsz + 1;
                    if (lo0 < 0) lo0 = 0;
                }
                if (kcausal && cur1 + 1 < hi1) hi1 = cur1 + 1;
                vis_len = (hi1 > lo0) ? (hi1 - lo0) : 0;
            }
            int nsplit = nse ? atoi(nse) : hip_attn_gqa_split(vis_len, Hkv, gq);
            if (nsplit < 1) nsplit = 1;
            if (nsplit > 64) nsplit = 64;
            size_t need = (size_t)nsplit * (size_t)M * (size_t)H *
                          (size_t)(D + 2) * sizeof(float);
            if (pQ && pKq && pVq && pKs && pVs && pO) {
                if (e->scratch_bytes < need) {
                    if (e->scratch) hipFree(e->scratch);
                    e->scratch = NULL;
                    e->scratch_bytes = 0;
                    if (hipMalloc(&e->scratch, need) == hipSuccess)
                        e->scratch_bytes = need;
                }
                if (e->scratch) {
                    int fM = M, fN = N, fH = H, fHkv = Hkv, fD = D;
                    void* pScr = e->scratch;
                    int fns = nsplit;
                    void* fargs[15] = {&fM, &fN, &fH, &fHkv, &fD, &sc,
                                       &kcausal, &kwinsz, &pQ, &pKq, &pVq,
                                       &pKs, &pVs, &pScr, &fns};
                    hipError_t r = hipModuleLaunchKernel(gsel,
                        (unsigned)Hkv, (unsigned)nsplit, (unsigned)(gqm ? (M + mg - 1) / mg : (use_m ? M : 1)),
                        (unsigned)bsel, 1, 1, 0, s, fargs, NULL);
                    if (r == hipSuccess) {
                        int cM = M, cH = H, cD = D, cns = nsplit;
                        void* cargs[6] = {&cM, &cH, &cD, &cns, &pScr, &pO};
                        /* combine 一线程一维：D=256（v1.14.0 gqa256）需要 256 个线程。 */
                        unsigned cbd = (D > 128) ? 256u : 128u;
                        r = hipModuleLaunchKernel(e->combine[slot],
                            (unsigned)(M * H), 1, 1, cbd, 1, 1, 0, s, cargs, NULL);
                    }
                    if (r != hipSuccess) {
                        printf("[HIP] static builtin attention gqa launch failed: %s\n",
                               hipGetErrorString(r));
                        return ACE_ERROR_LAUNCH;
                    }
                    if (stream) return ACE_OK;
                    return hipDeviceSynchronize() == hipSuccess ? ACE_OK
                                                                : ACE_ERROR_LAUNCH;
                }
            }
        }
        /* ---- 融合式（flash）路径：ACE_ATTN_FLASH=1 开启，默认关闭 ----
         * 一个 block 负责 32 token × 最多 4 个 q head × 1 个 KV head，KV 分片
         * 写部分状态，末尾用现成 combine 合并。条件：D<=128 / M>=16。 */
        const char* flashe = getenv("ACE_ATTN_FLASH");
        /* 默认启用：flash 已验证正确且更快（0.478 -> 0.288 ms）。
         * ACE_ATTN_FLASH=0 可回退到 GEMM 式路径。 */
        int flash_on = !(flashe && flashe[0] == '0');
        if (flash_on && D <= 128 && M >= 16 &&
            e->flash[slot]) {
            void* pQ = (hip_buffer_t*)args[8] ? ((hip_buffer_t*)args[8])->ptr : NULL;
            void* pKq = (hip_buffer_t*)args[9] ? ((hip_buffer_t*)args[9])->ptr : NULL;
            void* pVq = (hip_buffer_t*)args[10] ? ((hip_buffer_t*)args[10])->ptr : NULL;
            void* pKs = (hip_buffer_t*)args[11] ? ((hip_buffer_t*)args[11])->ptr : NULL;
            void* pVs = (hip_buffer_t*)args[12] ? ((hip_buffer_t*)args[12])->ptr : NULL;
            void* pO = (hip_buffer_t*)args[13] ? ((hip_buffer_t*)args[13])->ptr : NULL;
            int gq = H / Hkv;
            int ngroups = (gq + 3) / 4;
            int mtiles = (M + 31) / 32;
            const char* nse = getenv("ACE_ATTN_FLASH_NS");
            int nsplit = nse ? atoi(nse) : hip_attn_flash_split(N);
            if (nsplit < 1) nsplit = 1;
            if (nsplit > 32) nsplit = 32;
            size_t need = (size_t)nsplit * (size_t)M * (size_t)H *
                          (size_t)(D + 2) * sizeof(float);
            if (pQ && pKq && pVq && pKs && pVs && pO) {
                if (e->scratch_bytes < need) {
                    if (e->scratch) hipFree(e->scratch);
                    e->scratch = NULL;
                    e->scratch_bytes = 0;
                    if (hipMalloc(&e->scratch, need) == hipSuccess)
                        e->scratch_bytes = need;
                }
                if (e->scratch) {
                    float sc = *(const float*)args[5];
                    int kcausal = *(const int*)args[6];
                    int kwinsz = *(const int*)args[7];
                    int fM = M, fN = N, fH = H, fHkv = Hkv, fD = D;
                    void* pScr = e->scratch;
                    int fns = nsplit;
                    void* fargs[15] = {&fM, &fN, &fH, &fHkv, &fD, &sc,
                                       &kcausal, &kwinsz, &pQ, &pKq, &pVq,
                                       &pKs, &pVs, &pScr, &fns};
                    unsigned gx = (unsigned)(mtiles * Hkv * ngroups);
                    hipError_t r = hipModuleLaunchKernel(e->flash[slot],
                        gx, (unsigned)nsplit, 1, 512, 1, 1, 0, s, fargs, NULL);
                    if (r == hipSuccess) {
                        int cM = M, cH = H, cD = D, cns = nsplit;
                        void* cargs[6] = {&cM, &cH, &cD, &cns, &pScr, &pO};
                        /* combine 一线程一维：D=256（v1.14.0 gqa256）需要 256 个线程。 */
                        unsigned cbd = (D > 128) ? 256u : 128u;
                        r = hipModuleLaunchKernel(e->combine[slot],
                            (unsigned)(M * H), 1, 1, cbd, 1, 1, 0, s, cargs, NULL);
                    }
                    if (r != hipSuccess) {
                        printf("[HIP] static builtin attention flash launch failed: %s\n",
                               hipGetErrorString(r));
                        return ACE_ERROR_LAUNCH;
                    }
                    if (stream) return ACE_OK;
                    return hipDeviceSynchronize() == hipSuccess ? ACE_OK
                                                                : ACE_ERROR_LAUNCH;
                }
            }
        }
        /* ---- prefill 走 GEMM 式路径（f16 / D<=256 / M>=16）----
         * S = Q*K^T（稠密 GEMM f32）→ softmax（含 causal 掩码）→ O = P*V（f16 GEMM）。
         * 相比逐 token 的 wave 内 shuffle 归约：8 个 q head 共享的 KV 只读一次，
         * 且直接用上稠密 GEMM 的 9~12 TFLOPS。
         * v1.16.0：D 上限从 128 放宽到 256。这套分解里只有稠密 GEMM 关心 head_dim
         * （它就是 K 维，K 方向按 32 分块，任意值都成立）；cvtq/deqk/deqv/softmax/
         * unpack 都是按 D 元素寻址的，与 D 无关。MI50 实测 prefill
         * M=128 N=4096 H=16 Hkv=2 D=256：28.0 -> 1.37 ms（6.3 TFLOPS）。
         * v1.42.0：M 方向分块。原实现一次物化全部 M 行的 S/P（gq*M*N），4K 就要
         * 6.1 GB，被 `need <= 1GB` 的守卫直接挡掉、退回 gqm2（0.8 TFLOPS）；16K
         * 更不可能。现在按内存预算选每块行数 mc，逐块算行区间 [m0, m0+mc)，第 c
         * 块只看到 Nv = N - M + m0 + mc 个 KV 位置——causal 语义与整块一次算完
         * 相同（softmax 里的 cur = Nv - mc + m 正是整块的 N - M + m0 + m）。K/V
         * 只反量化一次：Kh 按 [hk][n][d] 排布，第 c 块要的 0..Nv-1 是它的连续前缀。 */
        if (slot >= 0 && have_gemm && D <= 256 && M >= 16 &&
            !(leg && leg[0] == '1')) {
            void* pQ = (hip_buffer_t*)args[8] ? ((hip_buffer_t*)args[8])->ptr : NULL;
            void* pKq = (hip_buffer_t*)args[9] ? ((hip_buffer_t*)args[9])->ptr : NULL;
            void* pVq = (hip_buffer_t*)args[10] ? ((hip_buffer_t*)args[10])->ptr : NULL;
            void* pKs = (hip_buffer_t*)args[11] ? ((hip_buffer_t*)args[11])->ptr : NULL;
            void* pVs = (hip_buffer_t*)args[12] ? ((hip_buffer_t*)args[12])->ptr : NULL;
            void* pO = (hip_buffer_t*)args[13] ? ((hip_buffer_t*)args[13])->ptr : NULL;
            if (pQ && pKq && pVq && pKs && pVs && pO) {
                const char* s16e0 = getenv("ACE_ATTN_S16");
                int s16 = (!wide && !(s16e0 && s16e0[0] == '0') && e->cvtq_h &&
                           e->deqk_h && e->softmax_h);
                long gq = (H % Hkv == 0) ? (H / Hkv) : 1;
                size_t nk = (size_t)Hkv * (size_t)N * D;   /* Kf float / Vh half 复用 */
                int kcausal0 = *(const int*)args[6];
                /* 每块行数：从 512 起按实际 need 折半，直到 S/P/Q 的总量进预算。
                 * 16K（N=16384, gq=8）落在 128 行，4K 落在 512 行。
                 * 布局：Qf/Kf/Sf(float) + Vh/Ph/Oh(half) + Vf/Pf/Of(float)，
                 * f16 只用前两段、宽精度用后两段，仍按三段总上界申请（原式）。
                 * 非 causal 不分块：那样每行都看得到全部 N 个位置，softmax 的 cur
                 * 只用来定 window 左边界、不再等于 Nv - mc + m（分块会改掉它）。
                 * prefill 都是 causal，这条只影响非 causal 的 window 形状。 */
                int mc = (M < 512) ? M : 512;
                if (!kcausal0) mc = M;
                size_t nq, nS, need;
                for (;;) {
                    nq = (size_t)H * (size_t)mc * D;
                    nS = (size_t)(gq * mc) * N;
                    need = (nq + nk + nS) * sizeof(float) +
                           (nk + nS + nq) * 2u +
                           (nk + nS + nq) * sizeof(float);
                    if (need <= (size_t)768 * 1024 * 1024 || mc <= 16) break;
                    mc /= 2;
                }
                if (need <= (size_t)1024 * 1024 * 1024) {
                    if (e->gs_bytes < need) {
                        if (e->gs) hipFree(e->gs);
                        e->gs = NULL;
                        e->gs_bytes = 0;
                        if (hipMalloc(&e->gs, need) == hipSuccess) e->gs_bytes = need;
                    }
                    if (e->gs) {
                        char* base = (char*)e->gs;
                        float* Qf = (float*)base;
                        float* Kf = Qf + nq;
                        float* Sf = Kf + nk;
                        short* Vh = (short*)(Sf + nS);      /* f16: V/P/O 用 half */
                        short* Ph = Vh + nk;
                        short* Oh = Ph + nS;
                        float* Vf = (float*)(Oh + nq);      /* 宽精度：紧跟其后 */
                        float* Pf = Vf + nk;
                        float* Of = Pf + nS;
                        void* pV = wide ? (void*)Vf : (void*)Vh;
                        void* pP = wide ? (void*)Pf : (void*)Ph;
                        void* pOscr = wide ? (void*)Of : (void*)Oh;
                        hipStream_t hs = stream ? (hipStream_t)stream : 0;
                        int own_stream = 0;
                        if (!hs) {
                            /* 没有外部流时：先同步一次，再在自己的流上跑完所有
                             * 子 kernel，最后同步一次。否则每个子 GEMM 内部都会
                             * hipDeviceSynchronize（本形状 8 次）。 */
                            if (!e->st_ok) {
                                if (hipStreamCreate(&e->st) == hipSuccess) e->st_ok = 1;
                            }
                            if (e->st_ok) {
                                hipDeviceSynchronize();
                                hs = e->st;
                                own_stream = 1;
                            }
                        }
                        float sc = *(const float*)args[5];
                        int kcausal = *(const int*)args[6];
                        int kwinsz = *(const int*)args[7];
                        int aH = H, aHkv = Hkv, aD = D, aN0 = N;
                        int g2 = (int)((nk + 255) / 256);
                        hipFunction_t fq = s16 ? e->cvtq_h
                                              : (wide ? e->cvtq_w[slot == 2 ? 1 : 0] : e->cvtq);
                        hipFunction_t fv = wide ? e->deqv_f : e->deqv;
                        hipFunction_t fs = s16 ? e->softmax_h
                                              : (wide ? e->softmax_f : e->softmax);
                        hipFunction_t fk = s16 ? e->deqk_h : e->deqk;
                        ace_dtype_t sc_dt = s16 ? ACE_DTYPE_FLOAT16 : ACE_DTYPE_FLOAT32;
                        hipFunction_t fu = wide ? e->unpack_w[slot == 2 ? 1 : 0] : e->unpack;
                        ace_dtype_t pv_dt = wide ? ACE_DTYPE_FLOAT32 : ACE_DTYPE_FLOAT16;
                        /* v1.16.0：A/B 的元素宽度随变体变化（s16 是 half，其他是
                         * float），偏移必须按字节算，否则 hk/h>0 时指到错误位置。 */
                        size_t ab_esz = (s16 && slot == 1) ? 2u : 4u;
                        /* 输入 Q / 输出 O 的元素宽度由 dtype 决定（f16 与 bf16 都是
                         * 2 字节，只有 f32 是 4）：分块后要按它算 m0 的字节偏移。 */
                        size_t dtsz = (slot == 0) ? 4u : 2u;
                        /* 1) K/V 反量化：整段一次（s16 时与 Q 共用三合一内核，
                         *    把 Q 的行数传 0 即只做 K/V 两段） */
                        if (s16 && e->prep_h) {
                            int aZero = 0;
                            void* pQh = (void*)Qf;
                            void* pKh = (void*)Kf;
                            int gp = (int)((2 * nk + 255) / 256);
                            void* pb2[13] = {&pQh, &pQ, &aZero, &aH, &aD,
                                             &pKh, &pKq, &pKs,
                                             &pV, &pVq, &pVs, &aN0, &aHkv};
                            hipModuleLaunchKernel(e->prep_h, (unsigned)gp, 1, 1, 256,
                                                  1, 1, 0, hs, pb2, NULL);
                        } else {
                            void* ck[6] = {&Kf, &pKq, &pKs, &aN0, &aHkv, &aD};
                            void* cv[6] = {&pV, &pVq, &pVs, &aN0, &aHkv, &aD};
                            hipModuleLaunchKernel(fk, (unsigned)g2, 1, 1, 256, 1, 1, 0, hs, ck, NULL);
                            hipModuleLaunchKernel(fv, (unsigned)g2, 1, 1, 256, 1, 1, 0, hs, cv, NULL);
                        }
                        int ok = 1;
                        void* Sarg = (void*)Sf;
                        /* 2) 逐块：Q 转换 → S = Q·K^T → softmax → P·V → unpack。
                         * 一个 KV head 的 gq 个 q head 合成一次 GEMM：A 的行按
                         * [head][token] 排列（Qf 的布局本来就是 h*M+m），B 是同
                         * 一份 K/V，所以 M 方向 gq 倍、块数 gq 倍。 */
                        for (int m0 = 0; m0 < M && ok; m0 += mc) {
                            int mcur = M - m0;
                            if (mcur > mc) mcur = mc;
                            /* 非 causal 时每行都看得到全部 N 个位置，causal 时只看
                             * 到 Nv（最后一行正好是 N）。 */
                            int Nv = N - M + m0 + mcur;
                            if (!kcausal || Nv > N) Nv = N;
                            if (Nv < 1) Nv = 1;
                            int aMc = mcur, aNv = Nv;
                            void* pQc = (char*)pQ + (size_t)m0 * H * D * dtsz;
                            void* pOc = (char*)pO + (size_t)m0 * H * D * dtsz;
                            void* cqc[5] = {&Qf, &pQc, &aMc, &aH, &aD};
                            int g1 = (int)(((size_t)H * (size_t)mcur * D + 255) / 256);
                            hipError_t rq = hipModuleLaunchKernel(fq, (unsigned)g1, 1, 1, 256, 1, 1,
                                                                  0, hs, cqc, NULL);
                            if (rq != hipSuccess) {
                                printf("[HIP] attn cvtq launch failed (M=%d m0=%d mc=%d Nv=%d): %s\n",
                                       M, m0, mcur, Nv, hipGetErrorString(rq));
                                ok = 0;
                                break;
                            }
                            int aM2 = (int)(gq * mcur);       /* 组内行数 */
                            for (int hk = 0; hk < Hkv && ok; hk++) {
                                int h = hk * (int)gq;
                                /* dense_gemm_launch 要的是 hip_buffer_t*，不是裸指针 */
                                hip_buffer_t qb, kb, sb, pb, vb, ob;
                                memset(&qb, 0, sizeof(qb));
                                memset(&kb, 0, sizeof(kb));
                                memset(&sb, 0, sizeof(sb));
                                memset(&pb, 0, sizeof(pb));
                                memset(&vb, 0, sizeof(vb));
                                memset(&ob, 0, sizeof(ob));
                                qb.ptr = (char*)Qf + (size_t)h * (size_t)mcur * D * ab_esz;
                                kb.ptr = (char*)Kf + (size_t)hk * N * D * ab_esz;
                                sb.ptr = Sf;
                                pb.ptr = pP;
                                vb.ptr = (char*)pV + (size_t)hk * N * D * (wide ? 4 : 2);
                                ob.ptr = (char*)pOscr + (size_t)h * (size_t)mcur * D * (wide ? 4 : 2);
                                void* Po = pP;
                                if (hip_builtin_dense_gemm_launch(dev, sc_dt,
                                                                  aM2, Nv, D, 1, &qb, &kb,
                                                                  &sb, hs) != ACE_OK) {
                                    ok = 0;
                                    break;
                                }
                                void* sa[8] = {&Po, &Sarg, &aM2, &aNv, &aMc, &sc,
                                               &kcausal, &kwinsz};
                                hipError_t rs = hipModuleLaunchKernel(fs, (unsigned)aM2, 1, 1,
                                                                      256, 1, 1, 0, hs, sa, NULL);
                                if (rs != hipSuccess) {
                                    printf("[HIP] attn softmax launch failed: %s\n",
                                           hipGetErrorString(rs));
                                    ok = 0;
                                    break;
                                }
                                if (hip_builtin_dense_gemm_launch(dev, pv_dt,
                                                                  aM2, D, Nv, 0, &pb, &vb,
                                                                  &ob, hs) != ACE_OK) {
                                    ok = 0;
                                    break;
                                }
                            }
                            if (ok) {
                                /* v1.16.0：unpack 的 ABI 是 (O, Oh, M, H, D)，原来漏了 D，
                                 * 第 5 个实参读到的是栈上残留，D 越大错得越明显。 */
                                void* ua[5] = {&pOc, &pOscr, &aMc, &aH, &aD};
                                int g3 = (int)(((size_t)H * (size_t)mcur * D + 255) / 256);
                                hipError_t ru = hipModuleLaunchKernel(fu, (unsigned)g3, 1, 1, 256,
                                                                      1, 1, 0, hs, ua, NULL);
                                if (ru != hipSuccess) {
                                    printf("[HIP] attn unpack launch failed (M=%d m0=%d mc=%d Nv=%d): %s\n",
                                           M, m0, mcur, Nv, hipGetErrorString(ru));
                                    ok = 0;
                                }
                            }
                        }
                        if (ok) {
                            if (own_stream) {
                                hipError_t rsy = hipStreamSynchronize(e->st);
                                if (rsy != hipSuccess) {
                                    printf("[HIP] attn prefill stream failed (M=%d N=%d D=%d): %s\n",
                                           M, N, D, hipGetErrorString(rsy));
                                    return ACE_ERROR_LAUNCH;
                                }
                            }
                            else if (!stream) hipDeviceSynchronize();
                            return ACE_OK;
                        }
                    }
                }
            }
        }
        int nsplit = hip_attn_split_count(M, N, H);
        if (nsplit > 1 && e->split[slot] && e->combine[slot]) {
            size_t need = (size_t)nsplit * (size_t)M * (size_t)H *
                          (size_t)(D + 2) * sizeof(float);
            if (e->scratch_bytes < need) {
                if (e->scratch) hipFree(e->scratch);
                e->scratch = NULL;
                e->scratch_bytes = 0;
                if (hipMalloc(&e->scratch, need) != hipSuccess) {
                    printf("[HIP] attention scratch alloc failed, fallback single-pass\n");
                    nsplit = 1;
                } else {
                    e->scratch_bytes = need;
                }
            }
        } else {
            nsplit = 1;
        }

        void* kargs[32];
        void* ptrs[32];
        for (int i = 0; i < nargs; i++) {
            if (sizes[i] <= 0) {
                hip_buffer_t* buf = (hip_buffer_t*)args[i];
                ptrs[i] = buf ? buf->ptr : NULL;
                kargs[i] = &ptrs[i];
            } else {
                kargs[i] = args[i];
            }
        }

        if (nsplit > 1) {
            void* scratch = e->scratch;
            /* split 内核参数：前 13 个与原 ABI 相同（到 Vsc），随后 scratch、nsplit */
            kargs[13] = &scratch;        /* float* scratch（替换 O） */
            kargs[14] = &nsplit;         /* int nsplit */
            hipError_t r = hipModuleLaunchKernel(e->split[slot],
                (unsigned int)(M * H), (unsigned int)nsplit, 1,
                1024, 1, 1, 0, s, kargs, NULL);
            if (r != hipSuccess) {
                printf("[HIP] static builtin attention split launch failed: %s\n",
                       hipGetErrorString(r));
                return ACE_ERROR_LAUNCH;
            }
            int cM = M, cH = H, cD = D, cns = nsplit;
            void* o_ptr = ptrs[13];
            void* cargs[6] = {&cM, &cH, &cD, &cns, &scratch, &o_ptr};
            /* combine 是一线程一维：D>128（Qwen4 head_dim=256）时必须给够
             * 线程，否则 128..D-1 维不会被写回（v1.11.0 修复）。 */
            unsigned cbd = (D > 128) ? 256u : 128u;
            r = hipModuleLaunchKernel(e->combine[slot],
                (unsigned int)(M * H), 1, 1,
                cbd, 1, 1, 0, s, cargs, NULL);
            if (r != hipSuccess) {
                printf("[HIP] static builtin attention combine launch failed: %s\n",
                       hipGetErrorString(r));
                return ACE_ERROR_LAUNCH;
            }
            if (stream) return ACE_OK;
            return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
        }

        hipError_t r = hipModuleLaunchKernel(e->fn[slot],
            (unsigned int)(M * H), 1, 1,
            1024, 1, 1, 0, s, kargs, NULL);
        if (r != hipSuccess) {
            printf("[HIP] static builtin attention hipModuleLaunchKernel failed: %s\n",
                   hipGetErrorString(r));
            return ACE_ERROR_LAUNCH;
        }
        if (stream) return ACE_OK;   /* 异步：调用方同步流 */
        return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
    }
#endif

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1004;
    def.name = "builtin_attention";
    def.src = ACE_BUILTIN_ATTENTION_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)H, 64);
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置稀疏注意力（builtin_attention_sel，v1.30.0）
 *
 * Qwen4 QSA 的消费端：每行 query 只 attend indexer 选出的 KV 位置。
 * 参数 ABI（17）：
 *   (int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
 *    T* Q, signed char* Kq, signed char* Vq, float* Ksc, float* Vsc,
 *    int* cells, int* ncells, int sel_stride, T* O)
 * cells 形状 [M, sel_stride]，升序绝对位置；ncells[m] < 0 表示这一行不稀疏
 * （按因果窗口全量算）。内核是 18 参（末位换成 scratch / nsplit），各分片的
 * 部分在线 softmax 状态由现成的 combine 合并。
 * ---------------------------------------------------------------------------- */
ace_error_t hip_builtin_attention_sel_launch(void* dev, ace_dtype_t dtype,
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

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);

#ifdef ACE_HIP_STATIC_BUILTIN
    int slot = hip_dtype_slot(dtype);
    hip_static_attn_t* e = (slot >= 0) ? hip_static_attn_entry(dev, d) : NULL;
    int gq = H / Hkv;
    int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
    long bdim = (long)gq * (long)ws;
    /* v1.31.0：优先「一个 wave 管 4 个 head + LDS tile 预取」的版本（NH=4、NW=gq/4
     * 必须是编译期常量，因此只实例化 gq=8/12 两档）。ACE_ATTN_SEL_MH=0 回退逐
     * head 版。 */
    int nh = 0;
    int wpb = 1;
    hipFunction_t sfn = e ? e->sel[slot] : NULL;
    if (e && slot >= 0 && (D % 16) == 0) {
        const char* mhe = getenv("ACE_ATTN_SEL_MH");
        int mh_on = !(mhe && mhe[0] == '0');
        /* 形状选择（MI50 实测）：gq=12 的 prefill 快 14%，decode 快 10~18%；
         * gq=8 的 prefill 反而慢 6%（block 内 wave 从 8 降到 2、并行度不够）。
         * 所以 gq=8 只在 decode（M<16）时走多 head 版。 */
        int prefer_mh = (gq >= 12) || (M < 16);
        /* v1.33.0：分组版（每 16 lane 一组、4 个 token 同时在飞）。ACE_ATTN_SEL_GRP=0
         * 关掉；D<=128 用 NC=8 的实例，D<=256 用 NC=16。 */
        const char* grpe = getenv("ACE_ATTN_SEL_GRP");
        int grp_on = !(grpe && grpe[0] == '0');
        /* 一个 block 的 4 个 wave 共用一个 LDS KV tile，因此这 4 个 head 必须
         * 属于同一个 KV head（gq 是 4 的倍数），否则各 wave 要的 K/V 行不同。 */
        /* 形状选择（MI50 实测）：分组版在 decode（M<16）上更快（每层 d128k16
         * 0.146 → 0.115、d128k24 0.146 → 0.129），但 prefill 更慢（32k
         * 18.0 → 21.4、gq=12 27.9 → 31.5）：prefill 的行并行本来够，分组版
         * 每 lane 要多持 NC=D/16 个 q/acc，且一个 wave 只算一个 head、
         * K/V 转换没法在多 head 间复用。所以只在 M<16 时走分组版。 */
        if (grp_on && M < 16 && ws == 64 && gq >= 4 && (gq % 4) == 0 && D <= 256) {
            hipFunction_t gf = (D <= 128) ? e->selg8[slot] : e->selg16[slot];
            if (gf) {
                sfn = gf;
                nh = 4;   /* 一个 block 4 个 wave、各管一个 head */
                wpb = 4;
                bdim = (long)ws * 4;
            }
        }
        if (sfn == e->sel[slot] && mh_on && prefer_mh && ws == 64 && gq == 8 && e->selmh4w2[slot]) {
            sfn = e->selmh4w2[slot];
            nh = 4;
            wpb = 2;
            bdim = (long)ws * 2;
        } else if (sfn == e->sel[slot] && mh_on && prefer_mh && ws == 64 && gq == 12 && e->selmh4w3[slot]) {
            sfn = e->selmh4w3[slot];
            nh = 4;
            wpb = 3;
            bdim = (long)ws * 3;
        }
    }
    if (e && sfn && gq >= 2 && (D % 16) == 0 &&
        bdim >= 32 && bdim <= 1024) {
        void* pQ = (hip_buffer_t*)args[8] ? ((hip_buffer_t*)args[8])->ptr : NULL;
        void* pKq = (hip_buffer_t*)args[9] ? ((hip_buffer_t*)args[9])->ptr : NULL;
        void* pVq = (hip_buffer_t*)args[10] ? ((hip_buffer_t*)args[10])->ptr : NULL;
        void* pKs = (hip_buffer_t*)args[11] ? ((hip_buffer_t*)args[11])->ptr : NULL;
        void* pVs = (hip_buffer_t*)args[12] ? ((hip_buffer_t*)args[12])->ptr : NULL;
        void* pCells = (hip_buffer_t*)args[13] ? ((hip_buffer_t*)args[13])->ptr : NULL;
        void* pNc = (hip_buffer_t*)args[14] ? ((hip_buffer_t*)args[14])->ptr : NULL;
        void* pO = (hip_buffer_t*)args[16] ? ((hip_buffer_t*)args[16])->ptr : NULL;
        int kcausal = *(const int*)args[6];
        int kwinsz = *(const int*)args[7];
        float sc = *(const float*)args[5];
        if (pQ && pKq && pVq && pKs && pVs && pCells && pNc && pO) {
            /* 分片数：prefill（M 大）时 M*Hkv 个 block 已经填满 GPU，分片只会
             * 放大 scratch（M=4096、H=24、D=256 每片约 100 MB）与 combine 开销。
             * decode 时按可见长度的上界（dense 窗口长度）分片，与 gqa 路径同
             * 口径；稀疏行的列表更短，只是每片 token 更少。 */
            const char* nse = getenv("ACE_ATTN_SEL_NS");
            int nsplit;
            if (nse) {
                nsplit = atoi(nse);
            } else if (M >= 16) {
                nsplit = 1;
            } else {
                int cur0 = N - M;
                int cur1 = N - 1;
                int lo0 = 0;
                int hi1 = N;
                if (kwinsz > 0) {
                    lo0 = cur0 - kwinsz + 1;
                    if (lo0 < 0) lo0 = 0;
                }
                if (kcausal && cur1 + 1 < hi1) hi1 = cur1 + 1;
                int vis = (hi1 > lo0) ? (hi1 - lo0) : 0;
                if (nh) {
                    /* 多 head 版每 block 只有 wpb 个 wave，按 480 wave 目标反推
                     * 分片数，每片至少 32 个位置。 */
                    int want = 480 / (Hkv * wpb);
                    if (want < 1) want = 1;
                    int cap = vis / 32;
                    if (cap < 1) cap = 1;
                    nsplit = (want < cap) ? want : cap;
                } else {
                    nsplit = hip_attn_gqa_split(vis, Hkv, gq);
                }
            }
            if (nsplit < 1) nsplit = 1;
            if (nsplit > 64) nsplit = 64;
            size_t need = (size_t)nsplit * (size_t)M * (size_t)H *
                          (size_t)(D + 2) * sizeof(float);
            if (e->scratch_bytes < need) {
                if (e->scratch) hipFree(e->scratch);
                e->scratch = NULL;
                e->scratch_bytes = 0;
                if (hipMalloc(&e->scratch, need) == hipSuccess) e->scratch_bytes = need;
            }
            if (e->scratch) {
                int fM = M, fN = N, fH = H, fHkv = Hkv, fD = D;
                int fst = sel_stride;
                void* pScr = e->scratch;
                int fns = nsplit;
                void* fargs[18] = {&fM, &fN, &fH, &fHkv, &fD, &sc,
                                   &kcausal, &kwinsz, &pQ, &pKq, &pVq,
                                   &pKs, &pVs, &pCells, &pNc, &fst,
                                   &pScr, &fns};
                hipStream_t s = stream ? (hipStream_t)stream : 0;
                /* 分组版（wpb=4）一个 block 覆盖 4 个 head，grid.x = ceil(H/4)；
                 * 逐 head 与 4-head/wave 版的 grid.x 是 Hkv（wave 由 gq 推出）。 */
                /* 分组版一个 block 覆盖 wpb 个 head（grid.x = ceil(H/wpb)）；逐 head 与
                 * 4-head/wave 版的 grid.x 是 Hkv，head 由 gq 和 wave 推出。 */
                unsigned gx = (wpb == 4) ? (unsigned)((H + 3) / 4) : (unsigned)Hkv;
                hipError_t r = hipModuleLaunchKernel(sfn,
                    gx, (unsigned)nsplit, (unsigned)M,
                    (unsigned)bdim, 1, 1, 0, s, fargs, NULL);
                if (r == hipSuccess) {
                    int cM = M, cH = H, cD = D, cns = nsplit;
                    void* cargs[6] = {&cM, &cH, &cD, &cns, &pScr, &pO};
                    unsigned cbd = (D > 128) ? 256u : 128u;
                    r = hipModuleLaunchKernel(e->combine[slot],
                        (unsigned)(M * H), 1, 1, cbd, 1, 1, 0, s, cargs, NULL);
                }
                if (r != hipSuccess) {
                    printf("[HIP] static builtin attention sel launch failed: %s\n",
                           hipGetErrorString(r));
                    return ACE_ERROR_LAUNCH;
                }
                if (stream) return ACE_OK;
                return hipDeviceSynchronize() == hipSuccess ? ACE_OK
                                                            : ACE_ERROR_LAUNCH;
            }
        }
    }
#endif

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1013;
    def.name = "builtin_attention_sel";
    def.src = ACE_BUILTIN_ATTENTION_SEL_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)H, 64);
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * QSA indexer（builtin_qsa_block_score / builtin_qsa_block_topk，v1.32.0）
 *
 * 选择端的两步：
 *   score：score[m][b] = Σ_h relu(dot(K[b], Q[m,h]))，一个 wave 一个 (m, b)；
 *   topk ：一行一个 block（256 线程），4 级 8 位基数选择 + 升序输出 cells。
 * 两个内核都只处理 FP32（Strata 的 indexer key 是 FP32），因此与 dtype 无关，
 * 每个设备只需要缓存一个 module 和两个函数句柄。
 *
 * 首选构建期 hipcc 静态编译的 hsaco；没有 hipcc 时回退 HIPRTC 源码
 * （ACE_BUILTIN_QSA_SCORE_SRC / ACE_BUILTIN_QSA_TOPK_SRC，一工作项一行）。
 * ---------------------------------------------------------------------------- */
#ifdef ACE_HIP_STATIC_BUILTIN
#include "hip_builtin_qsa_hsaco.h"

typedef struct {
    void* dev;
    hipModule_t module;
    hipFunction_t score, score_tile, topk, topk_wide, topk_c8, topk_c16;
    hipFunction_t pw_hist, pw_count, pw_emit;   /* 每行多 workgroup（decode 长上下文） */
    void* scratch;                              /* 分片直方图 + 状态 + 计数 */
    size_t scratch_bytes;
} hip_static_qsa_t;

#define MAX_HIP_STATIC_QSA_DEVS 16
static hip_static_qsa_t g_hip_static_qsa[MAX_HIP_STATIC_QSA_DEVS];
static int g_hip_static_qsa_count = 0;

static hip_static_qsa_t* hip_static_qsa_entry(void* dev, hip_device_t* d) {
    for (int i = 0; i < g_hip_static_qsa_count; i++) {
        if (g_hip_static_qsa[i].dev == dev) return &g_hip_static_qsa[i];
    }
    if (g_hip_static_qsa_count >= MAX_HIP_STATIC_QSA_DEVS) return NULL;
    hipSetDevice(d->device_id);
    hip_static_qsa_t* e = &g_hip_static_qsa[g_hip_static_qsa_count];
    memset(e, 0, sizeof(*e));
    if (hipModuleLoadData(&e->module, g_hip_builtin_qsa_hsaco) != hipSuccess) {
        printf("[HIP] static builtin QSA module load failed\n");
        return NULL;
    }
    hipModuleGetFunction(&e->score, e->module, "builtin_qsa_block_score");
    hipModuleGetFunction(&e->score_tile, e->module, "builtin_qsa_block_score_tile");
    hipModuleGetFunction(&e->topk, e->module, "builtin_qsa_block_topk");
    hipModuleGetFunction(&e->topk_wide, e->module, "builtin_qsa_block_topk_wide");
    hipModuleGetFunction(&e->topk_c8, e->module, "builtin_qsa_block_topk_c8");
    hipModuleGetFunction(&e->topk_c16, e->module, "builtin_qsa_block_topk_c16");
    hipModuleGetFunction(&e->pw_hist, e->module, "builtin_qsa_topk_pw_hist");
    hipModuleGetFunction(&e->pw_count, e->module, "builtin_qsa_topk_pw_count");
    hipModuleGetFunction(&e->pw_emit, e->module, "builtin_qsa_topk_pw_emit");
    if (!e->score || !e->topk) {
        printf("[HIP] static builtin QSA function lookup failed\n");
        return NULL;
    }
    e->dev = dev;
    g_hip_static_qsa_count++;
    return e;
}
#endif /* ACE_HIP_STATIC_BUILTIN */

/* args: (int M, int nblk, int Hq, int D, float* Q, float* K, float* S, int sstride) */
ace_error_t hip_builtin_qsa_block_score_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream) {
    (void)cfg; (void)dtype;
    if (!dev || nargs != 8 || !args || !sizes) return ACE_ERROR_INVALID;
    int M = *(const int*)args[0];
    int nblk = *(const int*)args[1];
    int Hq = *(const int*)args[2];
    int D = *(const int*)args[3];
    int sstride = *(const int*)args[7];
    if (M <= 0 || nblk <= 0 || Hq <= 0 || D <= 0 || sstride < nblk) {
        return ACE_ERROR_INVALID;
    }

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);

    /* 并行度：一条 query 一个 grid.y，grid.x 把 block 范围切开，保证 decode
     * （M=1）也有几百个 workgroup；同时每个 workgroup 至少 8 个 block。 */
    int nchunk = (240 + M - 1) / M;
    if (nchunk < 1) nchunk = 1;
    int maxc = nblk / 8;
    if (maxc < 1) maxc = 1;
    if (nchunk > maxc) nchunk = maxc;

#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_qsa_t* e = hip_static_qsa_entry(dev, d);
    if (e && e->score) {
        /* Hq=4、D=128 时走分块版：4 个 lane 一组持一条 query（每个 lane 4 个
         * head × 32 维），K[b] 一次读下来给 4 个 head 共用（见
         * src/qsa_select_device.h）。一个 workgroup 的 32 组按「QG 条 query ×
         * BG 个块」铺：prefill（M≥32）取 QG=32/BG=1，一组一条 query、所有组
         * 读同一块；decode（M<32）取 QG=1/BG=32，一组一个块、同一 wave 里
         * 32 个块在飞（这时 K 本来就没有跨 query 的复用）。 */
        if (e->score_tile && Hq == 4 && D == 128) {
            int qg = 1;
            while (qg * 2 <= M && qg * 2 <= 32) qg *= 2;   /* 2 的幂，<= min(M,32) */
            int bg = 32 / qg;
            int ny = (M + qg - 1) / qg;
            /* 目标 workgroup 数（MI50 上扫出来的）：prefill 每个 CU 8 个；
             * decode 每个 CU 一个就够——decode 没有跨 query 的 K 复用，每条
             * query 的那 2 KB Q 每个 workgroup 都要重读一遍，workgroup 越多这笔
             * 固定开销越大（240 → 60 实测 0.042 → 0.038 ms，480 是 0.050）。 */
            int cu = (d->compute_units > 0) ? d->compute_units : 60;
            int tgt = (qg >= 32) ? (8 * cu) : cu;
            int nc = (tgt + ny - 1) / ny;
            if (nc < 1) nc = 1;
            int mx = nblk / (2 * bg);          /* 每个 workgroup 至少两轮块 */
            if (mx < 1) mx = 1;
            if (nc > mx) nc = mx;
            void* pQ = (hip_buffer_t*)args[4] ? ((hip_buffer_t*)args[4])->ptr : NULL;
            void* pK = (hip_buffer_t*)args[5] ? ((hip_buffer_t*)args[5])->ptr : NULL;
            void* pS = (hip_buffer_t*)args[6] ? ((hip_buffer_t*)args[6])->ptr : NULL;
            if (pQ && pK && pS) {
                int fM = M, fN = nblk, fHq = Hq, fD = D, fSt = sstride;
                int fQG = qg, fBG = bg;
                void* fargs[10] = {&fM, &fN, &fHq, &fD, &pQ, &pK, &pS, &fSt,
                                   &fQG, &fBG};
                hipStream_t s = stream ? (hipStream_t)stream : 0;
                hipError_t r = hipModuleLaunchKernel(e->score_tile,
                    (unsigned)nc, (unsigned)ny, 1,
                    128u, 1, 1, 0, s, fargs, NULL);
                if (r == hipSuccess) {
                    return stream ? ACE_OK
                                  : (hipDeviceSynchronize() == hipSuccess ? ACE_OK
                                                                          : ACE_ERROR_LAUNCH);
                }
                printf("[HIP] static builtin qsa score tile launch failed: %s\n",
                       hipGetErrorString(r));
            }
        }
        int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
        int nw = 4;                       /* 一个 block 4 个 wave */
        int bdim = ws * nw;
        void* pQ = (hip_buffer_t*)args[4] ? ((hip_buffer_t*)args[4])->ptr : NULL;
        void* pK = (hip_buffer_t*)args[5] ? ((hip_buffer_t*)args[5])->ptr : NULL;
        void* pS = (hip_buffer_t*)args[6] ? ((hip_buffer_t*)args[6])->ptr : NULL;
        if (pQ && pK && pS) {
            int fM = M, fN = nblk, fHq = Hq, fD = D, fSt = sstride;
            void* fargs[8] = {&fM, &fN, &fHq, &fD, &pQ, &pK, &pS, &fSt};
            hipStream_t s = stream ? (hipStream_t)stream : 0;
            hipError_t r = hipModuleLaunchKernel(e->score,
                (unsigned)nchunk, (unsigned)M, 1,
                (unsigned)bdim, 1, 1, 0, s, fargs, NULL);
            if (r != hipSuccess) {
                printf("[HIP] static builtin qsa score launch failed: %s\n",
                       hipGetErrorString(r));
                return ACE_ERROR_LAUNCH;
            }
            return stream ? ACE_OK
                          : (hipDeviceSynchronize() == hipSuccess ? ACE_OK
                                                                  : ACE_ERROR_LAUNCH);
        }
    }
#endif

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1016;
    def.name = "builtin_qsa_block_score";
    def.src = ACE_BUILTIN_QSA_SCORE_SRC;
    def.dtype = (int)ACE_DTYPE_FLOAT32;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)nblk, 256);
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* args: (int M, int N, int block, int top_k, int nblk, int sstride,
 *        float* S, int* cells, int* ncells, int sel_stride) */
ace_error_t hip_builtin_qsa_block_topk_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream) {
    (void)cfg; (void)dtype;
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

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);

#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_qsa_t* e = hip_static_qsa_entry(dev, d);
    if (e && e->topk) {
        void* pS = (hip_buffer_t*)args[6] ? ((hip_buffer_t*)args[6])->ptr : NULL;
        void* pC = (hip_buffer_t*)args[7] ? ((hip_buffer_t*)args[7])->ptr : NULL;
        void* pNc = (hip_buffer_t*)args[8] ? ((hip_buffer_t*)args[8])->ptr : NULL;
        if (pS && pC) {
            hipStream_t s = stream ? (hipStream_t)stream : 0;

            /* decode 长上下文（一行放不进寄存器）：一行切成 nchunk 段，串
             * hist×4 → count → emit 共 6 次提交，把 6 遍全局读取摊到多个
             * workgroup 上。段数按每段至少 1024 块取，最多 32 段。 */
            if (M <= 16 && nblk > 16384 && e->pw_hist && e->pw_count && e->pw_emit) {
                int nchunk = nblk / 1024;
                if (nchunk > 32) nchunk = 32;
                if (nchunk < 2) nchunk = 2;
                const size_t per_row = (size_t)2 * (size_t)nchunk * 256 + 4 +
                                       (size_t)4 * (size_t)nchunk;
                const size_t ints = per_row * (size_t)M;
                const size_t bytes = ints * sizeof(int);
                if (e->scratch_bytes < bytes) {
                    if (e->scratch) hipFree(e->scratch);
                    e->scratch = NULL;
                    e->scratch_bytes = 0;
                    if (hipMalloc(&e->scratch, bytes) != hipSuccess) e->scratch = NULL;
                    else e->scratch_bytes = bytes;
                }
                if (e->scratch) {
                    int* base = (int*)e->scratch;
                    int* part[2] = {base, base + (size_t)M * nchunk * 256};
                    int* st[2] = {base + (size_t)2 * M * nchunk * 256,
                                  base + (size_t)2 * M * nchunk * 256 + 2 * M};
                    int* cnt = base + (size_t)2 * M * nchunk * 256 + 4 * M;
                    int fM = M, fN = N, fB = block, fK = top_k, fNb = nblk;
                    int fSt = sstride, fSel = sel_stride, fNc = nchunk;
                    hipError_t r = hipSuccess;
                    int fLv = 0;
                    for (fLv = 0; fLv < 4 && r == hipSuccess; fLv++) {
                        int* pc = part[fLv & 1];
                        int* pp = part[(fLv + 1) & 1];
                        int* sp = st[fLv & 1];
                        int* sn = st[(fLv + 1) & 1];
                        void* fargs[14] = {&fM, &fN, &fB, &fK, &fNb, &fSt, &fSel,
                                           &pS, &pc, &pp, &fNc, &fLv, &sp, &sn};
                        r = hipModuleLaunchKernel(e->pw_hist,
                            (unsigned)nchunk, (unsigned)M, 1, 1024u, 1, 1, 0, s,
                            fargs, NULL);
                    }
                    if (r == hipSuccess) {
                        int* pp = part[3 & 1];
                        int* sp = st[0];
                        int* sn = st[1];
                        void* fargs[13] = {&fM, &fN, &fB, &fK, &fNb, &fSt, &fSel,
                                           &pS, &pp, &fNc, &sp, &sn, &cnt};
                        r = hipModuleLaunchKernel(e->pw_count,
                            (unsigned)nchunk, (unsigned)M, 1, 1024u, 1, 1, 0, s,
                            fargs, NULL);
                    }
                    if (r == hipSuccess) {
                        int* sp = st[1];
                        void* fargs[13] = {&fM, &fN, &fB, &fK, &fNb, &fSt, &fSel,
                                           &pS, &cnt, &fNc, &sp, &pC, &pNc};
                        r = hipModuleLaunchKernel(e->pw_emit,
                            (unsigned)nchunk, (unsigned)M, 1, 1024u, 1, 1, 0, s,
                            fargs, NULL);
                    }
                    if (r != hipSuccess) {
                        printf("[HIP] static builtin qsa topk pw launch failed: %s\n",
                               hipGetErrorString(r));
                        return ACE_ERROR_LAUNCH;
                    }
                    return stream ? ACE_OK
                                  : (hipDeviceSynchronize() == hipSuccess ? ACE_OK
                                                                          : ACE_ERROR_LAUNCH);
                }
            }

            /* decode：整行只有一个 workgroup，用 1024 线程版；nbid 能整体放进
             * 每线程寄存器（nbid <= 1024*8 / 1024*16）时用键缓存版，4 级直方图 +
             * 计数 + 输出都不再回全局。prefill 一行一个 workgroup 已填满 GPU，
             * 256 线程版占用率更高。 */
            hipFunction_t fn = e->topk;
            unsigned bdim = 256u;
            if (M <= 16) {
                bdim = 1024u;
                fn = e->topk_wide ? e->topk_wide : e->topk;
                if (e->topk_c8 && nblk <= 8192) fn = e->topk_c8;
                else if (e->topk_c16 && nblk <= 16384) fn = e->topk_c16;
            }
            int fM = M, fN = N, fB = block, fK = top_k, fNb = nblk;
            int fSt = sstride, fSel = sel_stride;
            void* fargs[10] = {&fM, &fN, &fB, &fK, &fNb, &fSt,
                               &pS, &pC, &pNc, &fSel};
            hipError_t r = hipModuleLaunchKernel(fn,
                (unsigned)M, 1, 1, bdim, 1, 1, 0, s, fargs, NULL);
            if (r != hipSuccess) {
                printf("[HIP] static builtin qsa topk launch failed: %s\n",
                       hipGetErrorString(r));
                return ACE_ERROR_LAUNCH;
            }
            return stream ? ACE_OK
                          : (hipDeviceSynchronize() == hipSuccess ? ACE_OK
                                                                  : ACE_ERROR_LAUNCH);
        }
    }
#endif

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1017;
    def.name = "builtin_qsa_block_topk";
    def.src = ACE_BUILTIN_QSA_TOPK_SRC;
    def.dtype = (int)ACE_DTYPE_FLOAT32;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)M, 1);
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 MoE 路由 top-k softmax（builtin_topk_softmax）
 *
 * 参数 ABI：(int T, int E, int K, int normalize, float* logits, int* idx, float* weights)
 * 首选构建期 hipcc 静态编译 hsaco（一 block 一 token，block=128）；回退 HIPRTC
 * 源码为一工作项一 token 的串行实现。
 * ---------------------------------------------------------------------------- */


static const char* HIP_BUILTIN_MOE_GEMM_SRC =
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
    "    size_t roww = (size_t)e * (size_t)N + (size_t)n; \n"
    "    unsigned int* wrow = w + roww * (size_t)kw; \n"
    "    float* srow = sc + roww * (size_t)scw; \n"
    "    for (int r = row0; r < row_end; r++) { \n"
    "        float acc = 0.0f; \n"
    "        if (afmt == 1) { \n"
    "            for (int kb = 0; kb < scw; kb++) { \n"
    "                int k0 = kb << 5; \n"
    "                int k1 = k0 + 32; if (k1 > K) k1 = K; \n"
    "                int isum = 0; \n"
    "                for (int k = k0; k < k1; k++) { \n"
    "                    unsigned int word = wrow[k >> 2]; \n"
    "                    int q = (int)((word >> ((k & 3) * 8)) & 0xFFu); \n"
    "                    if (q >= 128) q -= 256; \n"
    "                    isum += (int)sorted_xq[r * K + k] * q; \n"
    "                } \n"
    "                acc += (float)isum * sorted_xsc[r * scw + kb] * srow[kb]; \n"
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
    "                    unsigned int word = wrow[k >> 2]; \n"
    "                    int q = (int)((word >> ((k & 3) * 8)) & 0xFFu); \n"
    "                    if (q >= 128) q -= 256; \n"
    "                    float xv = k_to_float(sorted_x[r * K + k]) * inv; \n"
    "                    int qx = (int)(xv >= 0.0f ? (xv + 0.5f) : (xv - 0.5f)); \n"
    "                    if (qx > 127) qx = 127; \n"
    "                    if (qx < -127) qx = -127; \n"
    "                    isum += qx * q; \n"
    "                } \n"
    "                acc += (float)isum * scale * srow[kb]; \n"
    "            } \n"
    "        } \n"
    "        sorted_y[r * N + n] = k_from_float(acc); \n"
    "    } \n"
    "} \n";

#ifdef ACE_HIP_STATIC_BUILTIN
#include "hip_builtin_moe_hsaco.h"

typedef struct {
    void* dev;
    hipModule_t module;
    hipFunction_t topk;
    hipFunction_t route;
    hipFunction_t tile_alloc;
    hipFunction_t gather[3];
    hipFunction_t combine[3];
    hipFunction_t gemm[3];
    hipFunction_t moe_gemm[3];
    hipFunction_t moe_gemm_dec[3];   /* v1.10.0 MoE decode 快路径 */
    hipFunction_t moe_gemm_dec2[3];  /* v1.11.0 整 wave 一列 + LDS 量化 */
    hipFunction_t moe_dec_gu[3];     /* v1.20.0 T=1 gate/up + SwiGLU */
    hipFunction_t moe_dec_gu_nt[3];  /* v1.23.0 同上，无尾部补齐（H%8==0） */
    hipFunction_t moe_dec_down[3];   /* v1.20.0 T=1 down + combine */
    hipFunction_t moe_dec_down8[3];  /* v1.20.1 top-K 固定 8（可展开循环） */
    hipFunction_t moe_dec_dn16[3];   /* v1.20.1 16 元素/lane（I%16==0） */
    hipFunction_t moe_dec_dn16x2[3]; /* v1.37.0 16 元素/lane、每 lane 2 行（只有 f32） */
    hipFunction_t moe_dec_dn16_i8[3];/* v1.38.0 16 元素/lane、int8 激活 + dp4a */
    hipFunction_t moe_dec_gu_kq[3][3];   /* v1.40.0 K-quant gu：[fmt][dtype] fmt 0/1/2 = Q4_K/Q5_K/Q6_K */
    hipFunction_t moe_dec_down_kq[3][3]; /* v1.40.0 K-quant down：[fmt][dtype] */
    hipFunction_t moe_gu_sw[2][3];   /* v1.46.0 gate/up 融合内核：按聚合策略分两档
                                        （0 = 打包 int8 的块外缩放，1 = 块内仿射） */
    hipFunction_t moe_gemm_t128[3];  /* v1.46.0 原始块的分组 GEMM（down，128 行 tile） */
    hipFunction_t moe_gemm_t128_ext[3]; /* v1.46.0 同上形状，缩放外置（打包 int8） */
    hipFunction_t moe_dec_gu_w1[3];  /* v1.49.0 T=1 decode：gate/up + SwiGLU，一 warp 一行 */
    hipFunction_t moe_dec_dn_w2[3];  /* v1.49.0 T=1 decode：down，一 warp 两行 */
    hipFunction_t topk_p1;           /* v1.21.0 大词表两段式 top-K 的第一段 */
    hipFunction_t topk_p2;           /* v1.21.0 归并段 */
    hipFunction_t topk_w;            /* v1.21.0 一个 wave 一个 token（小 E） */
    hipFunction_t topk_w4;           /* v1.21.0 同上，logit 进 4 个寄存器/lane */
    hipFunction_t topk_w8;           /* v1.21.0 同上，logit 进 8 个寄存器/lane */
} hip_static_moe_t;

#define MAX_HIP_STATIC_MOE_DEVS 16
static hip_static_moe_t g_hip_static_moe[MAX_HIP_STATIC_MOE_DEVS];
static int g_hip_static_moe_count = 0;

static hip_static_moe_t* hip_static_moe_entry(void* dev, hip_device_t* d) {
    for (int i = 0; i < g_hip_static_moe_count; i++) {
        if (g_hip_static_moe[i].dev == dev) return &g_hip_static_moe[i];
    }
    if (g_hip_static_moe_count >= MAX_HIP_STATIC_MOE_DEVS) return NULL;
    hipSetDevice(d->device_id);
    hip_static_moe_t* e = &g_hip_static_moe[g_hip_static_moe_count];
    memset(e, 0, sizeof(*e));
    if (hipModuleLoadData(&e->module, g_hip_builtin_moe_hsaco) != hipSuccess) {
        printf("[HIP] static builtin MoE module load failed\n");
        return NULL;
    }
    hipModuleGetFunction(&e->topk, e->module, "builtin_topk_softmax");
    hipModuleGetFunction(&e->topk_w, e->module, "builtin_topk_softmax_w");
    hipModuleGetFunction(&e->topk_w4, e->module, "builtin_topk_softmax_w4");
    hipModuleGetFunction(&e->topk_w8, e->module, "builtin_topk_softmax_w8");
    hipModuleGetFunction(&e->topk_p1, e->module, "builtin_topk_softmax_p1");
    hipModuleGetFunction(&e->topk_p2, e->module, "builtin_topk_softmax_p2");
    hipModuleGetFunction(&e->route, e->module, "builtin_moe_route");
    hipModuleGetFunction(&e->tile_alloc, e->module, "builtin_moe_tile_alloc");
    hipModuleGetFunction(&e->gather[0], e->module, "builtin_moe_gather_f32");
    hipModuleGetFunction(&e->gather[1], e->module, "builtin_moe_gather_f16");
    hipModuleGetFunction(&e->gather[2], e->module, "builtin_moe_gather_bf16");
    hipModuleGetFunction(&e->combine[0], e->module, "builtin_moe_combine_f32");
    hipModuleGetFunction(&e->combine[1], e->module, "builtin_moe_combine_f16");
    hipModuleGetFunction(&e->combine[2], e->module, "builtin_moe_combine_bf16");
    hipModuleGetFunction(&e->gemm[0], e->module, "builtin_gemm_f32");
    hipModuleGetFunction(&e->gemm[1], e->module, "builtin_gemm_f16");
    hipModuleGetFunction(&e->gemm[2], e->module, "builtin_gemm_bf16");
    hipModuleGetFunction(&e->moe_gemm[0], e->module, "builtin_moe_gemm_f32");
    hipModuleGetFunction(&e->moe_gemm[1], e->module, "builtin_moe_gemm_f16");
    hipModuleGetFunction(&e->moe_gemm[2], e->module, "builtin_moe_gemm_bf16");
    hipModuleGetFunction(&e->moe_gemm_dec[0], e->module, "builtin_moe_gemm_dec_f32");
    hipModuleGetFunction(&e->moe_gemm_dec[1], e->module, "builtin_moe_gemm_dec_f16");
    hipModuleGetFunction(&e->moe_gemm_dec[2], e->module, "builtin_moe_gemm_dec_bf16");
    hipModuleGetFunction(&e->moe_gemm_dec2[0], e->module, "builtin_moe_gemm_dec2_f32");
    hipModuleGetFunction(&e->moe_gemm_dec2[1], e->module, "builtin_moe_gemm_dec2_f16");
    hipModuleGetFunction(&e->moe_gemm_dec2[2], e->module, "builtin_moe_gemm_dec2_bf16");
    hipModuleGetFunction(&e->moe_dec_gu[0], e->module, "ace_llm_moe_gu_f32");
    hipModuleGetFunction(&e->moe_dec_gu[1], e->module, "ace_llm_moe_gu_f16");
    hipModuleGetFunction(&e->moe_dec_gu[2], e->module, "ace_llm_moe_gu_bf16");
    hipModuleGetFunction(&e->moe_dec_gu_nt[0], e->module, "ace_llm_moe_gu_nt_f32");
    hipModuleGetFunction(&e->moe_dec_gu_nt[1], e->module, "ace_llm_moe_gu_nt_f16");
    hipModuleGetFunction(&e->moe_dec_gu_nt[2], e->module, "ace_llm_moe_gu_nt_bf16");
    hipModuleGetFunction(&e->moe_dec_down[0], e->module, "ace_llm_moe_down_f32");
    hipModuleGetFunction(&e->moe_dec_down[1], e->module, "ace_llm_moe_down_f16");
    hipModuleGetFunction(&e->moe_dec_down[2], e->module, "ace_llm_moe_down_bf16");
    hipModuleGetFunction(&e->moe_dec_down8[0], e->module, "ace_llm_moe_down8_f32");
    hipModuleGetFunction(&e->moe_dec_down8[1], e->module, "ace_llm_moe_down8_f16");
    hipModuleGetFunction(&e->moe_dec_dn16[0], e->module, "ace_llm_moe_down16_f32");
    hipModuleGetFunction(&e->moe_dec_dn16[1], e->module, "ace_llm_moe_down16_f16");
    hipModuleGetFunction(&e->moe_dec_dn16x2[0], e->module, "ace_llm_moe_down16x2_f32");
    hipModuleGetFunction(&e->moe_dec_dn16_i8[0], e->module, "ace_llm_moe_dn16_i8_f32");
    hipModuleGetFunction(&e->moe_dec_dn16_i8[1], e->module, "ace_llm_moe_dn16_i8_f16");
    hipModuleGetFunction(&e->moe_dec_dn16_i8[2], e->module, "ace_llm_moe_dn16_i8_bf16");
    hipModuleGetFunction(&e->moe_gu_sw[0][0], e->module, "builtin_moe_gu_sw_f32");
    hipModuleGetFunction(&e->moe_gu_sw[0][1], e->module, "builtin_moe_gu_sw_f16");
    hipModuleGetFunction(&e->moe_gu_sw[0][2], e->module, "builtin_moe_gu_sw_bf16");
    hipModuleGetFunction(&e->moe_gu_sw[1][0], e->module, "builtin_moe_gu_sw_aff_f32");
    hipModuleGetFunction(&e->moe_gu_sw[1][1], e->module, "builtin_moe_gu_sw_aff_f16");
    hipModuleGetFunction(&e->moe_gu_sw[1][2], e->module, "builtin_moe_gu_sw_aff_bf16");
    hipModuleGetFunction(&e->moe_gemm_t128[0], e->module, "builtin_moe_gemm_t128_f32");
    hipModuleGetFunction(&e->moe_gemm_t128[1], e->module, "builtin_moe_gemm_t128_f16");
    hipModuleGetFunction(&e->moe_gemm_t128[2], e->module, "builtin_moe_gemm_t128_bf16");
    hipModuleGetFunction(&e->moe_gemm_t128_ext[0], e->module, "builtin_moe_gemm_t128_ext_f32");
    hipModuleGetFunction(&e->moe_gemm_t128_ext[1], e->module, "builtin_moe_gemm_t128_ext_f16");
    hipModuleGetFunction(&e->moe_gemm_t128_ext[2], e->module, "builtin_moe_gemm_t128_ext_bf16");
    hipModuleGetFunction(&e->moe_dec_gu_w1[0], e->module, "builtin_moe_dec_gu_w1_f32");
    hipModuleGetFunction(&e->moe_dec_gu_w1[1], e->module, "builtin_moe_dec_gu_w1_f16");
    hipModuleGetFunction(&e->moe_dec_gu_w1[2], e->module, "builtin_moe_dec_gu_w1_bf16");
    hipModuleGetFunction(&e->moe_dec_dn_w2[0], e->module, "builtin_moe_dec_dn_w2_f32");
    hipModuleGetFunction(&e->moe_dec_dn_w2[1], e->module, "builtin_moe_dec_dn_w2_f16");
    hipModuleGetFunction(&e->moe_dec_dn_w2[2], e->module, "builtin_moe_dec_dn_w2_bf16");
    {
        static const char* kq_fmt[3] = {"q4k", "q5k", "q6k"};
        static const char* kq_dt[3] = {"f32", "f16", "bf16"};
        char nm[64];
        for (int f = 0; f < 3; f++) {
            for (int s = 0; s < 3; s++) {
                snprintf(nm, sizeof(nm), "ace_llm_moe_gu_kq_%s_%s", kq_fmt[f], kq_dt[s]);
                hipModuleGetFunction(&e->moe_dec_gu_kq[f][s], e->module, nm);
                snprintf(nm, sizeof(nm), "ace_llm_moe_down_kq_%s_%s", kq_fmt[f], kq_dt[s]);
                hipModuleGetFunction(&e->moe_dec_down_kq[f][s], e->module, nm);
            }
        }
    }
    e->dev = dev;
    g_hip_static_moe_count++;
    return e;
}

/* v1.10.0：MoE decode 形态判定（与 moe_device.h 的 ace_moe_decode_mode 同式）。
 * cap 是 tile 容量上界，总行数上界 = (cap - E) * TM；每专家平均 <= 2 行时
 * 用 lane 分块的 decode 内核。ACE_MOE_DECODE=0/1 可强制关闭/开启。 */
static int hip_moe_decode_pick(int E, int TM, int cap) {
    const char* e = getenv("ACE_MOE_DECODE");
    if (e) {
        int v = atoi(e);
        if (v == 0) return 0;
        if (v > 0) return 1;
    }
    if (E <= 0 || TM <= 0 || cap <= 0) return 0;
    long rows_ub = (cap > E) ? (long)(cap - E) * (long)TM : 0L;
    return (rows_ub <= 2L * (long)E) ? 1 : 0;
}

/* v1.21.0：大词表两段式 top-K 的分段数、候选上限与每设备暂存区。
 *
 * 单 block 版（builtin_topk_softmax）对 E=248320 的 head 采样要 1.38 ms（MI50
 * 实测，见 docs/BACKEND_STATUS.md），两段式把它压到几十微秒：分段结果
 * [pmax nblk][psum nblk][pval nblk*K][pidx nblk*K] 放在一块每设备只分配一次的
 * 暂存区里（按 KMAX 预留，K 变化不再重分配，避免运行期同步）。 */
#define ACE_TOPK_SPLIT_MIN_E 8192   /* 小于此值单 block 版已经很快 */
#define ACE_TOPK_SPLIT_KMAX 64      /* 候选上限；更大的 K 走单 block 版 */
#define ACE_TOPK_SPLIT_BD 128       /* 与内核 __launch_bounds__ 一致 */
#define ACE_TOPK_SPLIT_SH 256       /* moe_device.h 的 ACE_TOPK_SH */
#define ACE_TOPK_WAVE_MAX_E 512     /* 单 wave 版的上界；更大的 E 走两段式或 LDS 版 */

typedef struct {
    void* dev;
    float* buf;
    size_t bytes;
} hip_topk_split_t;

static hip_topk_split_t g_hip_topk_split[MAX_HIP_STATIC_MOE_DEVS];
static int g_hip_topk_split_count = 0;

/* 每设备暂存区（首次用到时分配一次）。容量不够或分配失败返回 NULL，
 * 调用方退回单 block 版。 */
static float* hip_topk_split_scratch(void* dev, hip_device_t* d,
                                     int nblk, int K) {
    size_t need = (size_t)nblk * (size_t)(2 + 2 * K) * sizeof(float);
    hip_topk_split_t* e = NULL;
    for (int i = 0; i < g_hip_topk_split_count; i++) {
        if (g_hip_topk_split[i].dev == dev) { e = &g_hip_topk_split[i]; break; }
    }
    if (!e) {
        if (g_hip_topk_split_count >= MAX_HIP_STATIC_MOE_DEVS) return NULL;
        e = &g_hip_topk_split[g_hip_topk_split_count];
        memset(e, 0, sizeof(*e));
        e->dev = dev;
        g_hip_topk_split_count++;
    }
    if (e->buf && e->bytes >= need) return e->buf;
    if (e->buf) {
        hipFree(e->buf);
        e->buf = NULL;
        e->bytes = 0;
    }
    hipSetDevice(d->device_id);
    if (hipMalloc((void**)&e->buf, need) != hipSuccess) {
        e->buf = NULL;
        return NULL;
    }
    e->bytes = need;
    return e->buf;
}

/* 静态 MoE/GEMM 内核统一启动：组装参数、按 stream 同步或异步。 */static ace_error_t hip_static_launch_moe(hipFunction_t fn, unsigned gx,
                                         unsigned gy, unsigned bx, void** args,
                                         int* sizes, int nargs, void* stream,
                                         const char* tag, unsigned shmem) {
    void* kargs[32];
    void* ptrs[32];
    for (int i = 0; i < nargs; i++) {
        if (sizes[i] <= 0) {
            hip_buffer_t* buf = (hip_buffer_t*)args[i];
            ptrs[i] = buf ? buf->ptr : NULL;
            kargs[i] = &ptrs[i];
        } else {
            kargs[i] = args[i];
        }
    }
    hipError_t r = hipModuleLaunchKernel(fn, gx, gy, 1, bx, 1, 1, (size_t)shmem,
                                         stream ? (hipStream_t)stream : 0,
                                         kargs, NULL);
    if (r != hipSuccess) {
        printf("[HIP] static builtin %s launch failed: %s\n", tag, hipGetErrorString(r));
        return ACE_ERROR_LAUNCH;
    }
    if (stream) return ACE_OK;
    return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
}
#endif /* ACE_HIP_STATIC_BUILTIN */

ace_error_t hip_builtin_topk_softmax_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int E = *(const int*)args[1];
    int K = *(const int*)args[2];
    if (T <= 0 || E <= 0 || K <= 0 || K > E) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);

#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    hipFunction_t fn = me ? me->topk : NULL;
    if (fn) {
        int normalize = *(const int*)args[3];
        hipFunction_t p1 = me->topk_p1;
        hipFunction_t p2 = me->topk_p2;
        /* v1.21.0：小 E 走"一个 wave 一个 token"，K 轮里没有块内屏障
         * （2-wave 版 E=256/K=8 是 23 us，其中每轮 9 次屏障约 15 us）。 */
        int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
        hipFunction_t fw = NULL;
        if (E <= ACE_TOPK_WAVE_MAX_E && ws >= 32) {
            int per_lane = (E + ws - 1) / ws;
            fw = (per_lane <= 4 && me->topk_w4) ? me->topk_w4
                 : (per_lane <= 8 && me->topk_w8) ? me->topk_w8
                                                  : me->topk_w;
        }
        if (fw) {
            void* kargs[16];
            void* ptrs[16];
            for (int i = 0; i < nargs; i++) {
                if (sizes[i] <= 0) {
                    hip_buffer_t* buf = (hip_buffer_t*)args[i];
                    ptrs[i] = buf ? buf->ptr : NULL;
                    kargs[i] = &ptrs[i];
                } else {
                    kargs[i] = args[i];
                }
            }
            hipError_t r = hipModuleLaunchKernel(fw, (unsigned int)T, 1, 1,
                                                 (unsigned int)ws, 1, 1, 0,
                                                 stream ? (hipStream_t)stream : 0,
                                                 kargs, NULL);
            if (r != hipSuccess) {
                printf("[HIP] static builtin topk_softmax wave launch failed: %s\n",
                       hipGetErrorString(r));
                return ACE_ERROR_LAUNCH;
            }
            if (stream) return ACE_OK;
            return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
        }
        /* v1.21.0：大词表（head 采样）走两段式，见 hip_topk_split_scratch。
         * 单 block 版在 E=248320 时是 1.38 ms，两段式只需几十微秒。 */
        if (p1 && p2 && T == 1 && E >= ACE_TOPK_SPLIT_MIN_E &&
            K <= ACE_TOPK_SPLIT_KMAX) {
            int cu = (d->compute_units > 0) ? d->compute_units : 60;
            int stride = ACE_TOPK_SPLIT_BD * 8;   /* 每 lane 约 8 个 logit */
            int nblk = (E + stride - 1) / stride;
            if (nblk > 2 * cu) nblk = 2 * cu;
            if (nblk > ACE_TOPK_SPLIT_SH) nblk = ACE_TOPK_SPLIT_SH;
            float* scratch = hip_topk_split_scratch(dev, d, nblk, K);
            if (nblk > 0 && scratch) {
                float* pmax = scratch;
                float* psum = pmax + nblk;
                float* pval = psum + nblk;
                int* pidx = (int*)(pval + (size_t)nblk * (size_t)K);
                hip_buffer_t* lb = (hip_buffer_t*)args[4];
                hip_buffer_t* ib = (hip_buffer_t*)args[5];
                hip_buffer_t* wb = (hip_buffer_t*)args[6];
                const float* logits = lb ? (const float*)lb->ptr : NULL;
                int* oidx = ib ? (int*)ib->ptr : NULL;
                float* oweight = wb ? (float*)wb->ptr : NULL;
                if (logits && oidx && oweight) {
                    void* a1[8];
                    a1[0] = &E; a1[1] = &K; a1[2] = &nblk;
                    a1[3] = &logits; a1[4] = &pmax; a1[5] = &psum;
                    a1[6] = &pval; a1[7] = &pidx;
                    void* a2[9];
                    a2[0] = &K; a2[1] = &nblk; a2[2] = &normalize;
                    a2[3] = &pmax; a2[4] = &psum; a2[5] = &pval;
                    a2[6] = &pidx; a2[7] = &oidx; a2[8] = &oweight;
                    hipStream_t hs = stream ? (hipStream_t)stream : 0;
                    hipError_t r = hipModuleLaunchKernel(
                        p1, (unsigned)nblk, 1, 1, ACE_TOPK_SPLIT_BD, 1, 1, 0, hs,
                        a1, NULL);
                    if (r == hipSuccess) {
                        r = hipModuleLaunchKernel(p2, 1, 1, 1, ACE_TOPK_SPLIT_BD, 1,
                                                  1, 0, hs, a2, NULL);
                    }
                    if (r != hipSuccess) {
                        printf("[HIP] static builtin topk_softmax split launch "
                               "failed: %s\n", hipGetErrorString(r));
                        return ACE_ERROR_LAUNCH;
                    }
                    if (stream) return ACE_OK;
                    return hipDeviceSynchronize() == hipSuccess
                               ? ACE_OK : ACE_ERROR_LAUNCH;
                }
            }
        }
        void* kargs[16];
        void* ptrs[16];
        for (int i = 0; i < nargs; i++) {
            if (sizes[i] <= 0) {
                hip_buffer_t* buf = (hip_buffer_t*)args[i];
                ptrs[i] = buf ? buf->ptr : NULL;
                kargs[i] = &ptrs[i];
            } else {
                kargs[i] = args[i];
            }
        }
        hipError_t r = hipModuleLaunchKernel(fn,
            (unsigned int)T, 1, 1,
            128, 1, 1, 0,
            stream ? (hipStream_t)stream : 0, kargs, NULL);
        if (r != hipSuccess) {
            printf("[HIP] static builtin topk_softmax launch failed: %s\n",
                   hipGetErrorString(r));
            return ACE_ERROR_LAUNCH;
        }
        if (stream) return ACE_OK;   /* 异步：调用方同步流 */
        return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
    }
#endif

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1005;
    def.name = "builtin_topk_softmax";
    def.src = ACE_BUILTIN_TOPK_SOFTMAX_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)T, 128);
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * MoE 路由重排 / 专家 tile 分配 / gather / combine 与 INT8 GEMM
 *
 * 与 CUDA 完全同名同 ABI；首选构建期静态 hsaco，回退 HIPRTC 源码；
 * 全部支持 stream 异步语义。
 * ---------------------------------------------------------------------------- */

static const char* HIP_BUILTIN_MOE_ROUTE_SRC =
    "void builtin_moe_route(int Tn, int K, int E, int* idx, int* offsets, int* slot_map) { \n"
    "    int total = Tn * K; \n"
    "    int cur = 0; \n"
    "    for (int e = 0; e < E; e++) { \n"
    "        offsets[e] = cur; \n"
    "        for (int pos = 0; pos < total; pos++) \n"
    "            if (idx[pos] == e) slot_map[pos] = cur++; \n"
    "    } \n"
    "    offsets[E] = cur; \n"
    "} \n";

static const char* HIP_BUILTIN_MOE_TILE_ALLOC_SRC =
    "void builtin_moe_tile_alloc(int E, int TM, int* offsets, \n"
    "                            int* tile_expert, int* tile_row0, int* num_tiles) { \n"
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

static const char* HIP_BUILTIN_MOE_GATHER_SRC =
    "void builtin_moe_gather(int Tn, int K, int D, T* x, int* slot_map, float* weights, \n"
    "                        T* sorted_x, float* sorted_weights) { \n"
    "    int pos = GID; \n"
    "    int total = Tn * K; \n"
    "    if (pos >= total) return; \n"
    "    int t = pos / K; \n"
    "    int slot = slot_map[pos]; \n"
    "    sorted_weights[slot] = weights[pos]; \n"
    "    for (int d = 0; d < D; d++) sorted_x[slot * D + d] = x[t * D + d]; \n"
    "} \n";


static const char* HIP_BUILTIN_GEMM_SRC =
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
    "                unsigned int word = w[n * kw + (k >> 2)]; \n"
    "                int q = (int)((word >> ((k & 3) * 8)) & 0xFFu); \n"
    "                if (q >= 128) q -= 256; \n"
    "                isum += (int)xq[m * K + k] * q; \n"
    "            } \n"
    "            acc += (float)isum * xsc[m * scw + kb] * sc[n * scw + kb]; \n"
    "        } \n"
    "    } else { \n"
    "        for (int k = 0; k < K; k++) { \n"
    "            unsigned int word = w[n * kw + (k >> 2)]; \n"
    "            int q = (int)((word >> ((k & 3) * 8)) & 0xFFu); \n"
    "            if (q >= 128) q -= 256; \n"
    "            acc += k_to_float(x[m * K + k]) * (float)q * sc[n * scw + (k >> 5)]; \n"
    "        } \n"
    "    } \n"
    "    y[idx] = k_from_float(acc); \n"
    "} \n";

ace_error_t hip_builtin_moe_route_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)cfg; (void)dtype;
    if (!dev || nargs != 6 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int E = *(const int*)args[2];
    if (T <= 0 || K <= 0 || E <= 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);

    /* E <= 1024（Qwen4 是 256）：并行版两个内核（直方图+前缀、wave 一专家写
     * slot_map）。单块版是 O(E*T*K) 且只有一个 CU 在跑，prefill 时一次 3.9 ms
     * （M=1024）到 7.4 ms（M=4096），48 层合计占 4K prefill 的 11%。 */
    if (E <= 1024) {   /* 与设备端 ACE_MOE_SHARED_E 一致：LDS 直方图的上限 */
        int ws = (d->props.warpSize > 0) ? d->props.warpSize : 64;
        int nw = 256 / ws;
        if (nw < 1) nw = 1;
        ace_kernel_def_t dc;
        memset(&dc, 0, sizeof(dc));
        dc.id = -1024;
        dc.name = "builtin_moe_route_cnt";
        dc.src = ACE_BUILTIN_MOE_ROUTE_CNT_SRC;
        dc.dtype = (int)dtype;
        dc.config = NULL;
        ace_launch_config_t cc = {{1, 1, 1}, {256, 1, 1}, 0};
        ace_error_t rc = hip_builtin_submit(dev, &dc, &cc, args, sizes, nargs, stream);
        if (rc != ACE_OK) return rc;

        ace_kernel_def_t dm;
        memset(&dm, 0, sizeof(dm));
        dm.id = -1025;
        dm.name = "builtin_moe_route_map";
        dm.src = ACE_BUILTIN_MOE_ROUTE_MAP_SRC;
        dm.dtype = (int)dtype;
        dm.config = NULL;
        size_t gx = (size_t)((E + nw - 1) / nw);
        ace_launch_config_t cm = {{gx, 1, 1}, {256, 1, 1}, 0};
        return hip_builtin_submit(dev, &dm, &cm, args, sizes, nargs, stream);
    }
#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (me && me->route) {
        return hip_static_launch_moe(me->route, 1, 1, 128, args, sizes, nargs,
                                     stream, "moe_route", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1006;
    def.name = "builtin_moe_route";
    def.src = HIP_BUILTIN_MOE_ROUTE_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d(1, 1);
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t hip_builtin_moe_tile_alloc_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream) {
    (void)cfg; (void)dtype;
    if (!dev || nargs != 6 || !args || !sizes) return ACE_ERROR_INVALID;
    int E = *(const int*)args[0];
    int TM = *(const int*)args[1];
    if (E <= 0 || TM <= 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (me && me->tile_alloc) {
        /* v1.49.0：静态符号走块内并行版（256 线程），单线程那版是 RTC 回退与
         * 其它后端用的；两者输出逐字节相同（见 moe_device.h 的注释）。 */
        return hip_static_launch_moe(me->tile_alloc, 1, 1, 256, args, sizes, nargs,
                                     stream, "moe_tile_alloc", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1007;
    def.name = "builtin_moe_tile_alloc";
    def.src = HIP_BUILTIN_MOE_TILE_ALLOC_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d(1, 1);
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t hip_builtin_moe_gather_launch(void* dev, ace_dtype_t dtype,
                                          const ace_launch_config_t* cfg,
                                          void** args, int* sizes, int nargs,
                                          void* stream) {
    (void)cfg;
    if (!dev || nargs != 8 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int D = *(const int*)args[2];
    if (T <= 0 || K <= 0 || D <= 0) return ACE_ERROR_INVALID;
    int slot = hip_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (me && me->gather[slot]) {
        return hip_static_launch_moe(me->gather[slot], (unsigned)(T * K), 1, 128,
                                     args, sizes, nargs, stream, "moe_gather", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1008;
    def.name = "builtin_moe_gather";
    def.src = HIP_BUILTIN_MOE_GATHER_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)T * (size_t)K, 64);
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t hip_builtin_moe_combine_launch(void* dev, ace_dtype_t dtype,
                                           const ace_launch_config_t* cfg,
                                           void** args, int* sizes, int nargs,
                                           void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int D = *(const int*)args[2];
    if (T <= 0 || K <= 0 || D <= 0) return ACE_ERROR_INVALID;
    int slot = hip_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (me && me->combine[slot]) {
        unsigned total = (unsigned)((size_t)T * (size_t)D);
        unsigned grid = (total + 127u) / 128u;
        return hip_static_launch_moe(me->combine[slot], grid, 1, 128,
                                     args, sizes, nargs, stream, "moe_combine", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1009;
    def.name = "builtin_moe_combine";
    def.src = ACE_BUILTIN_MOE_COMBINE_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)T * (size_t)D, 64);
    return hip_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ============================================================================
 * 自研稠密 GEMM（builtin_gemm 稠密权重格式）：静态 hsaco，双缓冲 64x64x32
 * ============================================================================ */
#ifdef ACE_HIP_STATIC_BUILTIN
#include "hip_builtin_gemm_hsaco.h"

typedef struct {
    void* dev;
    hipModule_t module;
    hipFunction_t fn[2];        /* 0 = f16, 1 = f32 */
    hipFunction_t split[2];
    hipFunction_t reduce[2];
    void* scratch;
    size_t scratch_bytes;
} hip_static_gemm_t;

#define MAX_HIP_STATIC_GEMM_DEVS 16
static hip_static_gemm_t g_hip_static_gemm[MAX_HIP_STATIC_GEMM_DEVS];
static int g_hip_static_gemm_count = 0;

static hip_static_gemm_t* hip_static_gemm_entry(void* dev, hip_device_t* d) {
    for (int i = 0; i < g_hip_static_gemm_count; i++) {
        if (g_hip_static_gemm[i].dev == dev) return &g_hip_static_gemm[i];
    }
    if (g_hip_static_gemm_count >= MAX_HIP_STATIC_GEMM_DEVS) return NULL;
    hipSetDevice(d->device_id);
    hip_static_gemm_t* e = &g_hip_static_gemm[g_hip_static_gemm_count];
    memset(e, 0, sizeof(*e));
    if (hipModuleLoadData(&e->module, g_hip_builtin_gemm_hsaco) != hipSuccess) {
        printf("[HIP] static builtin dense GEMM module load failed\n");
        return NULL;
    }
    hipModuleGetFunction(&e->fn[0], e->module, "builtin_gemm_dense_f16");
    hipModuleGetFunction(&e->fn[1], e->module, "builtin_gemm_dense_f32");
    hipModuleGetFunction(&e->split[0], e->module, "builtin_gemm_dense_split_f16");
    hipModuleGetFunction(&e->split[1], e->module, "builtin_gemm_dense_split_f32");
    hipModuleGetFunction(&e->reduce[0], e->module, "builtin_gemm_dense_reduce_f16");
    hipModuleGetFunction(&e->reduce[1], e->module, "builtin_gemm_dense_reduce_f32");
    e->dev = dev;
    g_hip_static_gemm_count++;
    return e;
}

ace_error_t hip_builtin_dense_gemm_launch(void* dev, ace_dtype_t dtype,
                                          int M, int N, int K, int trans_b,
                                          void* a, void* b, void* c, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
    int slot = (dtype == ACE_DTYPE_FLOAT16) ? 0 : 1;
    hip_static_gemm_t* e = hip_static_gemm_entry(dev, d);
    if (!e || !e->fn[slot]) return ACE_ERROR_BACKEND;
    hip_buffer_t* ba = (hip_buffer_t*)a;
    hip_buffer_t* bb = (hip_buffer_t*)b;
    hip_buffer_t* bc = (hip_buffer_t*)c;
    if (!ba || !bb || !bc || !ba->ptr || !bb->ptr || !bc->ptr) return ACE_ERROR_INVALID;

    int kM = M, kN = N, kK = K, kTb = trans_b;
    void* pa = ba->ptr;
    void* pb = bb->ptr;
    void* pc = bc->ptr;
    void* kargs[7] = {&kM, &kN, &kK, &kTb, &pa, &pb, &pc};
    unsigned gx = (unsigned)((N + 63) / 64);    /* BN = 64 */
    unsigned gy = (unsigned)((M + 127) / 128);  /* BM = 128 */
    hipStream_t hs = stream ? (hipStream_t)stream : 0;

    /* M 小时（prompt chunk 128~512 行）块数填不满 GPU：把 K 切 ksplit 段。
     * 目标块数约 4*CU（60 CU -> 240），每段至少 512 个 K。 */
    int blocks = (int)gx * (int)gy;
    int ksplit = 1;
    if (blocks < 240 && M >= 128 && K >= 1024 && e->split[slot] && e->reduce[slot]) {
        ksplit = (240 + blocks - 1) / blocks;
        /* 每片至少 256 个 K：像 PV 这种 N 只有 D=128 的窄 GEMM 块数很少，
         * 切得更细才能填满 GPU（60 CU * 4 blocks）。 */
        int maxby = K / 256;
        if (ksplit > maxby) ksplit = maxby;
        if (ksplit > 16) ksplit = 16;
        if (ksplit < 1) ksplit = 1;
    }
    {
        const char* kse = getenv("ACE_GEMM_KS");   /* 调优用：强制 ksplit */
        if (kse && kse[0] >= '1' && kse[0] <= '9') {
            int f = kse[0] - '0';
            if (f > K / 128) f = K / 128;
            if (f < 1) f = 1;
            ksplit = f;
        }
    }
    if (ksplit > 1) {
        size_t need = (size_t)ksplit * (size_t)M * (size_t)N * sizeof(float);
        if (e->scratch_bytes < need) {
            if (e->scratch) hipFree(e->scratch);
            e->scratch = NULL;
            e->scratch_bytes = 0;
            if (hipMalloc(&e->scratch, need) == hipSuccess) e->scratch_bytes = need;
        }
        if (e->scratch && e->scratch_bytes >= need) {
            void* scr = e->scratch;
            int ks = ksplit;
            void* sargs[8] = {&kM, &kN, &kK, &kTb, &ks, &pa, &pb, &scr};
            hipError_t rs = hipModuleLaunchKernel(e->split[slot], gx, gy,
                                                  (unsigned)ksplit, 512, 1, 1, 0,
                                                  hs, sargs, NULL);
            if (rs == hipSuccess) {
                int rM = M, rN = N, rks = ksplit;
                void* rargs[5] = {&rM, &rN, &rks, &scr, &pc};
                unsigned rblocks = (unsigned)(((size_t)M * (size_t)N + 255) / 256);
                if (rblocks > 4096u) rblocks = 4096u;
                rs = hipModuleLaunchKernel(e->reduce[slot], rblocks, 1, 1, 256, 1, 1,
                                           0, hs, rargs, NULL);
                if (rs == hipSuccess) {
                    if (stream) return ACE_OK;
                    return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
                }
                printf("[HIP] dense gemm reduce launch failed: %s\n", hipGetErrorString(rs));
            } else {
                printf("[HIP] dense gemm split launch failed: %s\n", hipGetErrorString(rs));
            }
        }
    }

    hipError_t r = hipModuleLaunchKernel(e->fn[slot], gx, gy, 1, 512, 1, 1, 0,
                                         hs, kargs, NULL);
    if (r != hipSuccess) {
        printf("[HIP] dense gemm launch failed: %s\n", hipGetErrorString(r));
        return ACE_ERROR_LAUNCH;
    }
    if (stream) return ACE_OK;
    return hipDeviceSynchronize() == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
}
#else
ace_error_t hip_builtin_dense_gemm_launch(void* dev, ace_dtype_t dtype,
                                          int M, int N, int K, int trans_b,
                                          void* a, void* b, void* c, void* stream) {
    (void)dev; (void)dtype; (void)M; (void)N; (void)K; (void)trans_b;
    (void)a; (void)b; (void)c; (void)stream;
    return ACE_ERROR_BACKEND;
}
#endif /* ACE_HIP_STATIC_BUILTIN */

ace_error_t hip_builtin_gemm_launch(void* dev, ace_dtype_t dtype,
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
    /* 稠密权重格式（FLOAT32/FLOAT16/BFLOAT16）：权重 w 为 [N, K] 行主序，
     * 语义与量化路径一致（y[m,n] = sum_k x[m,k] * w[n,k]），只是不做反量化。
     * 大形状直接交给厂商 BLAS（rocBLAS）—— 对使用者透明：仍然是同一个
     * builtin_gemm 调用，没有新增接口；rocBLAS 未链接时返回错误（与之前一致，
     * 量化路径不受影响）。 */
    if (fmt == (int)ACE_DTYPE_FLOAT32 || fmt == (int)ACE_DTYPE_FLOAT16 ||
        fmt == (int)ACE_DTYPE_BFLOAT16) {
        if (afmt != (int)ACE_ACT_FMT_T) return ACE_ERROR_INVALID;
        int dM = M, dN = N, dK = K, dtb = 1;   /* 权重布局 [N, K] */
        void* dargs[7] = {&dM, &dN, &dK, &dtb, args[5], args[8], args[10]};
        int dsizes[7] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
        /* 默认走自研双缓冲 kernel（FLOAT16/FLOAT32）；BF16、小 M（GEMV 形状）、
         * 或设置 ACE_GEMM_FORCE_BLAS=1 时走 rocBLAS。两边对使用者完全透明：
         * 都是同一个 builtin_gemm 调用。 */
        const char* force = getenv("ACE_GEMM_FORCE_BLAS");
        int use_blas = (force && force[0] == '1');
        const char* force_own = getenv("ACE_GEMM_FORCE_OWN");
        int have_own = (dtype == ACE_DTYPE_FLOAT16 || dtype == ACE_DTYPE_FLOAT32);
        /* 实测选路（MI50，F16，10 次平均）。自研 kernel 在大 N / 中 M 上领先：
         *   512x11008x4096 12.39 vs 7.52（+65%），128x11008x4096 7.92 vs 5.36（+48%）
         *   512x4096x4096  8.33 vs 7.49（+11%），1024x4096 10.94 vs 10.38（+5%）
         *   2048x4096x4096 12.99 vs 11.12（+17%）
         * rocBLAS 更强的形状：短 K（K=1024: 9.56 vs 8.16）、M 很大而 N 小
         *   （4096x2048x2048 13.78 vs 11.15）、M<=256 的窄形状、超大块数
         *   （2048x11008x4096 15.91 vs 14.85）。
         * 两条路径都在后端内部，使用者无感。 */
        long blocks = (long)((N + 63) / 64) * (long)((M + 127) / 128);
        int own_win = (K >= 2048) &&
                      (((N >= 8192) && (M >= 128) && (M <= 1536)) ||
                       ((N >= 4096) && (M >= 384) && (M <= 2048) && blocks <= 2000));
        if (force_own && force_own[0] == '1') own_win = 1;
        if (!use_blas && have_own && M >= 16 && own_win) {
            ace_error_t rc = hip_builtin_dense_gemm_launch(dev, dtype,
                                                           dM, dN, dK, dtb,
                                                           args[5], args[8], args[10],
                                                           stream);
            if (rc == ACE_OK) return ACE_OK;
        }
        return hip_builtin_blas_gemm_launch(dev, dtype, cfg, dargs, dsizes, 7, stream);
    }
    if (fmt != (int)ACE_DTYPE_Q8_PACKED) return ACE_ERROR_INVALID;
    if (afmt != (int)ACE_ACT_FMT_T && afmt != (int)ACE_ACT_FMT_INT8)
        return ACE_ERROR_INVALID;
    if (afmt == (int)ACE_ACT_FMT_INT8 && !args[7]) return ACE_ERROR_INVALID;
    int slot = hip_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;

    void* arg_ptrs[32];
    for (int i = 0; i < nargs; i++) arg_ptrs[i] = args[i];
    if (afmt == (int)ACE_ACT_FMT_T && !arg_ptrs[7]) arg_ptrs[7] = arg_ptrs[8];

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (me && me->gemm[slot]) {
        unsigned gx = (unsigned)((N + 127) / 128);
        unsigned gy = (unsigned)((M + 3) / 4);
        return hip_static_launch_moe(me->gemm[slot], gx, gy, 128,
                                     arg_ptrs, sizes, nargs, stream, "gemm", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1010;
    def.name = "builtin_gemm";
    def.src = HIP_BUILTIN_GEMM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)N, 64);
    return hip_builtin_submit(dev, &def, &c, arg_ptrs, sizes, nargs, stream);
}

/* 原始块格式的"仿射解码面"：gate/up 的 builtin_moe_gu_sw_aff_* 与 down 的
 * builtin_moe_gemm_t128_* 两个符号族当前实现了哪些 dtype。这是设计稿 §3.2 第 3 条
 * "各后端的能力表加一条"在 HIP 上的落点：加一种格式只改这里一处（并在符号里加
 * 同一个解码 case），路由本身按块值数与对齐从唯一表派生，不看格式名。
 *
 * 第二列是块字节数：内核的行宽按它算（moe_device.h 的 ACE_Q4K/Q5K_BLK_BYTES），
 * 这里与唯一表核对一次，表若漂移就返回 NOT_SUPPORTED 而不是按错的步长静默读错。
 * v1.47.0：加 Q5_K（176 B）：Q4_K 的块首 16 字节与 6 位缩放打包原样，多一个
 * 32 字节的 qh 位面，解码原语见 moe_device.h 的 ace_q5k_stage32。
 * v1.48.0：加 IQ4_XS（136 B）：16 项非线性码本 + 每 32 值一个 6 位整数缩放，
 * 对齐只保证 8（136 = 8×17），解码原语见 ace_iq4xs_stage32。
 * v1.48.2：加 Q6_K（210 B）：ql/qh 两级 6 位码 + 每 16 值一个 int8 缩放（一个
 * 32 值子块两个），对齐只保证 2（210 = 2 mod 4），载荷按 32 位非对齐读，解码
 * 原语见 ace_q6k_stage32。 */
static int hip_moe_aff_blk_bytes(int fmt) {
    switch ((ace_dtype_t)fmt) {
        case ACE_DTYPE_Q4_K: return 144;
        case ACE_DTYPE_Q5_K: return 176;
        case ACE_DTYPE_IQ4_XS: return 136;
        case ACE_DTYPE_Q6_K: return 210;
        default: return 0;
    }
}

static int hip_moe_aff_covered(int fmt) {
    const int blk = hip_moe_aff_blk_bytes(fmt);
    if (blk <= 0) return 0;
    return (int)ace_dtype_pack_info((ace_dtype_t)fmt).bytes == blk;
}

ace_error_t hip_builtin_moe_gemm_launch(void* dev, ace_dtype_t dtype,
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
    /* v1.43.0：原始块格式（权重每 256 个值一个自描述块，缩放与最小值在块内）。
     * 形态是 Strata 的 i8b_kernel<·,false>：128 个权重行 x 128 个 entry 一个
     * block、K 按 64 值一个 stage 双缓冲、LDS 53248 B。要求 K 是 256 的整数倍
     * （块整块）、N 是 128 的整数倍、tile 行数不超过 128。
     * v1.46.0：判据从唯一表派生（块值数认形状、块字节数与该格式的对齐认取数约束），
     * 不再写 fmt == Q4_K；"这个格式当前有没有实现"由能力表回答。 */
    {
        const ace_dtype_pack_t pack = ace_dtype_pack_info((ace_dtype_t)fmt);
        /* 256 值一块 = 原始块格式这一"形状类"（Q4_K/Q5_K/Q6_K/IQ4_XS…）。形状类
         * 认出来了，但本后端的仿射解码面没实现这一种（能力表没这一行）：能力缺失，
         * 返回 NOT_SUPPORTED 让调用方回退。不能掉到下面的 Q8_PACKED 分支去报
         * INVALID——那会让"没实现"看起来像"调用方参数写错"
         * （docs/CAPABILITY_OWNERSHIP_DESIGN.md §2.3 的两条规则）。 */
        if (pack.elems == 256 && !hip_moe_aff_covered(fmt))
            return ACE_ERROR_NOT_SUPPORTED;
        if (pack.elems == 256 && hip_moe_aff_covered(fmt)) {
            if (afmt != (int)ACE_ACT_FMT_INT8) return ACE_ERROR_NOT_SUPPORTED;
            if ((K % 256) != 0 || (N % 128) != 0 || TM > 128) return ACE_ERROR_NOT_SUPPORTED;
            if (!args[13] || !args[14]) return ACE_ERROR_INVALID;
            size_t align = 1;
            ace_dtype_align((ace_dtype_t)fmt, &align);
            if (align > 1 && ((size_t)args[14] & (align - 1))) return ACE_ERROR_INVALID;
            int slot_t128 = hip_dtype_slot(dtype);
            if (slot_t128 < 0) return ACE_ERROR_INVALID;
            void* t128_args[32];
            for (int i = 0; i < nargs; i++) t128_args[i] = args[i];
            hip_device_t* dk = (hip_device_t*)dev;
            hipSetDevice(dk->device_id);
#ifdef ACE_HIP_STATIC_BUILTIN
            hip_static_moe_t* mek = hip_static_moe_entry(dev, dk);
            if (mek && mek->moe_gemm_t128[slot_t128]) {
                return hip_static_launch_moe(mek->moe_gemm_t128[slot_t128], (unsigned)cap,
                                             (unsigned)(N / 128), 256, t128_args, sizes, nargs,
                                             stream, "moe_gemm_t128", 53248u);
            }
#endif
            return ACE_ERROR_NOT_SUPPORTED;
        }
    }
    if (fmt != (int)ACE_DTYPE_Q8_PACKED) return ACE_ERROR_INVALID;
    if (afmt != (int)ACE_ACT_FMT_T && afmt != (int)ACE_ACT_FMT_INT8)
        return ACE_ERROR_INVALID;
    if (afmt == (int)ACE_ACT_FMT_INT8 && !args[13]) return ACE_ERROR_INVALID;
    int slot = hip_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;

    void* arg_ptrs[32];
    for (int i = 0; i < nargs; i++) arg_ptrs[i] = args[i];
    if (afmt == (int)ACE_ACT_FMT_T && !arg_ptrs[13]) arg_ptrs[13] = arg_ptrs[14];

    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
    /* v1.46.0：packed（Q8_PACKED）的 down 段在"128 行 tile"下走与原始块同一形态的
     * 内核（builtin_moe_gemm_t128_ext，FMT=0 特化）：一个 block 覆盖 tile 的全部
     * 激活行（<=128）x 128 个输出特征，K 按 64 值一个 stage 双缓冲，权重在 tile
     * 内只读一遍。旧几何（一列一线程、每 8 行重读一次权重）在 4K、每专家 128~256
     * 行时把同一份权重读 16~33 次，实测 down 单段 11.145 ms；新形态的目标是把
     * 重读降到 1 次（判据与数字见 docs/KERNEL_BENCH.md §9.6、§9.7）。
     *
     * 只在 TM > 8 时走：TM <= 8 的调用（decode、T=1 与既有测试的几何）保持原来的
     * 内核不动，数值逐位不变。形状要求与内核一一对应：K % 64 == 0（stage 整块）、
     * N % 128 == 0（一个 block 覆盖 128 个特征）、TM <= 128（entry 上限）、
     * 激活必须已量化成 int8（afmt=INT8，缩放数组非空）。 */
    if (afmt == (int)ACE_ACT_FMT_INT8 && TM > 8 && TM <= 128 &&
        (K % 64) == 0 && (N % 128) == 0 && args[13] && args[14]) {
#ifdef ACE_HIP_STATIC_BUILTIN
        hip_static_moe_t* me_ext = hip_static_moe_entry(dev, d);
        if (me_ext && me_ext->moe_gemm_t128_ext[slot]) {
            void* a128[32];
            for (int i = 0; i < nargs; i++) a128[i] = args[i];
            return hip_static_launch_moe(me_ext->moe_gemm_t128_ext[slot], (unsigned)cap,
                                         (unsigned)(N / 128), 256, a128, sizes, nargs,
                                         stream, "moe_gemm_t128_ext", 53248u);
        }
#endif
    }
#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (me && me->moe_gemm[slot]) {
        unsigned gx = (unsigned)((N + 127) / 128);
        unsigned gy = (unsigned)cap;
        /* v1.10.0：decode 形态改走 lane 分块的 dp4a 快路径（独立内核符号，
         * prefill 内核的寄存器分配保持与发布版本一致）。ACE_MOE_DECODE=0
         * 可强制回退到 v1.9.x 的几何。 */
        if (me->moe_gemm_dec[slot] && hip_moe_decode_pick(E, TM, cap)) {
            /* v1.11.0：K % 32 == 0 时走整 wave 一列 + 激活量化进 LDS 的路径。
             * 列内 lane 数按 scw 选 64/32/16（与 moe_device.h 的
             * ace_moe_gemm_decode2_entry 同式）；一个 block（128 线程）覆盖
             * (128/lpc)*CPW 列，LDS = 2 行 int8 + 2 行缩放。该式在 wave64
             * （gfx906）与 wave32（RDNA）设备上都是覆盖列数的下界，因此网格
             * 只会多出空块、不会漏列。其余形状走 v1.10.0 的 grid-stride 几何。 */
            int scw = (K + 31) >> 5;
            unsigned shmem = (unsigned)(2 * K + 2 * scw * 4);
            if (me->moe_gemm_dec2[slot] && (K & 31) == 0 && shmem <= 32768u) {
                int lpc = (scw >= 64) ? 64 : (scw >= 32 ? 32 : 16);
                unsigned per = (unsigned)((128 / lpc) * 2);
                gx = (unsigned)((N + (int)per - 1) / (int)per);
                return hip_static_launch_moe(me->moe_gemm_dec2[slot], gx, gy, 128,
                                             arg_ptrs, sizes, nargs, stream,
                                             "moe_gemm_dec2", shmem);
            }
            gx = (unsigned)((N + 31) / 32);
            return hip_static_launch_moe(me->moe_gemm_dec[slot], gx, gy, 128,
                                         arg_ptrs, sizes, nargs, stream,
                                         "moe_gemm_dec", 0);
        }
        return hip_static_launch_moe(me->moe_gemm[slot], gx, gy, 128,
                                     arg_ptrs, sizes, nargs, stream, "moe_gemm", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1011;
    def.name = "builtin_moe_gemm";
    def.src = HIP_BUILTIN_MOE_GEMM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)cap * (size_t)N, 64);
    return hip_builtin_submit(dev, &def, &c, arg_ptrs, sizes, nargs, stream);
}

/* v1.41.0：prefill 的专家 gate/up 融合内核（形态借鉴 Strata-gfx906 i8b_kernel）。
 * 几何：grid = (cap, N/64)、block = 256、动态 LDS 53248 B；一个 block 覆盖一个
 * 专家 tile 的 128 行 x (64 gate + 64 up)。
 *
 * v1.46.0：注册名只有一个（builtin_moe_gu_sw），数据格式是参数：
 *   - ABI 末尾两个 int：fmt（ace_dtype_t）与 wblk_bytes（该格式的块字节数，由
 *     host 从 ace_dtype_pack_info 读出后下发，设备端不维护第二张带字节数的表）；
 *   - 形状要求由唯一表派生：Q8_PACKED 是 32 值块（K、N 都是 64 的倍数），其余
 *     是 256 值块（K % 256、N % 64、tile 行数 <= 128）；
 *   - 对齐要求同样来自表：ace_dtype_align(fmt) 是该格式允许的最小取数宽度
 *     （Q6_K 2、IQ4_XS 8、Q4_K/Q5_K 16），权重指针不满足就报 INVALID 而不是
 *     静默读错。
 * LDS 按两个数据面的较大值 53248 B 统一申请：45056 与 53248 都超过 32 KB，
 * gfx906 每 CU（64 KB）两种情况下都只放得下 1 个 block，占用不因统一而下降。 */
ace_error_t hip_builtin_moe_gu_sw_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)cfg;
    if (!dev || nargs != 19 || !args || !sizes) return ACE_ERROR_INVALID;
    int E = *(const int*)args[0];
    int N = *(const int*)args[1];
    int K = *(const int*)args[2];
    int TM = *(const int*)args[3];
    int cap = *(const int*)args[4];
    int fmt = *(const int*)args[17];
    int wblk = *(const int*)args[18];
    if (E <= 0 || N <= 0 || K <= 0 || TM <= 0 || cap <= 0) return ACE_ERROR_INVALID;
    const ace_dtype_pack_t pack = ace_dtype_pack_info((ace_dtype_t)fmt);
    const int packed = (fmt == (int)ACE_DTYPE_Q8_PACKED);
    if (packed) {
        if ((K & 63) != 0 || (N & 63) != 0) return ACE_ERROR_NOT_SUPPORTED;
    } else {
        /* 形状类约束：原始块格式都是 256 值一个块（与 moe_device.h 的
         * ACE_KQ_BLK_VALS 同一件事，这里是 host 侧的可判定版本）；表里有这一行
         * 不等于内核实现了它，能力由 hip_moe_aff_covered 回答。 */
        if (pack.elems != 256 || (int)pack.bytes != wblk) return ACE_ERROR_INVALID;
        if (!hip_moe_aff_covered(fmt)) return ACE_ERROR_NOT_SUPPORTED;
        if ((K % 256) != 0 || (N % 64) != 0 || TM > 128) return ACE_ERROR_NOT_SUPPORTED;
    }
    size_t align = 1;
    ace_dtype_align((ace_dtype_t)fmt, &align);
    if (align > 1 && (((size_t)args[11] & (align - 1)) || ((size_t)args[13] & (align - 1))))
        return ACE_ERROR_INVALID;
    int slot = hip_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;
    for (int i = 5; i < 17; i++) {
        if (i == 12 || i == 14) {          /* gsc/usc：原始块的缩放在块内 */
            if (packed && !args[i]) return ACE_ERROR_INVALID;
            continue;
        }
        if (!args[i]) return ACE_ERROR_INVALID;
    }
    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (me && me->moe_gu_sw[packed ? 0 : 1][slot]) {
        return hip_static_launch_moe(me->moe_gu_sw[packed ? 0 : 1][slot], (unsigned)cap,
                                     (unsigned)(N / 64), 256, args, sizes, nargs,
                                     stream, "moe_gu_sw", 53248u);
    }
#endif
    return ACE_ERROR_NOT_SUPPORTED;
}

/* v1.49.0：T=1 decode 的"K 按 lane 分摊、一个 warp 出一行"两段（见 moe_device.h）。
 *
 * 与 prefill 的两族内核（builtin_moe_gu_sw* / builtin_moe_gemm_t128*）完全分开：
 * 0 B 动态 LDS、block 只有 256 个线程、没有 tile 列表参数（行 -> 专家由 offsets
 * 二分得到，行就是分组缓冲的行号）。
 *   builtin_moe_dec_gu：gate/up + SwiGLU，一个 warp 一行（32 lane 分摊 K）；
 *   builtin_moe_dec_dn：down，一个 warp 两行（16 lane 一行，down 的 K 是 MoE 中间维）。
 * 形状与格式判据与 prefill 那两个入口同源：块值数 256 = 原始块数据面（块字节数
 * 还要与唯一表核对），Q8_PACKED = 打包 int8（缩放块外）。两者都要求 K 是 32 的
 * 整数倍（子块完整），原始块额外要求 K 是 256 的整数倍（块整块）。 */
static int hip_moe_dec_fmt_ok(int fmt, int wblk, int K) {
    if ((K & 31) != 0) return 0;
    if (fmt == (int)ACE_DTYPE_Q8_PACKED) return wblk == 0;
    if (!hip_moe_aff_covered(fmt)) return 0;
    if ((int)ace_dtype_pack_info((ace_dtype_t)fmt).bytes != wblk) return 0;
    return (K % 256) == 0;
}

static int hip_moe_dec_ptr_ok(void* arg, int fmt) {
    size_t align = 1;
    ace_dtype_align((ace_dtype_t)fmt, &align);
    if (arg && align <= 1) return 1;
    const hip_buffer_t* b = (const hip_buffer_t*)arg;
    return (b && b->ptr && ((size_t)b->ptr & (align - 1)) == 0);
}

ace_error_t hip_builtin_moe_dec_gu_launch(void* dev, ace_dtype_t dtype,
                                          const ace_launch_config_t* cfg,
                                          void** args, int* sizes, int nargs,
                                          void* stream) {
    (void)cfg;
    if (!dev || nargs != 14 || !args || !sizes) return ACE_ERROR_INVALID;
    int rows = *(const int*)args[0];
    int E = *(const int*)args[1];
    int N = *(const int*)args[2];
    int K = *(const int*)args[3];
    int fmt = *(const int*)args[4];
    int wblk = *(const int*)args[5];
    if (rows <= 0 || E <= 0 || N <= 0 || K <= 0) return ACE_ERROR_INVALID;
    if ((N & 31) != 0) return ACE_ERROR_NOT_SUPPORTED;   /* h 的缩放按 32 个特征一块 */
    if (!hip_moe_dec_fmt_ok(fmt, wblk, K)) return ACE_ERROR_NOT_SUPPORTED;
    if (!hip_moe_dec_ptr_ok(args[9], fmt) || !hip_moe_dec_ptr_ok(args[11], fmt))
        return ACE_ERROR_INVALID;
    for (int i = 6; i < 14; i++) {
        if (i == 10 || i == 12) continue;   /* gsc/usc：原始块没有块外缩放 */
        if (!args[i]) return ACE_ERROR_INVALID;
    }
    int slot = hip_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;
    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (me && me->moe_dec_gu_w1[slot]) {
        /* 一个 warp 一行、8 个 warp 一个 block：block 覆盖 8 行输出 */
        return hip_static_launch_moe(me->moe_dec_gu_w1[slot], (unsigned)rows,
                                     (unsigned)((N + 7) / 8), 256, args, sizes, nargs,
                                     stream, "moe_dec_gu_w1", 0);
    }
#endif
    return ACE_ERROR_NOT_SUPPORTED;
}

ace_error_t hip_builtin_moe_dec_dn_launch(void* dev, ace_dtype_t dtype,
                                          const ace_launch_config_t* cfg,
                                          void** args, int* sizes, int nargs,
                                          void* stream) {
    (void)cfg;
    if (!dev || nargs != 12 || !args || !sizes) return ACE_ERROR_INVALID;
    int rows = *(const int*)args[0];
    int E = *(const int*)args[1];
    int N = *(const int*)args[2];
    int K = *(const int*)args[3];
    int fmt = *(const int*)args[4];
    int wblk = *(const int*)args[5];
    if (rows <= 0 || E <= 0 || N <= 0 || K <= 0) return ACE_ERROR_INVALID;
    if (!hip_moe_dec_fmt_ok(fmt, wblk, K)) return ACE_ERROR_NOT_SUPPORTED;
    if (!hip_moe_dec_ptr_ok(args[9], fmt)) return ACE_ERROR_INVALID;
    for (int i = 6; i < 12; i++) {
        if (i == 10) continue;              /* sc：原始块没有块外缩放 */
        if (!args[i]) return ACE_ERROR_INVALID;
    }
    int slot = hip_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;
    hip_device_t* d = (hip_device_t*)dev;
    hipSetDevice(d->device_id);
#ifdef ACE_HIP_STATIC_BUILTIN
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (me && me->moe_dec_dn_w2[slot]) {
        /* 一个 warp 两行（16 lane 一行）、8 个 warp 一个 block：block 覆盖 16 行 */
        return hip_static_launch_moe(me->moe_dec_dn_w2[slot], (unsigned)rows,
                                     (unsigned)((N + 15) / 16), 256, args, sizes, nargs,
                                     stream, "moe_dec_dn_w2", 0);
    }
#endif
    return ACE_ERROR_NOT_SUPPORTED;
}

#ifdef ACE_HIP_STATIC_BUILTIN
/* T=1 专家 FFN 两段的静态 hsaco 路径：构建期 hipcc 编译、入口声明
 * __launch_bounds__(256)，与内置 GEMV 同一 VGPR 预算。 */static ace_error_t hip_try_static_moe_dec(void* dev, ace_dtype_t dtype, int is_down,
                                          unsigned blocks, void** args, int* sizes,
                                          int nargs, void* stream, int ktop) {
    hip_device_t* d = (hip_device_t*)dev;
    int slot = hip_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_NOT_SUPPORTED;
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (!me) return ACE_ERROR_NOT_SUPPORTED;
    hipFunction_t fn = is_down ? me->moe_dec_down[slot] : me->moe_dec_gu[slot];
    if (!is_down) {
        /* H % 8 == 0 时用无尾部补齐的入口（MI50 上快 12%，见 moe_device.h） */
        int Hg = *(const int*)args[1];
        if ((Hg & 7) == 0 && me->moe_dec_gu_nt[slot]) fn = me->moe_dec_gu_nt[slot];
    }
    if (is_down && slot <= 1) {
        int I = *(const int*)args[2];
        /* dn16 / dn16x2 每个 lane 16 元素、32 lane 一行，内层只有
         * nlp = I / 512 轮、没有尾部补齐：只有 I 是 512 的整数倍时才正确
         * （I=768 曾在这里被误选，算出来的行全是错的，见 test_llm_ops 的
         * "moe decode ffn" 用例）。 */
        if (ktop == 8 && I > 0 && (I % 512) == 0 && 1 /* AMD wave64 */) {
            hipFunction_t f16 = me->moe_dec_dn16[slot];
            if (f16) fn = f16;
            /* v1.37.0：F32 激活用每 lane 2 行的版本（wavefront 4 行），激活读一次
             * 给两行用：MI50 上同形状 25.7 us / 367 GB/s，dn16 36.2 us / 261。
             * F16 的激活字节只有一半，dn16 反而快 6%，所以不换。
             * ACE_MOE_DOWN_X2=0 可回退做同日对照。 */
            const char* x2 = getenv("ACE_MOE_DOWN_X2");
            if (slot == 0 && me->moe_dec_dn16x2[0] && !(x2 && x2[0] == '0'))
                fn = me->moe_dec_dn16x2[0];
            /* v1.38.0：int8 激活 + dp4a（激活在块首量化进 LDS）。MI50 同形状
             * 21.8 -> 19.5 us（433 -> 485 GB/s），但激活多了一次 int8 量化，
             * 合成数据上 down 的相对偏差到 1~2%（test_llm_ops 的 moe decode
             * ffn 用 2e-2 容差，随机权重下会踩线），所以默认关闭：
             * ACE_MOE_DOWN_I8=1 打开。 */
            const char* i8 = getenv("ACE_MOE_DOWN_I8");
            if (me->moe_dec_dn16_i8[slot] && i8 && i8[0] != '0' &&
                8 * I <= 4096)
                fn = me->moe_dec_dn16_i8[slot];
        } else if (ktop == 8) {
            hipFunction_t f8 = me->moe_dec_down8[slot];
            if (f8) fn = f8;
        }
    }
    if (!fn) return ACE_ERROR_NOT_SUPPORTED;
    return hip_static_launch_moe(fn, blocks, 1, 256, args, sizes, nargs, stream,
                                 is_down ? "moe_dec_down" : "moe_dec_gu", 0);
}

/* v1.40.0：K-quant 专家 decode 的静态 hsaco 路径（见 hip_moe_kq_launch）。 */
static ace_error_t hip_try_static_moe_kq(void* dev, ace_dtype_t dtype, int is_down,
                                         int fmt, unsigned blocks, void** args,
                                         int* sizes, int nargs, void* stream,
                                         unsigned shmem) {
    hip_device_t* d = (hip_device_t*)dev;
    int slot = hip_dtype_slot(dtype);
    int f = hip_moe_kq_fmt_index(fmt);
    if (slot < 0 || f < 0) return ACE_ERROR_NOT_SUPPORTED;
    hip_static_moe_t* me = hip_static_moe_entry(dev, d);
    if (!me) return ACE_ERROR_NOT_SUPPORTED;
    hipFunction_t fn = is_down ? me->moe_dec_down_kq[f][slot] : me->moe_dec_gu_kq[f][slot];
    if (!fn) return ACE_ERROR_NOT_SUPPORTED;
    return hip_static_launch_moe(fn, blocks, 1, 256, args, sizes, nargs, stream,
                                 is_down ? "moe_dec_down_kq" : "moe_dec_gu_kq", shmem);
}
#endif /* ACE_HIP_STATIC_BUILTIN */

#endif /* HIP_AVAILABLE */
