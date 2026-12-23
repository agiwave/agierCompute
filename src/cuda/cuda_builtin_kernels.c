/**
 * @file cuda_builtin_kernels.c
 * @brief CUDA 后端内置高性能内核
 *
 * 内置内核由后端提供实现，调用方仍通过 ACE_INVOKE / ace_kernel_invoke 或
 * include/ace.h 的 inline 封装使用，不区分设备类型。这里不写"用户内核"：
 * 源码由后端持有，按 NVIDIA wave32 使用 warp shuffle 归约，避免共享内存与
 * 块内屏障。
 */
#include "cuda_backend.h"
#include "../builtin_rtc_src.h"

#include <string.h>

#ifdef CUDA_AVAILABLE

/*
 * GDN step：一个 warp(32 lane) 处理一个 value 列，lane 处理 S/32 个 state 行。
 * block = (32, 4)：每个 block 的 4 个 warp 分别处理相邻的 4 列，grid.y 覆盖
 * S/128 个列块。S<=128 时每 lane 持 4 行 state 寄存器（快速路径）；S>128 时
 * 走两遍扫描的通用路径，保证任意 S 都有实现、无形状例外。
 *
 * 参数 ABI 与 ACE_KERNEL(builtin_gdn_step, ...) 完全一致：
 *   S, h_k, h_v, pair_mode, q, k, v, gate, beta, state, o
 */
/* 回退路径提交：stream == NULL 同步（保持 ace_kernel_invoke 语义），
 * stream != NULL 异步提交到流（调用方负责同步）。 */
static ace_error_t cuda_builtin_submit(void* dev, ace_kernel_def_t* def,
                                       ace_launch_config_t* c,
                                       void** args, int* sizes, int nargs, void* stream) {
    size_t arg_sizes[32];
    for (int i = 0; i < nargs; i++) arg_sizes[i] = (size_t)sizes[i];
    if (stream)
        return cuda_kernel_launch_async(dev, def, c, args, arg_sizes, nargs, stream);
    return cuda_kernel_launch(dev, def, c, args, arg_sizes, nargs);
}

static const char* CUDA_BUILTIN_GDN_STEP_SRC =
    "void builtin_gdn_step(int S, int h_k, int h_v, int pair_mode, \n"
    "                      T* q, T* k, T* v, \n"
    "                      float* gate, float* beta, \n"
    "                      float* state, T* o) { \n"
    "    int head = blockIdx.x; \n"
    "    int lane = threadIdx.x; \n"
    "    int warp = threadIdx.y; \n"
    "    int col = blockIdx.y * 4 + warp; \n"
    "    if (head >= h_v) return; \n"
    "    int valid = col < S; \n"
    "    int qh = (pair_mode == 0) ? (head / (h_v / h_k)) : (head % h_k); \n"
    "    float g = kexp(gate[head]); \n"
    "    float b = beta[head]; \n"
    "    float sk = 0.0f; \n"
    "    float ov = 0.0f; \n"
    "    if (S <= 128) { \n"
    "        float s[4]; \n"
    "        #pragma unroll \n"
    "        for (int r = 0; r < 4; r++) { \n"
    "            int i = lane + r * 32; \n"
    "            s[r] = (valid && i < S) ? state[((i * h_v) + head) * S + col] : 0.0f; \n"
    "        } \n"
    "        #pragma unroll \n"
    "        for (int r = 0; r < 4; r++) { \n"
    "            int i = lane + r * 32; \n"
    "            if (valid && i < S) sk += (s[r] * g) * k_to_float(k[qh * S + i]); \n"
    "        } \n"
    "        #pragma unroll \n"
    "        for (int off = 16; off > 0; off >>= 1) \n"
    "            sk += __shfl_down_sync(0xffffffffu, sk, off); \n"
    "        sk = __shfl_sync(0xffffffffu, sk, 0); \n"
    "        float d = ((valid ? k_to_float(v[head * S + col]) : 0.0f) - sk) * b; \n"
    "        #pragma unroll \n"
    "        for (int r = 0; r < 4; r++) { \n"
    "            int i = lane + r * 32; \n"
    "            if (valid && i < S) { \n"
    "                float kk = k_to_float(k[qh * S + i]); \n"
    "                float si = s[r] * g + kk * d; \n"
    "                state[((i * h_v) + head) * S + col] = si; \n"
    "                ov += si * k_to_float(q[qh * S + i]); \n"
    "            } \n"
    "        } \n"
    "    } else { \n"
    "        for (int i = lane; i < S; i += 32) { \n"
    "            if (valid) \n"
    "                sk += (state[((i * h_v) + head) * S + col] * g) \n"
    "                    * k_to_float(k[qh * S + i]); \n"
    "        } \n"
    "        #pragma unroll \n"
    "        for (int off = 16; off > 0; off >>= 1) \n"
    "            sk += __shfl_down_sync(0xffffffffu, sk, off); \n"
    "        sk = __shfl_sync(0xffffffffu, sk, 0); \n"
    "        float d = ((valid ? k_to_float(v[head * S + col]) : 0.0f) - sk) * b; \n"
    "        for (int i = lane; i < S; i += 32) { \n"
    "            if (valid) { \n"
    "                float kk = k_to_float(k[qh * S + i]); \n"
    "                int off = ((i * h_v) + head) * S + col; \n"
    "                float si = state[off] * g + kk * d; \n"
    "                state[off] = si; \n"
    "                ov += si * k_to_float(q[qh * S + i]); \n"
    "            } \n"
    "        } \n"
    "    } \n"
    "    #pragma unroll \n"
    "    for (int off = 16; off > 0; off >>= 1) \n"
    "        ov += __shfl_down_sync(0xffffffffu, ov, off); \n"
    "    if (lane == 0 && valid) \n"
    "        o[head * S + col] = k_from_float(ov * krsqrt((float)S)); \n"
    "} \n";

#ifdef ACE_CUDA_STATIC_BUILTIN
#include "cuda_builtin_gdn_step_fatbin.h"

/* 静态编译的 fatbin 按设备缓存模块与函数句柄（CUmodule 属于创建它的 context）。 */
typedef struct {
    void* dev;
    CUmodule module;
    CUfunction f32, f16, bf16;
} cuda_static_gdn_t;

#define MAX_CUDA_STATIC_DEVS 16
static cuda_static_gdn_t g_cuda_static_gdn[MAX_CUDA_STATIC_DEVS];
static int g_cuda_static_gdn_count = 0;

static CUfunction cuda_static_gdn_func(void* dev, ace_dtype_t dtype) {
    if (dtype != ACE_DTYPE_FLOAT32 && dtype != ACE_DTYPE_FLOAT16 &&
        dtype != ACE_DTYPE_BFLOAT16) {
        return NULL;  /* 其他 dtype 走 NVRTC 源码路径 */
    }
    cuda_static_gdn_t* e = NULL;
    for (int i = 0; i < g_cuda_static_gdn_count; i++) {
        if (g_cuda_static_gdn[i].dev == dev) { e = &g_cuda_static_gdn[i]; break; }
    }
    if (!e) {
        if (g_cuda_static_gdn_count >= MAX_CUDA_STATIC_DEVS) return NULL;
        e = &g_cuda_static_gdn[g_cuda_static_gdn_count];
        memset(e, 0, sizeof(*e));
        if (cuModuleLoadData(&e->module, g_cuda_builtin_gdn_step_fatbin) != CUDA_SUCCESS) {
            printf("[CUDA] static builtin GDN module load failed\n");
            return NULL;
        }
        cuModuleGetFunction(&e->f32, e->module, "builtin_gdn_step_f32");
        cuModuleGetFunction(&e->f16, e->module, "builtin_gdn_step_f16");
        cuModuleGetFunction(&e->bf16, e->module, "builtin_gdn_step_bf16");
        e->dev = dev;
        g_cuda_static_gdn_count++;
    }
    if (dtype == ACE_DTYPE_FLOAT32) return e->f32;
    if (dtype == ACE_DTYPE_FLOAT16) return e->f16;
    return e->bf16;
}
#endif /* ACE_CUDA_STATIC_BUILTIN */

/* ----------------------------------------------------------------------------
 * 内置 RMSNorm（同名覆盖 ace_llm_rmsnorm）
 *
 * 一个 block 一行，block=256：decode 时 rows=1，256 个线程把整行（dim=2048
 * 时每线程 8 个元素）一次读完，warp 内 shuffle 归约后每个线程拿到整行平方和。
 * DSL 版是"一工作项一行"，rows=1 时整行两遍循环只有单 lane 在跑，每次加载
 * 都等满内存延迟。源码与 HIP 共用 ACE_BUILTIN_RMSNORM_SRC。
 * args 布局：rows, dim, eps, x, weight, out
 * -------------------------------------------------------------------------- */
ace_error_t cuda_builtin_rmsnorm_launch(void* dev, ace_dtype_t dtype,
                                        const ace_launch_config_t* cfg,
                                        void** args, int* sizes, int nargs,
                                        void* stream) {
    (void)cfg;
    if (!dev || nargs != 6 || !args || !sizes) return ACE_ERROR_INVALID;
    int rows = *(const int*)args[0];
    int dim = *(const int*)args[1];
    if (rows <= 0 || dim <= 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1010;
    def.name = "ace_llm_rmsnorm";
    def.src = ACE_BUILTIN_RMSNORM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {{(size_t)rows, 1, 1}, {256, 1, 1}, 0};
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* 残差 + RMSNorm 融合（同名覆盖 ace_llm_resid_rmsnorm）。几何同上：
 * 一个 block 一行。args 布局：
 *   rows, dim, eps, a, b, c, weight, out_res, out_norm（c / 输出可传 NULL） */
ace_error_t cuda_builtin_resid_rmsnorm_launch(void* dev, ace_dtype_t dtype,
                                              const ace_launch_config_t* cfg,
                                              void** args, int* sizes, int nargs,
                                              void* stream) {
    (void)cfg;
    if (!dev || nargs != 9 || !args || !sizes) return ACE_ERROR_INVALID;
    int rows = *(const int*)args[0];
    int dim = *(const int*)args[1];
    if (rows <= 0 || dim <= 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1030;
    def.name = "ace_llm_resid_rmsnorm";
    def.src = ACE_BUILTIN_RESID_RMSNORM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {{(size_t)rows, 1, 1}, {256, 1, 1}, 0};
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* MoE decode 快路径（同名覆盖 DSL 版 ace_llm_moe_gu / ace_llm_moe_down）。
 * 源码与 HIP 共用：每 wavefront 处理同一专家的 2 行 gate/up（SwiGLU 就地算），
 * down 每 wavefront 处理一行输出并把 combine 融进累加。 */
static ace_error_t cuda_moe_dec_launch(void* dev, ace_dtype_t dtype,
                                       void** args, int* sizes, int nargs,
                                       void* stream, const char* name,
                                       const char* src, int id, size_t rows,
                                       size_t per_block) {
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = id;
    def.name = name;
    def.src = src;
    def.dtype = (int)dtype;
    def.config = NULL;

    size_t blocks = (rows + per_block - 1) / per_block;
    if (blocks > 1024) blocks = 1024;
    if (blocks < 1) blocks = 1;

    ace_launch_config_t c = {{blocks, 1, 1}, {256, 1, 1}, 0};
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t cuda_builtin_moe_gu_launch(void* dev, ace_dtype_t dtype,
                                       const ace_launch_config_t* cfg,
                                       void** args, int* sizes, int nargs,
                                       void* stream) {
    (void)cfg;
    if (!dev || nargs != 10 || !args || !sizes) return ACE_ERROR_INVALID;
    int Ktop = *(const int*)args[0];
    int H = *(const int*)args[1];
    int I = *(const int*)args[2];
    if (Ktop <= 0 || H <= 0 || I <= 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);
    size_t groups = (size_t)Ktop * (size_t)((I + 1) / 2);
    return cuda_moe_dec_launch(dev, dtype, args, sizes, nargs, stream,
                               "ace_llm_moe_gu", ACE_BUILTIN_MOE_GU_SRC, -1020,
                               groups, 8);
}

ace_error_t cuda_builtin_moe_down_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)cfg;
    if (!dev || nargs != 9 || !args || !sizes) return ACE_ERROR_INVALID;
    int Ktop = *(const int*)args[0];
    int H = *(const int*)args[1];
    int I = *(const int*)args[2];
    if (Ktop <= 0 || H <= 0 || I <= 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);
    return cuda_moe_dec_launch(dev, dtype, args, sizes, nargs, stream,
                               "ace_llm_moe_down", ACE_BUILTIN_MOE_DOWN_SRC, -1021,
                               (size_t)H, 8);
}

/* int8 KV 量化（同名覆盖 DSL 版 ace_llm_kv_quantize），源码与 HIP 共用。 */
ace_error_t cuda_builtin_kvq_launch(void* dev, ace_dtype_t dtype,
                                    const ace_launch_config_t* cfg,
                                    void** args, int* sizes, int nargs,
                                    void* stream) {
    (void)cfg;
    if (!dev || nargs != 9 || !args || !sizes) return ACE_ERROR_INVALID;
    int N = *(const int*)args[0];
    int H = *(const int*)args[1];
    int D = *(const int*)args[2];
    if (N <= 0 || H <= 0 || D <= 0) return ACE_ERROR_INVALID;

    cuCtxSetCurrent(((cuda_device_t*)dev)->context);

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1022;
    def.name = "ace_llm_kv_quantize";
    def.src = ACE_BUILTIN_KVQ_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {{(size_t)N * (size_t)H, 1, 1}, {256, 1, 1}, 0};
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t cuda_builtin_gdn_step_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)cfg;
    if (!dev || nargs != 11 || !args || !sizes) return ACE_ERROR_INVALID;

    int S = *(const int*)args[0];
    int h_v = *(const int*)args[2];
    if (S <= 0 || h_v <= 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

#ifdef ACE_CUDA_STATIC_BUILTIN
    /* 首选：构建期 nvcc 静态编译的 fatbin（无 NVRTC 运行时编译开销）。 */
    CUfunction fn = cuda_static_gdn_func(dev, dtype);
    if (fn) {
        void* kargs[32];
        CUdeviceptr ptrs[32];
        for (int i = 0; i < nargs; i++) {
            if (sizes[i] <= 0) {
                cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
                ptrs[i] = buf ? buf->ptr : 0;
                kargs[i] = &ptrs[i];
            } else {
                kargs[i] = args[i];
            }
        }
        CUresult r = cuLaunchKernel(fn,
            (unsigned int)h_v, (unsigned int)((S + 31) / 32), 1,
            32, 8, 1, 0,
            stream ? (CUstream)stream : CU_STREAM_LEGACY, kargs, NULL);
        if (r != CUDA_SUCCESS) {
            printf("[CUDA] static builtin cuLaunchKernel failed: %d\n", r);
            return ACE_ERROR_LAUNCH;
        }
        if (stream) return ACE_OK;   /* 异步：调用方同步流 */
        return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
    }
#endif

    /* 回退：无 nvcc 构建或非 FP32/FP16/BF16 dtype 时使用后端自有源码走 NVRTC。 */
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1001;                 /* 后端内置源码固定缓存键 */
    def.name = "builtin_gdn_step";
    def.src = CUDA_BUILTIN_GDN_STEP_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = {
        {(size_t)h_v, (size_t)((S + 3) / 4), 1},
        {32, 4, 1},                 /* 4 warps = 4 columns / block, 32 lanes/col */
        0
    };
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 GDN 多 token 扫描（builtin_gdn_scan）
 *
 * 语义等价于按 token 顺序调用 builtin_gdn_step T 次：
 *   q/k 形状 (T,h_k,S)，v/o 形状 (T,h_v,S)，gate/beta 形状 (T,h_v)，
 *   state 形状 (S,h_v,S) 跨 token 共享。
 * CUDA 当前以通用源码落地（每 token 仍读写 state），与 HIP 的
 * S==128 分块内核语义一致；专用分块内核等有 NVIDIA 卡时再补。
 * args 布局：S,h_k,h_v,pair_mode,T,q,k,v,gate,beta,state,o
 * -------------------------------------------------------------------------- */
ace_error_t cuda_builtin_gdn_scan_launch(void* dev, ace_dtype_t dtype,
                                         const ace_launch_config_t* cfg,
                                         void** args, int* sizes, int nargs,
                                         void* stream) {
    (void)cfg;
    if (!dev || nargs != 13 || !args || !sizes) return ACE_ERROR_INVALID;

    int S = *(const int*)args[0];
    int h_v = *(const int*)args[2];
    int T = *(const int*)args[4];
    if (S <= 0 || h_v <= 0 || T <= 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1015;                 /* 与 builtin_gemv(-1002) 区分：模块按 id 缓存 */
    def.name = "builtin_gdn_scan";
    def.src = ACE_BUILTIN_GDN_SCAN_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;

    ace_launch_config_t c = ace_launch_1d((size_t)h_v * (size_t)S, 256);
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置量化 GEMV（builtin_gemv / builtin_gemv_batch）
 *
 * 首选路径：构建期 nvcc 静态编译的 fatbin（与 GDN 相同的嵌入方式），
 * 运行时 cuModuleLoadData + cuLaunchKernel；回退路径：后端自有源码走 NVRTC。
 * 参数 ABI：
 *   builtin_gemv      (T* x, unsigned int* w, float* sc, T* y, int N, int K, int fmt)
 *   builtin_gemv_batch(T* x, unsigned int* w, T* y, int N, int K, int M, int fmt)
 * fmt 为 ace_dtype_t（10=Q8_PACKED，11=Q4_K，12=Q4_0，13=Q8_0，14=Q5_K，15=Q6_K）。
 * ---------------------------------------------------------------------------- */



#ifdef ACE_CUDA_STATIC_BUILTIN
#include "cuda_builtin_gemv_fatbin.h"

typedef struct {
    void* dev;
    CUmodule module;
    CUfunction gemv[3];
    CUfunction batch[3];
    CUfunction bq8[3];      /* v1.25.0：Q8_PACKED 的 small-M batch（带缩放） */
    CUfunction bq8s[3];    /* v1.26.0：同上，SLAB=1024（小 N 用） */
    CUfunction bq80[3];    /* v1.36.0：Q8_0 的 small-M batch（LDS 激活分块） */
    CUfunction kfmt[3][3];  /* [1..2][dtype]：Q5_K / Q6_K 单列专用入口 */
} cuda_static_gemv_t;

#define MAX_CUDA_STATIC_GEMV_DEVS 16
static cuda_static_gemv_t g_cuda_static_gemv[MAX_CUDA_STATIC_GEMV_DEVS];
static int g_cuda_static_gemv_count = 0;

static int cuda_dtype_slot(ace_dtype_t dtype) {
    if (dtype == ACE_DTYPE_FLOAT32) return 0;
    if (dtype == ACE_DTYPE_FLOAT16) return 1;
    if (dtype == ACE_DTYPE_BFLOAT16) return 2;
    return -1;
}

static CUfunction cuda_static_gemv_func(void* dev, ace_dtype_t dtype, int batch, int group) {
    int slot = cuda_dtype_slot(dtype);
    if (slot < 0) return NULL;
    cuda_static_gemv_t* e = NULL;
    for (int i = 0; i < g_cuda_static_gemv_count; i++) {
        if (g_cuda_static_gemv[i].dev == dev) { e = &g_cuda_static_gemv[i]; break; }
    }
    if (!e) {
        if (g_cuda_static_gemv_count >= MAX_CUDA_STATIC_GEMV_DEVS) return NULL;
        e = &g_cuda_static_gemv[g_cuda_static_gemv_count];
        memset(e, 0, sizeof(*e));
        if (cuModuleLoadData(&e->module, g_cuda_builtin_gemv_fatbin) != CUDA_SUCCESS) {
            printf("[CUDA] static builtin GEMV module load failed\n");
            return NULL;
        }
        cuModuleGetFunction(&e->gemv[0], e->module, "builtin_gemv_f32");
        cuModuleGetFunction(&e->gemv[1], e->module, "builtin_gemv_f16");
        cuModuleGetFunction(&e->gemv[2], e->module, "builtin_gemv_bf16");
        cuModuleGetFunction(&e->batch[0], e->module, "builtin_gemv_batch_f32");
        cuModuleGetFunction(&e->batch[1], e->module, "builtin_gemv_batch_f16");
        cuModuleGetFunction(&e->batch[2], e->module, "builtin_gemv_batch_bf16");
        cuModuleGetFunction(&e->bq8[0], e->module, "builtin_gemv_batch_q8_f32");
        cuModuleGetFunction(&e->bq8[1], e->module, "builtin_gemv_batch_q8_f16");
        cuModuleGetFunction(&e->bq8[2], e->module, "builtin_gemv_batch_q8_bf16");
        cuModuleGetFunction(&e->bq8s[0], e->module, "builtin_gemv_batch_q8s_f32");
        cuModuleGetFunction(&e->bq8s[1], e->module, "builtin_gemv_batch_q8s_f16");
        cuModuleGetFunction(&e->bq8s[2], e->module, "builtin_gemv_batch_q8s_bf16");
        cuModuleGetFunction(&e->bq80[0], e->module, "builtin_gemv_batch_q80_f32");
        cuModuleGetFunction(&e->bq80[1], e->module, "builtin_gemv_batch_q80_f16");
        cuModuleGetFunction(&e->bq80[2], e->module, "builtin_gemv_batch_q80_bf16");
        cuModuleGetFunction(&e->kfmt[0][0], e->module, "builtin_gemv_q5k_f32");
        cuModuleGetFunction(&e->kfmt[0][1], e->module, "builtin_gemv_q5k_f16");
        cuModuleGetFunction(&e->kfmt[0][2], e->module, "builtin_gemv_q5k_bf16");
        cuModuleGetFunction(&e->kfmt[1][0], e->module, "builtin_gemv_q6k_f32");
        cuModuleGetFunction(&e->kfmt[1][1], e->module, "builtin_gemv_q6k_f16");
        cuModuleGetFunction(&e->kfmt[1][2], e->module, "builtin_gemv_q6k_bf16");
        e->dev = dev;
        g_cuda_static_gemv_count++;
    }
    if (group == 5) return e->bq80[slot];
    if (group == 4) return e->bq8s[slot];
    if (group == 3) return e->bq8[slot];
    if (batch) return e->batch[slot];
    if (group > 0) return e->kfmt[group - 1][slot];
    return e->gemv[slot];
}
#endif /* ACE_CUDA_STATIC_BUILTIN */

static ace_error_t cuda_static_launch_gemv(CUfunction fn, int N, int K, int fmt,
                                           void** args, int* sizes, int nargs,
                                           int is_batch, void* stream) {
    void* kargs[32];
    CUdeviceptr ptrs[32];
    for (int i = 0; i < nargs; i++) {
        if (sizes[i] <= 0) {
            cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
            ptrs[i] = buf ? buf->ptr : 0;
            kargs[i] = &ptrs[i];
        } else {
            kargs[i] = args[i];
        }
    }
    unsigned int grid;
    if (fmt == (int)ACE_DTYPE_Q8_PACKED || fmt == (int)ACE_DTYPE_Q8_0) {
        /* 每 wavefront 处理 RQ 行（Q8_PACKED 与 Q8_0 共用同一套行数规则），
         * block=256 时 CUDA 8 个 wavefront。两者的内核都是 row group grid-stride。 */
        int rq = ((K & 15) != 0) ? 1 : ((N >= 4096 && (N & 1) == 0) ? 2 : ((N >= 2048 && (N & 1) == 0 && K <= 1024) ? 2 : 1));
        int rows_per_block = (256 / 32) * rq;
        grid = (unsigned int)((N + rows_per_block - 1) / rows_per_block);
        if (grid > 512) grid = 512;   /* 持久块：每 wave grid-stride 多行组 */
    } else if (!is_batch && (fmt == (int)ACE_DTYPE_Q4_K || fmt == (int)ACE_DTYPE_Q5_K ||
                            fmt == (int)ACE_DTYPE_Q6_K)) {
        /* v1.14.0/v1.15.0：K 量化单列快路径每 wavefront 处理 RQ 行（行数规则
         * 与设备端 ace_gemv_kquant_rows_per_wave 一致），内核两条路径都是
         * 行组 grid-stride，grid 限制成持久块即可。 */
        int rq = (K < 1024 || (K & 255) != 0)
                     ? 1
                     : ((N >= 4096 && (N & 3) == 0)
                            ? 4
                            : ((N >= 512 && (N & 1) == 0) ? 2 : 1));
        int rows_per_block = (256 / 32) * rq;
        grid = (unsigned int)((N + rows_per_block - 1) / rows_per_block);
        if (grid > 512) grid = 512;
    } else if (is_batch) {
        /* v1.12.0：small-M batch（LDS 分块 + 4 行/wave，见 ACE_GEMV_BATCH_ROWS）
         * 行组 grid-stride，持久 grid 上限 1024，避免大 N（head）时几万个块。 */
        int rows_per_block = (256 / 32) * 2;
        grid = (unsigned int)((N + rows_per_block - 1) / rows_per_block);
        if (grid > 1024) grid = 1024;
    } else {
        int rows_per_block = (256 / 32) * 2;  /* CUDA wave32：每 block 32 行 */
        grid = (unsigned int)((N + rows_per_block - 1) / rows_per_block);
    }
    CUresult r = cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0,
                                stream ? (CUstream)stream : CU_STREAM_LEGACY,
                                kargs, NULL);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] static builtin GEMV cuLaunchKernel failed: %d\n", r);
        return ACE_ERROR_LAUNCH;
    }
    if (stream) return ACE_OK;   /* 异步：调用方同步流 */
    return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
}

ace_error_t cuda_builtin_gemv_launch(void* dev, ace_dtype_t dtype,
                                     const ace_launch_config_t* cfg,
                                     void** args, int* sizes, int nargs,
                                     void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int N = *(const int*)args[4];
    int K = *(const int*)args[5];
    int fmt = *(const int*)args[6];
    if (N <= 0 || K <= 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

#ifdef ACE_CUDA_STATIC_BUILTIN
    int grp = (fmt == (int)ACE_DTYPE_Q5_K) ? 1 : ((fmt == (int)ACE_DTYPE_Q6_K) ? 2 : 0);
    CUfunction fn = cuda_static_gemv_func(dev, dtype, 0, grp);
    if (fn) return cuda_static_launch_gemv(fn, N, K, fmt, args, sizes, nargs, 0, stream);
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
        /* NVRTC 回退源里的 k_gemv_q8 是每 block 一行（grid=N）；新几何只在
         * 静态 fatbin 快路径使用。 */
        c = (ace_launch_config_t){{(size_t)N, 1, 1}, {256, 1, 1}, 0};
    } else {
        c = (ace_launch_config_t){{(size_t)((N + 15) / 16), 1, 1}, {256, 1, 1}, 0};
    }
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t cuda_builtin_gemv_batch_launch(void* dev, ace_dtype_t dtype,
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

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

    /* Q8_PACKED 要行缩放，走带 sc 的静态入口；其余格式的内核没有 sc，
     * 把参数表压回 7 项后走原路径。 */
    if (fmt == (int)ACE_DTYPE_Q8_PACKED) {
#ifdef ACE_CUDA_STATIC_BUILTIN
        CUfunction fn = cuda_static_gemv_func(dev, dtype, 0, 3);
        if (fn) return cuda_static_launch_gemv(fn, N, K, 0, args, sizes, nargs, 1, stream);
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
        return cuda_builtin_submit(dev, &qdef, &qc, args, sizes, nargs, stream);
    }

    /* v1.36.0：Q8_0 的 small-M batch 走「LDS 激活分块 + lane 协作读权重」几何
     * （见 gemv_quant_device.h 的 ace_gemv_q8_0_batch_lds_body）。条件与 HIP 侧
     * 一致：K%32==0、M<=8、行数够。CUDA 未实测，几何按 HIP 的结论搬过来。 */
    if (fmt == (int)ACE_DTYPE_Q8_0) {
#ifdef ACE_CUDA_STATIC_BUILTIN
        /* block = 256（与 HIP 侧一致；HIP 上按 N 自适应更差，见 hip 侧注释） */
        int th = 256, on = 1;
        {
            const char* e = getenv("ACE_BQ80");
            if (e) on = atoi(e);
            e = getenv("ACE_BQ80_T");
            if (e) th = atoi(e);
        }
        if (on && (K & 31) == 0 && M >= 1 && M <= 8 && N >= 64) {
            if (th < 32) th = 32;
            if (th > 256) th = 256;
            th = (th / 32) * 32;
            CUfunction fn = cuda_static_gemv_func(dev, dtype, 1, 5);
            if (fn) {
                void* kargs[16];
                CUdeviceptr ptrs[16];
                int n = 0;
                for (int i = 0; i < nargs && i < 7; i++) {   /* 新入口没有 fmt */
                    if (sizes[i] <= 0) {
                        cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
                        ptrs[n] = buf ? buf->ptr : 0;
                        kargs[n] = &ptrs[n];
                    } else {
                        kargs[n] = args[i];
                    }
                    n++;
                }
                int ns = (d->sm_count > 0) ? d->sm_count : 60;
                int rpb = (th / 32) * 4;   /* 与 ACE_GEMV_Q80_ROWS 一致 */
                int nblk = (N + rpb - 1) / rpb;
                if (nblk > 4 * ns) nblk = 4 * ns;
                if (nblk < 1) nblk = 1;
                CUresult r = cuLaunchKernel(fn, (unsigned)nblk, 1, 1, (unsigned)th, 1, 1, 0,
                                            stream ? (CUstream)stream : CU_STREAM_LEGACY,
                                            kargs, NULL);
                if (r != CUDA_SUCCESS) return ACE_ERROR_LAUNCH;
                if (stream) return ACE_OK;
                return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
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

#ifdef ACE_CUDA_STATIC_BUILTIN
    CUfunction fn = cuda_static_gemv_func(dev, dtype, 1, 0);
    if (fn) return cuda_static_launch_gemv(fn, N, K, fmt, a7, s7, n7, 1, stream);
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
    return cuda_builtin_submit(dev, &def, &c, a7, s7, n7, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 GQA+int8-KV 注意力（builtin_attention）
 *
 * 首选路径：构建期 nvcc 静态编译的 fatbin（wave 级 KV 并行 + 寄存器 online
 * softmax + 跨 warp 合并）；回退路径：后端自有源码走 NVRTC（一个工作项处理
 * 一个 (m, h)，流式遍历可见 KV）。
 * 参数 ABI：
 *   (int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
 *    T* Q, signed char* Kq, signed char* Vq, float* Ksc, float* Vsc, T* O)
 * ---------------------------------------------------------------------------- */


#ifdef ACE_CUDA_STATIC_BUILTIN
#include "cuda_builtin_attention_fatbin.h"

typedef struct {
    void* dev;
    CUmodule module;
    CUfunction fn[3];
    CUfunction split[3];
    CUfunction combine[3];
    CUfunction flash[3];      /* v1.11.0：融合式 prefill 路径（动态共享内存） */
    CUfunction sel[3];        /* v1.30.0：稀疏选择路径（Qwen4 QSA），一行一 block */
    CUfunction selmh4w2[3];   /* v1.31.0：一个 warp 4 个 head，block 2 warp（gq=8） */
    CUfunction selmh4w3[3];   /* v1.31.0：同上，3 warp（gq=12） */
    int flash_smem_ok;
    CUdeviceptr scratch;
    size_t scratch_bytes;
} cuda_static_attn_t;

/* 融合式路径一个 block 需要的动态共享内存：与 src/attention_flash_device.h 的
 * ACE_FA_SMEM_HALVES 一致（4 个 half 段：Q 128x132、K 32x132、Vt 128x34、P 128x34）。 */
#define CUDA_FA_SMEM_BYTES \
    ((int)((128 * 132 + 32 * 132 + 128 * 34 + 128 * 34) * 2))

#define MAX_CUDA_STATIC_ATTN_DEVS 16
static cuda_static_attn_t g_cuda_static_attn[MAX_CUDA_STATIC_ATTN_DEVS];
static int g_cuda_static_attn_count = 0;

static cuda_static_attn_t* cuda_static_attn_entry(void* dev) {
    for (int i = 0; i < g_cuda_static_attn_count; i++) {
        if (g_cuda_static_attn[i].dev == dev) return &g_cuda_static_attn[i];
    }
    if (g_cuda_static_attn_count >= MAX_CUDA_STATIC_ATTN_DEVS) return NULL;
    cuda_static_attn_t* e = &g_cuda_static_attn[g_cuda_static_attn_count];
    memset(e, 0, sizeof(*e));
    if (cuModuleLoadData(&e->module, g_cuda_builtin_attention_fatbin) != CUDA_SUCCESS) {
        printf("[CUDA] static builtin attention module load failed\n");
        return NULL;
    }
    cuModuleGetFunction(&e->fn[0], e->module, "builtin_attention_f32");
    cuModuleGetFunction(&e->fn[1], e->module, "builtin_attention_f16");
    cuModuleGetFunction(&e->fn[2], e->module, "builtin_attention_bf16");
    cuModuleGetFunction(&e->split[0], e->module, "builtin_attention_split_f32");
    cuModuleGetFunction(&e->split[1], e->module, "builtin_attention_split_f16");
    cuModuleGetFunction(&e->split[2], e->module, "builtin_attention_split_bf16");
    cuModuleGetFunction(&e->combine[0], e->module, "builtin_attention_combine_f32");
    cuModuleGetFunction(&e->combine[1], e->module, "builtin_attention_combine_f16");
    cuModuleGetFunction(&e->combine[2], e->module, "builtin_attention_combine_bf16");
    cuModuleGetFunction(&e->flash[0], e->module, "builtin_attention_flash_f32");
    cuModuleGetFunction(&e->flash[1], e->module, "builtin_attention_flash_f16");
    cuModuleGetFunction(&e->flash[2], e->module, "builtin_attention_flash_bf16");
    cuModuleGetFunction(&e->sel[0], e->module, "builtin_attention_sel_f32");
    cuModuleGetFunction(&e->sel[1], e->module, "builtin_attention_sel_f16");
    cuModuleGetFunction(&e->sel[2], e->module, "builtin_attention_sel_bf16");
    cuModuleGetFunction(&e->selmh4w2[0], e->module, "builtin_attention_sel_mh4w2_f32");
    cuModuleGetFunction(&e->selmh4w2[1], e->module, "builtin_attention_sel_mh4w2_f16");
    cuModuleGetFunction(&e->selmh4w2[2], e->module, "builtin_attention_sel_mh4w2_bf16");
    cuModuleGetFunction(&e->selmh4w3[0], e->module, "builtin_attention_sel_mh4w3_f32");
    cuModuleGetFunction(&e->selmh4w3[1], e->module, "builtin_attention_sel_mh4w3_f16");
    cuModuleGetFunction(&e->selmh4w3[2], e->module, "builtin_attention_sel_mh4w3_bf16");
    /* 放开动态共享内存上限（sm_86 默认 48 KB，这里要约 58 KB）。 */
    e->flash_smem_ok = 0;
    if (e->flash[0] || e->flash[1] || e->flash[2]) {
        int all_ok = 1;
        for (int i = 0; i < 3; i++) {
            if (!e->flash[i]) continue;
            if (cuFuncSetAttribute(e->flash[i],
                                   CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                   CUDA_FA_SMEM_BYTES) != CUDA_SUCCESS) {
                all_ok = 0;
            }
        }
        e->flash_smem_ok = all_ok;
        if (!all_ok) {
            printf("[CUDA] attention flash dynamic shared memory %d B not allowed\n",
                   CUDA_FA_SMEM_BYTES);
        }
    }
    e->dev = dev;
    g_cuda_static_attn_count++;
    return e;
}
#endif /* ACE_CUDA_STATIC_BUILTIN */

/* decode 低并行度时按 KV 切分：M*H < 64 且 N >= 256，每片约 256 token，
 * 最多 16 片（填满 GPU 同时控制 scratch 大小与 combine 开销）。 */
static int cuda_attn_split_count(int M, int N, int H) {
    if (M * H >= 64 || N < 256) return 1;
    int ns = (N + 255) / 256;
    if (ns > 16) ns = 16;
    if (ns < 1) ns = 1;
    return ns;
}

/* prefill 的 KV 分片数（与 HIP 一致）：每片约 384 token，最多 16 片。 */
static int cuda_attn_flash_split(int N) {
    int ns = (N + 383) / 384;
    if (ns < 1) ns = 1;
    if (ns > 16) ns = 16;
    return ns;
}

ace_error_t cuda_builtin_attention_launch(void* dev, ace_dtype_t dtype,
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

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

#ifdef ACE_CUDA_STATIC_BUILTIN
    int slot = cuda_dtype_slot(dtype);
    cuda_static_attn_t* e = (slot >= 0) ? cuda_static_attn_entry(dev) : NULL;
    if (e && e->fn[slot]) {
        CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
        /* ---- 融合式（flash）prefill 路径（v1.11.0，与 HIP 对齐）----
         * 一个 block 负责 32 token × 最多 4 个 q head × 1 个 KV head，KV 按
         * nsplit 分片写部分状态，末尾用 combine 合并。D<=128 / M>=16。
         * 之前 CUDA 没有这条路径，prefill 只能退回"一个工作项一个 (m, h)"
         * 的朴素实现（A3000 上 M=128 N=2048 要 5.2 ms，HIP 只要 0.29 ms）。 */
        const char* flashe = getenv("ACE_ATTN_FLASH");
        int flash_on = !(flashe && flashe[0] == '0');
        if (flash_on && D <= 128 && M >= 16 && e->flash[slot] && e->flash_smem_ok) {
            CUdeviceptr pQ = ((cuda_buffer_t*)args[8]) ? ((cuda_buffer_t*)args[8])->ptr : 0;
            CUdeviceptr pKq = ((cuda_buffer_t*)args[9]) ? ((cuda_buffer_t*)args[9])->ptr : 0;
            CUdeviceptr pVq = ((cuda_buffer_t*)args[10]) ? ((cuda_buffer_t*)args[10])->ptr : 0;
            CUdeviceptr pKs = ((cuda_buffer_t*)args[11]) ? ((cuda_buffer_t*)args[11])->ptr : 0;
            CUdeviceptr pVs = ((cuda_buffer_t*)args[12]) ? ((cuda_buffer_t*)args[12])->ptr : 0;
            CUdeviceptr pO = ((cuda_buffer_t*)args[13]) ? ((cuda_buffer_t*)args[13])->ptr : 0;
            int gq = H / Hkv;
            int ngroups = (gq + 3) / 4;
            int mtiles = (M + 31) / 32;
            const char* nse = getenv("ACE_ATTN_FLASH_NS");
            int nsplit = nse ? atoi(nse) : cuda_attn_flash_split(N);
            if (nsplit < 1) nsplit = 1;
            if (nsplit > 32) nsplit = 32;
            size_t need = (size_t)nsplit * (size_t)M * (size_t)H *
                          (size_t)(D + 2) * sizeof(float);
            if (pQ && pKq && pVq && pKs && pVs && pO) {
                if (e->scratch_bytes < need) {
                    if (e->scratch) cuMemFree(e->scratch);
                    e->scratch = 0;
                    e->scratch_bytes = 0;
                    if (cuMemAlloc(&e->scratch, need) == CUDA_SUCCESS)
                        e->scratch_bytes = need;
                }
                if (e->scratch) {
                    float sc = *(const float*)args[5];
                    int kcausal = *(const int*)args[6];
                    int kwinsz = *(const int*)args[7];
                    int fM = M, fN = N, fH = H, fHkv = Hkv, fD = D;
                    CUdeviceptr pScr = e->scratch;
                    int fns = nsplit;
                    void* fargs[15] = {&fM, &fN, &fH, &fHkv, &fD, &sc,
                                       &kcausal, &kwinsz, &pQ, &pKq, &pVq,
                                       &pKs, &pVs, &pScr, &fns};
                    CUresult r = cuLaunchKernel(e->flash[slot],
                        (unsigned)(mtiles * Hkv * ngroups), (unsigned)nsplit, 1,
                        512, 1, 1, (unsigned)CUDA_FA_SMEM_BYTES, s, fargs, NULL);
                    if (r == CUDA_SUCCESS) {
                        int cM = M, cH = H, cD = D, cns = nsplit;
                        void* cargs[6] = {&cM, &cH, &cD, &cns, &pScr, &pO};
                        r = cuLaunchKernel(e->combine[slot],
                            (unsigned)(M * H), 1, 1, 128, 1, 1, 0, s, cargs, NULL);
                    }
                    if (r != CUDA_SUCCESS) {
                        printf("[CUDA] builtin attention flash launch failed: %d\n", (int)r);
                        return ACE_ERROR_LAUNCH;
                    }
                    if (stream) return ACE_OK;
                    return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK
                                                              : ACE_ERROR_LAUNCH;
                }
            }
        }
        int nsplit = cuda_attn_split_count(M, N, H);
        if (nsplit > 1 && e->split[slot] && e->combine[slot]) {
            size_t need = (size_t)nsplit * (size_t)M * (size_t)H *
                          (size_t)(D + 2) * sizeof(float);
            if (e->scratch_bytes < need) {
                if (e->scratch) cuMemFree(e->scratch);
                e->scratch = 0;
                e->scratch_bytes = 0;
                if (cuMemAlloc(&e->scratch, need) != CUDA_SUCCESS) {
                    printf("[CUDA] attention scratch alloc failed, fallback single-pass\n");
                    nsplit = 1;
                } else {
                    e->scratch_bytes = need;
                }
            }
        } else {
            nsplit = 1;
        }

        void* kargs[32];
        CUdeviceptr ptrs[32];
        for (int i = 0; i < nargs; i++) {
            if (sizes[i] <= 0) {
                cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
                ptrs[i] = buf ? buf->ptr : 0;
                kargs[i] = &ptrs[i];
            } else {
                kargs[i] = args[i];
            }
        }

        if (nsplit > 1) {
            CUdeviceptr scratch = e->scratch;
            /* split 内核参数：前 13 个与原 ABI 相同（到 Vsc），随后 scratch、nsplit */
            kargs[13] = &scratch;         /* float* scratch（替换 O） */
            kargs[14] = &nsplit;          /* int nsplit */
            CUresult r = cuLaunchKernel(e->split[slot],
                (unsigned int)(M * H), (unsigned int)nsplit, 1,
                1024, 1, 1, 0, s, kargs, NULL);
            if (r != CUDA_SUCCESS) {
                printf("[CUDA] static builtin attention split launch failed: %d\n", r);
                return ACE_ERROR_LAUNCH;
            }
            int cM = M, cH = H, cD = D, cns = nsplit;
            CUdeviceptr o_ptr = ptrs[13];
            void* cargs[6] = {&cM, &cH, &cD, &cns, &scratch, &o_ptr};
            /* combine 是一线程一维：D>128（Qwen4 head_dim=256）时必须给够
             * 线程，否则 128..D-1 维不会被写回（v1.11.0 修复）。 */
            unsigned cbd = (D > 128) ? 256u : 128u;
            r = cuLaunchKernel(e->combine[slot],
                (unsigned int)(M * H), 1, 1,
                cbd, 1, 1, 0, s, cargs, NULL);
            if (r != CUDA_SUCCESS) {
                printf("[CUDA] static builtin attention combine launch failed: %d\n", r);
                return ACE_ERROR_LAUNCH;
            }
            if (stream) return ACE_OK;
            return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
        }

        CUresult r = cuLaunchKernel(e->fn[slot],
            (unsigned int)(M * H), 1, 1,
            1024, 1, 1, 0, s, kargs, NULL);
        if (r != CUDA_SUCCESS) {
            printf("[CUDA] static builtin attention cuLaunchKernel failed: %d\n", r);
            return ACE_ERROR_LAUNCH;
        }
        if (stream) return ACE_OK;   /* 异步：调用方同步流 */
        return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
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
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置稀疏注意力（builtin_attention_sel，v1.30.0，与 HIP 同 ABI）
 *
 * 参数 ABI（17）：
 *   (int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
 *    T* Q, signed char* Kq, signed char* Vq, float* Ksc, float* Vsc,
 *    int* cells, int* ncells, int sel_stride, T* O)
 * cells 形状 [M, sel_stride]，升序绝对位置；ncells[m] < 0 表示这一行不稀疏。
 * 内核 18 参（末位换成 scratch / nsplit），分片状态由 combine 合并。
 * ---------------------------------------------------------------------------- */
ace_error_t cuda_builtin_attention_sel_launch(void* dev, ace_dtype_t dtype,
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

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

#ifdef ACE_CUDA_STATIC_BUILTIN
    int slot = cuda_dtype_slot(dtype);
    cuda_static_attn_t* e = (slot >= 0) ? cuda_static_attn_entry(dev) : NULL;
    int gq = H / Hkv;
    long bdim = (long)gq * 32L;   /* CUDA warp 恒 32 */
    /* v1.31.0：优先「一个 warp 管 4 个 head + LDS tile 预取」的版本（与 HIP 同一
     * 份模板）。NW = gq/4 必须是编译期常量，只实例化 gq=8/12 两档。 */
    int nh = 0;
    int wpb = 1;
    CUfunction sfn = e ? e->sel[slot] : NULL;
    if (e && slot >= 0 && (D % 16) == 0) {
        const char* mhe = getenv("ACE_ATTN_SEL_MH");
        int mh_on = !(mhe && mhe[0] == '0');
        /* 与 HIP 同一套形状选择（依据 HIP 上的实测）。 */
        int prefer_mh = (gq >= 12) || (M < 16);
        if (mh_on && prefer_mh && gq == 8 && e->selmh4w2[slot]) {
            sfn = e->selmh4w2[slot];
            nh = 4;
            wpb = 2;
            bdim = 64L;
        } else if (mh_on && prefer_mh && gq == 12 && e->selmh4w3[slot]) {
            sfn = e->selmh4w3[slot];
            nh = 4;
            wpb = 3;
            bdim = 96L;
        }
    }
    if (e && sfn && e->combine[slot] && gq >= 2 && (D % 16) == 0 &&
        bdim >= 32 && bdim <= 1024) {
        CUdeviceptr pQ = ((cuda_buffer_t*)args[8]) ? ((cuda_buffer_t*)args[8])->ptr : 0;
        CUdeviceptr pKq = ((cuda_buffer_t*)args[9]) ? ((cuda_buffer_t*)args[9])->ptr : 0;
        CUdeviceptr pVq = ((cuda_buffer_t*)args[10]) ? ((cuda_buffer_t*)args[10])->ptr : 0;
        CUdeviceptr pKs = ((cuda_buffer_t*)args[11]) ? ((cuda_buffer_t*)args[11])->ptr : 0;
        CUdeviceptr pVs = ((cuda_buffer_t*)args[12]) ? ((cuda_buffer_t*)args[12])->ptr : 0;
        CUdeviceptr pCells = ((cuda_buffer_t*)args[13]) ? ((cuda_buffer_t*)args[13])->ptr : 0;
        CUdeviceptr pNc = ((cuda_buffer_t*)args[14]) ? ((cuda_buffer_t*)args[14])->ptr : 0;
        CUdeviceptr pO = ((cuda_buffer_t*)args[16]) ? ((cuda_buffer_t*)args[16])->ptr : 0;
        if (pQ && pKq && pVq && pKs && pVs && pCells && pNc && pO) {
            int kcausal = *(const int*)args[6];
            int kwinsz = *(const int*)args[7];
            float sc = *(const float*)args[5];
            /* 分片数口径与 HIP 一致：prefill 用 1 片，decode 按可见长度。 */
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
                    /* 多 head 版每 block 只有 wpb 个 warp，按 480 warp 目标反推
                     * 分片数，每片至少 32 个位置。 */
                    int want = 480 / (Hkv * wpb);
                    if (want < 1) want = 1;
                    int cap = vis / 32;
                    if (cap < 1) cap = 1;
                    nsplit = (want < cap) ? want : cap;
                } else {
                    /* 每片至少 64 个可见位置，最多 20 片（与 gqa 路径同量级）。 */
                    int cap = vis / 64;
                    if (cap < 1) cap = 1;
                    nsplit = (cap < 20) ? cap : 20;
                }
            }
            if (nsplit < 1) nsplit = 1;
            if (nsplit > 64) nsplit = 64;
            size_t need = (size_t)nsplit * (size_t)M * (size_t)H *
                          (size_t)(D + 2) * sizeof(float);
            if (e->scratch_bytes < need) {
                if (e->scratch) cuMemFree(e->scratch);
                e->scratch = 0;
                e->scratch_bytes = 0;
                if (cuMemAlloc(&e->scratch, need) == CUDA_SUCCESS)
                    e->scratch_bytes = need;
            }
            if (e->scratch) {
                CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
                int fM = M, fN = N, fH = H, fHkv = Hkv, fD = D, fst = sel_stride;
                CUdeviceptr pScr = e->scratch;
                int fns = nsplit;
                void* fargs[18] = {&fM, &fN, &fH, &fHkv, &fD, &sc,
                                   &kcausal, &kwinsz, &pQ, &pKq, &pVq,
                                   &pKs, &pVs, &pCells, &pNc, &fst,
                                   &pScr, &fns};
                CUresult r = cuLaunchKernel(sfn,
                    (unsigned)Hkv, (unsigned)nsplit, (unsigned)M,
                    (unsigned)bdim, 1, 1, 0, s, fargs, NULL);
                if (r == CUDA_SUCCESS) {
                    int cM = M, cH = H, cD = D, cns = nsplit;
                    void* cargs[6] = {&cM, &cH, &cD, &cns, &pScr, &pO};
                    unsigned cbd = (D > 128) ? 256u : 128u;
                    r = cuLaunchKernel(e->combine[slot],
                        (unsigned)(M * H), 1, 1, cbd, 1, 1, 0, s, cargs, NULL);
                }
                if (r != CUDA_SUCCESS) {
                    printf("[CUDA] builtin attention sel launch failed: %d\n", (int)r);
                    return ACE_ERROR_LAUNCH;
                }
                if (stream) return ACE_OK;
                return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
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
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * QSA indexer（builtin_qsa_block_score / builtin_qsa_block_topk，v1.32.0，
 * 与 HIP 同 ABI、同一份设备端模板 src/qsa_select_device.h）
 *
 * 两个内核都只处理 FP32（indexer key 在 Strata 里就是 FP32），与 dtype 无关。
 * 首选构建期 nvcc 静态编译的 fatbin；没有 nvcc 时回退 NVRTC 源码
 * （ACE_BUILTIN_QSA_SCORE_SRC / ACE_BUILTIN_QSA_TOPK_SRC）。
 * ---------------------------------------------------------------------------- */
#ifdef ACE_CUDA_STATIC_BUILTIN
#include "cuda_builtin_qsa_fatbin.h"

typedef struct {
    void* dev;
    CUmodule module;
    CUfunction score, score_tile, topk, topk_wide, topk_c8, topk_c16;
} cuda_static_qsa_t;

#define MAX_CUDA_STATIC_QSA_DEVS 16
static cuda_static_qsa_t g_cuda_static_qsa[MAX_CUDA_STATIC_QSA_DEVS];
static int g_cuda_static_qsa_count = 0;

static cuda_static_qsa_t* cuda_static_qsa_entry(void* dev) {
    for (int i = 0; i < g_cuda_static_qsa_count; i++) {
        if (g_cuda_static_qsa[i].dev == dev) return &g_cuda_static_qsa[i];
    }
    if (g_cuda_static_qsa_count >= MAX_CUDA_STATIC_QSA_DEVS) return NULL;
    cuda_static_qsa_t* e = &g_cuda_static_qsa[g_cuda_static_qsa_count];
    memset(e, 0, sizeof(*e));
    if (cuModuleLoadData(&e->module, g_cuda_builtin_qsa_fatbin) != CUDA_SUCCESS) {
        printf("[CUDA] static builtin QSA module load failed\n");
        return NULL;
    }
    cuModuleGetFunction(&e->score, e->module, "builtin_qsa_block_score");
    cuModuleGetFunction(&e->score_tile, e->module, "builtin_qsa_block_score_tile");
    cuModuleGetFunction(&e->topk, e->module, "builtin_qsa_block_topk");
    cuModuleGetFunction(&e->topk_wide, e->module, "builtin_qsa_block_topk_wide");
    cuModuleGetFunction(&e->topk_c8, e->module, "builtin_qsa_block_topk_c8");
    cuModuleGetFunction(&e->topk_c16, e->module, "builtin_qsa_block_topk_c16");
    if (!e->score || !e->topk) {
        printf("[CUDA] static builtin QSA function lookup failed\n");
        return NULL;
    }
    e->dev = dev;
    g_cuda_static_qsa_count++;
    return e;
}
#endif /* ACE_CUDA_STATIC_BUILTIN */

/* args: (int M, int nblk, int Hq, int D, float* Q, float* K, float* S, int sstride) */
ace_error_t cuda_builtin_qsa_block_score_launch(void* dev, ace_dtype_t dtype,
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

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

    /* 并行度：一条 query 一个 grid.y，grid.x 把 block 范围切开（与 HIP 同一
     * 规则：至少 240 个 workgroup，每个 workgroup 至少 8 个 block）。 */
    int nchunk = (240 + M - 1) / M;
    if (nchunk < 1) nchunk = 1;
    int maxc = nblk / 8;
    if (maxc < 1) maxc = 1;
    if (nchunk > maxc) nchunk = maxc;

#ifdef ACE_CUDA_STATIC_BUILTIN
    cuda_static_qsa_t* e = cuda_static_qsa_entry(dev);
    if (e && e->score) {
        /* 与 HIP 同一规则：Hq=4、D=128 走分块版（4 个 lane 一组持一条 query，
         * 每 lane 4 个 head × 32 维，K[b] 一次读下来给 4 个 head 共用）。
         * 32 组按「QG 条 query × BG 个块」铺：M≥32 取 QG=32/BG=1，
         * decode 取 QG=1/BG=32（同一 wave 里 32 个块在飞）。 */
        CUdeviceptr pQ = ((cuda_buffer_t*)args[4]) ? ((cuda_buffer_t*)args[4])->ptr : 0;
        CUdeviceptr pK = ((cuda_buffer_t*)args[5]) ? ((cuda_buffer_t*)args[5])->ptr : 0;
        CUdeviceptr pS = ((cuda_buffer_t*)args[6]) ? ((cuda_buffer_t*)args[6])->ptr : 0;
        if (e->score_tile && Hq == 4 && D == 128 && pQ && pK && pS) {
            int qg = 1;
            while (qg * 2 <= M && qg * 2 <= 32) qg *= 2;
            int bg = 32 / qg;
            int ny = (M + qg - 1) / qg;
            int tgt = (qg >= 32) ? 480 : 240;
            int nc = (tgt + ny - 1) / ny;
            if (nc < 1) nc = 1;
            int mx = nblk / (2 * bg);
            if (mx < 1) mx = 1;
            if (nc > mx) nc = mx;
            int fM = M, fN = nblk, fHq = Hq, fD = D, fSt = sstride;
            int fQG = qg, fBG = bg;
            void* fargs[10] = {&fM, &fN, &fHq, &fD, &pQ, &pK, &pS, &fSt,
                               &fQG, &fBG};
            CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
            CUresult r = cuLaunchKernel(e->score_tile,
                (unsigned)nc, (unsigned)ny, 1,
                128u, 1, 1, 0, s, fargs, NULL);
            if (r == CUDA_SUCCESS) {
                return stream ? ACE_OK
                              : (cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK
                                                                    : ACE_ERROR_LAUNCH);
            }
            printf("[CUDA] builtin qsa score tile launch failed: %d\n", (int)r);
        }
        if (pQ && pK && pS) {
            const unsigned nw = 4;        /* 一个 block 4 个 warp */
            int fM = M, fN = nblk, fHq = Hq, fD = D, fSt = sstride;
            void* fargs[8] = {&fM, &fN, &fHq, &fD, &pQ, &pK, &pS, &fSt};
            CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
            CUresult r = cuLaunchKernel(e->score,
                (unsigned)nchunk, (unsigned)M, 1,
                nw * 32u, 1, 1, 0, s, fargs, NULL);
            if (r != CUDA_SUCCESS) {
                printf("[CUDA] builtin qsa score launch failed: %d\n", (int)r);
                return ACE_ERROR_LAUNCH;
            }
            return stream ? ACE_OK
                          : (cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK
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
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* args: (int M, int N, int block, int top_k, int nblk, int sstride,
 *        float* S, int* cells, int* ncells, int sel_stride) */
ace_error_t cuda_builtin_qsa_block_topk_launch(void* dev, ace_dtype_t dtype,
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

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);

#ifdef ACE_CUDA_STATIC_BUILTIN
    cuda_static_qsa_t* e = cuda_static_qsa_entry(dev);
    if (e && e->topk) {
        CUdeviceptr pS = ((cuda_buffer_t*)args[6]) ? ((cuda_buffer_t*)args[6])->ptr : 0;
        CUdeviceptr pC = ((cuda_buffer_t*)args[7]) ? ((cuda_buffer_t*)args[7])->ptr : 0;
        CUdeviceptr pNc = ((cuda_buffer_t*)args[8]) ? ((cuda_buffer_t*)args[8])->ptr : 0;
        if (pS && pC) {
            /* decode：整行只有一个 workgroup，用 1024 线程版；nbid 能整体放进
             * 每线程寄存器时用键缓存版。prefill 用 256 线程版保持占用率
             * （与 HIP 同一规则）。 */
            CUfunction fn = e->topk;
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
            CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
            CUresult r = cuLaunchKernel(fn,
                (unsigned)M, 1, 1, bdim, 1, 1, 0, s, fargs, NULL);
            if (r != CUDA_SUCCESS) {
                printf("[CUDA] builtin qsa topk launch failed: %d\n", (int)r);
                return ACE_ERROR_LAUNCH;
            }
            return stream ? ACE_OK
                          : (cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK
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
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* ----------------------------------------------------------------------------
 * 内置 MoE 路由 top-k softmax（builtin_topk_softmax）
 *
 * 参数 ABI：(int T, int E, int K, int normalize, float* logits, int* idx, float* weights)
 * 首选构建期 nvcc 静态编译 fatbin（一 block 一 token，block=128，块内归约 +
 * K 轮 argmax）；回退 NVRTC 源码为一工作项一 token 的串行实现。
 * ---------------------------------------------------------------------------- */


static const char* CUDA_BUILTIN_MOE_GEMM_SRC =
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

#ifdef ACE_CUDA_STATIC_BUILTIN
#include "cuda_builtin_moe_fatbin.h"

typedef struct {
    void* dev;
    CUmodule module;
    CUfunction topk;
    CUfunction route;
    CUfunction tile_alloc;
    CUfunction gather[3];
    CUfunction combine[3];
    CUfunction gemm[3];
    CUfunction moe_gemm[3];
    CUfunction moe_gemm_dec[3];   /* v1.10.0 MoE decode 快路径 */
    CUfunction moe_gemm_dec2[3];  /* v1.11.0 整 wave 一列 + LDS 量化 */
} cuda_static_moe_t;

#define MAX_CUDA_STATIC_MOE_DEVS 16
static cuda_static_moe_t g_cuda_static_moe[MAX_CUDA_STATIC_MOE_DEVS];
static int g_cuda_static_moe_count = 0;

static cuda_static_moe_t* cuda_static_moe_entry(void* dev) {
    for (int i = 0; i < g_cuda_static_moe_count; i++) {
        if (g_cuda_static_moe[i].dev == dev) return &g_cuda_static_moe[i];
    }
    if (g_cuda_static_moe_count >= MAX_CUDA_STATIC_MOE_DEVS) return NULL;
    cuda_static_moe_t* e = &g_cuda_static_moe[g_cuda_static_moe_count];
    memset(e, 0, sizeof(*e));
    if (cuModuleLoadData(&e->module, g_cuda_builtin_moe_fatbin) != CUDA_SUCCESS) {
        printf("[CUDA] static builtin MoE module load failed\n");
        return NULL;
    }
    cuModuleGetFunction(&e->topk, e->module, "builtin_topk_softmax");
    cuModuleGetFunction(&e->route, e->module, "builtin_moe_route");
    cuModuleGetFunction(&e->tile_alloc, e->module, "builtin_moe_tile_alloc");
    cuModuleGetFunction(&e->gather[0], e->module, "builtin_moe_gather_f32");
    cuModuleGetFunction(&e->gather[1], e->module, "builtin_moe_gather_f16");
    cuModuleGetFunction(&e->gather[2], e->module, "builtin_moe_gather_bf16");
    cuModuleGetFunction(&e->combine[0], e->module, "builtin_moe_combine_f32");
    cuModuleGetFunction(&e->combine[1], e->module, "builtin_moe_combine_f16");
    cuModuleGetFunction(&e->combine[2], e->module, "builtin_moe_combine_bf16");
    cuModuleGetFunction(&e->gemm[0], e->module, "builtin_gemm_f32");
    cuModuleGetFunction(&e->gemm[1], e->module, "builtin_gemm_f16");
    cuModuleGetFunction(&e->gemm[2], e->module, "builtin_gemm_bf16");
    cuModuleGetFunction(&e->moe_gemm[0], e->module, "builtin_moe_gemm_f32");
    cuModuleGetFunction(&e->moe_gemm[1], e->module, "builtin_moe_gemm_f16");
    cuModuleGetFunction(&e->moe_gemm[2], e->module, "builtin_moe_gemm_bf16");
    cuModuleGetFunction(&e->moe_gemm_dec[0], e->module, "builtin_moe_gemm_dec_f32");
    cuModuleGetFunction(&e->moe_gemm_dec[1], e->module, "builtin_moe_gemm_dec_f16");
    cuModuleGetFunction(&e->moe_gemm_dec[2], e->module, "builtin_moe_gemm_dec_bf16");
    cuModuleGetFunction(&e->moe_gemm_dec2[0], e->module, "builtin_moe_gemm_dec2_f32");
    cuModuleGetFunction(&e->moe_gemm_dec2[1], e->module, "builtin_moe_gemm_dec2_f16");
    cuModuleGetFunction(&e->moe_gemm_dec2[2], e->module, "builtin_moe_gemm_dec2_bf16");
    e->dev = dev;
    g_cuda_static_moe_count++;
    return e;
}

/* v1.10.0：MoE decode 形态判定（与 moe_device.h 的 ace_moe_decode_mode 同式）。
 * cap 是 tile 容量上界，总行数上界 = (cap - E) * TM；每专家平均 <= 2 行时
 * 用 lane 分块的 decode 内核。ACE_MOE_DECODE=0/1 可强制关闭/开启。 */
static int cuda_moe_decode_pick(int E, int TM, int cap) {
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

/* 静态 MoE/GEMM 内核统一启动：组装参数、按 stream 同步或异步。 */
static ace_error_t cuda_static_launch_moe(CUfunction fn, unsigned gx, unsigned gy,
                                          unsigned bx, void** args, int* sizes,
                                          int nargs, void* stream, const char* tag,
                                          unsigned shmem) {
    void* kargs[32];
    CUdeviceptr ptrs[32];
    for (int i = 0; i < nargs; i++) {
        if (sizes[i] <= 0) {
            cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
            ptrs[i] = buf ? buf->ptr : 0;
            kargs[i] = &ptrs[i];
        } else {
            kargs[i] = args[i];
        }
    }
    CUresult r = cuLaunchKernel(fn, gx, gy, 1, bx, 1, 1, (unsigned)shmem,
                                stream ? (CUstream)stream : CU_STREAM_LEGACY,
                                kargs, NULL);
    if (r != CUDA_SUCCESS) {
        printf("[CUDA] static builtin %s cuLaunchKernel failed: %d\n", tag, r);
        return ACE_ERROR_LAUNCH;
    }
    if (stream) return ACE_OK;
    return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
}
#endif /* ACE_CUDA_STATIC_BUILTIN */

ace_error_t cuda_builtin_topk_softmax_launch(void* dev, ace_dtype_t dtype,
                                             const ace_launch_config_t* cfg,
                                             void** args, int* sizes, int nargs,
                                             void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int E = *(const int*)args[1];
    int K = *(const int*)args[2];
    if (T <= 0 || E <= 0 || K <= 0 || K > E) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);
#ifdef ACE_CUDA_STATIC_BUILTIN
    cuda_static_moe_t* me = cuda_static_moe_entry(dev);
    CUfunction fn = me ? me->topk : NULL;
    if (fn) {
        void* kargs[16];
        CUdeviceptr ptrs[16];
        for (int i = 0; i < nargs; i++) {
            if (sizes[i] <= 0) {
                cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
                ptrs[i] = buf ? buf->ptr : 0;
                kargs[i] = &ptrs[i];
            } else {
                kargs[i] = args[i];
            }
        }
        CUresult r = cuLaunchKernel(fn,
            (unsigned int)T, 1, 1,
            128, 1, 1, 0,
            stream ? (CUstream)stream : CU_STREAM_LEGACY, kargs, NULL);
        if (r != CUDA_SUCCESS) {
            printf("[CUDA] static builtin topk_softmax cuLaunchKernel failed: %d\n", r);
            return ACE_ERROR_LAUNCH;
        }
        if (stream) return ACE_OK;   /* 异步：调用方同步流 */
        return cuCtxSynchronize() == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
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
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

/* GEMV + top-K softmax 融合（v1.39.0）：CUDA 端以等价的两步实现
 * （Q8_PACKED GEMV + top-k），语义与 HIP 的融合内核一致。 */
ace_error_t cuda_builtin_gemv_topk_launch(void* dev, ace_dtype_t dtype,
                                          const ace_launch_config_t* cfg,
                                          void** args, int* sizes, int nargs,
                                          void* stream) {
    if (!dev || nargs != 10 || !args || !sizes) return ACE_ERROR_INVALID;
    int fmt = (int)ACE_DTYPE_Q8_PACKED;
    void* g[7] = {args[0], args[1], args[2], args[3], args[4], args[5], &fmt};
    int gs[7] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int)};
    ace_error_t rc = cuda_builtin_gemv_launch(dev, dtype, cfg, g, gs, 7, stream);
    if (rc != ACE_OK) return rc;
    int T = 1;
    void* t[7] = {&T, args[4], args[6], args[7], args[3], args[8], args[9]};
    int ts[7] = {(int)sizeof(int), (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                 0, 0, 0};
    return cuda_builtin_topk_softmax_launch(dev, dtype, cfg, t, ts, 7, stream);
}

/* ----------------------------------------------------------------------------
 * MoE 路由重排 / 专家 tile 分配 / gather / combine 与 INT8 GEMM
 *
 * 参数 ABI：
 *   builtin_moe_route     (int T, int K, int E, int* idx, int* offsets, int* slot_map)
 *   builtin_moe_tile_alloc(int E, int TM, int* offsets, int* tile_expert,
 *                          int* tile_row0, int* num_tiles)
 *   builtin_moe_gather    (int T, int K, int D, T* x, int* slot_map, float* weights,
 *                          T* sorted_x, float* sorted_weights)
 *   builtin_moe_combine   (int T, int K, int D, T* sorted_y, int* slot_map,
 *                          float* weights, T* out)
 *   builtin_gemm          (int M, int N, int K, int fmt, int afmt,
 *                          T* x, signed char* xq, float* xsc,
 *                          unsigned int* w, float* sc, T* y)
 * 首选构建期静态 fatbin，回退 NVRTC 源码；全部支持 stream 异步语义。
 * ---------------------------------------------------------------------------- */

static const char* CUDA_BUILTIN_MOE_ROUTE_SRC =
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

static const char* CUDA_BUILTIN_MOE_TILE_ALLOC_SRC =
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

static const char* CUDA_BUILTIN_MOE_GATHER_SRC =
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


static const char* CUDA_BUILTIN_GEMM_SRC =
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

ace_error_t cuda_builtin_moe_route_launch(void* dev, ace_dtype_t dtype,
                                          const ace_launch_config_t* cfg,
                                          void** args, int* sizes, int nargs,
                                          void* stream) {
    (void)cfg; (void)dtype;
    if (!dev || nargs != 6 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int E = *(const int*)args[2];
    if (T <= 0 || K <= 0 || E <= 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);
#ifdef ACE_CUDA_STATIC_BUILTIN
    cuda_static_moe_t* me = cuda_static_moe_entry(dev);
    if (me && me->route) {
        return cuda_static_launch_moe(me->route, 1, 1, 128, args, sizes, nargs,
                                      stream, "moe_route", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1006;
    def.name = "builtin_moe_route";
    def.src = CUDA_BUILTIN_MOE_ROUTE_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d(1, 1);
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t cuda_builtin_moe_tile_alloc_launch(void* dev, ace_dtype_t dtype,
                                               const ace_launch_config_t* cfg,
                                               void** args, int* sizes, int nargs,
                                               void* stream) {
    (void)cfg; (void)dtype;
    if (!dev || nargs != 6 || !args || !sizes) return ACE_ERROR_INVALID;
    int E = *(const int*)args[0];
    int TM = *(const int*)args[1];
    if (E <= 0 || TM <= 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);
#ifdef ACE_CUDA_STATIC_BUILTIN
    cuda_static_moe_t* me = cuda_static_moe_entry(dev);
    if (me && me->tile_alloc) {
        return cuda_static_launch_moe(me->tile_alloc, 1, 1, 1, args, sizes, nargs,
                                      stream, "moe_tile_alloc", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1007;
    def.name = "builtin_moe_tile_alloc";
    def.src = CUDA_BUILTIN_MOE_TILE_ALLOC_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d(1, 1);
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t cuda_builtin_moe_gather_launch(void* dev, ace_dtype_t dtype,
                                           const ace_launch_config_t* cfg,
                                           void** args, int* sizes, int nargs,
                                           void* stream) {
    (void)cfg;
    if (!dev || nargs != 8 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int D = *(const int*)args[2];
    if (T <= 0 || K <= 0 || D <= 0) return ACE_ERROR_INVALID;
    int slot = cuda_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);
#ifdef ACE_CUDA_STATIC_BUILTIN
    cuda_static_moe_t* me = cuda_static_moe_entry(dev);
    if (me && me->gather[slot]) {
        return cuda_static_launch_moe(me->gather[slot], (unsigned)(T * K), 1, 128,
                                      args, sizes, nargs, stream, "moe_gather", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1008;
    def.name = "builtin_moe_gather";
    def.src = CUDA_BUILTIN_MOE_GATHER_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)T * (size_t)K, 64);
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t cuda_builtin_moe_combine_launch(void* dev, ace_dtype_t dtype,
                                            const ace_launch_config_t* cfg,
                                            void** args, int* sizes, int nargs,
                                            void* stream) {
    (void)cfg;
    if (!dev || nargs != 7 || !args || !sizes) return ACE_ERROR_INVALID;
    int T = *(const int*)args[0];
    int K = *(const int*)args[1];
    int D = *(const int*)args[2];
    if (T <= 0 || K <= 0 || D <= 0) return ACE_ERROR_INVALID;
    int slot = cuda_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);
#ifdef ACE_CUDA_STATIC_BUILTIN
    cuda_static_moe_t* me = cuda_static_moe_entry(dev);
    if (me && me->combine[slot]) {
        unsigned total = (unsigned)((size_t)T * (size_t)D);
        unsigned grid = (total + 127u) / 128u;
        return cuda_static_launch_moe(me->combine[slot], grid, 1, 128,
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
    return cuda_builtin_submit(dev, &def, &c, args, sizes, nargs, stream);
}

ace_error_t cuda_builtin_gemm_launch(void* dev, ace_dtype_t dtype,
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
    int slot = cuda_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;

    void* arg_ptrs[32];
    for (int i = 0; i < nargs; i++) arg_ptrs[i] = args[i];
    /* afmt=T 时内核不访问 xsc；回退路径避免空指针参数。 */
    if (afmt == (int)ACE_ACT_FMT_T && !arg_ptrs[7]) arg_ptrs[7] = arg_ptrs[8];

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);
#ifdef ACE_CUDA_STATIC_BUILTIN
    cuda_static_moe_t* me = cuda_static_moe_entry(dev);
    if (me && me->gemm[slot]) {
        unsigned gx = (unsigned)((N + 127) / 128);
        unsigned gy = (unsigned)((M + 3) / 4);
        return cuda_static_launch_moe(me->gemm[slot], gx, gy, 128,
                                      arg_ptrs, sizes, nargs, stream, "gemm", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1010;
    def.name = "builtin_gemm";
    def.src = CUDA_BUILTIN_GEMM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)M * (size_t)N, 64);
    return cuda_builtin_submit(dev, &def, &c, arg_ptrs, sizes, nargs, stream);
}

ace_error_t cuda_builtin_moe_gemm_launch(void* dev, ace_dtype_t dtype,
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
    int slot = cuda_dtype_slot(dtype);
    if (slot < 0) return ACE_ERROR_INVALID;

    void* arg_ptrs[32];
    for (int i = 0; i < nargs; i++) arg_ptrs[i] = args[i];
    if (afmt == (int)ACE_ACT_FMT_T && !arg_ptrs[13]) arg_ptrs[13] = arg_ptrs[14];

    cuda_device_t* d = (cuda_device_t*)dev;
    cuCtxSetCurrent(d->context);
#ifdef ACE_CUDA_STATIC_BUILTIN
    cuda_static_moe_t* me = cuda_static_moe_entry(dev);
    if (me && me->moe_gemm[slot]) {
        unsigned gx = (unsigned)((N + 127) / 128);
        unsigned gy = (unsigned)cap;
        /* v1.10.0：decode 形态改走 lane 分块的 dp4a 快路径（独立内核符号）。
         * ACE_MOE_DECODE=0 可强制回退到 v1.9.x 的几何。 */
        if (me->moe_gemm_dec[slot] && cuda_moe_decode_pick(E, TM, cap)) {
            /* v1.11.0：K % 32 == 0 时走整 wave 一列 + 激活量化进 LDS 的路径。
             * 列内 lane 数按 scw 选 64/32/16（与 moe_device.h 的
             * ace_moe_gemm_decode2_entry 同式）；一个 block（128 线程）覆盖
             * (128/lpc)*CPW 列，LDS = 2 行 int8 + 2 行缩放。该式在 wave32
             * （CUDA）与 wave64（AMD）设备上都是覆盖列数的下界，因此网格
             * 只会多出空块、不会漏列。其余形状走 v1.10.0 的 grid-stride 几何。 */
            int scw = (K + 31) >> 5;
            unsigned shmem = (unsigned)(2 * K + 2 * scw * 4);
            if (me->moe_gemm_dec2[slot] && (K & 31) == 0 && shmem <= 32768u) {
                int lpc = (scw >= 64) ? 64 : (scw >= 32 ? 32 : 16);
                unsigned per = (unsigned)((128 / lpc) * 2);
                gx = (unsigned)((N + (int)per - 1) / (int)per);
                return cuda_static_launch_moe(me->moe_gemm_dec2[slot], gx, gy, 128,
                                              arg_ptrs, sizes, nargs, stream,
                                              "moe_gemm_dec2", shmem);
            }
            gx = (unsigned)((N + 31) / 32);
            return cuda_static_launch_moe(me->moe_gemm_dec[slot], gx, gy, 128,
                                          arg_ptrs, sizes, nargs, stream,
                                          "moe_gemm_dec", 0);
        }
        return cuda_static_launch_moe(me->moe_gemm[slot], gx, gy, 128,
                                      arg_ptrs, sizes, nargs, stream, "moe_gemm", 0);
    }
#endif
    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = -1011;
    def.name = "builtin_moe_gemm";
    def.src = CUDA_BUILTIN_MOE_GEMM_SRC;
    def.dtype = (int)dtype;
    def.config = NULL;
    ace_launch_config_t c = ace_launch_1d((size_t)cap * (size_t)N, 64);
    return cuda_builtin_submit(dev, &def, &c, arg_ptrs, sizes, nargs, stream);
}

#endif /* CUDA_AVAILABLE */
