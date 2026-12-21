/**
 * @file hip_type_utils.c
 * @brief HIP 类型辅助工具 - 基于设备级别类型表
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <hip/hip_runtime_api.h>
#include "ace.h"
#include "hip_backend.h"
#include "hip_kernel_ops_table.h"
#include "../ace_gemm_dsl.h"
#include "../ace_gemv_dsl.h"

/* 原子操作前缀：HIP 的原子内建与 CUDA 同名（atomicAdd 等） */
static const char* HIP_ATOMIC_PREFIX =
    "#define atomic_add(ptr, val) atomicAdd((ptr), (val))\n"
    "#define atomic_max(ptr, val) atomicMax((ptr), (val))\n"
    "#define atomic_min(ptr, val) atomicMin((ptr), (val))\n"
    "#define atomic_cas(ptr, cmp, val) atomicCAS((ptr), (cmp), (val))\n"
    "#define atomic_xchg(ptr, val) atomicExch((ptr), (val))\n"
    "#define atomic_inc(ptr) atomicAdd((ptr), 1)\n"
    "#define atomic_dec(ptr) atomicAdd((ptr), -1)\n"
    "#define atomic_or(ptr, val) atomicOr((ptr), (val))\n"
    "#define atomic_and(ptr, val) atomicAnd((ptr), (val))\n"
    "#define atomic_xor(ptr, val) atomicXor((ptr), (val))\n";

/* warp/subgroup 原语前缀：HIP 提供 __shfl_* 与 __ballot（wave32/64 自动） */
static const char* HIP_WAVE_PREFIX =
    "#include <hip/hip_fp16.h>\n"
    "#define _ACEG_H2F(u) __half2float(__ushort_as_half((unsigned short)(u)))\n"
    "#define K_WAVE_SIZE warpSize\n"
    "#define K_WAVE_ACTIVE_MASK() __activemask()\n"
    "#define K_SHUFFLE(v, lane) __shfl((v), (lane))\n"
    "#define K_SHUFFLE_UP(v, d) __shfl_up((v), (d))\n"
    "#define K_SHUFFLE_DOWN(v, d) __shfl_down((v), (d))\n"
    "#define K_SHUFFLE_XOR(v, m) __shfl_xor((v), (m))\n"
    "#define K_BALLOT(pred) __ballot((pred))\n"
    "#define _ACEG_U2F(u) __uint_as_float(u)\n"
    "#define _ACEG_DEVICE __device__\n"
    "#define _ACEG_PTR_Q\n"
    "#define _ACEG_PTR16(p) ((((unsigned long long)(p)) & 15ULL) == 0)\n"
    /* hipRTC 的 runtime 头文件在部分平台只提供 half 版本的 __ldcg，
     * 对 unsigned int* 重载缺失；内置 GEMV 的权重流式加载直接解引用即可。 */
    "#define _ACEG_LDCG(p) (*(p))\n"
    /* 小写别名：与 CPU 后端 k_* 函数命名统一 */
    "#define k_wave_size() K_WAVE_SIZE\n"
    "#define k_wave_active_mask() K_WAVE_ACTIVE_MASK()\n"
    "#define k_shuffle(v, lane) K_SHUFFLE(v, lane)\n"
    "#define k_shuffle_up(v, d) K_SHUFFLE_UP(v, d)\n"
    "#define k_shuffle_down(v, d) K_SHUFFLE_DOWN(v, d)\n"
    "#define k_shuffle_xor(v, m) K_SHUFFLE_XOR(v, m)\n"
    "#define k_ballot(pred) K_BALLOT(pred)\n"
    /* 向量访存辅助：连续 4 分量块 */
    "#define k_vsum4(p, i) ((p)[(i)*4] + (p)[(i)*4+1] + (p)[(i)*4+2] + (p)[(i)*4+3])\n"
    "#define k_vdot4(p, i, a, b, c, d) ((p)[(i)*4]*(a) + (p)[(i)*4+1]*(b) + (p)[(i)*4+2]*(c) + (p)[(i)*4+3]*(d))\n"
    "#define k_vfill4(p, i, v) do { int _vo=(i)*4; (p)[_vo]=(v); (p)[_vo+1]=(v); (p)[_vo+2]=(v); (p)[_vo+3]=(v); } while(0)\n"
    /* 块级语义化归约：使用端 ACE_SHARED(T, work, BSIZE) 提供工作区，结果写入 work[0] */
    "#define k_reduce_sum(v, w) do { (w)[LID]=(v); __syncthreads(); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n) (w)[LID]+=(w)[LID+_h]; __syncthreads(); _n=_h; } } while(0)\n"
    "#define k_reduce_max(v, w) do { (w)[LID]=(v); __syncthreads(); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID]<(w)[LID+_h]) (w)[LID]=(w)[LID+_h]; __syncthreads(); _n=_h; } } while(0)\n"
    "#define k_reduce_min(v, w) do { (w)[LID]=(v); __syncthreads(); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID+_h]<(w)[LID]) (w)[LID]=(w)[LID+_h]; __syncthreads(); _n=_h; } } while(0)\n"
    /* 块级语义化前缀扫描（inclusive）：结束后 (w)[LID]=v[0]+...+v[LID]，对任意 block size 正确 */
    "#define k_prefix_scan(v, w) do { (w)[LID]=(v); __syncthreads(); " \
        "for (int _o=1; _o<BSIZE; _o<<=1) { T _t=(LID>=_o)?(w)[LID-_o]:(T)0; __syncthreads(); " \
        "if (LID>=_o) (w)[LID]=(w)[LID]+_t; __syncthreads(); } } while(0)\n";

static const char* HIP_GEMM_PREFIX =
    "#include <hip/hip_bf16.h>\n"
    /* BF16 <-> FP32 快速路径：gfx906 无原生 BF16，位搬运比库类型转换快数倍 */
    "static __device__ inline float ace_bf16_to_f32(__hip_bfloat16 v) {\n"
    "    __hip_bfloat16_raw r = v;\n"
    "    union { unsigned int u; float f; } c;\n"
    "    c.u = ((unsigned int)r.x) << 16;\n"
    "    return c.f;\n"
    "}\n"
    "static __device__ inline __hip_bfloat16 ace_f32_to_bf16(float f) {\n"
    "    union { unsigned int u; float f; } c;\n"
    "    c.f = f;\n"
    "    __hip_bfloat16_raw r;\n"
    "    r.x = (unsigned short)(c.u >> 16);\n"
    "    return __hip_bfloat16(r);\n"
    "}\n"
    "#define ACE_GEMM_GLOBAL\n"
    "#define ACE_GEMM_SHARED __shared__\n"
    "#define ACE_GEMM_SYNC __syncthreads()\n"
    "#define ACE_GEMM_OPEN do {\n"
    "#define ACE_GEMM_CLOSE } while(0)\n"
    "#define ACE_GEMM_UNROLL _Pragma(\"unroll 2\")\n";

/* x 的 4/8 元素向量加载宏：按 dtype 生成并写入 conv_macros（DSL 的 _ACEG_DOT4/DOT8 使用） */
static void hip_build_ldx(char* buf, size_t cap, ace_dtype_t dtype, int native_fp16) {
    switch (dtype) {
    case ACE_DTYPE_FLOAT32:
        snprintf(buf, cap,
            "#define _ACEG_LDX4(xp, k0, a, b, c, d) do { \\\n"
            "    const _ACEG_PTR_Q float4 _acegXv = *((_ACEG_PTR_Q const float4*)((xp) + (k0))); \\\n"
            "    a = _acegXv.x; b = _acegXv.y; c = _acegXv.z; d = _acegXv.w; \\\n"
            "} while(0)\n"
            "#define _ACEG_LDX8(xp, k0, a0, a1, a2, a3, a4, a5, a6, a7) do { \\\n"
            "    const _ACEG_PTR_Q float4* _acegXp = (_ACEG_PTR_Q const float4*)((xp) + (k0)); \\\n"
            "    float4 _acegXa = _acegXp[0]; float4 _acegXb = _acegXp[1]; \\\n"
            "    a0 = _acegXa.x; a1 = _acegXa.y; a2 = _acegXa.z; a3 = _acegXa.w; \\\n"
            "    a4 = _acegXb.x; a5 = _acegXb.y; a6 = _acegXb.z; a7 = _acegXb.w; \\\n"
            "} while(0)\n");
        break;
    case ACE_DTYPE_FLOAT16:
        if (native_fp16) {
            snprintf(buf, cap,
                "#define _ACEG_LDX4(xp, k0, a, b, c, d) do { \\\n"
                "    const _ACEG_PTR_Q __half2* _acegXp = (_ACEG_PTR_Q const __half2*)((xp) + (k0)); \\\n"
                "    __half2 _acegXh0 = _acegXp[0]; __half2 _acegXh1 = _acegXp[1]; \\\n"
                "    a = __half2float(_acegXh0.x); b = __half2float(_acegXh0.y); \\\n"
                "    c = __half2float(_acegXh1.x); d = __half2float(_acegXh1.y); \\\n"
                "} while(0)\n"
                "#define _ACEG_LDX8(xp, k0, a0, a1, a2, a3, a4, a5, a6, a7) do { \\\n"
                "    const _ACEG_PTR_Q __half2* _acegXp = (_ACEG_PTR_Q const __half2*)((xp) + (k0)); \\\n"
                "    __half2 _acegXh0 = _acegXp[0]; __half2 _acegXh1 = _acegXp[1]; \\\n"
                "    __half2 _acegXh2 = _acegXp[2]; __half2 _acegXh3 = _acegXp[3]; \\\n"
                "    a0 = __half2float(_acegXh0.x); a1 = __half2float(_acegXh0.y); \\\n"
                "    a2 = __half2float(_acegXh1.x); a3 = __half2float(_acegXh1.y); \\\n"
                "    a4 = __half2float(_acegXh2.x); a5 = __half2float(_acegXh2.y); \\\n"
                "    a6 = __half2float(_acegXh3.x); a7 = __half2float(_acegXh3.y); \\\n"
                "} while(0)\n");
        } else {
            snprintf(buf, cap,
                "#define _ACEG_LDX4(xp, k0, a, b, c, d) do { \\\n"
                "    const _ACEG_PTR_Q ushort4 _acegXv = *((_ACEG_PTR_Q const ushort4*)((xp) + (k0))); \\\n"
                "    a = _acegHalfToFloat(_acegXv.x); b = _acegHalfToFloat(_acegXv.y); \\\n"
                "    c = _acegHalfToFloat(_acegXv.z); d = _acegHalfToFloat(_acegXv.w); \\\n"
                "} while(0)\n"
                "#define _ACEG_LDX8(xp, k0, a0, a1, a2, a3, a4, a5, a6, a7) do { \\\n"
                "    const _ACEG_PTR_Q ushort4* _acegXp = (_ACEG_PTR_Q const ushort4*)((xp) + (k0)); \\\n"
                "    ushort4 _acegXa = _acegXp[0]; ushort4 _acegXb = _acegXp[1]; \\\n"
                "    a0 = _acegHalfToFloat(_acegXa.x); a1 = _acegHalfToFloat(_acegXa.y); \\\n"
                "    a2 = _acegHalfToFloat(_acegXa.z); a3 = _acegHalfToFloat(_acegXa.w); \\\n"
                "    a4 = _acegHalfToFloat(_acegXb.x); a5 = _acegHalfToFloat(_acegXb.y); \\\n"
                "    a6 = _acegHalfToFloat(_acegXb.z); a7 = _acegHalfToFloat(_acegXb.w); \\\n"
                "} while(0)\n");
        }
        break;
    case ACE_DTYPE_BFLOAT16:
        snprintf(buf, cap,
            "#define _ACEG_LDX4(xp, k0, a, b, c, d) do { \\\n"
            "    const _ACEG_PTR_Q ushort4 _acegXv = *((_ACEG_PTR_Q const ushort4*)((xp) + (k0))); \\\n"
            "    a = _ACEG_U2F(((unsigned int)_acegXv.x) << 16); \\\n"
            "    b = _ACEG_U2F(((unsigned int)_acegXv.y) << 16); \\\n"
            "    c = _ACEG_U2F(((unsigned int)_acegXv.z) << 16); \\\n"
            "    d = _ACEG_U2F(((unsigned int)_acegXv.w) << 16); \\\n"
            "} while(0)\n"
            "#define _ACEG_LDX8(xp, k0, a0, a1, a2, a3, a4, a5, a6, a7) do { \\\n"
            "    const _ACEG_PTR_Q ushort4* _acegXp = (_ACEG_PTR_Q const ushort4*)((xp) + (k0)); \\\n"
            "    ushort4 _acegXa = _acegXp[0]; ushort4 _acegXb = _acegXp[1]; \\\n"
            "    a0 = _ACEG_U2F(((unsigned int)_acegXa.x) << 16); a1 = _ACEG_U2F(((unsigned int)_acegXa.y) << 16); \\\n"
            "    a2 = _ACEG_U2F(((unsigned int)_acegXa.z) << 16); a3 = _ACEG_U2F(((unsigned int)_acegXa.w) << 16); \\\n"
            "    a4 = _ACEG_U2F(((unsigned int)_acegXb.x) << 16); a5 = _ACEG_U2F(((unsigned int)_acegXb.y) << 16); \\\n"
            "    a6 = _ACEG_U2F(((unsigned int)_acegXb.z) << 16); a7 = _ACEG_U2F(((unsigned int)_acegXb.w) << 16); \\\n"
            "} while(0)\n");
        break;
    default:
        snprintf(buf, cap,
            "#define _ACEG_LDX4(xp, k0, a, b, c, d) do { \\\n"
            "    a = k_to_float((xp)[(k0) + 0]); b = k_to_float((xp)[(k0) + 1]); \\\n"
            "    c = k_to_float((xp)[(k0) + 2]); d = k_to_float((xp)[(k0) + 3]); \\\n"
            "} while(0)\n"
            "#define _ACEG_LDX8(xp, k0, a0, a1, a2, a3, a4, a5, a6, a7) do { \\\n"
            "    a0 = k_to_float((xp)[(k0) + 0]); a1 = k_to_float((xp)[(k0) + 1]); \\\n"
            "    a2 = k_to_float((xp)[(k0) + 2]); a3 = k_to_float((xp)[(k0) + 3]); \\\n"
            "    a4 = k_to_float((xp)[(k0) + 4]); a5 = k_to_float((xp)[(k0) + 5]); \\\n"
            "    a6 = k_to_float((xp)[(k0) + 6]); a7 = k_to_float((xp)[(k0) + 7]); \\\n"
            "} while(0)\n");
        break;
    }
}

char* hip_translate_code(const hip_device_t* dev, const char* name, const char* src, ace_dtype_t dtype) {
    const dtype_info_t* type = hip_dtype_info(&dev->dtype_table, dtype);

    const char* body_start = strchr(src, '{');
    const char* body_end = strrchr(src, '}');

    if (!body_start || !body_end) {
        char* out = (char*)malloc(256);
        snprintf(out, 256, "extern \"C\" __global__ void %s() {}\n", name);
        return out;
    }

    size_t body_len = body_end - body_start - 1;
    int is_int8_gemm = strstr(src, ", 1)") != NULL;

    char conv_macros[2048];
    if (type->fn_to_f32 && type->fn_from_f32) {
        snprintf(conv_macros, sizeof(conv_macros),
                 "#define k_to_float(x) %s((x))\n"
                 "#define k_from_float(x) %s((x))\n",
                 type->fn_to_f32, type->fn_from_f32);
    } else {
        snprintf(conv_macros, sizeof(conv_macros),
                 "#define k_to_float(x) ((float)(x))\n"
                 "#define k_from_float(x) ((T)(x))\n");
    }

    {
        size_t _clen = strlen(conv_macros);
        hip_build_ldx(conv_macros + _clen, sizeof(conv_macros) - _clen, dtype, !type->needs_emulation);
    }

    /* 与 CUDA 一致：total_len 与 snprintf 共用同一份 gemm_dsl，避免选择条件漂移。
     * INT8 GEMM 在 gfx906+ 走 sdot4（v_dot4_i32_i8）路径；ACE_DISABLE_DP4A=1
     * 可强制回退通用 int8->float 路径用于 A/B 基准。 */
    int force_generic_i8 = getenv("ACE_DISABLE_DP4A") != NULL;
    const char* gemm_dsl = is_int8_gemm
                               ? (force_generic_i8 ? ACE_GEMM_DSL_GPU : ACE_GEMM_DSL_HIP_I8)
                               : ((dtype == ACE_DTYPE_FLOAT16) ? ACE_GEMM_DSL_HIP_F16
                                                               : ACE_GEMM_DSL_GPU);

    /* 量化 GEMV 已内置化：仅后端内置回退源码仍使用 k_gemv_* 内部 DSL，按需注入。 */
    int need_gemv = (strstr(src, "k_gemv_") != NULL);
    size_t gemv_len = need_gemv
        ? strlen(ACE_GEMV_COMMON_DSL_C) + strlen(ACE_GEMV_Q8_DSL_C) +
          strlen(ACE_GEMV_Q4K_DSL_C) + strlen(ACE_GEMV_Q4_0_DSL_C) +
          strlen(ACE_GEMV_Q8_0_DSL_C) + strlen(ACE_GEMV_Q5K_DSL_C) +
          strlen(ACE_GEMV_Q6K_DSL_C) + strlen(ACE_GEMV_QUANT_DSL_C)
        : 0;
    size_t total_len = strlen(name) + body_len + 4096 + strlen(conv_macros) +
                       strlen(type->headers) + strlen(type->k_zero) +
                       strlen(type->k_one) + strlen(type->k_neg_one) +
                       strlen(type->name) + strlen(HIP_ATOMIC_PREFIX) +
                       strlen(HIP_WAVE_PREFIX) + strlen(HIP_GEMM_PREFIX) +
                       strlen(gemm_dsl) + strlen(ACE_GEMM_GROUPED_DSL) + gemv_len;
    char* out = (char*)malloc(total_len);

    snprintf(out, total_len,
        "%s"
        "%s\n%s\n%s\n"
        "#define T %s\n"
        "#define GID_X ((int)(blockIdx.x * blockDim.x + threadIdx.x))\n"
        "#define GID_Y ((int)(blockIdx.y * blockDim.y + threadIdx.y))\n"
        "#define GID_Z ((int)(blockIdx.z * blockDim.z + threadIdx.z))\n"
        "#define GID (GID_X + ((int)(gridDim.x * blockDim.x)) * (GID_Y + ((int)(gridDim.y * blockDim.y)) * GID_Z))\n"
        "#define LID_X ((int)threadIdx.x)\n"
        "#define LID_Y ((int)threadIdx.y)\n"
        "#define LID_Z ((int)threadIdx.z)\n"
        "#define LID (LID_X + ((int)blockDim.x) * (LID_Y + ((int)blockDim.y) * LID_Z))\n"
        "#define BID_X ((int)blockIdx.x)\n"
        "#define BID_Y ((int)blockIdx.y)\n"
        "#define BID_Z ((int)blockIdx.z)\n"
        "#define BID (BID_X + ((int)gridDim.x) * (BID_Y + ((int)gridDim.y) * BID_Z))\n"
        "#define BSIZE_X ((int)blockDim.x)\n"
        "#define BSIZE_Y ((int)blockDim.y)\n"
        "#define BSIZE_Z ((int)blockDim.z)\n"
        "#define BSIZE (BSIZE_X * BSIZE_Y * BSIZE_Z)\n"
        "#define GRID_X ((int)gridDim.x)\n"
        "#define GRID_Y ((int)gridDim.y)\n"
        "#define GRID_Z ((int)gridDim.z)\n"
        "#define NBLOCKS (GRID_X * GRID_Y * GRID_Z)\n"
        "%s"
        "#define kexp(x) expf(x)\n"
        "#define ksqrt(x) sqrtf(x)\n"
        "#define krsqrt(x) rsqrtf(x)\n"
        "#define ktanh(x) tanhf(x)\n"
        "#define klog(x) logf(x)\n"
        "#define kpow(x, y) powf((x), (y))\n"
        "#define kabs(x) fabsf(x)\n"
        "#define kmax(a, b) fmaxf((a), (b))\n"
        "#define kmin(a, b) fminf((a), (b))\n"
        "#define BARRIER() __syncthreads()\n"
        "#define ACE_SHARED(type, name, count) __shared__ type name[count]\n"
        "%s%s%s%s%s%s%s%s%s%s%s%s%s"
        "extern \"C\" __global__ void %s%s\n",
        type->headers,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        type->name,
        conv_macros,
        HIP_ATOMIC_PREFIX,
        HIP_WAVE_PREFIX,
        HIP_GEMM_PREFIX,
        gemm_dsl,
        ACE_GEMM_GROUPED_DSL,
        need_gemv ? ACE_GEMV_COMMON_DSL_C : "",
        need_gemv ? ACE_GEMV_Q8_DSL_C : "",
        need_gemv ? ACE_GEMV_Q4K_DSL_C : "",
        need_gemv ? ACE_GEMV_Q4_0_DSL_C : "",
        need_gemv ? ACE_GEMV_Q8_0_DSL_C : "",
        need_gemv ? ACE_GEMV_Q5K_DSL_C : "",
        need_gemv ? ACE_GEMV_Q6K_DSL_C : "",
        need_gemv ? ACE_GEMV_QUANT_DSL_C : "",
        name, strchr(src, '(')
    );

    if (type->needs_emulation && type->type_def && type->type_def[0]) {
        char* insert_pos = strstr(out, type->headers);
        if (insert_pos) {
            insert_pos += strlen(type->headers);
            size_t prefix_len = insert_pos - out;
            size_t new_len = strlen(out) + strlen(type->type_def) + 10;
            char* temp = (char*)malloc(new_len);
            if (temp) {
                strncpy(temp, out, prefix_len);
                temp[prefix_len] = '\0';
                strcat(temp, type->type_def);
                strcat(temp, "\n");
                strcat(temp, insert_pos);
                free(out);
                out = temp;
            }
        }
    }

    /* 同名操作只注入一次（仿真 dtype 用函数定义，重复会冲突） */
    const char* injected_ops[16];
    int injected_count = 0;
    const char* s = src;
    while (*s) {
        if (islower(*s) && s[1] && islower(s[1]) && s[2] && islower(s[2])) {
            const char* start = s;
            while (islower(*s)) s++;
            if (*s == '(') {
                char func_name[16];
                size_t len = s - start;
                if (len < sizeof(func_name)) {
                    strncpy(func_name, start, len);
                    func_name[len] = '\0';
                    if (func_name[0] == 'k' && func_name[1] && func_name[2]) {
                        const kernel_op_t* op = hip_find_kernel_op(func_name);
                        int already_injected = 0;
                        if (op) {
                            for (int _inj_i = 0; _inj_i < injected_count; _inj_i++) {
                                if (strcmp(injected_ops[_inj_i], op->name) == 0) { already_injected = 1; break; }
                            }
                        }
                        if (op && op->inject && !already_injected) {
                            if (injected_count < (int)(sizeof(injected_ops)/sizeof(injected_ops[0]))) injected_ops[injected_count++] = op->name;
                            char* insert_pos = strstr(out, "extern \"C\"");
                            if (!insert_pos) insert_pos = out + strlen(out);

                            char inject_buf[512];
                            int inj_len = op->inject(inject_buf, type);
                            if (inj_len > 0) {
                                size_t prefix_len = insert_pos - out;
                                size_t new_len = strlen(out) + inj_len + 10;
                                char* temp = (char*)malloc(new_len);
                                if (temp) {
                                    strncpy(temp, out, prefix_len);
                                    temp[prefix_len] = '\0';
                                    strncat(temp, inject_buf, inj_len);
                                    strcat(temp, "\n");
                                    strcat(temp, insert_pos);
                                    free(out);
                                    out = temp;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            s++;
        }
    }

    return out;
}
