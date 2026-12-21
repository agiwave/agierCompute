/**
 * @file opencl_type_utils.c
 * @brief OpenCL 类型辅助工具 - 基于设备级别类型表
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <CL/cl.h>
#include "ace.h"
#include "opencl_backend.h"
#include "opencl_kernel_ops_table.h"
#include "../ace_gemm_dsl.h"
#include "../ace_gemv_dsl.h"
#include "../ace_gdn_dsl.h"

/* 原子操作前缀：OpenCL 2.x/3.0 内建 atomic_*（设备扩展检测决定可用性）。
 * 注意：atomic_add/max/min/xchg/or/and/xor 是 OpenCL 内建函数，名字与 DSL
 * 一致，不能再定义同名宏（自引用宏会使预处理器保留原样，某些后端将其
 * 误判为未解析外部函数）。仅 cas 需映射到内建 atomic_cmpxchg。
 * inc/dec 用复合宏展开为 atomic_add。 */
static const char* OCL_ATOMIC_PREFIX =
    "#define atomic_cas(ptr, cmp, val) atomic_cmpxchg(ptr, cmp, val)\n"
    "#define atomic_inc(ptr) atomic_add(ptr, 1)\n"
    "#define atomic_dec(ptr) atomic_add(ptr, -1)\n";

/* warp/subgroup 原语前缀：cl_khr_subgroups 设备能力（运行时由检测决定）。
 * 支持时用 OpenCL 2.0+ 内建 sub_group_*（需 -cl-std=CL2.0+）；
 * 不支持时退化为单 lane 语义（wave=1，shuffle 恒等），保证内核仍可编译运行。
 * 对应 CPU 后端参考语义，退化路径下工作组内各 work-item 独立执行。 */
static const char* OCL_WAVE_PREFIX_NATIVE =
    "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
    "#define K_WAVE_SIZE sub_group_get_size(max_size_t(1))\n"
    "#define K_WAVE_ACTIVE_MASK() sub_group_ballot(1)\n"
    "#define K_SHUFFLE(v, lane) sub_group_shuffle((v), (lane))\n"
    "#define K_SHUFFLE_UP(v, d) sub_group_shuffle_up((v), (d))\n"
    "#define K_SHUFFLE_DOWN(v, d) sub_group_shuffle_down((v), (d))\n"
    "#define K_SHUFFLE_XOR(v, m) sub_group_shuffle_xor((v), (m))\n"
    "#define K_BALLOT(pred) sub_group_ballot((pred))\n"
    "#define _ACEG_U2F(u) as_float(u)\n"
    "#define _ACEG_H2F(u) _acegHalfToFloat((u))\n"
    "#define _ACEG_DEVICE\n"
    "#define _ACEG_PTR_Q __global\n"
    "#define _ACEG_PTR16(p) ((((unsigned long)(p)) & 15UL) == 0)\n"
    "#define _ACEG_LDCG(p) (*(p))\n"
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
    "#define k_reduce_sum(v, w) do { (w)[LID]=(v); barrier(CLK_LOCAL_MEM_FENCE); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n) (w)[LID]+=(w)[LID+_h]; barrier(CLK_LOCAL_MEM_FENCE); _n=_h; } } while(0)\n"
    "#define k_reduce_max(v, w) do { (w)[LID]=(v); barrier(CLK_LOCAL_MEM_FENCE); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID]<(w)[LID+_h]) (w)[LID]=(w)[LID+_h]; barrier(CLK_LOCAL_MEM_FENCE); _n=_h; } } while(0)\n"
    "#define k_reduce_min(v, w) do { (w)[LID]=(v); barrier(CLK_LOCAL_MEM_FENCE); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID+_h]<(w)[LID]) (w)[LID]=(w)[LID+_h]; barrier(CLK_LOCAL_MEM_FENCE); _n=_h; } } while(0)\n"
    /* 块级语义化前缀扫描（inclusive）：结束后 (w)[LID]=v[0]+...+v[LID]，对任意 block size 正确 */
    "#define k_prefix_scan(v, w) do { (w)[LID]=(v); barrier(CLK_LOCAL_MEM_FENCE); " \
        "for (int _o=1; _o<BSIZE; _o<<=1) { T _t=(LID>=_o)?(w)[LID-_o]:(T)0; barrier(CLK_LOCAL_MEM_FENCE); " \
        "if (LID>=_o) (w)[LID]=(w)[LID]+_t; barrier(CLK_LOCAL_MEM_FENCE); } } while(0)\n";
static const char* OCL_WAVE_PREFIX_FALLBACK =
    "#define K_WAVE_SIZE 1\n"
    "#define K_WAVE_ACTIVE_MASK() 1u\n"
    "#define _ACEG_U2F(u) as_float(u)\n"
    "#define _ACEG_H2F(u) _acegHalfToFloat((u))\n"
    "#define _ACEG_DEVICE\n"
    "#define _ACEG_PTR_Q __global\n"
    "#define _ACEG_PTR16(p) ((((unsigned long)(p)) & 15UL) == 0)\n"
    "#define _ACEG_LDCG(p) (*(p))\n"
    "#define K_SHUFFLE(v, lane) (v)\n"
    "#define K_SHUFFLE_UP(v, d) (v)\n"
    "#define K_SHUFFLE_DOWN(v, d) (v)\n"
    "#define K_SHUFFLE_XOR(v, m) (v)\n"
    "#define K_BALLOT(pred) ((pred) ? 1u : 0u)\n"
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
    /* 块级语义化归约：FALLBACK 路径 wave=1，BSIZE 仍为工作组大小，走共享内存归约 */
    "#define k_reduce_sum(v, w) do { (w)[LID]=(v); barrier(CLK_LOCAL_MEM_FENCE); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n) (w)[LID]+=(w)[LID+_h]; barrier(CLK_LOCAL_MEM_FENCE); _n=_h; } } while(0)\n"
    "#define k_reduce_max(v, w) do { (w)[LID]=(v); barrier(CLK_LOCAL_MEM_FENCE); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID]<(w)[LID+_h]) (w)[LID]=(w)[LID+_h]; barrier(CLK_LOCAL_MEM_FENCE); _n=_h; } } while(0)\n"
    "#define k_reduce_min(v, w) do { (w)[LID]=(v); barrier(CLK_LOCAL_MEM_FENCE); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID+_h]<(w)[LID]) (w)[LID]=(w)[LID+_h]; barrier(CLK_LOCAL_MEM_FENCE); _n=_h; } } while(0)\n"
    /* 块级语义化前缀扫描（inclusive）：结束后 (w)[LID]=v[0]+...+v[LID]，对任意 block size 正确 */
    "#define k_prefix_scan(v, w) do { (w)[LID]=(v); barrier(CLK_LOCAL_MEM_FENCE); " \
        "for (int _o=1; _o<BSIZE; _o<<=1) { T _t=(LID>=_o)?(w)[LID-_o]:(T)0; barrier(CLK_LOCAL_MEM_FENCE); " \
        "if (LID>=_o) (w)[LID]=(w)[LID]+_t; barrier(CLK_LOCAL_MEM_FENCE); } } while(0)\n";

static const char* OCL_GEMM_PREFIX =
    /* OpenCL 内核参数是 __global 指针，禁止隐式转为 generic void* */
    "#define ACE_GEMM_GLOBAL __global\n"
    "#define ACE_GEMM_SHARED __local\n"
    "#define ACE_GEMM_SYNC barrier(CLK_LOCAL_MEM_FENCE)\n"
    "#define ACE_GEMM_OPEN\n"
    "#define ACE_GEMM_CLOSE\n"
    "#define ACE_GEMM_UNROLL\n";

/* x 的 4/8 元素向量加载宏：按 dtype 生成并写入 conv_macros（DSL 的 _ACEG_DOT4/DOT8 使用） */
static void ocl_build_ldx(char* buf, size_t cap, ace_dtype_t dtype, int native_fp16) {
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
                "    const _ACEG_PTR_Q half4 _acegXv = *((_ACEG_PTR_Q const half4*)((xp) + (k0))); \\\n"
                "    a = (float)_acegXv.x; b = (float)_acegXv.y; \\\n"
                "    c = (float)_acegXv.z; d = (float)_acegXv.w; \\\n"
                "} while(0)\n"
                "#define _ACEG_LDX8(xp, k0, a0, a1, a2, a3, a4, a5, a6, a7) do { \\\n"
                "    const _ACEG_PTR_Q half4* _acegXp = (_ACEG_PTR_Q const half4*)((xp) + (k0)); \\\n"
                "    half4 _acegXa = _acegXp[0]; half4 _acegXb = _acegXp[1]; \\\n"
                "    a0 = (float)_acegXa.x; a1 = (float)_acegXa.y; \\\n"
                "    a2 = (float)_acegXa.z; a3 = (float)_acegXa.w; \\\n"
                "    a4 = (float)_acegXb.x; a5 = (float)_acegXb.y; \\\n"
                "    a6 = (float)_acegXb.z; a7 = (float)_acegXb.w; \\\n"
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

char* ocl_translate_code(const ocl_device_t* dev, const char* name, const char* src, ace_dtype_t dtype) {
    const dtype_info_t* type = ocl_dtype_info(&dev->dtype_table, dtype);

    /* 部分实现（如 Intel UHD 630 的 cl_khr_subgroups）声明支持扩展，但其
     * sub_group_* 内建在 clBuildProgram 时触发驱动段错误。默认使用可移植的
     * workgroup fallback（wave=1，语义正确），ACE_OCL_SUBGROUPS=1 可强制启用。 */
    int use_subgroups = dev->dtype_table.exts.has_subgroups &&
                        getenv("ACE_OCL_SUBGROUPS") != NULL;
    
    const char* body_start = strchr(src, '{');
    const char* body_end = strrchr(src, '}');

    if (!body_start || !body_end) {
        char* out = (char*)malloc(256);
        snprintf(out, 256, "%s__kernel void %s() { int GID = get_global_id(0); }\n",
                 type->extension, name);
        return out;
    }

    size_t body_len = body_end - body_start - 1;

    /* 构建基础代码框架 */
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
        ocl_build_ldx(conv_macros + _clen, sizeof(conv_macros) - _clen, dtype, !type->needs_emulation);
    }

    /* 按需注入 DSL：只注入内核实际引用的语义原语对应的 DSL。
     * 好处：生成代码更小、编译更快、每个内核的编译单元更专注。
     * 用单一 %s 承载全部 DSL，避免格式串与参数数量不匹配。 */
    int need_gemm = (strstr(src, "k_gemm_tile(") != NULL) ||
                    (strstr(src, "k_gemm_grouped(") != NULL);
    int need_gemv = (strstr(src, "k_gemv_") != NULL);
    int need_gdn = (strstr(src, "k_gdn_step(") != NULL);
    size_t dsl_cap = 1;
    if (need_gemm) {
        dsl_cap += strlen(ACE_GEMM_DSL_GPU) + strlen(ACE_GEMM_GROUPED_DSL_OCL);
    }
    if (need_gemv) {
        dsl_cap += strlen(ACE_GEMV_COMMON_DSL_C) + strlen(ACE_GEMV_Q8_DSL_C) +
                   strlen(ACE_GEMV_Q4K_DSL_C) + strlen(ACE_GEMV_Q4_0_DSL_C) +
                   strlen(ACE_GEMV_Q8_0_DSL_C) + strlen(ACE_GEMV_Q5K_DSL_C) +
                   strlen(ACE_GEMV_Q6K_DSL_C) + strlen(ACE_GEMV_QUANT_DSL_C);
    }
    if (need_gdn) dsl_cap += strlen(ACE_GDN_STEP_DSL);
    char* dsl = (char*)malloc(dsl_cap);
    dsl[0] = '\0';
    if (need_gemm) {
        strcat(dsl, ACE_GEMM_DSL_GPU);
        strcat(dsl, ACE_GEMM_GROUPED_DSL_OCL);
    }
    if (need_gemv) {
        strcat(dsl, ACE_GEMV_COMMON_DSL_C);
        strcat(dsl, ACE_GEMV_Q8_DSL_C);
        strcat(dsl, ACE_GEMV_Q4K_DSL_C);
        strcat(dsl, ACE_GEMV_Q4_0_DSL_C);
        strcat(dsl, ACE_GEMV_Q8_0_DSL_C);
        strcat(dsl, ACE_GEMV_Q5K_DSL_C);
        strcat(dsl, ACE_GEMV_Q6K_DSL_C);
        strcat(dsl, ACE_GEMV_QUANT_DSL_C);
    }
    if (need_gdn) strcat(dsl, ACE_GDN_STEP_DSL);

    size_t total_len = strlen(name) + body_len + 8192 + strlen(conv_macros) +
                       strlen(type->extension) + strlen(type->k_zero) +
                       strlen(type->k_one) + strlen(type->k_neg_one) +
                       strlen(type->name) + strlen(OCL_ATOMIC_PREFIX) +
                       strlen(use_subgroups ? OCL_WAVE_PREFIX_NATIVE : OCL_WAVE_PREFIX_FALLBACK) +
                       strlen(OCL_GEMM_PREFIX) + strlen(dsl) + 1;
    char* out = (char*)malloc(total_len);

    snprintf(out, total_len,
        "%s"
        "%s\n%s\n%s\n"
        "#define T %s\n"
        "#define GID_X ((int)get_global_id(0))\n"
        "#define GID_Y ((int)get_global_id(1))\n"
        "#define GID_Z ((int)get_global_id(2))\n"
        "#define GID (GID_X + ((int)get_global_size(0)) * (GID_Y + ((int)get_global_size(1)) * GID_Z))\n"
        "#define LID_X ((int)get_local_id(0))\n"
        "#define LID_Y ((int)get_local_id(1))\n"
        "#define LID_Z ((int)get_local_id(2))\n"
        "#define LID (LID_X + ((int)get_local_size(0)) * (LID_Y + ((int)get_local_size(1)) * LID_Z))\n"
        "#define BID_X ((int)get_group_id(0))\n"
        "#define BID_Y ((int)get_group_id(1))\n"
        "#define BID_Z ((int)get_group_id(2))\n"
        "#define BID (BID_X + ((int)get_num_groups(0)) * (BID_Y + ((int)get_num_groups(1)) * BID_Z))\n"
        "#define BSIZE_X ((int)get_local_size(0))\n"
        "#define BSIZE_Y ((int)get_local_size(1))\n"
        "#define BSIZE_Z ((int)get_local_size(2))\n"
        "#define BSIZE (BSIZE_X * BSIZE_Y * BSIZE_Z)\n"
        "#define GRID_X ((int)get_num_groups(0))\n"
        "#define GRID_Y ((int)get_num_groups(1))\n"
        "#define GRID_Z ((int)get_num_groups(2))\n"
        "#define NBLOCKS (GRID_X * GRID_Y * GRID_Z)\n"
        "%s"
        "#define kexp(x) exp((float)(x))\n"
        "#define ksqrt(x) sqrt((float)(x))\n"
        "#define krsqrt(x) rsqrt((float)(x))\n"
        "#define ktanh(x) tanh((float)(x))\n"
        "#define klog(x) log((float)(x))\n"
        "#define kpow(x, y) pow((float)(x), (float)(y))\n"
        "#define kabs(x) fabs((float)(x))\n"
        "#define kmax(a, b) fmax((float)(a), (float)(b))\n"
        "#define kmin(a, b) fmin((float)(a), (float)(b))\n"
        "#define BARRIER() barrier(CLK_LOCAL_MEM_FENCE)\n"
        "#define ACE_SHARED(type, name, count) __local type name[count]\n"
        "%s%s%s%s",
        type->extension,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        type->name,
        conv_macros,
        OCL_ATOMIC_PREFIX,
        use_subgroups ? OCL_WAVE_PREFIX_NATIVE : OCL_WAVE_PREFIX_FALLBACK,
        OCL_GEMM_PREFIX,
        dsl
    );
    free(dsl);

    /* 处理参数列表，添加 __global 限定符 */
    const char* params_start = strchr(src, '(');
    const char* params_end = strchr(src, ')');
    if (params_start && params_end) {
        strcat(out, "__kernel void ");
        strcat(out, name);
        
        /* 简单处理：直接复制参数列表，在 * 前添加 __global */
        const char* p = params_start;
        while (p <= params_end) {
            if (*p == '*' && p > params_start && *(p-1) != '*' && *(p+1) != '*') {
                strcat(out, " __global");
            }
            char ch[2] = {*p, '\0'};
            strcat(out, ch);
            p++;
        }
        strcat(out, "\n");
    }

    /* 追加函数体 */
    strcat(out, body_start);
    strcat(out, "\n");

    /* 非原生支持时注入类型定义 */
    if (type->needs_emulation && type->type_def && type->type_def[0]) {
        char* insert_pos = strstr(out, type->extension);
        if (insert_pos) {
            insert_pos += strlen(type->extension);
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

    /* 扫描并注入内核操作（同名操作只注入一次） */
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
                        const kernel_op_t* op = opencl_find_kernel_op(func_name);
                        int already_injected = 0;
                        if (op) {
                            for (int i = 0; i < injected_count; i++) {
                                if (strcmp(injected_ops[i], op->name) == 0) {
                                    already_injected = 1;
                                    break;
                                }
                            }
                        }
                        if (op && op->inject && !already_injected) {
                            if (injected_count < (int)(sizeof(injected_ops) / sizeof(injected_ops[0]))) {
                                injected_ops[injected_count++] = op->name;
                            }
                            char* insert_pos = strstr(out, "__kernel");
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