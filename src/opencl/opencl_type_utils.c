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
    "#define k_reduce_sum(v, w) do { __typeof__((v)) _acegr = (v); int _acegws = k_wave_size(); " \
    "if (_acegws >= 32 && (BSIZE % _acegws) == 0) { " \
    "if (_acegws >= 64) { __typeof__(_acegr) _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 32); _acegr = _acegr + _acegn; } " \
    "{ __typeof__(_acegr) _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 16); _acegr = _acegr + _acegn; } " \
    "{ __typeof__(_acegr) _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 8); _acegr = _acegr + _acegn; } " \
    "{ __typeof__(_acegr) _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 4); _acegr = _acegr + _acegn; } " \
    "{ __typeof__(_acegr) _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 2); _acegr = _acegr + _acegn; } " \
    "{ __typeof__(_acegr) _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 1); _acegr = _acegr + _acegn; } " \
    "if ((LID % _acegws) == 0) (w)[LID / _acegws] = _acegr; BARRIER(); " \
    "if (LID == 0) { int _acegnw = BSIZE / _acegws; __typeof__((w)[0]) _acegt = (w)[0]; " \
    "for (int _acegi = 1; _acegi < _acegnw; _acegi++) _acegt = _acegt + (w)[_acegi]; (w)[0] = _acegt; } " \
    "BARRIER(); " \
    "} else { (w)[LID] = _acegr; BARRIER(); " \
    "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n) (w)[LID]+=(w)[LID+_h]; BARRIER(); _n=_h; } } } while(0)\n" \
    "#define k_reduce_max(v, w) do { __typeof__((v)) _acegr = (v); int _acegws = k_wave_size(); " \
    "if (_acegws >= 32 && (BSIZE % _acegws) == 0) { " \
    "if (_acegws >= 64) { __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 32); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 16); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 8); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 4); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 2); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 1); if (_acegt > _acegr) _acegr = _acegt; } " \
    "if ((LID % _acegws) == 0) (w)[LID / _acegws] = _acegr; BARRIER(); " \
    "if (LID == 0) { int _acegnw = BSIZE / _acegws; __typeof__((w)[0]) _acegt = (w)[0]; " \
    "for (int _acegi = 1; _acegi < _acegnw; _acegi++) { if ((w)[_acegi] > _acegt) _acegt = (w)[_acegi]; } (w)[0] = _acegt; } " \
    "BARRIER(); " \
    "} else { (w)[LID] = _acegr; BARRIER(); " \
    "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID]<(w)[LID+_h]) (w)[LID]=(w)[LID+_h]; BARRIER(); _n=_h; } } } while(0)\n" \
    "#define k_reduce_min(v, w) do { __typeof__((v)) _acegr = (v); int _acegws = k_wave_size(); " \
    "if (_acegws >= 32 && (BSIZE % _acegws) == 0) { " \
    "if (_acegws >= 64) { __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 32); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 16); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 8); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 4); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 2); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ __typeof__(_acegr) _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 1); if (_acegt < _acegr) _acegr = _acegt; } " \
    "if ((LID % _acegws) == 0) (w)[LID / _acegws] = _acegr; BARRIER(); " \
    "if (LID == 0) { int _acegnw = BSIZE / _acegws; __typeof__((w)[0]) _acegt = (w)[0]; " \
    "for (int _acegi = 1; _acegi < _acegnw; _acegi++) { if ((w)[_acegi] < _acegt) _acegt = (w)[_acegi]; } (w)[0] = _acegt; } " \
    "BARRIER(); " \
    "} else { (w)[LID] = _acegr; BARRIER(); " \
    "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID+_h]<(w)[LID]) (w)[LID]=(w)[LID+_h]; BARRIER(); _n=_h; } } } while(0)\n" \
    "#define k_prefix_scan(v, w) do { __typeof__((v)) _acegv = (v); int _acegws = k_wave_size(); " \
    "if (_acegws >= 32 && (BSIZE % _acegws) == 0 && (BSIZE / _acegws) <= _acegws) { " \
    "int _aceglane = LID % _acegws; int _acegwid = LID / _acegws; int _acegnw = BSIZE / _acegws; " \
    "__typeof__(_acegv) _acegt = _acegv; " \
    "for (int _acegd = 1; _acegd < _acegws; _acegd <<= 1) { __typeof__(_acegt) _acegn = _acegt; _acegn = k_shuffle_up(_acegt, _acegd); if (_aceglane >= _acegd) _acegt = _acegt + _acegn; } " \
    "if (_aceglane == _acegws - 1) (w)[_acegwid] = _acegt; BARRIER(); " \
    "if (_acegwid == 0) { __typeof__((w)[0]) _acegw = (w)[LID]; if (LID >= _acegnw) _acegw = _acegw - _acegw; " \
    "for (int _acegd = 1; _acegd < _acegnw; _acegd <<= 1) { __typeof__(_acegw) _acegn = _acegw; _acegn = k_shuffle_up(_acegw, _acegd); if (LID >= _acegd) _acegw = _acegw + _acegn; } " \
    "if (LID < _acegnw) (w)[LID] = _acegw; } BARRIER(); " \
    "__typeof__(_acegt) _acegb = _acegt; _acegb = _acegb - _acegb; if (_acegwid > 0) _acegb = (w)[_acegwid - 1]; BARRIER(); " \
    "if (_acegwid > 0) _acegt = _acegt + _acegb; (w)[LID] = _acegt; BARRIER(); " \
    "} else { (w)[LID]=(v); BARRIER(); " \
    "for (int _o=1; _o<BSIZE; _o<<=1) { T _t=(LID>=_o)?(w)[LID-_o]:(T)0; BARRIER(); " \
    "if (LID>=_o) (w)[LID]=(w)[LID]+_t; BARRIER(); } } } while(0)\n"
    /* 可移植 int8x4 点积累加（OpenCL 走标量展开） */
    "inline int _acegDot4i8(int a, int b, int c) {\n"
    "    int s = c;\n"
    "    s += (int)(char)(a & 255) * (int)(char)(b & 255);\n"
    "    s += (int)(char)((a >> 8) & 255) * (int)(char)((b >> 8) & 255);\n"
    "    s += (int)(char)((a >> 16) & 255) * (int)(char)((b >> 16) & 255);\n"
    "    s += (int)(char)((a >> 24) & 255) * (int)(char)((b >> 24) & 255);\n"
    "    return s;\n"
    "}\n"
    "#define k_dot4_i8(a, b, c) _acegDot4i8((a), (b), (c))\n";
static const char* OCL_WAVE_PREFIX_FALLBACK =
    "#define K_WAVE_SIZE 1\n"
    "#define K_WAVE_ACTIVE_MASK() 1u\n"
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
        "if (LID>=_o) (w)[LID]=(w)[LID]+_t; barrier(CLK_LOCAL_MEM_FENCE); } } while(0)\n"
    /* 可移植 int8x4 点积累加（OpenCL 走标量展开） */
    "inline int _acegDot4i8(int a, int b, int c) {\n"
    "    int s = c;\n"
    "    s += (int)(char)(a & 255) * (int)(char)(b & 255);\n"
    "    s += (int)(char)((a >> 8) & 255) * (int)(char)((b >> 8) & 255);\n"
    "    s += (int)(char)((a >> 16) & 255) * (int)(char)((b >> 16) & 255);\n"
    "    s += (int)(char)((a >> 24) & 255) * (int)(char)((b >> 24) & 255);\n"
    "    return s;\n"
    "}\n"
    "#define k_dot4_i8(a, b, c) _acegDot4i8((a), (b), (c))\n";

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
    size_t total_len = strlen(name) + body_len + 8192 +
                       strlen(type->extension) + strlen(type->k_zero);
    char* out = (char*)malloc(total_len);

    char conv_macros[512];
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
        "%s%s",
        type->extension,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        type->name,
        conv_macros,
        OCL_ATOMIC_PREFIX,
        use_subgroups ? OCL_WAVE_PREFIX_NATIVE : OCL_WAVE_PREFIX_FALLBACK
    );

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