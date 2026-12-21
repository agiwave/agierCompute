/**
 * @file vulkan_type_utils.c
 * @brief Vulkan 类型辅助工具 - 基于设备级别类型表
 *
 * 设计说明:
 * - 所有类型相关信息在 dtype_info_t 表中
 * - 所有内核操作在 kernel_op_t 表中
 * - 本文件只负责：扫描代码、查表、调用注入函数
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <vulkan/vulkan.h>
#include "ace.h"
#include "vulkan_backend.h"
#include "vulkan_kernel_ops_table.h"
#include "../ace_gemv_dsl.h"

/* ============================================================================
 * 公共 API：GLSL 代码翻译
 * ============================================================================ */

static int is_glsl_scalar_type(const char* s, size_t n) {
    static const char* types[] = {
        /* T 为 DSL 泛型类型宏（#define T float 等），(T)expr 需重写为
         * T(expr) 构造器形式，否则 GLSL 不接受 C 风格强转。 */
        "T", "float", "double", "int", "uint", "bool",
        "int64_t", "uint64_t", "float16_t", "uint16_t",
        "int8_t", "uint8_t", "int16_t"
    };
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        if (strlen(types[i]) == n && strncmp(types[i], s, n) == 0) return 1;
    }
    return 0;
}

static size_t scan_glsl_operand(const char* s) {
    size_t i = 0;
    while (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') i++;
    while (s[i] == '!' || s[i] == '~' || s[i] == '+' || s[i] == '-') i++;

    if (s[i] == '(') {
        int depth = 0;
        do {
            if (s[i] == '(') depth++;
            else if (s[i] == ')') depth--;
            i++;
        } while (s[i] && depth > 0);
    } else {
        size_t start = i;
        while (isalnum((unsigned char)s[i]) || s[i] == '_' || s[i] == '.') i++;
        if (i == start) return 0;
    }

    for (;;) {
        if (s[i] == '[') {
            int depth = 0;
            do {
                if (s[i] == '[') depth++;
                else if (s[i] == ']') depth--;
                i++;
            } while (s[i] && depth > 0);
        } else if (s[i] == '(') {
            int depth = 0;
            do {
                if (s[i] == '(') depth++;
                else if (s[i] == ')') depth--;
                i++;
            } while (s[i] && depth > 0);
        } else if (s[i] == '.') {
            i++;
            while (isalnum((unsigned char)s[i]) || s[i] == '_') i++;
        } else {
            break;
        }
    }
    return i;
}

/* GLSL 不支持 C 风格强制类型转换，把 (float)x 转成 float(x)。 */
static char* rewrite_c_casts(const char* src) {
    size_t cap = strlen(src) * 2 + 64;
    char* out = (char*)malloc(cap);
    if (!out) return NULL;
    size_t used = 0;

    for (size_t i = 0; src[i]; ) {
        if (src[i] == '(') {
            const char* t = src + i + 1;
            while (*t == ' ' || *t == '\t' || *t == '\n' || *t == '\r') t++;
            const char* ts = t;
            while (isalnum((unsigned char)*t) || *t == '_') t++;
            size_t tlen = (size_t)(t - ts);
            const char* after = t;
            while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
            /* 多词 C 类型：signed char -> int8_t，unsigned char -> uint8_t */
            const char* cast_t = ts;
            size_t cast_len = tlen;
            if ((tlen == 6 && strncmp(ts, "signed", 6) == 0) ||
                (tlen == 8 && strncmp(ts, "unsigned", 8) == 0)) {
                const char* q = after;
                if (strncmp(q, "char", 4) == 0) {
                    const char* q2 = q + 4;
                    while (*q2 == ' ' || *q2 == '\t' || *q2 == '\n' || *q2 == '\r') q2++;
                    if (*q2 == ')') {
                        cast_t = (tlen == 6) ? "int8_t" : "uint8_t";
                        cast_len = 6;
                        after = q2;
                        tlen = cast_len;
                    }
                }
            }
            if (tlen > 0 && *after == ')' && is_glsl_scalar_type(cast_t, cast_len)) {
                const char* op = after + 1;
                size_t oplen = scan_glsl_operand(op);
                if (oplen > 0 && used + cast_len + oplen + 3 < cap) {
                    /* 保留类型与操作数之间的空格：GLSL 构造器 int(expr) 与
                     * C 转换 (int)expr 语义相同，但若输出 intexpr 会被解析为
                     * 一个标识符（如 int(sx_q[...]) -> intsx_q[...]）。 */
                    memcpy(out + used, cast_t, cast_len);
                    used += cast_len;
                    out[used++] = ' ';
                    out[used++] = '(';
                    memcpy(out + used, op, oplen);
                    used += oplen;
                    out[used++] = ')';
                    i = (size_t)(op - src) + oplen;
                    continue;
                }
            }
        }
        if (used + 1 >= cap) break;
        out[used++] = src[i++];
    }
    out[used] = '\0';
    return out;
}

/* GLSL 要求 shared 变量声明在全局作用域，这里把内核体内的 ACE_SHARED
 * 声明提升到全局，并在原位置留下空白。 */
static void hoist_shared_decls(char* body, char* decls, size_t decls_cap) {
    if (!body || !decls || decls_cap == 0) return;
    decls[0] = '\0';
    size_t used = 0;
    char* p = body;
    while ((p = strstr(p, "ACE_SHARED")) != NULL) {
        char* q = p + strlen("ACE_SHARED");
        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
        if (*q != '(') { p += strlen("ACE_SHARED"); continue; }

        char* close = NULL;
        int depth = 0;
        for (char* r = q; *r; r++) {
            if (*r == '(') depth++;
            else if (*r == ')') {
                depth--;
                if (depth == 0) { close = r; break; }
            }
        }
        if (!close) break;

        char args[3][128];
        int nargs = 0;
        const char* seg = q + 1;
        int inner_depth = 0;
        for (const char* r = q + 1; r <= close; r++) {
            if (r < close) {
                if (*r == '(') inner_depth++;
                else if (*r == ')') inner_depth--;
            }
            if (r == close || (*r == ',' && inner_depth == 0)) {
                if (nargs < 3) {
                    const char* s = seg;
                    const char* e = r;
                    while (s < e && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')) s++;
                    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\n' || e[-1] == '\r')) e--;
                    size_t n = (size_t)(e - s);
                    if (n >= sizeof(args[0])) n = sizeof(args[0]) - 1;
                    memcpy(args[nargs], s, n);
                    args[nargs][n] = '\0';
                }
                nargs++;
                seg = r + 1;
            }
        }

        if (nargs == 3) {
            int written = snprintf(decls + used, decls_cap - used,
                                   "shared %s %s[%s];\n", args[0], args[1], args[2]);
            if (written > 0 && (size_t)written < decls_cap - used) {
                used += (size_t)written;
            }
        }

        char* stmt_end = close + 1;
        char* t = stmt_end;
        while (*t == ' ' || *t == '\t' || *t == '\n' || *t == '\r') t++;
        if (*t == ';') stmt_end = t + 1;
        for (char* r = p; r < stmt_end; r++) {
            if (*r != '\n' && *r != '\r') *r = ' ';
        }
        p = stmt_end;
    }
}

/* 原子操作前缀：GLSL 4.50 内建原子（buffer 声明为 buffer B%d { T dN[]; }，
 * 数组元素可取地址）。
 *
 * 能力分层（vk_detect_device_features 实测）：
 *  - int/uint 原子（atomicAdd/Max/Min/CompSwap/Exchange/Or/And/Xor）：
 *    GLSL 4.50 核心能力，恒可用。注意 atomicOr/And/Xor 的实参必须是
 *    int/uint —— 传 uint 字面量会因重载解析失败（实测）。
 *  - float 原子：需 GL_EXT_shader_atomic_float + shaderBufferFloat32AtomicAdd。
 *    设备不支持时用 int 位模式 CAS 循环仿真（IEEE754 位序对正数单调，
 *    对 add 的精确语义近似；max/min 用位序比较对正数正确）。
 *  - double 原子：需 shaderBufferFloat64AtomicAdd；不支持时同法仿真。
 *
 * 浮点原子扩展声明由翻译器按设备能力追加（见 atomic_ext 拼接处），
 * 避免在不支持的设备上 require 不存在的扩展导致编译失败。 */
/* GLSL 无指针：DSL 的 buffer 指针参数（如 int* acc）被 #define 映射为
 * 数组名（d0）。原子内建要求 l-value 元素，故宏对 ptr 取 [0] —— 对应
 * CUDA/OpenCL/CPU 中"指针指向 buffer 首元素"的语义。
 * 约定：ACE 原子操作作用于 buffer 首元素（ptr[0]）。 */
static const char* VK_ATOMIC_INT_PREFIX =
    "#define atomic_add(ptr, val) atomicAdd(ptr[0], val)\n"
    "#define atomic_max(ptr, val) atomicMax(ptr[0], val)\n"
    "#define atomic_min(ptr, val) atomicMin(ptr[0], val)\n"
    "#define atomic_cas(ptr, cmp, val) atomicCompSwap(ptr[0], cmp, val)\n"
    "#define atomic_xchg(ptr, val) atomicExchange(ptr[0], val)\n"
    "#define atomic_inc(ptr) atomicAdd(ptr[0], 1)\n"
    "#define atomic_dec(ptr) atomicAdd(ptr[0], -1)\n"
    "#define atomic_or(ptr, val) atomicOr(ptr[0], int(val))\n"
    "#define atomic_and(ptr, val) atomicAnd(ptr[0], int(val))\n"
    "#define atomic_xor(ptr, val) atomicXor(ptr[0], int(val))\n";

/* float 原子：原生路径（设备支持 GL_EXT_shader_atomic_float 时）。
 * 扩展声明（#extension GL_EXT_shader_atomic_float : require）由翻译器
 * 在能力检测通过后追加，避免在不支持的设备上 require 失败。 */
static const char* VK_ATOMIC_FLOAT_EXT =
    "#extension GL_EXT_shader_atomic_float : require\n";
/* atomic_add 的宏定义已统一放在 VK_ATOMIC_INT_PREFIX（atomicAdd 对 int/float
 * 均可用）；浮点路径只需扩展声明（atomic_ext 注入），无需重复定义宏。 */
static const char* VK_ATOMIC_FLOAT_NATIVE = "";

/* float 原子：CAS 位模式仿真（设备不支持浮点原子时的降级路径）。
 *
 * 原理：翻译器为每个 buffer 追加同 binding 的 uint 视图（BU%d/du%d），
 * 用 atomicCompSwap 在 uint 视图上做 read-modify-write 循环，循环体内
 * 用 floatBitsToUint / uintBitsToFloat 在两种视图间转换值。
 *
 * 关键限制：GLSL 原子内建只接受 l-value（buffer/shared 变量），
 * 无法从 float* 反查 uint 视图，故仿真以 **函数式宏** 实现：
 *   ATOMIC_ADD_F(view, idx, val)  —— view 为 uint 视图名（du%d），
 *   idx 为元素下标。内核源码中的 atomic_add(ptr, val) 调用在
 *   仿真路径下被重写为 ATOMIC_ADD_F(duN, idx, val)（见 rewrite 逻辑）。
 *
 * 语义：
 *  - add：CAS 循环精确浮点加法（冲突重试，无丢失更新）。
 *  - max/min：CAS 循环 + float 比较（对负数也正确）。
 *  - xchg/inc/dec：CAS 循环。
 *  - cas：CAS 循环实现比较-交换（old==expected 时写入 val）。
 * 或/与/异或：float 位模式的或/与/异或无数学意义，仿真路径不提供
 *  （内核若对 float 用 atomic_or 属误用，编译期即报未定义宏）。
 *
 * 实现方式：GLSL 不支持 statement-expression（GNU `({...})` 扩展，
 * shaderc 实测拒绝），故用 **per-buffer 函数** 而非宏。翻译器在
 * buffer 声明区为每个 float buffer 生成 ace_af_addN(uint[] view,
 * int idx, float val) 等函数（N 为 buffer 序号），函数体直接对
 * uint 视图做 atomicCompSwap CAS 循环。内核源码中的 atomic_add(ptr, v)
 * 在仿真路径下被重写为 ace_af_addN(duN, idx, v)（rewrite 阶段按
 * buffer 名匹配替换）。 */
/* 每个函数直接引用全局 uint 视图数组 du%d（同 binding 双视图）。
 * GLSL 的 atomicCompSwap 只接受 buffer/shared 存储 l-value，不能对函数
 * 参数数组做原子操作，故函数签名不含 view 参数，序号在生成时固化。 */
static const char* VK_AF_FUNC_TMPL =
    /* add：目标位模式基于当前值 + val，需循环内更新 b */
    "float ace_af_add%d(int idx, float val) {\n"
    "    uint b = floatBitsToUint(du%d[idx]); uint oldv; int done = 0;\n"
    "    while (done == 0) {\n"
    "        oldv = atomicCompSwap(du%d[idx], b, b);\n"
    "        if (oldv != b) { b = oldv; }\n"
    "        else { b = floatBitsToUint(uintBitsToFloat(b) + val); }\n"
    "    }\n"
    "    return uintBitsToFloat(oldv);\n"
    "}\n"
    /* max：目标位模式取 max(cur, val)，无变化时退出 */
    "float ace_af_max%d(int idx, float val) {\n"
    "    uint b = floatBitsToUint(du%d[idx]); uint oldv; int done = 0;\n"
    "    while (done == 0) {\n"
    "        oldv = atomicCompSwap(du%d[idx], b, b);\n"
    "        if (oldv != b) { b = oldv; }\n"
    "        else { float cur = uintBitsToFloat(b); if (val > cur) { b = floatBitsToUint(val); } else { done = 1; } }\n"
    "    }\n"
    "    return uintBitsToFloat(oldv);\n"
    "}\n"
    /* min */
    "float ace_af_min%d(int idx, float val) {\n"
    "    uint b = floatBitsToUint(du%d[idx]); uint oldv; int done = 0;\n"
    "    while (done == 0) {\n"
    "        oldv = atomicCompSwap(du%d[idx], b, b);\n"
    "        if (oldv != b) { b = oldv; }\n"
    "        else { float cur = uintBitsToFloat(b); if (val < cur) { b = floatBitsToUint(val); } else { done = 1; } }\n"
    "    }\n"
    "    return uintBitsToFloat(oldv);\n"
    "}\n"
    /* xchg：直接交换为目标值位模式 */
    "float ace_af_xchg%d(int idx, float val) {\n"
    "    uint b = floatBitsToUint(du%d[idx]); uint oldv; int done = 0;\n"
    "    while (done == 0) {\n"
    "        oldv = atomicCompSwap(du%d[idx], b, floatBitsToUint(val));\n"
    "        if (oldv != b) { b = oldv; } else { done = 1; }\n"
    "    }\n"
    "    return uintBitsToFloat(oldv);\n"
    "}\n"
    /* cas：仅当当前值 == cmp 时写 val */
    "float ace_af_cas%d(int idx, float cmp, float val) {\n"
    "    uint b = floatBitsToUint(du%d[idx]); uint oldv; int done = 0;\n"
    "    while (done == 0) {\n"
    "        oldv = atomicCompSwap(du%d[idx], b, b);\n"
    "        if (oldv != b) { b = oldv; }\n"
    "        else { if (uintBitsToFloat(b) == cmp) { b = floatBitsToUint(val); } done = 1; }\n"
    "    }\n"
    "    return uintBitsToFloat(oldv);\n"
    "}\n";

/* warp/subgroup 原语前缀：GL_KHR_shader_subgroup_*（SPIR-V 1.3 subgroup
 * 特性；不支持时 K_SHUFFLE/K_BALLOT 退化为恒等/单 lane 语义，内核仍可编译）。
 * subgroupBallot 返回 uvec4（32 lane 位向量）；K_BALLOT 取 .x 作 32 位掩码。
 * gl_SubgroupSize 为常量表达式，可直接用于 #define。 */
static const char* VK_WAVE_PREFIX =
    "#extension GL_KHR_shader_subgroup_basic : require\n"
    "#extension GL_KHR_shader_subgroup_ballot : require\n"
    "#extension GL_KHR_shader_subgroup_vote : require\n"
    "#extension GL_KHR_shader_subgroup_arithmetic : require\n"
    "#extension GL_KHR_shader_subgroup_shuffle : require\n"
    "#extension GL_KHR_shader_subgroup_shuffle_relative : require\n"
    "#define K_WAVE_SIZE int(gl_SubgroupSize)\n"
    "#define K_WAVE_ACTIVE_MASK() 0x7fffffff\n"
    "#define K_SHUFFLE(v, lane) subgroupBroadcast(v, lane)\n"
    "#define K_SHUFFLE_UP(v, d) subgroupShuffleUp(v, d)\n"
    "#define K_SHUFFLE_DOWN(v, d) subgroupShuffleDown(v, d)\n"
    "#define K_SHUFFLE_XOR(v, m) subgroupShuffleXor(v, m)\n"
    "#define K_BALLOT(pred) int(subgroupBallot(pred).x)\n"
    "#define _ACEG_U2F(u) uintBitsToFloat(u)\n"
    "#define _ACEG_DEVICE\n"
    "#define k_wave_size() K_WAVE_SIZE\n"
    "#define k_wave_active_mask() K_WAVE_ACTIVE_MASK()\n"
    "#define k_shuffle(v, lane) K_SHUFFLE(v, lane)\n"
    "#define k_shuffle_up(v, d) K_SHUFFLE_UP(v, d)\n"
    "#define k_shuffle_down(v, d) K_SHUFFLE_DOWN(v, d)\n"
    "#define k_shuffle_xor(v, m) K_SHUFFLE_XOR(v, m)\n"
    "#define k_ballot(pred) K_BALLOT(pred)\n"
    /* 向量访存辅助：连续 4 分量块（GLSL buffer 数组标量访问） */
    "#define k_vsum4(p, i) ((p)[(i)*4] + (p)[(i)*4+1] + (p)[(i)*4+2] + (p)[(i)*4+3])\n"
    "#define k_vdot4(p, i, a, b, c, d) ((p)[(i)*4]*(a) + (p)[(i)*4+1]*(b) + (p)[(i)*4+2]*(c) + (p)[(i)*4+3]*(d))\n"
    "#define k_vfill4(p, i, v) do { int _vo=(i)*4; (p)[_vo]=(v); (p)[_vo+1]=(v); (p)[_vo+2]=(v); (p)[_vo+3]=(v); } while(false)\n"
    /* 块级语义化归约：使用端 ACE_SHARED(T, work, BSIZE) 提升为全局 shared，结果写入 work[0] */
    "#define k_reduce_sum(v, w) do { (w)[LID]=(v); ace_barrier(); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n) (w)[LID]+=(w)[LID+_h]; ace_barrier(); _n=_h; } } while(false)\n"
    "#define k_reduce_max(v, w) do { (w)[LID]=(v); ace_barrier(); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID]<(w)[LID+_h]) (w)[LID]=(w)[LID+_h]; ace_barrier(); _n=_h; } } while(false)\n"
    "#define k_reduce_min(v, w) do { (w)[LID]=(v); ace_barrier(); " \
        "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID+_h]<(w)[LID]) (w)[LID]=(w)[LID+_h]; ace_barrier(); _n=_h; } } while(false)\n"
    /* 块级语义化前缀扫描（inclusive）：结束后 (w)[LID]=v[0]+...+v[LID]，对任意 block size 正确。
     * 注意 GLSL 不支持 C 风格强转 (T)0，改用构造形式 T(0)（T 由 #define T <type> 提供）。 */
    "#define k_prefix_scan(v, w) do { (w)[LID]=(v); ace_barrier(); " \
        "for (int _o=1; _o<BSIZE; _o<<=1) { T _t=(LID>=_o)?(w)[LID-_o]:T(0); ace_barrier(); " \
        "if (LID>=_o) (w)[LID]=(w)[LID]+_t; ace_barrier(); } } while(false)\n";

/* 可移植 tiled GEMM 语义原语（GLSL 共享内存分块路径）：
 * 64x64 输出块，256 线程，4x4 寄存器块；A/B 分块装入 shared 内存（B 行步长 72 减少 bank 冲突），
 * 屏障使用 ace_barrier()。shared 声明由翻译器在检测到 k_gemm_tile( 时注入。 */
static const char* VK_GEMM_PREFIX =
    "#define k_gemm_tile_off(A_, B_, C_, M_, N_, K_, lda_, ldb_, ldc_, tb_, in_dtype_, BOFF_) do { \\\n"
    "    int _acegM = int(M_); int _acegN = int(N_); int _acegK = int(K_); \\\n"
    "    int _acegLda = int(lda_); int _acegLdb = int(ldb_); int _acegLdc = int(ldc_); \\\n"
    "    int _acegTb = int(tb_); \\\n"
    "    int _acegX = LID & 15; int _acegY = LID >> 4; \\\n"
    "    int _acegBm = BID_Y * 64; int _acegBn = BID_X * 64; \\\n"
    "    float _acegAcc[4][4]; \\\n"
    "    for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "        for (int _acegj = 0; _acegj < 4; _acegj++) _acegAcc[_acegi][_acegj] = 0.0; \\\n"
    "    for (int _acegk0 = 0; _acegk0 < _acegK; _acegk0 += 16) { \\\n"
    "        for (int _acege = 0; _acege < 4; _acege++) { \\\n"
    "            int _acegix = LID + _acege * BSIZE; \\\n"
    "            int _acegr = _acegix >> 4; int _acegc = _acegix & 15; \\\n"
    "            int _aceggm = _acegBm + _acegr; int _aceggk = _acegk0 + _acegc; \\\n"
    "            _acegAs[_acegr * 16 + _acegc] = (_aceggm < _acegM && _aceggk < _acegK) ? ((in_dtype_ == 0) ? (A_)[_aceggm * _acegLda + _aceggk] : k_from_float(float((A_)[_aceggm * _acegLda + _aceggk]))) : K_ZERO; \\\n"
    "        } \\\n"
    "        if (_acegTb != 0) { \\\n"
    "            for (int _acege = 0; _acege < 4; _acege++) { \\\n"
    "                int _acegix = LID + _acege * BSIZE; \\\n"
    "                int _acegcn = _acegix >> 4; int _acegrk = _acegix & 15; \\\n"
    "                int _aceggk = _acegk0 + _acegrk; int _aceggn = _acegBn + _acegcn; \\\n"
    "                T _acegv = K_ZERO; \\\n"
    "                if (_aceggk < _acegK && _aceggn < _acegN) _acegv = (in_dtype_ == 0) ? (B_)[(BOFF_) + _aceggn * _acegLdb + _aceggk] : k_from_float(float((B_)[(BOFF_) + _aceggn * _acegLdb + _aceggk])); \\\n"
    "                _acegBs[_acegrk * 72 + _acegcn] = _acegv; \\\n"
    "            } \\\n"
    "        } else { \\\n"
    "            for (int _acege = 0; _acege < 4; _acege++) { \\\n"
    "                int _acegix = LID + _acege * BSIZE; \\\n"
    "                int _acegrk = _acegix >> 6; int _acegcn = _acegix & 63; \\\n"
    "                int _aceggk = _acegk0 + _acegrk; int _aceggn = _acegBn + _acegcn; \\\n"
    "                T _acegv = K_ZERO; \\\n"
    "                if (_aceggk < _acegK && _aceggn < _acegN) _acegv = (in_dtype_ == 0) ? (B_)[(BOFF_) + _aceggk * _acegLdb + _aceggn] : k_from_float(float((B_)[(BOFF_) + _aceggk * _acegLdb + _aceggn])); \\\n"
    "                _acegBs[_acegrk * 72 + _acegcn] = _acegv; \\\n"
    "            } \\\n"
    "        } \\\n"
    "        ace_barrier(); \\\n"
    "        for (int _acegkk = 0; _acegkk < 16; _acegkk++) { \\\n"
    "            for (int _acegi = 0; _acegi < 4; _acegi++) { \\\n"
    "                float _acega = k_to_float(_acegAs[(_acegY * 4 + _acegi) * 16 + _acegkk]); \\\n"
    "                for (int _acegj = 0; _acegj < 4; _acegj++) { \\\n"
    "                    float _acegb = k_to_float(_acegBs[_acegkk * 72 + (_acegX * 4 + _acegj)]); \\\n"
    "                    _acegAcc[_acegi][_acegj] += _acega * _acegb; \\\n"
    "                } \\\n"
    "            } \\\n"
    "        } \\\n"
    "        ace_barrier(); \\\n"
    "    } \\\n"
    "    for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "        for (int _acegj = 0; _acegj < 4; _acegj++) { \\\n"
    "            int _aceggm = _acegBm + _acegY * 4 + _acegi; \\\n"
    "            int _aceggn = _acegBn + _acegX * 4 + _acegj; \\\n"
    "            if (_aceggm < _acegM && _aceggn < _acegN) \\\n"
    "                (C_)[_aceggm * _acegLdc + _aceggn] = k_from_float(_acegAcc[_acegi][_acegj]); \\\n"
    "        } \\\n"
    "} while(false)\n"
    /* 原有稠密 GEMM 接口保持不变，仅把 B 偏移设为 0 */
    "#define k_gemm_tile(A_, B_, C_, M_, N_, K_, lda_, ldb_, ldc_, tb_, in_dtype_) \\\n"
    "    k_gemm_tile_off(A_, B_, C_, M_, N_, K_, lda_, ldb_, ldc_, tb_, in_dtype_, 0)\n"
    /* MoE 分组 GEMM：按 BID_Y 查专家，B 基址加 e*K*N */
    "#define k_gemm_grouped(A_, B_, C_, N_, K_, E_, G_, GS_, lda_, ldb_, ldc_, tb_, dt_) do { \\\n"
    "    int _acegt = BID_Y * 64; \\\n"
    "    int _acegExp = 0; \\\n"
    "    for (int _acegx = 0; _acegx < int(E_); _acegx++) { \\\n"
    "        if (_acegt >= (G_)[_acegx] && _acegt < (G_)[_acegx] + (GS_)[_acegx]) { _acegExp = _acegx; break; } \\\n"
    "    } \\\n"
    "    int _acegme = (G_)[_acegExp] + (GS_)[_acegExp]; \\\n"
    "    int _acegmlim = _acegt + 64; if (_acegmlim > _acegme) _acegmlim = _acegme; \\\n"
    "    k_gemm_tile_off((A_), (B_), (C_), _acegmlim, (N_), (K_), (lda_), (ldb_), (ldc_), (tb_), (dt_), \\\n"
    "                    _acegExp * int(K_) * int(N_)); \\\n"
    "} while(false)\n";

/* 内核参数信息（翻译器与条件重写共用） */
typedef struct {
    char name[64];
    char glsl_type[32];
    int is_buffer;
} vk_param_info_t;

/* 按参数类型补齐 GLSL 扩展：输出 dtype 可能只是 float，但内核参数里出现
 * int8_t/int16_t 等缓冲区类型时，仍需要显式算术类型扩展，否则 GLSL 报
 * 未知类型（例如 int8 权重的 MoE 分组 GEMM 在 FLOAT32 输出下编译失败）。 */
static void vk_append_ext_unique(char* dst, size_t cap, const char* base,
                                 const char* ext, const char* key) {
    if (!dst || cap == 0 || !ext || !key) return;
    if ((base && strstr(base, key)) || strstr(dst, key)) return;
    size_t used = strlen(dst);
    if (used + 1 >= cap) return;
    strncat(dst, ext, cap - used - 1);
}

static void vk_param_extensions(const vk_param_info_t* params, int n_params,
                                const char* base_ext, char* out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    for (int i = 0; i < n_params; i++) {
        const char* t = params[i].glsl_type;
        if (!strcmp(t, "int8_t") || !strcmp(t, "uint8_t")) {
            vk_append_ext_unique(out, cap, base_ext,
                "#extension GL_EXT_shader_8bit_storage : require\n"
                "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require\n",
                "GL_EXT_shader_explicit_arithmetic_types_int8");
        } else if (!strcmp(t, "int16_t") || !strcmp(t, "uint16_t")) {
            vk_append_ext_unique(out, cap, base_ext,
                "#extension GL_EXT_shader_16bit_storage : require\n"
                "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n",
                "GL_EXT_shader_explicit_arithmetic_types_int16");
        } else if (!strcmp(t, "int64_t") || !strcmp(t, "uint64_t")) {
            vk_append_ext_unique(out, cap, base_ext,
                "#extension GL_EXT_shader_explicit_arithmetic_types : require\n"
                "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n",
                "GL_EXT_shader_explicit_arithmetic_types_int64");
        } else if (!strcmp(t, "float16_t")) {
            vk_append_ext_unique(out, cap, base_ext,
                "#extension GL_EXT_shader_16bit_storage : require\n"
                "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n",
                "GL_EXT_shader_explicit_arithmetic_types_float16");
        } else if (!strcmp(t, "double")) {
            vk_append_ext_unique(out, cap, base_ext,
                "#extension GL_EXT_shader_explicit_arithmetic_types : require\n"
                "#extension GL_EXT_shader_explicit_arithmetic_types_float64 : require\n",
                "GL_EXT_shader_explicit_arithmetic_types_float64");
        }
    }
}

/* 返回标量参数的数值类别：1=int/uint，2=float/double，0=非标量参数 */
static int vk_scalar_param_kind(const vk_param_info_t* params, int n_params,
                                const char* name, size_t len) {
    for (int i = 0; i < n_params; i++) {
        if (params[i].is_buffer) continue;
        if (strlen(params[i].name) != len || strncmp(params[i].name, name, len) != 0) continue;
        const char* t = params[i].glsl_type;
        if (!strcmp(t, "int") || !strcmp(t, "uint")) return 1;
        if (!strcmp(t, "float") || !strcmp(t, "double")) return 2;
        return 0;
    }
    return 0;
}

/* C 允许 int/float 直接作为布尔条件（if (flag)、flag && x），GLSL 要求严格 bool。
 * 这里把条件表达式里的裸标量参数改写成显式比较，覆盖常见可移植内核写法。 */
static void vk_rewrite_cond_expr(const char* s, size_t len,
                                 const vk_param_info_t* params, int n_params,
                                 char* out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    while (len > 0 && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')) { s++; len--; }
    while (len > 0 && (s[len-1] == ' ' || s[len-1] == '\t' || s[len-1] == '\n' || s[len-1] == '\r')) len--;
    if (len == 0) return;

    /* 去掉最外层包裹括号 */
    if (s[0] == '(' && s[len-1] == ')') {
        int depth = 0, wraps = 1;
        for (size_t i = 0; i < len; i++) {
            if (s[i] == '(') depth++;
            else if (s[i] == ')') { depth--; if (depth == 0 && i + 1 < len) { wraps = 0; break; } }
        }
        if (wraps) {
            char inner[1024];
            vk_rewrite_cond_expr(s + 1, len - 2, params, n_params, inner, sizeof(inner));
            snprintf(out, cap, "(%s)", inner);
            return;
        }
    }

    /* 顶层 || / &&：拆分后递归处理两侧 */
    int pdepth = 0, bdepth = 0;
    for (int pass = 0; pass < 2; pass++) {
        const char* op = (pass == 0) ? "||" : "&&";
        size_t oplen = 2;
        pdepth = bdepth = 0;
        for (size_t i = 0; i + 1 < len; i++) {
            char c = s[i];
            if (c == '(') pdepth++;
            else if (c == ')') pdepth--;
            else if (c == '[') bdepth++;
            else if (c == ']') bdepth--;
            if (pdepth == 0 && bdepth == 0 && c == op[0] && s[i+1] == op[1]) {
                char left[1024], right[1024];
                vk_rewrite_cond_expr(s, i, params, n_params, left, sizeof(left));
                vk_rewrite_cond_expr(s + i + oplen, len - i - oplen, params, n_params, right, sizeof(right));
                snprintf(out, cap, "%s %s %s", left, op, right);
                return;
            }
        }
    }

    /* 顶层比较运算：已经是布尔表达式，原样保留 */
    pdepth = bdepth = 0;
    for (size_t i = 0; i < len; i++) {
        char c = s[i];
        if (c == '(') pdepth++;
        else if (c == ')') pdepth--;
        else if (c == '[') bdepth++;
        else if (c == ']') bdepth--;
        if (pdepth != 0 || bdepth != 0) continue;
        if (c == '=' && i + 1 < len && s[i+1] == '=') {
            memcpy(out, s, len); out[len] = '\0'; return;
        }
        if (c == '!' && i + 1 < len && s[i+1] == '=') {
            memcpy(out, s, len); out[len] = '\0'; return;
        }
        if ((c == '<' || c == '>') && i + 1 < len && s[i+1] == '=') {
            memcpy(out, s, len); out[len] = '\0'; return;
        }
        if (c == '<' || c == '>') {
            memcpy(out, s, len); out[len] = '\0'; return;
        }
    }

    /* 逻辑非：!expr -> !(expr') */
    if (s[0] == '!' && !(len > 1 && s[1] == '=')) {
        char inner[1024];
        vk_rewrite_cond_expr(s + 1, len - 1, params, n_params, inner, sizeof(inner));
        snprintf(out, cap, "!(%s)", inner);
        return;
    }

    /* 裸标识符：若是数值标量参数，转成显式比较 */
    int ident = 1;
    for (size_t i = 0; i < len; i++) {
        if (!(isalnum((unsigned char)s[i]) || s[i] == '_')) { ident = 0; break; }
    }
    if (ident) {
        int kind = vk_scalar_param_kind(params, n_params, s, len);
        if (kind == 1) {
            snprintf(out, cap, "((%.*s) != 0)", (int)len, s);
            return;
        }
        if (kind == 2) {
            snprintf(out, cap, "((%.*s) != 0.0)", (int)len, s);
            return;
        }
    }

    memcpy(out, s, len);
    out[len] = '\0';
}

/* 扫描函数体，重写 if/while 的条件表达式 */
static char* vk_rewrite_bool_conditions(const char* body, const vk_param_info_t* params,
                                        int n_params) {
    if (!body) return NULL;
    size_t cap = strlen(body) * 2 + 256;
    char* out = (char*)malloc(cap);
    if (!out) return NULL;
    size_t used = 0;
    size_t n = strlen(body);
    for (size_t i = 0; i < n; ) {
        int is_kw = 0;
        size_t kwlen = 0;
        if (i + 2 <= n && strncmp(body + i, "if", 2) == 0 &&
            (i == 0 || !(isalnum((unsigned char)body[i-1]) || body[i-1] == '_')) &&
            (i + 2 >= n || !(isalnum((unsigned char)body[i+2]) || body[i+2] == '_'))) {
            is_kw = 1; kwlen = 2;
        } else if (i + 5 <= n && strncmp(body + i, "while", 5) == 0 &&
                   (i == 0 || !(isalnum((unsigned char)body[i-1]) || body[i-1] == '_')) &&
                   (i + 5 >= n || !(isalnum((unsigned char)body[i+5]) || body[i+5] == '_'))) {
            is_kw = 1; kwlen = 5;
        }
        if (!is_kw) {
            if (used + 2 >= cap) break;
            out[used++] = body[i++];
            continue;
        }
        size_t j = i + kwlen;
        while (j < n && (body[j] == ' ' || body[j] == '\t' || body[j] == '\n' || body[j] == '\r')) j++;
        if (j >= n || body[j] != '(') {
            if (used + 2 >= cap) break;
            out[used++] = body[i++];
            continue;
        }
        size_t open = j;
        int depth = 0;
        size_t close = open;
        for (size_t k = open; k < n; k++) {
            if (body[k] == '(') depth++;
            else if (body[k] == ')') { depth--; if (depth == 0) { close = k; break; } }
        }
        if (depth != 0) {
            if (used + 2 >= cap) break;
            out[used++] = body[i++];
            continue;
        }
        size_t cond_len = close - open - 1;
        char cond[1024];
        vk_rewrite_cond_expr(body + open + 1, cond_len, params, n_params, cond, sizeof(cond));
        size_t kw_copy = open - i;
        size_t clen = strlen(cond);
        if (used + kw_copy + clen + 4 >= cap) break;
        memcpy(out + used, body + i, kw_copy);
        used += kw_copy;
        out[used++] = '(';
        memcpy(out + used, cond, clen);
        used += clen;
        out[used++] = ')';
        i = close + 1;
    }
    out[used] = '\0';
    return out;
}

char* vk_translate_to_glsl(const vk_device_internal_t* dev, const char* name, const char* src,
                           ace_dtype_t dtype, int* n_buffers, int* n_scalars) {
    (void)name;
    const dtype_info_t* type = vk_dtype_info(&dev->dtype_table, dtype);

    /* 解析函数体 */
    const char* body_start = strchr(src, '{');
    const char* body_end = strrchr(src, '}');
    if (!body_start || !body_end) {
        *n_buffers = 0;
        *n_scalars = 0;
        return strdup("#version 450\nlayout(local_size_x=256) in;\nvoid main(){}\n");
    }

    /* 解析参数 */
    vk_param_info_t params[24];
    int n_params = 0;
    *n_buffers = 0;
    *n_scalars = 0;

    const char* p = strchr(src, '(');
    if (p) {
        p++;
        while (*p && *p != ')') {
            while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
            if (*p == ')' || *p == '{') break;
            if (n_params >= 24) break;

            char raw[160];
            size_t rlen = 0;
            while (*p && *p != ',' && *p != ')') {
                if (rlen + 1 < sizeof(raw)) {
                    raw[rlen++] = (*p == '\t' || *p == '\n' || *p == '\r') ? ' ' : *p;
                }
                p++;
            }
            raw[rlen] = '\0';
            if (*p == ',') p++;

            char* s = raw;
            while (*s == ' ') s++;
            char* e = s + strlen(s);
            while (e > s && e[-1] == ' ') e--;
            *e = '\0';
            if (!*s || strcmp(s, "void") == 0) continue;

            int is_ptr = strchr(s, '*') != NULL || strchr(s, '&') != NULL;
            char* end = e;
            while (end > s && !(isalnum((unsigned char)end[-1]) || end[-1] == '_')) end--;
            char* ns = end;
            while (ns > s && (isalnum((unsigned char)ns[-1]) || ns[-1] == '_')) ns--;
            if (end == ns) continue;

            vk_param_info_t* param = &params[n_params];
            size_t nlen = (size_t)(end - ns);
            if (nlen >= sizeof(param->name)) nlen = sizeof(param->name) - 1;
            memcpy(param->name, ns, nlen);
            param->name[nlen] = '\0';

            char typ[96];
            size_t tl = 0;
            for (char* q = s; q < ns && tl + 1 < sizeof(typ); q++) {
                if (*q == '*' || *q == '&' || *q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') continue;
                typ[tl++] = *q;
            }
            typ[tl] = '\0';
            if (strncmp(typ, "const", 5) == 0) memmove(typ, typ + 5, strlen(typ + 5) + 1);

            if (!strcmp(typ, "T")) snprintf(param->glsl_type, sizeof(param->glsl_type), "T");
            else if (!strcmp(typ, "int") || !strcmp(typ, "int32_t") || !strcmp(typ, "signedint")) snprintf(param->glsl_type, sizeof(param->glsl_type), "int");
            else if (!strcmp(typ, "unsignedint") || !strcmp(typ, "uint") || !strcmp(typ, "uint32_t")) snprintf(param->glsl_type, sizeof(param->glsl_type), "uint");
            else if (!strcmp(typ, "float")) snprintf(param->glsl_type, sizeof(param->glsl_type), "float");
            else if (!strcmp(typ, "double")) snprintf(param->glsl_type, sizeof(param->glsl_type), "double");
            else if (!strcmp(typ, "bool")) snprintf(param->glsl_type, sizeof(param->glsl_type), "bool");
            else if (!strcmp(typ, "int64_t") || !strcmp(typ, "int64")) snprintf(param->glsl_type, sizeof(param->glsl_type), "int64_t");
            else if (!strcmp(typ, "uint64_t") || !strcmp(typ, "uint64")) snprintf(param->glsl_type, sizeof(param->glsl_type), "uint64_t");
            else if (!strcmp(typ, "int16_t") || !strcmp(typ, "int16")) snprintf(param->glsl_type, sizeof(param->glsl_type), "int16_t");
            else if (!strcmp(typ, "uint16_t") || !strcmp(typ, "uint16")) snprintf(param->glsl_type, sizeof(param->glsl_type), "uint16_t");
            else if (!strcmp(typ, "int8_t") || !strcmp(typ, "int8") || !strcmp(typ, "signedchar") || !strcmp(typ, "char")) snprintf(param->glsl_type, sizeof(param->glsl_type), "int8_t");
            else if (!strcmp(typ, "uint8_t") || !strcmp(typ, "uint8") || !strcmp(typ, "unsignedchar")) snprintf(param->glsl_type, sizeof(param->glsl_type), "uint8_t");
            else snprintf(param->glsl_type, sizeof(param->glsl_type), "T");

            param->is_buffer = is_ptr;
            if (is_ptr) (*n_buffers)++; else (*n_scalars)++;
            n_params++;
        }
    }

    /* 构建 push constants */
    char push_constants[1024] = "";
    char pc_access[1024] = "";
    if (*n_scalars > 0) {
        strcpy(push_constants, "layout(push_constant) uniform PC {\n");
        int scalar_idx = 0;
        for (int i = 0; i < n_params; i++) {
            if (!params[i].is_buffer) {
                char line[128];
                snprintf(line, sizeof(line), "  %s s%d;\n", params[i].glsl_type, scalar_idx);
                strcat(push_constants, line);
                char access[128];
                snprintf(access, sizeof(access), "#define %s pc.s%d\n", params[i].name, scalar_idx);
                strcat(pc_access, access);
                scalar_idx++;
            }
        }
        strcat(push_constants, "} pc;\n");
    }

    /* 构建 buffers。
     * 浮点 dtype 且设备不支持浮点原子时，为每个 buffer 追加同 binding 的
     * uint 视图（BU%d），供 CAS 位模式仿真使用（同 binding 双声明已被
     * shaderc 实测接受；描述符集按 binding 绑定，运行时视图一致）。 */
    /* 仅当内核实际使用原子操作、且设备不支持原生浮点原子时才需要 CAS 仿真。
     * 若不加 src 检测，所有 FLOAT32 内核（含 vec_add 等无原子操作者）都会
     * 注入仿真函数与 uint 视图，既浪费又因 GLSL 函数参数数组原子限制而编译失败。 */
    int src_has_atomic = (strstr(src, "atomic_") != NULL);
    /* CAS 仿真仅针对 FLOAT32：INT32 的 atomicAdd 是 GLSL 核心能力，
     * 无需位模式仿真；误触发会生成以浮点位操作的仿真函数导致类型错误。 */
    int is_float32 = (type->size == 4 && strcmp(type->name, "float") == 0);
    int need_uint_view = is_float32 && src_has_atomic &&
                         !dev->dtype_table.features.has_atomic_float;
    char buffers[4096] = "";
    int buf_idx = 0;
    for (int i = 0; i < n_params && buf_idx < *n_buffers; i++) {
        if (params[i].is_buffer) {
            char buf_decl[256];
            snprintf(buf_decl, sizeof(buf_decl),
                "layout(binding = %d, std430) buffer B%d { %s d%d[]; };\n",
                buf_idx, buf_idx, params[i].glsl_type, buf_idx);
            strcat(buffers, buf_decl);
            if (need_uint_view) {
                char uv_decl[256];
                snprintf(uv_decl, sizeof(uv_decl),
                    "layout(binding = %d, std430) buffer BU%d { uint du%d[]; };\n",
                    buf_idx, buf_idx, buf_idx);
                strcat(buffers, uv_decl);
            }
            char def[128];
            snprintf(def, sizeof(def), "#define %s d%d\n", params[i].name, buf_idx);
            strcat(buffers, def);
            buf_idx++;
        }
    }

    /* 提取函数体 */
    size_t body_len = body_end - body_start - 1;
    char* body = (char*)malloc(body_len + 1);
    strncpy(body, body_start + 1, body_len);
    body[body_len] = '\0';

    /* 转换 C 风格类型转换，然后提升 ACE_SHARED 到全局作用域 */
    char* glsl_body = rewrite_c_casts(body);
    if (glsl_body) {
        free(body);
        body = glsl_body;
    }
    char* cond_body = vk_rewrite_bool_conditions(body, params, n_params);
    if (cond_body) {
        free(body);
        body = cond_body;
    }
    char shared_decls[4096];
    hoist_shared_decls(body, shared_decls, sizeof(shared_decls));
    /* 注意：本机 shaderc/spirv-cross 工具链不支持 main 内 shared 声明
     * （"shared not allowed in nested scope"），shared 必须 hoist 到
     * main 外的全局作用域（与既有 k_gemm_tile 注入方式一致）。 */
    if (strstr(body, "k_gemm_tile(") || strstr(body, "k_gemm_grouped(")) {
        size_t sd_len = strlen(shared_decls);
        snprintf(shared_decls + sd_len, sizeof(shared_decls) - sd_len,
                 "shared T _acegAs[64 * 16];\nshared T _acegBs[16 * 72];\n");
    }

    /* 模拟类型使用位转换函数，原生类型使用构造函数 */
    char conversion_macros[512];
    if (type->needs_emulation && type->fn_to_f32 && type->fn_from_f32) {
        snprintf(conversion_macros, sizeof(conversion_macros),
                 "#define k_to_float(x) %s(x)\n"
                 "#define k_from_float(x) %s(x)\n",
                 type->fn_to_f32, type->fn_from_f32);
    } else {
        snprintf(conversion_macros, sizeof(conversion_macros),
                 "#define k_to_float(x) float(x)\n"
                 "#define k_from_float(x) T(x)\n");
    }

    /* 原子操作前缀按设备能力选择：
     *  - int/uint 原子恒可用（GLSL 4.50 核心）；
     *  - float 原子（dtype==FLOAT32 且设备支持）：原生 atomicAdd +
     *    GL_EXT_shader_atomic_float 扩展声明；
     *  - float 原子（dtype==FLOAT32 但设备不支持）：生成 per-buffer
     *    CAS 仿真函数（ace_af_*N），内核源码中的 atomic_add/max/min/
     *    xchg/cas(ptr, ...) 由 rewrite_float_atomics 重写为
     *    ace_af_*N(duN, idx, ...)；
     *  - 其他 dtype（int/uint/double...）：int 前缀恒注入；double 的
     *    float 原子走原生路径需 atomic_float64，不支持时不注入 add
     *    （编译期报错优于静默错误结果）。 */
    char atomic_prefix[2048] = "";
    char atomic_ext[256] = "";
    char af_funcs[16384] = "";
    strcpy(atomic_prefix, VK_ATOMIC_INT_PREFIX);
    if (is_float32 && dev->dtype_table.features.has_atomic_float) {
        strcat(atomic_ext, VK_ATOMIC_FLOAT_EXT);
        strcat(atomic_prefix, VK_ATOMIC_FLOAT_NATIVE);
    }
    if (need_uint_view) {
        /* 为每个 buffer 生成 CAS 仿真函数 */
        for (int b = 0; b < *n_buffers; b++) {
            char fn[4096];
            /* 模板含 15 个 %d（5 个函数 × 3 处 buffer 序号），全部填 b */
            snprintf(fn, sizeof(fn), VK_AF_FUNC_TMPL,
                     b, b, b,  /* add */
                     b, b, b,  /* max */
                     b, b, b,  /* min */
                     b, b, b,  /* xchg */
                     b, b, b); /* cas */
            strncat(af_funcs, fn, sizeof(af_funcs) - strlen(af_funcs) - 1);
        }
    }

    /* 量化 GEMV 已内置化：仅后端内置回退源码仍使用 k_gemv_* 内部 DSL，按需注入。 */
    int need_gemv = (strstr(body, "k_gemv_") != NULL);
    size_t gemv_len = need_gemv
        ? strlen(ACE_GEMV_COMMON_DSL_GLSL) + strlen(ACE_GEMV_Q8_DSL_GLSL) +
          strlen(ACE_GEMV_Q4K_DSL_GLSL) + strlen(ACE_GEMV_Q4_0_DSL_GLSL) +
          strlen(ACE_GEMV_Q8_0_DSL_GLSL) + strlen(ACE_GEMV_Q5K_DSL_GLSL) +
          strlen(ACE_GEMV_Q6K_DSL_GLSL) + strlen(ACE_GEMV_QUANT_DSL_GLSL)
        : 0;
    /* 参数里出现的 int8_t/int16_t 等类型需要对应 GLSL 扩展（即使输出 dtype 为 float） */
    char param_ext[2048];
    vk_param_extensions(params, n_params, type->extensions, param_ext, sizeof(param_ext));

    /* 构建基础 GLSL 代码 */
    size_t len = 16384 + strlen(buffers) + strlen(push_constants) + strlen(pc_access) +
                 strlen(type->extensions) + strlen(param_ext) + strlen(type->type_def) + strlen(shared_decls) +
                 strlen(conversion_macros) + strlen(body) + strlen(af_funcs) + strlen(atomic_ext) +
                 strlen(VK_GEMM_PREFIX) + gemv_len;
    char* out = (char*)malloc(len);

    snprintf(out, len,
        "#version 450\n"
        "%s" /* type->extensions */
        "%s" /* param_ext */
        "%s" /* atomic_ext */
        "%s" /* atomic_prefix */
        "%s" /* VK_WAVE_PREFIX */
        "%s" /* VK_GEMM_PREFIX */
        "%s" /* ACE_GEMV_COMMON_DSL_GLSL */
        "%s" /* ACE_GEMV_Q8_DSL_GLSL */
        "%s" /* ACE_GEMV_Q4K_DSL_GLSL */
        "%s" /* ACE_GEMV_Q4_0_DSL_GLSL */
        "%s" /* ACE_GEMV_Q8_0_DSL_GLSL */
        "%s" /* ACE_GEMV_Q5K_DSL_GLSL */
        "%s" /* ACE_GEMV_Q6K_DSL_GLSL */
        "%s" /* ACE_GEMV_QUANT_DSL_GLSL */
        "layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;\n"
        "#define T %s\n" /* type->name */
        "%s" /* type->type_def */
        "%s" /* buffers */
        "%s" /* push_constants */
        "%s" /* pc_access */
        "#define GID_X int(gl_GlobalInvocationID[0])\n"
        "#define GID_Y int(gl_GlobalInvocationID[1])\n"
        "#define GID_Z int(gl_GlobalInvocationID[2])\n"
        "#define GID (GID_X + int(gl_NumWorkGroups[0] * gl_WorkGroupSize[0]) * (GID_Y + int(gl_NumWorkGroups[1] * gl_WorkGroupSize[1]) * GID_Z))\n"
        "#define LID_X int(gl_LocalInvocationID[0])\n"
        "#define LID_Y int(gl_LocalInvocationID[1])\n"
        "#define LID_Z int(gl_LocalInvocationID[2])\n"
        "#define LID (LID_X + int(gl_WorkGroupSize[0]) * (LID_Y + int(gl_WorkGroupSize[1]) * LID_Z))\n"
        "#define BID_X int(gl_WorkGroupID[0])\n"
        "#define BID_Y int(gl_WorkGroupID[1])\n"
        "#define BID_Z int(gl_WorkGroupID[2])\n"
        "#define BID (BID_X + int(gl_NumWorkGroups[0]) * (BID_Y + int(gl_NumWorkGroups[1]) * BID_Z))\n"
        "#define BSIZE_X int(gl_WorkGroupSize[0])\n"
        "#define BSIZE_Y int(gl_WorkGroupSize[1])\n"
        "#define BSIZE_Z int(gl_WorkGroupSize[2])\n"
        "#define BSIZE (BSIZE_X * BSIZE_Y * BSIZE_Z)\n"
        "#define GRID_X int(gl_NumWorkGroups[0])\n"
        "#define GRID_Y int(gl_NumWorkGroups[1])\n"
        "#define GRID_Z int(gl_NumWorkGroups[2])\n"
        "#define NBLOCKS (GRID_X * GRID_Y * GRID_Z)\n"
        "%s" /* conversion_macros */
        "#define kexp(x) exp(float(x))\n"
        "#define ksqrt(x) sqrt(float(x))\n"
        "#define krsqrt(x) inversesqrt(float(x))\n"
        "#define ktanh(x) tanh(float(x))\n"
        "#define klog(x) log(float(x))\n"
        "#define kpow(x, y) pow(float(x), float(y))\n"
        "#define kabs(x) abs(float(x))\n"
        "#define kmax(a, b) max(float(a), float(b))\n"
        "#define kmin(a, b) min(float(a), float(b))\n"
        "#define fabs(x) abs(x)\n"
        "#define fabsf(x) abs(x)\n"
        "#define sqrtf(x) sqrt(x)\n"
        "#define expf(x) exp(x)\n"
        "#define logf(x) log(x)\n"
        "#define sinf(x) sin(x)\n"
        "#define cosf(x) cos(x)\n"
        "#define tanf(x) tan(x)\n"
        "#define tanhf(x) tanh(x)\n"
        "#define powf(x, y) pow(x, y)\n"
        "#define floorf(x) floor(x)\n"
        "#define ceilf(x) ceil(x)\n"
        "#define fmaxf(a, b) max(a, b)\n"
        "#define fminf(a, b) min(a, b)\n"
        "#define rsqrtf(x) inversesqrt(x)\n"
        "#define ACE_SHARED(type, name, size) shared type name[size]\n"
        "#define BARRIER() ace_barrier()\n"
        "%s\n" /* shared_decls（hoist 到 main 外全局作用域） */
        "%s\n" /* k_zero */
        "%s\n" /* k_one */
        "%s\n" /* k_neg_one */
        "%s\n" /* af_funcs */
        "void ace_barrier() { memoryBarrierShared(); barrier(); }\n"
        "void main() {\n"
        "%s" /* body */
        "}\n",
        type->extensions,
        param_ext,
        atomic_ext,
        atomic_prefix,
        VK_WAVE_PREFIX,
        VK_GEMM_PREFIX,
        need_gemv ? ACE_GEMV_COMMON_DSL_GLSL : "",
        need_gemv ? ACE_GEMV_Q8_DSL_GLSL : "",
        need_gemv ? ACE_GEMV_Q4K_DSL_GLSL : "",
        need_gemv ? ACE_GEMV_Q4_0_DSL_GLSL : "",
        need_gemv ? ACE_GEMV_Q8_0_DSL_GLSL : "",
        need_gemv ? ACE_GEMV_Q5K_DSL_GLSL : "",
        need_gemv ? ACE_GEMV_Q6K_DSL_GLSL : "",
        need_gemv ? ACE_GEMV_QUANT_DSL_GLSL : "",
        type->name,
        type->type_def,
        buffers,
        push_constants,
        pc_access,
        conversion_macros,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        shared_decls,
        af_funcs,
        body
    );

    free(body);

    /* float 原子仿真路径：把内核源码中的 atomic_add/max/min/xchg/cas(ptr, ...)
     * 重写为 ace_af_*N(duN, idx, ...)。ptr 经 #define 映射到 dN，
     * 故在 body 中按 buffer 名匹配 atomic_*(dN...) 调用并替换。
     * 注意：此重写发生在 snprintf 组装之前——body 已经过 rewrite_c_casts，
     * 这里直接在最终 out 的 main 函数体上做文本替换（out 中 body 是原文）。 */
    if (need_uint_view) {
        /* 收集 buffer 名 -> idx 映射（与 buffers 声明一致） */
        char* main_pos = strstr(out, "void main()");
        if (main_pos) {
            /* 对每个 buffer 序号 b，把 atomic_xxx(d<b> ... 替换为 ace_af_xxx<b>(du<b>, idx, ...) */
            for (int b = 0; b < *n_buffers; b++) {
                char pat[64];
                snprintf(pat, sizeof(pat), "d%d", b);
                char* scan = main_pos;
                while ((scan = strstr(scan, pat)) != NULL) {
                    /* 确认是原子调用：向前找 atomic_ 前缀
                     * 简单策略：找 "atomic_add(" / "atomic_max(" 等，参数首项是 dN */
                    static const char* ops[] = {"atomic_add", "atomic_max", "atomic_min",
                                                "atomic_xchg", "atomic_cas", "atomic_inc", "atomic_dec"};
                    int matched = 0;
                    for (int oi = 0; oi < 7; oi++) {
                        size_t plen = strlen(ops[oi]);
                        /* 检查 scan 前是否有 ops[oi] + '(' （允许中间空格） */
                        if (scan >= out + (long)plen) {
                            char* pre = scan - plen;
                            if (strncmp(pre, ops[oi], plen) == 0) {
                                matched = 1;
                                /* 替换：atomic_xxx(dN[a], val) -> ace_af_xxxN(duN, a, val)
                                 * 这里采用保守策略：仅当 dN 后跟 '[' 时处理，
                                 * 提取下标表达式。 */
                                char* bracket = strchr(scan, '[');
                                if (bracket && bracket < scan + 16) {
                                    char* close = strchr(bracket, ']');
                                    if (close) {
                                        /* 构造新调用：在 scan 前插入函数名，删除 atomic_xxx( 和 dN */
                                        /* 简化实现：把 "atomic_add(dN[" 替换为 "ace_af_addN(duN, " */
                                        char old_call[128];
                                        size_t old_len = (size_t)(bracket - pre) + 1; /* 含 '[' */
                                        if (old_len < sizeof(old_call)) {
                                            memcpy(old_call, pre, old_len);
                                            old_call[old_len] = '\0';
                                            char new_call[160];
                                            /* 新函数签名：ace_af_<op><N>(idx, ...)，
                                             * buffer 序号 N 已固化在函数体内（引用全局 duN），
                                             * 不再传 view 参数。 */
                                            snprintf(new_call, sizeof(new_call), "ace_af_%s%d(",
                                                     ops[oi] + 7, b);
                                            /* ops[oi]+7: "atomic_add"->"add", "atomic_max"->"max" 等 */
                                            size_t new_len = strlen(new_call);
                                            size_t rest_len = strlen(close + 1); /* "]" 之后 */
                                            char* rest = close + 1;
                                            char* newbuf = (char*)malloc(new_len + rest_len + 1);
                                            if (newbuf) {
                                                memcpy(newbuf, new_call, new_len);
                                                memcpy(newbuf + new_len, rest, rest_len + 1);
                                                size_t tail_len = strlen(scan + strlen(pat));
                                                char* tail = (char*)malloc(tail_len + 1);
                                                if (tail) {
                                                    memcpy(tail, scan + strlen(pat), tail_len + 1);
                                                    memmove(pre, newbuf, new_len);
                                                    memmove(pre + new_len, tail, tail_len + 1);
                                                    free(newbuf);
                                                    free(tail);
                                                    /* 重新定位 main_pos（memmove 可能移动了它） */
                                                    main_pos = strstr(out, "void main()");
                                                    scan = pre + new_len;
                                                } else {
                                                    free(newbuf);
                                                    scan += strlen(pat);
                                                }
                                            } else {
                                                scan += strlen(pat);
                                            }
                                        } else {
                                            scan += strlen(pat);
                                        }
                                    } else {
                                        scan += strlen(pat);
                                    }
                                } else {
                                    scan += strlen(pat);
                                }
                                break;
                            }
                        }
                    }
                    if (!matched) scan += strlen(pat);
                }
            }
        }
    }

    /* 扫描并注入内核操作（同名操作只注入一次） */
    const char* injected_ops[16];
    int injected_count = 0;
    const char* s = src;
    while (*s) {
        if (islower((unsigned char)*s) && s[1] && islower((unsigned char)s[1]) && s[2] && islower((unsigned char)s[2])) {
            const char* start = s;
            while (islower((unsigned char)*s)) s++;
            if (*s == '(') {
                char func_name[16];
                size_t len = (size_t)(s - start);
                if (len < sizeof(func_name)) {
                    strncpy(func_name, start, len);
                    func_name[len] = '\0';
                    if (func_name[0] == 'k' && func_name[1] && func_name[2]) {
                        const kernel_op_t* op = find_kernel_op(func_name);
                        int already = 0;
                        for (int oi = 0; oi < injected_count; oi++) {
                            if (strcmp(injected_ops[oi], func_name) == 0) { already = 1; break; }
                        }
                        if (op && op->inject && !already && injected_count < 16) {
                            injected_ops[injected_count++] = op->name;
                            /* 查找注入位置：在类型定义之后，void main() 之前 */
                            char* insert_pos = strstr(out, "void main()");
                            if (!insert_pos) insert_pos = out + strlen(out);
                            
                            /* 注入操作实现 */
                            char inject_buf[1024];
                            int inj_len = op->inject(inject_buf, type);
                            if (inj_len > 0) {
                                if (inj_len >= (int)sizeof(inject_buf)) inj_len = (int)sizeof(inject_buf) - 1;
                                inject_buf[inj_len] = '\0';
                                size_t prefix_len = (size_t)(insert_pos - out);
                                size_t new_len = strlen(out) + (size_t)inj_len + 10;
                                char* temp = (char*)malloc(new_len);
                                if (temp) {
                                    memcpy(temp, out, prefix_len);
                                    memcpy(temp + prefix_len, inject_buf, (size_t)inj_len);
                                    memcpy(temp + prefix_len + inj_len, "\n", 1);
                                    strcpy(temp + prefix_len + inj_len + 1, insert_pos);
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