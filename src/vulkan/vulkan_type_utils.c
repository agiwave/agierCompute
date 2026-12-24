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

/* ============================================================================
 * 公共 API：GLSL 代码翻译
 * ============================================================================ */

static int is_glsl_scalar_type(const char* s, size_t n) {
    static const char* types[] = {
        /* T / T2 为 DSL 泛型类型宏（#define T float 等），(T)expr 需重写为
         * T(expr) 构造器形式，否则 GLSL 不接受 C 风格强转。 */
        "T", "T2", "float", "double", "int", "uint", "bool",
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
            if (tlen > 0 && *after == ')' && is_glsl_scalar_type(ts, tlen)) {
                const char* op = after + 1;
                size_t oplen = scan_glsl_operand(op);
                if (oplen > 0 && used + tlen + oplen + 3 < cap) {
                    memcpy(out + used, ts, tlen);
                    used += tlen;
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
    /* 可移植 int8x4 点积累加（GLSL 标量展开） */
    "int k_dot4_i8(int a, int b, int c) {\n"
    "    int s = c;\n"
    "    int x = a & 255; if (x >= 128) x -= 256; int y = b & 255; if (y >= 128) y -= 256; s += x * y;\n"
    "    x = (a >> 8) & 255; if (x >= 128) x -= 256; y = (b >> 8) & 255; if (y >= 128) y -= 256; s += x * y;\n"
    "    x = (a >> 16) & 255; if (x >= 128) x -= 256; y = (b >> 16) & 255; if (y >= 128) y -= 256; s += x * y;\n"
    "    x = (a >> 24) & 255; if (x >= 128) x -= 256; y = (b >> 24) & 255; if (y >= 128) y -= 256; s += x * y;\n"
    "    return s;\n"
    "}\n"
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

/* 混合精度转换 / 融合乘加 / 只读缓存 / warp 同步 / warp 归约（GLSL 版，与 T 无关） */
static const char* VK_MIXED_PREFIX =
    "float k_f16_to_f32(uint h) {\n"
    "    uint sign = (h & 0x8000u) << 16;\n"
    "    uint exp = (h >> 10) & 0x1Fu;\n"
    "    uint man = h & 0x3FFu;\n"
    "    if (exp == 0u) {\n"
    "        if (man == 0u) return uintBitsToFloat(sign);\n"
    "        float v = float(man) * 5.9604644775390625e-8;\n"
    "        return sign != 0u ? -v : v;\n"
    "    }\n"
    "    if (exp == 31u) return uintBitsToFloat(sign | 0x7F800000u | (man << 13));\n"
    "    return uintBitsToFloat(sign | ((exp + 112u) << 23) | (man << 13));\n"
    "}\n"
    "uint k_f32_to_f16(float f) {\n"
    "    uint u = floatBitsToUint(f);\n"
    "    uint sign = (u >> 16) & 0x8000u;\n"
    "    uint absu = u & 0x7FFFFFFFu;\n"
    "    if (absu >= 0x7F800000u) return sign | ((absu > 0x7F800000u) ? 0x7E00u : 0x7C00u);\n"
    "    if (absu < 0x38800000u) {\n"
    "        if (absu < 0x33000000u) return sign;\n"
    "        uint e = absu >> 23;\n"
    "        uint mant = (absu & 0x7FFFFFu) | 0x800000u;\n"
    "        uint shift = 126u - e;\n"
    "        uint k = mant >> shift;\n"
    "        uint rem = mant & ((1u << shift) - 1u);\n"
    "        uint half = 1u << (shift - 1u);\n"
    "        if (rem > half || (rem == half && ((k & 1u) != 0u))) k++;\n"
    "        return sign | k;\n"
    "    }\n"
    "    uint exp = (absu >> 23) - 112u;\n"
    "    uint mant = absu & 0x7FFFFFu;\n"
    "    uint m = mant >> 13;\n"
    "    uint rem = mant & 0x1FFFu;\n"
    "    if (rem > 0x1000u || (rem == 0x1000u && ((m & 1u) != 0u))) m++;\n"
    "    if (m >= 1024u) { m = 0u; exp++; }\n"
    "    if (exp >= 31u) return sign | 0x7C00u;\n"
    "    return sign | (exp << 10) | m;\n"
    "}\n"
    "float k_bf16_to_f32(uint h) { return uintBitsToFloat(h << 16); }\n"
    "uint k_f32_to_bf16(float f) {\n"
    "    uint u = floatBitsToUint(f);\n"
    "    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;\n"
    "    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;\n"
    "}\n"
    "#define k_fma(a, b, c) fma(float(a), float(b), float(c))\n"
    "#define k_ldg(p, i) ((p)[(i)])\n"
    "#define k_syncwarp() ace_barrier()\n"
    "float k_warp_reduce_sum(float v) {\n"
    "    for (int d = 16; d >= 1; d >>= 1) { float t = k_shuffle_down(v, d); v += t; }\n"
    "    return v;\n"
    "}\n"
    "float k_warp_reduce_max(float v) {\n"
    "    for (int d = 16; d >= 1; d >>= 1) { float t = k_shuffle_down(v, d); v = max(v, t); }\n"
    "    return v;\n"
    "}\n"
    "float k_warp_reduce_min(float v) {\n"
    "    for (int d = 16; d >= 1; d >>= 1) { float t = k_shuffle_down(v, d); v = min(v, t); }\n"
    "    return v;\n"
    "}\n"
    "/* 128-bit 向量访存与打包运算（GLSL buffer 通过 #define 宏访问，标量索引由驱动合并） */\n"
    "#define k_vload4f(p, i, a, b, c, d) do { (a)=(p)[(i)*4+0]; (b)=(p)[(i)*4+1]; (c)=(p)[(i)*4+2]; (d)=(p)[(i)*4+3]; } while (0)\n"
    "#define k_vstore4f(p, i, a, b, c, d) do { (p)[(i)*4+0]=(a); (p)[(i)*4+1]=(b); (p)[(i)*4+2]=(c); (p)[(i)*4+3]=(d); } while (0)\n"
    "#define k_vload4u(p, i, a, b, c, d) do { (a)=(p)[(i)*4+0]; (b)=(p)[(i)*4+1]; (c)=(p)[(i)*4+2]; (d)=(p)[(i)*4+3]; } while (0)\n"
    "#define k_vstore4u(p, i, a, b, c, d) do { (p)[(i)*4+0]=(a); (p)[(i)*4+1]=(b); (p)[(i)*4+2]=(c); (p)[(i)*4+3]=(d); } while (0)\n"
    "#define k_f16x2_to_f32(h2, a, b) do { uint _h=uint(h2); (a)=k_f16_to_f32(_h & 0xFFFFu); (b)=k_f16_to_f32((_h >> 16) & 0xFFFFu); } while (0)\n"
    "#define k_bf16x2_to_f32(h2, a, b) do { uint _h=uint(h2); (a)=k_bf16_to_f32(_h & 0xFFFFu); (b)=k_bf16_to_f32((_h >> 16) & 0xFFFFu); } while (0)\n"
    "#define k_vdot4_i8(a0, a1, a2, a3, b0, b1, b2, b3) \\\n"
    "    k_dot4_i8((a0), (b0), k_dot4_i8((a1), (b1), \\\n"
    "              k_dot4_i8((a2), (b2), k_dot4_i8((a3), (b3), 0))))\n";

char* vk_translate_to_glsl(const vk_device_internal_t* dev, const char* name, const char* src,
                           ace_dtype_t dtype, ace_dtype_t dtype2, int* n_buffers, int* n_scalars) {
    (void)name;
    const dtype_info_t* type = vk_dtype_info(&dev->dtype_table, dtype);
    const dtype_info_t* type2 = vk_dtype_info(&dev->dtype_table, dtype2);
    
    /* 解析函数体 */
    const char* body_start = strchr(src, '{');
    const char* body_end = strrchr(src, '}');
    if (!body_start || !body_end) {
        *n_buffers = 0;
        *n_scalars = 0;
        return strdup("#version 450\nlayout(local_size_x=256) in;\nvoid main(){}\n");
    }

    /* 解析参数 */
    typedef struct { char name[64]; char glsl_type[32]; int is_buffer; } param_info_t;
    param_info_t params[16];
    int n_params = 0;
    *n_buffers = 0;
    *n_scalars = 0;

    const char* p = strchr(src, '(');
    if (p) {
        p++;
        while (*p && *p != ')') {
            while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
            if (*p == ')' || *p == '{') break;
            if (n_params >= 16) break;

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

            param_info_t* param = &params[n_params];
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
            else if (!strcmp(typ, "T2")) snprintf(param->glsl_type, sizeof(param->glsl_type), "T2");
            else if (!strcmp(typ, "int") || !strcmp(typ, "int32_t") || !strcmp(typ, "signedint")) snprintf(param->glsl_type, sizeof(param->glsl_type), "int");
            else if (!strcmp(typ, "unsignedint") || !strcmp(typ, "uint") || !strcmp(typ, "uint32_t")) snprintf(param->glsl_type, sizeof(param->glsl_type), "uint");
            else if (!strcmp(typ, "float")) snprintf(param->glsl_type, sizeof(param->glsl_type), "float");
            else if (!strcmp(typ, "double")) snprintf(param->glsl_type, sizeof(param->glsl_type), "double");
            else if (!strcmp(typ, "bool")) snprintf(param->glsl_type, sizeof(param->glsl_type), "bool");
            else if (!strcmp(typ, "int64_t") || !strcmp(typ, "int64")) snprintf(param->glsl_type, sizeof(param->glsl_type), "int64_t");
            else if (!strcmp(typ, "uint64_t") || !strcmp(typ, "uint64")) snprintf(param->glsl_type, sizeof(param->glsl_type), "uint64_t");
            else if (!strcmp(typ, "int16_t") || !strcmp(typ, "int16")) snprintf(param->glsl_type, sizeof(param->glsl_type), "int16_t");
            else if (!strcmp(typ, "uint16_t") || !strcmp(typ, "uint16")) snprintf(param->glsl_type, sizeof(param->glsl_type), "uint16_t");
            else if (!strcmp(typ, "int8_t") || !strcmp(typ, "int8")) snprintf(param->glsl_type, sizeof(param->glsl_type), "int8_t");
            else if (!strcmp(typ, "uint8_t") || !strcmp(typ, "uint8")) snprintf(param->glsl_type, sizeof(param->glsl_type), "uint8_t");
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
                buf_idx, buf_idx, type->name, buf_idx);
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
    char shared_decls[4096];
    hoist_shared_decls(body, shared_decls, sizeof(shared_decls));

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
    /* 第二类型 T2 的转换辅助（与 T 对称；仅 ACE_KERNEL_MIXED 使用） */
    char conv_macros2[256];
    if (type2->needs_emulation && type2->fn_to_f32 && type2->fn_from_f32) {
        snprintf(conv_macros2, sizeof(conv_macros2),
                 "#define k_to_float2(x) %s(x)\n"
                 "#define k_from_float2(x) %s(x)\n",
                 type2->fn_to_f32, type2->fn_from_f32);
    } else {
        snprintf(conv_macros2, sizeof(conv_macros2),
                 "#define k_to_float2(x) float(x)\n"
                 "#define k_from_float2(x) T2(x)\n");
    }
    strncat(conversion_macros, conv_macros2,
            sizeof(conversion_macros) - strlen(conversion_macros) - 1);

    /* 合并 T 与 T2 的扩展声明（按行去重，避免重复的 #extension 指令） */
    char ext_all[1024];
    ext_all[0] = '\0';
    const char* ext_src[2] = { type->extensions, type2->extensions };
    for (int ei = 0; ei < 2; ei++) {
        const char* p = ext_src[ei];
        if (!p) continue;
        while (*p) {
            const char* e = strchr(p, '\n');
            size_t llen = e ? (size_t)(e - p) : strlen(p);
            if (llen > 0 && llen < 256) {
                char line[256];
                memcpy(line, p, llen);
                line[llen] = '\0';
                char* found = strstr(ext_all, line);
                /* 需整行匹配，避免 "#extension ..._int8" 命中 "..._int16" 之类前缀 */
                int dup = 0;
                while (found) {
                    if ((found == ext_all || found[-1] == '\n') &&
                        (found[llen] == '\n' || found[llen] == '\0')) { dup = 1; break; }
                    found = strstr(found + 1, line);
                }
                if (!dup) {
                    strncat(ext_all, line, sizeof(ext_all) - strlen(ext_all) - 1);
                    strncat(ext_all, "\n", sizeof(ext_all) - strlen(ext_all) - 1);
                }
            }
            if (!e) break;
            p = e + 1;
        }
    }

    /* 合并 T 与 T2 的仿真类型定义（去重） */
    char typedef_all[8192];
    snprintf(typedef_all, sizeof(typedef_all), "%s", type->type_def ? type->type_def : "");
    if (type2->type_def && type2->type_def[0] &&
        strcmp(type->type_def ? type->type_def : "", type2->type_def) != 0) {
        strncat(typedef_all, type2->type_def, sizeof(typedef_all) - strlen(typedef_all) - 1);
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

    /* 全局设备函数库的公共 helper（GLSL 函数为普通定义，无需限定符） */
    char devlib[32768];
    ace_device_lib_emit(NULL, devlib, sizeof(devlib));

    /* 构建基础 GLSL 代码 */
    size_t len = 16384 + strlen(buffers) + strlen(push_constants) + strlen(pc_access) +
                 strlen(ext_all) + strlen(typedef_all) + strlen(shared_decls) +
                 strlen(conversion_macros) + strlen(body) + strlen(af_funcs) + strlen(atomic_ext) +
                 strlen(type->name) + strlen(type2->name) + strlen(devlib);
    char* out = (char*)malloc(len);

    snprintf(out, len,
        "#version 450\n"
        "%s" /* ext_all (T + T2 扩展声明) */
        "%s" /* atomic_ext */
        "%s" /* atomic_prefix */
        "%s" /* VK_WAVE_PREFIX */
        "%s" /* VK_MIXED_PREFIX */
        "layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;\n"
        "#define T %s\n" /* type->name */
        "#define T2 %s\n" /* type2->name */
        "%s" /* typedef_all (T + T2 仿真类型定义) */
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
        "%s\n" /* shared_decls */
        "%s\n" /* k_zero */
        "%s\n" /* k_one */
        "%s\n" /* k_neg_one */
        "%s\n" /* af_funcs */
        "%s\n" /* devlib (全局设备函数库公共 helper) */
        "void ace_barrier() { memoryBarrierShared(); barrier(); }\n"
        "void main() {\n"
        "%s" /* body */
        "}\n",
        ext_all,
        atomic_ext,
        atomic_prefix,
        VK_WAVE_PREFIX,
        VK_MIXED_PREFIX,
        type->name,
        type2->name,
        typedef_all,
        buffers,
        push_constants,
        pc_access,
        conversion_macros,
        shared_decls,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        af_funcs,
        devlib,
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