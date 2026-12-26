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
#include "../ace_backend_api.h"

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
/* 把内核源码中的 C 多词整型类型替换为 GLSL 类型（unsigned int -> uint 等）。
 * GLSL 中 unsigned / signed 是保留字且没有多词类型写法。 */
static char* rewrite_c_int_types(const char* src) {
    static const struct { const char* from; const char* to; } rules[] = {
        {"unsigned int", "uint"},
        {"unsigned short", "uint16_t"},
        {"unsigned char", "uint8_t"},
        {"signed char", "int8_t"},
        {"signed int", "int"},
        {"unsigned long", "uint"},
        {"long long", "int"},
    };
    size_t cap = strlen(src) * 2 + 256;
    char* out = (char*)malloc(cap);
    if (!out) return NULL;
    size_t o = 0;
    const char* p = src;
    while (*p) {
        int matched = 0;
        if (isalpha((unsigned char)*p) || *p == '_') {
            for (size_t r = 0; r < sizeof(rules) / sizeof(rules[0]); r++) {
                size_t fl = strlen(rules[r].from);
                if (strncmp(p, rules[r].from, fl) == 0 &&
                    !(isalnum((unsigned char)p[fl]) || p[fl] == '_')) {
                    /* 确认是独立类型词（前一个字符不是标识符字符） */
                    int prev_ok = (p == src) || !(isalnum((unsigned char)p[-1]) || p[-1] == '_');
                    if (prev_ok) {
                        size_t tl = strlen(rules[r].to);
                        if (o + tl + 1 < cap) {
                            memcpy(out + o, rules[r].to, tl);
                            o += tl;
                        }
                        p += fl;
                        matched = 1;
                        break;
                    }
                }
            }
        }
        if (!matched) {
            if (o + 2 < cap) out[o++] = *p;
            p++;
        }
    }
    out[o] = '\0';
    return out;
}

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
    /* 固定宽度 subgroup 原语：转发到 _aceg_vk_shfl_*_w（在 #define T 之后定义），
     * 保证 subgroup 内建始终在一致控制流中执行，再做局部选择。 */
    "#define K_SHUFFLE_UP_W(v, d, w) _aceg_vk_shfl_up_w((v), (d), (w))\n"
    "#define K_SHUFFLE_DOWN_W(v, d, w) _aceg_vk_shfl_down_w((v), (d), (w))\n"
    "#define K_SHUFFLE_XOR_W(v, m, w) _aceg_vk_shfl_xor_w((v), (m), (w))\n"
    "#define k_wave_size() K_WAVE_SIZE\n"
    "#define k_wave_active_mask() K_WAVE_ACTIVE_MASK()\n"
    "#define k_shuffle(v, lane) K_SHUFFLE(v, lane)\n"
    "#define k_shuffle_up(v, d) K_SHUFFLE_UP(v, d)\n"
    "#define k_shuffle_down(v, d) K_SHUFFLE_DOWN(v, d)\n"
    "#define k_shuffle_xor(v, m) K_SHUFFLE_XOR(v, m)\n"
    "#define k_shuffle_up_w(v, d, w) K_SHUFFLE_UP_W(v, d, w)\n"
    "#define k_shuffle_down_w(v, d, w) K_SHUFFLE_DOWN_W(v, d, w)\n"
    "#define k_shuffle_xor_w(v, m, w) K_SHUFFLE_XOR_W(v, m, w)\n"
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
    "float k_f16_to_f32(uint16_t h16) {\n"
    "    uint h = uint(h16);\n"
    "    uint sign = (h & 0x8000u) << 16;\n"
    "    uint exp = (h >> 10) & 0x1Fu;\n"
    "    uint man = h & 0x3FFu;\n"
    "    if (exp == 0u) {\n"
    "        if (man == 0u) return uintBitsToFloat(sign);\n"
    "        float v = float(man) * 5.9604644775390625e-8;\n"
    "        return sign != 0u ? -v : v;\n"
    "    }\n"
    "    if (exp == 31u) return uintBitsToFloat(sign | (man != 0u ? 0x7FC00000u : 0x7F800000u) | (man << 13));\n"
    "    return uintBitsToFloat(sign | ((exp + 112u) << 23) | (man << 13));\n"
    "}\n"
    "uint16_t k_f32_to_f16(float f) {\n"
    "    uint u = floatBitsToUint(f);\n"
    "    uint sign = (u >> 16) & 0x8000u;\n"
    "    uint absu = u & 0x7FFFFFFFu;\n"
    "    if (absu >= 0x7F800000u) return uint16_t(sign | ((absu > 0x7F800000u) ? 0x7E00u : 0x7C00u));\n"
    "    if (absu < 0x38800000u) {\n"
    "        if (absu < 0x33000000u) return uint16_t(sign);\n"
    "        uint e = absu >> 23;\n"
    "        uint mant = (absu & 0x7FFFFFu) | 0x800000u;\n"
    "        uint shift = 126u - e;\n"
    "        uint k = mant >> shift;\n"
    "        uint rem = mant & ((1u << shift) - 1u);\n"
    "        uint halfv = 1u << (shift - 1u);\n"
    "        if (rem > halfv || (rem == halfv && ((k & 1u) != 0u))) k++;\n"
    "        return uint16_t(sign | k);\n"
    "    }\n"
    "    uint exp = (absu >> 23) - 112u;\n"
    "    uint mant = absu & 0x7FFFFFu;\n"
    "    uint m = mant >> 13;\n"
    "    uint rem = mant & 0x1FFFu;\n"
    "    if (rem > 0x1000u || (rem == 0x1000u && ((m & 1u) != 0u))) m++;\n"
    "    if (m >= 1024u) { m = 0u; exp++; }\n"
    "    if (exp >= 31u) return uint16_t(sign | 0x7C00u);\n"
    "    return uint16_t(sign | (exp << 10) | m);\n"
    "}\n"
    "float k_bf16_to_f32(uint16_t h16) { uint h = uint(h16); return uintBitsToFloat(h << 16); }\n"
    "uint16_t k_f32_to_bf16(float f) {\n"
    "    uint u = floatBitsToUint(f);\n"
    "    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);\n"
    "    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);\n"
    "}\n"
    "#define k_fma(a, b, c) fma(float(a), float(b), float(c))\n"
    "#define k_ldg(p, i) ((p)[(i)])\n"
    "#define k_syncwarp() ace_barrier()\n"
    /* GLSL 无独立的 device/system 两级 fence，均映射为全内存屏障 */
    "#define k_threadfence() memoryBarrier()\n"
    "#define k_threadfence_system() memoryBarrier()\n"
    "float k_warp_reduce_sum(float v) { return subgroupAdd(v); }\n"
    "float k_warp_reduce_max(float v) { return subgroupMax(v); }\n"
    "float k_warp_reduce_min(float v) { return subgroupMin(v); }\n"
    "/* 128-bit 向量访存与打包运算（GLSL buffer 通过 #define 宏访问，标量索引由驱动合并） */\n"
    "#define k_vload4f(p, i, a, b, c, d) do { (a)=(p)[(i)*4+0]; (b)=(p)[(i)*4+1]; (c)=(p)[(i)*4+2]; (d)=(p)[(i)*4+3]; } while (false)\n"
    "#define k_vstore4f(p, i, a, b, c, d) do { (p)[(i)*4+0]=(a); (p)[(i)*4+1]=(b); (p)[(i)*4+2]=(c); (p)[(i)*4+3]=(d); } while (false)\n"
    "#define k_vload4u(p, i, a, b, c, d) do { (a)=(p)[(i)*4+0]; (b)=(p)[(i)*4+1]; (c)=(p)[(i)*4+2]; (d)=(p)[(i)*4+3]; } while (false)\n"
    "#define k_vstore4u(p, i, a, b, c, d) do { (p)[(i)*4+0]=(a); (p)[(i)*4+1]=(b); (p)[(i)*4+2]=(c); (p)[(i)*4+3]=(d); } while (false)\n"
    "#define k_vload4f_a(p, i, a, b, c, d) k_vload4f(p, i, a, b, c, d)\n"
    "#define k_vstore4f_a(p, i, a, b, c, d) k_vstore4f(p, i, a, b, c, d)\n"
    "#define k_vload4u_a(p, i, a, b, c, d) k_vload4u(p, i, a, b, c, d)\n"
    "#define k_vstore4u_a(p, i, a, b, c, d) k_vstore4u(p, i, a, b, c, d)\n"
    "#define k_f16x2_to_f32(h2, a, b) do { uint _h=uint(h2); (a)=k_f16_to_f32(uint16_t(_h & 0xFFFFu)); (b)=k_f16_to_f32(uint16_t((_h >> 16) & 0xFFFFu)); } while (false)\n"
    "#define k_bf16x2_to_f32(h2, a, b) do { uint _h=uint(h2); (a)=k_bf16_to_f32(uint16_t(_h & 0xFFFFu)); (b)=k_bf16_to_f32(uint16_t((_h >> 16) & 0xFFFFu)); } while (false)\n"
    "float k_f16x2_dot(uint a, uint b, float c) {\n"
    "    float a0 = k_f16_to_f32(uint16_t(a & 0xFFFFu));\n"
    "    float a1 = k_f16_to_f32(uint16_t((a >> 16) & 0xFFFFu));\n"
    "    float b0 = k_f16_to_f32(uint16_t(b & 0xFFFFu));\n"
    "    float b1 = k_f16_to_f32(uint16_t((b >> 16) & 0xFFFFu));\n"
    "    return c + a0 * b0 + a1 * b1;\n"
    "}\n"
    "#define k_vdot4_i8(a0, a1, a2, a3, b0, b1, b2, b3) \\\n"
    "    k_dot4_i8(int(a0), int(b0), k_dot4_i8(int(a1), int(b1), \\\n"
    "              k_dot4_i8(int(a2), int(b2), k_dot4_i8(int(a3), int(b3), 0))))\n";

/* 非核心 subgroup 类型（16/8 位、仿真类型等）的降级实现：
 * GLSL 450 核心的 subgroup 内建仅保证 float/int/uint（64 位需扩展），
 * 对其它 dtype 直接注入恒等函数，避免要求 GL_EXT_shader_subgroup_extended_types_*。 */
static const char* VK_SUBGROUP_REDUCE_FALLBACK =
    "T _aceg_vk_shfl_up_w(T v, int d, int w) { return v; }\n"
    "T _aceg_vk_shfl_down_w(T v, int d, int w) { return v; }\n"
    "T _aceg_vk_shfl_xor_w(T v, int m, int w) { return v; }\n"
    "T k_subgroup_reduce_sum(T v, int w) { return v; }\n"
    "T k_subgroup_reduce_max(T v, int w) { return v; }\n"
    "T k_subgroup_reduce_min(T v, int w) { return v; }\n";

/* 固定宽度 subgroup 原语与归约：GLSL 版，T 由 #define T <type> 提供。
 * Vulkan/SPIR-V 要求 subgroup 内建在一致控制流中执行，因此先无条件执行内建，
 * 再用普通分支选择返回值；请求宽度 w > gl_SubgroupSize 时退化为恒等。
 * w == gl_SubgroupSize 时归约直接走原生 subgroupAdd/Max/Min。 */
static const char* VK_SUBGROUP_REDUCE =
    "T _aceg_vk_shfl_up_w(T v, int d, int w) {\n"
    "    T _s = (d == 1) ? subgroupShuffleUp(v, 1) : subgroupShuffleUp(v, d);\n"
    "    int _lane = int(gl_SubgroupInvocationID) % (w);\n"
    "    if ((w) > int(gl_SubgroupSize) || _lane < d) return v;\n"
    "    return _s;\n"
    "}\n"
    "T _aceg_vk_shfl_down_w(T v, int d, int w) {\n"
    "    T _s = (d == 1) ? subgroupShuffleDown(v, 1) : subgroupShuffleDown(v, d);\n"
    "    int _lane = int(gl_SubgroupInvocationID) % (w);\n"
    "    if ((w) > int(gl_SubgroupSize) || _lane + d >= (w)) return v;\n"
    "    return _s;\n"
    "}\n"
    "T _aceg_vk_shfl_xor_w(T v, int m, int w) {\n"
    "    if ((w) <= int(gl_SubgroupSize) && (m) < int(gl_SubgroupSize)) {\n"
    "        if (m == 32) return subgroupShuffleXor(v, 32u);\n"
    "        if (m == 16) return subgroupShuffleXor(v, 16u);\n"
    "        if (m == 8)  return subgroupShuffleXor(v, 8u);\n"
    "        if (m == 4)  return subgroupShuffleXor(v, 4u);\n"
    "        if (m == 2)  return subgroupShuffleXor(v, 2u);\n"
    "        if (m == 1)  return subgroupShuffleXor(v, 1u);\n"
    "        return subgroupShuffleXor(v, uint(m));\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "T k_subgroup_reduce_sum(T v, int w) {\n"
    "    if ((w) <= int(gl_SubgroupSize)) {\n"
    "        if ((w) == int(gl_SubgroupSize)) return subgroupAdd(v);\n"
    "        if (w >= 64) v += _aceg_vk_shfl_xor_w(v, 32, w);\n"
    "        if (w >= 32) v += _aceg_vk_shfl_xor_w(v, 16, w);\n"
    "        if (w >= 16) v += _aceg_vk_shfl_xor_w(v, 8, w);\n"
    "        if (w >= 8)  v += _aceg_vk_shfl_xor_w(v, 4, w);\n"
    "        if (w >= 4)  v += _aceg_vk_shfl_xor_w(v, 2, w);\n"
    "        if (w >= 2)  v += _aceg_vk_shfl_xor_w(v, 1, w);\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "T k_subgroup_reduce_max(T v, int w) {\n"
    "    if ((w) <= int(gl_SubgroupSize)) {\n"
    "        if ((w) == int(gl_SubgroupSize)) return subgroupMax(v);\n"
    "        T _t;\n"
    "        if (w >= 64) { _t = _aceg_vk_shfl_xor_w(v, 32, w); if (_t > v) v = _t; }\n"
    "        if (w >= 32) { _t = _aceg_vk_shfl_xor_w(v, 16, w); if (_t > v) v = _t; }\n"
    "        if (w >= 16) { _t = _aceg_vk_shfl_xor_w(v, 8, w); if (_t > v) v = _t; }\n"
    "        if (w >= 8)  { _t = _aceg_vk_shfl_xor_w(v, 4, w); if (_t > v) v = _t; }\n"
    "        if (w >= 4)  { _t = _aceg_vk_shfl_xor_w(v, 2, w); if (_t > v) v = _t; }\n"
    "        if (w >= 2)  { _t = _aceg_vk_shfl_xor_w(v, 1, w); if (_t > v) v = _t; }\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "T k_subgroup_reduce_min(T v, int w) {\n"
    "    if ((w) <= int(gl_SubgroupSize)) {\n"
    "        if ((w) == int(gl_SubgroupSize)) return subgroupMin(v);\n"
    "        T _t;\n"
    "        if (w >= 64) { _t = _aceg_vk_shfl_xor_w(v, 32, w); if (_t < v) v = _t; }\n"
    "        if (w >= 32) { _t = _aceg_vk_shfl_xor_w(v, 16, w); if (_t < v) v = _t; }\n"
    "        if (w >= 16) { _t = _aceg_vk_shfl_xor_w(v, 8, w); if (_t < v) v = _t; }\n"
    "        if (w >= 8)  { _t = _aceg_vk_shfl_xor_w(v, 4, w); if (_t < v) v = _t; }\n"
    "        if (w >= 4)  { _t = _aceg_vk_shfl_xor_w(v, 2, w); if (_t < v) v = _t; }\n"
    "        if (w >= 2)  { _t = _aceg_vk_shfl_xor_w(v, 1, w); if (_t < v) v = _t; }\n"
    "    }\n"
    "    return v;\n"
    "}\n";

/* ---- 多函数源码支持：把 helper 函数翻译为 GLSL 函数 ---- */
typedef struct {
    char name[64];
    char glsl_type[32];
    int is_buffer;
} vk_param_info_t;

typedef struct {
    char name[64];
    char glsl_type[32];
    int is_ptr;
} vk_hparam_t;

static void vk_map_glsl_type(const char* typ, char* out, size_t cap) {
    if (!strcmp(typ, "T")) snprintf(out, cap, "T");
    else if (!strcmp(typ, "T2")) snprintf(out, cap, "T2");
    else if (!strcmp(typ, "int") || !strcmp(typ, "int32_t") || !strcmp(typ, "signedint")) snprintf(out, cap, "int");
    else if (!strcmp(typ, "unsignedint") || !strcmp(typ, "uint") || !strcmp(typ, "uint32_t")) snprintf(out, cap, "uint");
    else if (!strcmp(typ, "float")) snprintf(out, cap, "float");
    else if (!strcmp(typ, "double")) snprintf(out, cap, "double");
    else if (!strcmp(typ, "bool")) snprintf(out, cap, "bool");
    else if (!strcmp(typ, "int64_t") || !strcmp(typ, "int64")) snprintf(out, cap, "int64_t");
    else if (!strcmp(typ, "uint64_t") || !strcmp(typ, "uint64")) snprintf(out, cap, "uint64_t");
    else if (!strcmp(typ, "int16_t") || !strcmp(typ, "int16") || !strcmp(typ, "short") || !strcmp(typ, "signedshort")) snprintf(out, cap, "int16_t");
    else if (!strcmp(typ, "uint16_t") || !strcmp(typ, "uint16") || !strcmp(typ, "unsignedshort")) snprintf(out, cap, "uint16_t");
    else if (!strcmp(typ, "int8_t") || !strcmp(typ, "int8") || !strcmp(typ, "signedchar") || !strcmp(typ, "char")) snprintf(out, cap, "int8_t");
    else if (!strcmp(typ, "uint8_t") || !strcmp(typ, "uint8") || !strcmp(typ, "unsignedchar")) snprintf(out, cap, "uint8_t");
    else snprintf(out, cap, "T");
}

/* 解析参数列表文本（括号内），返回参数个数。 */
static int vk_parse_params(const char* s, const char* end, vk_hparam_t* out, int max) {
    int n = 0;
    const char* p = s;
    while (p < end && n < max) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) p++;
        if (p >= end || *p == ')') break;
        const char* seg = p;
        const char* q = p;
        while (q < end && *q != ',') q++;
        const char* seg_end = q;
        p = (q < end) ? q + 1 : q;
        while (seg_end > seg && (seg_end[-1] == ' ' || seg_end[-1] == '\t' || seg_end[-1] == '\n' || seg_end[-1] == '\r')) seg_end--;
        if (seg_end <= seg) continue;
        const char* ne = seg_end;
        const char* ns = ne;
        while (ns > seg && (isalnum((unsigned char)ns[-1]) || ns[-1] == '_')) ns--;
        if (ns == ne) continue;
        vk_hparam_t* hp = &out[n];
        size_t nl = (size_t)(ne - ns);
        if (nl >= sizeof(hp->name)) nl = sizeof(hp->name) - 1;
        memcpy(hp->name, ns, nl); hp->name[nl] = '\0';
        const char* t = seg;
        const char* te = ns;
        while (te > t && (te[-1] == ' ' || te[-1] == '\t' || te[-1] == '\n' || te[-1] == '\r')) te--;
        int is_ptr = 0;
        for (const char* r = seg; r < ns; r++) if (*r == '*' || *r == '&') is_ptr = 1;
        char typ[96]; size_t tl = 0;
        for (const char* r = t; r < te; r++) {
            if (*r == '*' || *r == '&' || *r == ' ' || *r == '\t' || *r == '\n' || *r == '\r') continue;
            if (tl + 1 < sizeof(typ)) typ[tl++] = *r;
        }
        typ[tl] = '\0';
        if (strncmp(typ, "const", 5) == 0) memmove(typ, typ + 5, strlen(typ + 5) + 1);
        hp->is_ptr = is_ptr;
        vk_map_glsl_type(typ, hp->glsl_type, sizeof(hp->glsl_type));
        n++;
    }
    return n;
}

static void vk_replace_ident(const char* src, const char* ident, const char* repl,
                             char* dst, size_t cap) {
    size_t used = 0;
    size_t il = strlen(ident);
    const char* p = src;
    while (*p) {
        if (strncmp(p, ident, il) == 0 &&
            (p == src || !(isalnum((unsigned char)p[-1]) || p[-1] == '_')) &&
            !(isalnum((unsigned char)p[il]) || p[il] == '_')) {
            size_t rl = strlen(repl);
            if (used + rl + 1 >= cap) break;
            memcpy(dst + used, repl, rl); used += rl;
            p += il;
        } else {
            if (used + 2 >= cap) break;
            dst[used++] = *p++;
        }
    }
    dst[used] = '\0';
}

/* 把多函数内核拆成入口函数源码 + 翻译好的 GLSL helper 函数集合。 */
static char* vk_split_and_translate_helpers(const char* src, const char* name,
                                            char** entry_out, char** helpers_out) {
    ace_src_func_t funcs[16];
    int nfuncs = ace_split_functions(src, funcs, 16);
    int entry_idx = -1;
    ace_find_entry_func(funcs, nfuncs, name, &entry_idx);
    if (nfuncs <= 1 || entry_idx < 0) return NULL;

    char* glsl_helpers = (char*)calloc(1, 65536);
    if (!glsl_helpers) return NULL;
    char* entry = (char*)malloc((size_t)(funcs[entry_idx].end - funcs[entry_idx].start) + 1);
    if (!entry) { free(glsl_helpers); return NULL; }
    size_t entry_len = (size_t)(funcs[entry_idx].end - funcs[entry_idx].start);
    memcpy(entry, funcs[entry_idx].start, entry_len);
    entry[entry_len] = '\0';

    for (int fi = 0; fi < nfuncs; fi++) {
        if (fi == entry_idx) continue;
        if (!funcs[fi].name[0]) continue;   /* 类型声明块：Vulkan 后端不参与翻译 */
        const char* fs = funcs[fi].start;
        const char* fe = funcs[fi].end;
        const char* lbrace = strchr(fs, '{');
        if (!lbrace || lbrace >= fe) continue;
        const char* lparen = strchr(fs, '(');
        if (!lparen || lparen >= lbrace) continue;
        /* 定位函数名，再从函数名前提取返回类型（支持多词类型） */
        const char* fn_end = lparen;
        while (fn_end > fs && (fn_end[-1] == ' ' || fn_end[-1] == '\t')) fn_end--;
        const char* fn_start = fn_end;
        while (fn_start > fs && (isalnum((unsigned char)fn_start[-1]) || fn_start[-1] == '_')) fn_start--;
        const char* ret_end = fn_start;
        while (ret_end > fs && (ret_end[-1] == ' ' || ret_end[-1] == '\t' || ret_end[-1] == '\n' || ret_end[-1] == '\r')) ret_end--;
        char retty[64]; size_t rtl = 0;
        for (const char* q = fs; q < ret_end && rtl + 1 < sizeof(retty); q++) {
            if (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') continue;
            retty[rtl++] = *q;
        }
        retty[rtl] = '\0';
        if (strncmp(retty, "static", 6) == 0) memmove(retty, retty + 6, strlen(retty + 6) + 1);
        if (strncmp(retty, "inline", 6) == 0) memmove(retty, retty + 6, strlen(retty + 6) + 1);
        char glsl_ret[32];
        vk_map_glsl_type(retty, glsl_ret, sizeof(glsl_ret));

        const char* rparen = lparen;
        { int depth = 0; for (const char* q = lparen; q < lbrace; q++) { if (*q == '(') depth++; else if (*q == ')') { depth--; if (depth == 0) { rparen = q; break; } } } }
        vk_hparam_t hp[16];
        int nhp = vk_parse_params(lparen + 1, rparen, hp, 16);
        int has_ptr = 0;
        for (int k = 0; k < nhp; k++) if (hp[k].is_ptr) has_ptr = 1;

        const char* body_s = lbrace + 1;
        const char* body_e = fe - 1;
        while (body_e > body_s && *body_e != '}') body_e--;
        size_t blen = (size_t)(body_e - body_s);
        char* body_raw = (char*)malloc(blen + 1);
        if (!body_raw) continue;
        memcpy(body_raw, body_s, blen); body_raw[blen] = '\0';
        char* body_i = rewrite_c_int_types(body_raw);
        if (body_i) { free(body_raw); body_raw = body_i; }
        char* body_c = rewrite_c_casts(body_raw);
        if (body_c) { free(body_raw); body_raw = body_c; }
        /* 重命名非指针参数：避免与入口函数的 push-constant 宏（如 #define D pc.s4）冲突 */
        char hp_new[16][80];
        for (int k = 0; k < nhp; k++) {
            snprintf(hp_new[k], sizeof(hp_new[k]), "_vk_%s", hp[k].name);
            if (hp[k].is_ptr) continue;
            char* nxt = (char*)malloc(strlen(body_raw) * 3 + 4096);
            if (!nxt) continue;
            vk_replace_ident(body_raw, hp[k].name, hp_new[k], nxt, strlen(body_raw) * 3 + 4096);
            free(body_raw);
            body_raw = nxt;
        }

        if (!has_ptr) {
            size_t used = strlen(glsl_helpers);
            used += (size_t)snprintf(glsl_helpers + used, 65536 - used, "%s %s(", glsl_ret, funcs[fi].name);
            int first = 1;
            for (int k = 0; k < nhp; k++) {
                if (hp[k].is_ptr) continue;
                used += (size_t)snprintf(glsl_helpers + used, 65536 - used, "%s%s %s",
                                         first ? "" : ", ", hp[k].glsl_type, hp_new[k]);
                first = 0;
            }
            snprintf(glsl_helpers + used, 65536 - used, ") {\n%s\n}\n", body_raw);
        } else {
            int spec = 0;
            size_t used = strlen(glsl_helpers);
            const char* scan = entry;
            size_t hname_len = strlen(funcs[fi].name);
            char* new_entry = (char*)malloc(strlen(entry) * 3 + 4096);
            if (!new_entry) { free(body_raw); continue; }
            new_entry[0] = '\0';
            const char* ep = entry;
            while ((scan = strstr(ep, funcs[fi].name)) != NULL) {
                int ok = (scan == entry || !(isalnum((unsigned char)scan[-1]) || scan[-1] == '_')) &&
                         !(isalnum((unsigned char)scan[hname_len]) || scan[hname_len] == '_');
                const char* lpar = ok ? strchr(scan + hname_len, '(') : NULL;
                if (!ok || !lpar) {
                    size_t cl = (size_t)(scan - ep) + hname_len;
                    strncat(new_entry, ep, cl);
                    ep = scan + hname_len;
                    continue;
                }
                const char* rpar = lpar;
                { int depth = 0; for (const char* q = lpar; *q; q++) { if (*q == '(') depth++; else if (*q == ')') { depth--; if (depth == 0) { rpar = q; break; } } } }
                char args[16][128];
                int nargs = 0;
                { const char* q = lpar + 1; while (q < rpar && nargs < 16) {
                    while (q < rpar && (*q == ' ' || *q == '\t')) q++;
                    const char* a0 = q; int depth = 0;
                    while (q < rpar && !(*q == ',' && depth == 0)) { if (*q == '(') depth++; else if (*q == ')') depth--; q++; }
                    size_t al = (size_t)(q - a0);
                    while (al > 0 && (a0[al-1] == ' ' || a0[al-1] == '\t')) al--;
                    if (al >= sizeof(args[0])) al = sizeof(args[0]) - 1;
                    memcpy(args[nargs], a0, al); args[nargs][al] = '\0'; nargs++;
                    if (q < rpar) q++;
                } }
                if (nargs == nhp) {
                    char sym[64]; snprintf(sym, sizeof(sym), "%s_vk%d", funcs[fi].name, spec++);
                    char* cur = strdup(body_raw);
                    for (int k = 0; k < nhp && cur; k++) {
                        if (!hp[k].is_ptr) continue;
                        char* nxt = (char*)malloc(strlen(cur) * 3 + 4096);
                        if (!nxt) { free(cur); cur = NULL; break; }
                        vk_replace_ident(cur, hp[k].name, args[k], nxt, strlen(cur) * 3 + 4096);
                        free(cur); cur = nxt;
                    }
                    if (cur) {
                        used += (size_t)snprintf(glsl_helpers + used, 65536 - used, "%s %s(", glsl_ret, sym);
                        int first = 1;
                        for (int k = 0; k < nhp; k++) {
                            if (hp[k].is_ptr) continue;
                            used += (size_t)snprintf(glsl_helpers + used, 65536 - used, "%s%s %s",
                                                     first ? "" : ", ", hp[k].glsl_type, hp_new[k]);
                            first = 0;
                        }
                        used += (size_t)snprintf(glsl_helpers + used, 65536 - used, ") {\n%s\n}\n", cur);
                        free(cur);
                    }
                    size_t cl = (size_t)(scan - ep);
                    strncat(new_entry, ep, cl);
                    strcat(new_entry, sym);
                    strcat(new_entry, "(");
                    int first = 1;
                    for (int k = 0; k < nhp; k++) {
                        if (hp[k].is_ptr) continue;
                        if (!first) strcat(new_entry, ", ");
                        strcat(new_entry, args[k]);
                        first = 0;
                    }
                    strcat(new_entry, ")");
                    ep = rpar + 1;
                    continue;
                }
                size_t cl = (size_t)(scan - ep) + hname_len;
                strncat(new_entry, ep, cl);
                ep = scan + hname_len;
            }
            strcat(new_entry, ep);
            free(entry);
            entry = new_entry;
        }
        free(body_raw);
    }
    *entry_out = entry;
    *helpers_out = glsl_helpers;
    return entry;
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

    if (s[0] == '!' && !(len > 1 && s[1] == '=')) {
        char inner[1024];
        vk_rewrite_cond_expr(s + 1, len - 1, params, n_params, inner, sizeof(inner));
        snprintf(out, cap, "!(%s)", inner);
        return;
    }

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

/* 可移植循环展开注解：GLSL 无对应指令，翻译前删除 ACE_LOOP_UNROLL /
 * ACE_LOOP_UNROLL_N(...) 标记，循环交给着色器编译器自动优化。 */
static int vk_is_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static char* vk_strip_loop_annotations(const char* src) {
    if (!src) return NULL;
    size_t n = strlen(src);
    char* out = (char*)malloc(n + 1);
    if (!out) return NULL;
    size_t w = 0;
    for (size_t i = 0; i < n; ) {
        int at_boundary = (i == 0) || !vk_is_ident_char(src[i - 1]);
        if (at_boundary && strncmp(src + i, "ACE_LOOP_UNROLL_N", 17) == 0 &&
            !vk_is_ident_char(src[i + 17])) {
            size_t j = i + 17;
            while (j < n && (src[j] == ' ' || src[j] == '\t' ||
                             src[j] == '\n' || src[j] == '\r')) j++;
            if (j < n && src[j] == '(') {
                int depth = 0;
                size_t k = j;
                for (; k < n; ++k) {
                    if (src[k] == '(') depth++;
                    else if (src[k] == ')') {
                        depth--;
                        if (depth == 0) { ++k; break; }
                    }
                }
                out[w++] = ' ';
                if (depth == 0) { i = k; continue; }
            }
            out[w++] = ' ';
            i += 17;
            continue;
        }
        if (at_boundary && strncmp(src + i, "ACE_LOOP_UNROLL", 15) == 0 &&
            !vk_is_ident_char(src[i + 15])) {
            out[w++] = ' ';
            i += 15;
            continue;
        }
        out[w++] = src[i++];
    }
    out[w] = '\0';
    return out;
}

char* vk_translate_to_glsl(const vk_device_internal_t* dev, const char* name, const char* src,
                           ace_dtype_t dtype, ace_dtype_t dtype2, int* n_buffers, int* n_scalars) {
    (void)name;
    char* clean_src = vk_strip_loop_annotations(src);
    if (clean_src) src = clean_src;
    const dtype_info_t* type = vk_dtype_info(&dev->dtype_table, dtype);
    const dtype_info_t* type2 = vk_dtype_info(&dev->dtype_table, dtype2);

    /* 多函数源码：helpers 翻译为 GLSL 函数，入口函数单独交由下面流程处理 */
    char* entry_src = NULL;
    char* glsl_helpers = NULL;
    if (vk_split_and_translate_helpers(src, name, &entry_src, &glsl_helpers) && entry_src) {
        src = entry_src;
    } else {
        entry_src = NULL;
        glsl_helpers = NULL;
    }

    /* 解析函数体 */
    const char* body_start = strchr(src, '{');
    const char* body_end = strrchr(src, '}');
    if (!body_start || !body_end) {
        *n_buffers = 0;
        *n_scalars = 0;
        free(clean_src);
        return strdup("#version 450\nlayout(local_size_x=256) in;\nvoid main(){}\n");
    }

    /* 解析参数 */
    vk_param_info_t params[16];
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
            vk_map_glsl_type(typ, param->glsl_type, sizeof(param->glsl_type));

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
            /* 按参数声明的指针元素类型生成 buffer 类型（如 unsigned int* -> uint[]、
             * int* -> int[]、float* -> float[]），使同一内核可混用多种参数类型。 */
            const char* elem_type = params[i].glsl_type;
            if (!elem_type[0]) elem_type = type->name;
            snprintf(buf_decl, sizeof(buf_decl),
                "layout(binding = %d, std430) buffer B%d { %s d%d[]; };\n",
                buf_idx, buf_idx, elem_type, buf_idx);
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

    /* 转换 C 多词整型类型与 C 风格类型转换，然后提升 ACE_SHARED 到全局作用域 */
    char* body_ints = rewrite_c_int_types(body);
    if (body_ints) {
        free(body);
        body = body_ints;
    }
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

    /* 参数或内核体使用 8/16 位整型时补齐显式算术类型与存储扩展 */
    int uses_int8 = 0, uses_int16 = 0;
    for (int i = 0; i < n_params; i++) {
        if (!strcmp(params[i].glsl_type, "int8_t") || !strcmp(params[i].glsl_type, "uint8_t")) uses_int8 = 1;
        if (!strcmp(params[i].glsl_type, "int16_t") || !strcmp(params[i].glsl_type, "uint16_t")) uses_int16 = 1;
    }
    if (strstr(body, "int8_t") || strstr(body, "uint8_t")) uses_int8 = 1;
    if (strstr(body, "int16_t") || strstr(body, "uint16_t")) uses_int16 = 1;

    /* 合并 T 与 T2 的扩展声明（按行去重，避免重复的 #extension 指令） */
    char ext_all[2048];
    ext_all[0] = '\0';
    /* 混合精度前缀（k_f16_to_f32 等）固定使用 uint16_t，需显式 16 位算术类型扩展 */
    strcat(ext_all, "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n");
    if (uses_int8) {
        strcat(ext_all, "#extension GL_EXT_shader_8bit_storage : require\n");
        strcat(ext_all, "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require\n");
    }
    if (uses_int16) {
        strcat(ext_all, "#extension GL_EXT_shader_16bit_storage : require\n");
    }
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
    size_t devlib_cap = ace_device_lib_size(NULL) + 64;
    char* devlib_raw = (char*)malloc(devlib_cap);
    if (!devlib_raw) { free(clean_src); return NULL; }
    ace_device_lib_emit(NULL, devlib_raw, devlib_cap);
    char* devlib_clean = vk_strip_loop_annotations(devlib_raw);
    const char* devlib_in = devlib_clean ? devlib_clean : devlib_raw;
    char* devlib_tmp = rewrite_c_int_types(devlib_in);
    char* devlib_c = rewrite_c_casts(devlib_tmp ? devlib_tmp : devlib_in);
    const char* devlib = devlib_c ? devlib_c : (devlib_tmp ? devlib_tmp : devlib_in);
    const char* helpers_glsl = glsl_helpers ? glsl_helpers : "";

    /* 设备能力编译宏：动态编译时注入实际设备资源上限，供内核按设备特化 */
    char device_macros[256];
    snprintf(device_macros, sizeof(device_macros),
             "#define ACE_DEVICE_MAX_SHARED_MEMORY %u\n"
             "#define ACE_DEVICE_MAX_THREADS %u\n"
             "#define ACE_DEVICE_COMPUTE_UNITS %u\n"
             "#define ACE_DEVICE_WARP_SIZE %u\n",
             (unsigned)dev->dev->props.limits.maxComputeSharedMemorySize,
             (unsigned)dev->dev->props.limits.maxComputeWorkGroupSize[0],
             (unsigned)(dev->dev->props.limits.maxComputeWorkGroupInvocations /
                        (dev->dev->props.limits.maxComputeWorkGroupSize[0] ?
                         dev->dev->props.limits.maxComputeWorkGroupSize[0] : 1)),
             (unsigned)(dev->dev->subgroup_size ? dev->dev->subgroup_size : 0));

    const char* sg_reduce = (dtype == ACE_DTYPE_FLOAT32 || dtype == ACE_DTYPE_INT32)
                                ? VK_SUBGROUP_REDUCE : VK_SUBGROUP_REDUCE_FALLBACK;

    /* 构建基础 GLSL 代码 */
    size_t len = 16384 + strlen(device_macros) + strlen(buffers) + strlen(push_constants) + strlen(pc_access) +
                 strlen(ext_all) + strlen(typedef_all) + strlen(shared_decls) +
                 strlen(conversion_macros) + strlen(body) + strlen(af_funcs) + strlen(atomic_ext) +
                 strlen(type->name) + strlen(type2->name) + strlen(devlib) + strlen(helpers_glsl) +
                 strlen(sg_reduce);
    char* out = (char*)malloc(len);

    snprintf(out, len,
        "#version 450\n"
        "%s" /* device_macros */
        "%s" /* ext_all (T + T2 扩展声明) */
        "%s" /* atomic_ext */
        "%s" /* atomic_prefix */
        "%s" /* VK_WAVE_PREFIX */
        "%s" /* VK_MIXED_PREFIX */
        "%s\n" /* devlib (全局设备函数库公共 helper，置于参数/缓冲宏之前避免命名冲突) */
        "layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;\n"
    "#define T %s\n" /* type->name */
    "#define T2 %s\n" /* type2->name */
    "%s" /* VK_SUBGROUP_REDUCE */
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
        "%s\n" /* 多函数源码 helper */
        "void ace_barrier() { memoryBarrierShared(); barrier(); }\n"
        "void main() {\n"
        "%s" /* body */
        "}\n",
        device_macros,
        ext_all,
        atomic_ext,
        atomic_prefix,
        VK_WAVE_PREFIX,
        VK_MIXED_PREFIX,
        devlib,
        type->name,
        type2->name,
        sg_reduce,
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
        helpers_glsl,
        body
    );

    free(body);
    free(devlib_c);
    free(devlib_tmp);
    free(devlib_clean);
    free(devlib_raw);
    if (glsl_helpers) free(glsl_helpers);
    if (entry_src) free(entry_src);
    free(clean_src);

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