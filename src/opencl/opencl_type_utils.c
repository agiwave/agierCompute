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
    /* 固定宽度 subgroup 原语：XOR mask < w 时天然停留在 w-lane 对齐子组内；
     * up/down 需要按子组内 lane 号显式拦截跨界移位。 */
    "#define K_SHUFFLE_W(v, lane, w) ((w) <= k_wave_size() ? sub_group_shuffle((v), ((int)get_sub_group_local_id() / (w)) * (w) + ((lane) % (w))) : (v))\n"
    "#define K_SHUFFLE_UP_W(v, d, w) ((w) <= k_wave_size() && (int)(get_sub_group_local_id() % (w)) >= (int)(d) ? sub_group_shuffle_up((v), (d)) : (v))\n"
    "#define K_SHUFFLE_DOWN_W(v, d, w) ((w) <= k_wave_size() && (int)(get_sub_group_local_id() % (w)) + (int)(d) < (int)(w) ? sub_group_shuffle_down((v), (d)) : (v))\n"
    "#define K_SHUFFLE_XOR_W(v, m, w) ((w) <= k_wave_size() && (m) < k_wave_size() ? sub_group_shuffle_xor((v), (m)) : (v))\n"
    "#define k_wave_size() K_WAVE_SIZE\n"
    "#define k_wave_active_mask() K_WAVE_ACTIVE_MASK()\n"
    "#define k_shuffle(v, lane) K_SHUFFLE(v, lane)\n"
    "#define k_shuffle_up(v, d) K_SHUFFLE_UP(v, d)\n"
    "#define k_shuffle_down(v, d) K_SHUFFLE_DOWN(v, d)\n"
    "#define k_shuffle_xor(v, m) K_SHUFFLE_XOR(v, m)\n"
    "#define k_shuffle_w(v, lane, w) K_SHUFFLE_W(v, lane, w)\n"
    "#define k_shuffle_up_w(v, d, w) K_SHUFFLE_UP_W(v, d, w)\n"
    "#define k_shuffle_down_w(v, d, w) K_SHUFFLE_DOWN_W(v, d, w)\n"
    "#define k_shuffle_xor_w(v, m, w) K_SHUFFLE_XOR_W(v, m, w)\n"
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
    "#define K_SHUFFLE_W(v, lane, w) (v)\n"
    "#define K_SHUFFLE_UP_W(v, d, w) (v)\n"
    "#define K_SHUFFLE_DOWN_W(v, d, w) (v)\n"
    "#define K_SHUFFLE_XOR_W(v, m, w) (v)\n"
    "#define k_wave_size() K_WAVE_SIZE\n"
    "#define k_wave_active_mask() K_WAVE_ACTIVE_MASK()\n"
    "#define k_shuffle(v, lane) K_SHUFFLE(v, lane)\n"
    "#define k_shuffle_up(v, d) K_SHUFFLE_UP(v, d)\n"
    "#define k_shuffle_down(v, d) K_SHUFFLE_DOWN(v, d)\n"
    "#define k_shuffle_xor(v, m) K_SHUFFLE_XOR(v, m)\n"
    "#define k_shuffle_w(v, lane, w) K_SHUFFLE_W(v, lane, w)\n"
    "#define k_shuffle_up_w(v, d, w) K_SHUFFLE_UP_W(v, d, w)\n"
    "#define k_shuffle_down_w(v, d, w) K_SHUFFLE_DOWN_W(v, d, w)\n"
    "#define k_shuffle_xor_w(v, m, w) K_SHUFFLE_XOR_W(v, m, w)\n"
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

/* 混合精度转换 / 融合乘加 / 只读缓存 / warp 同步（OpenCL 版，与 T 无关） */
static const char* OCL_MIXED_PREFIX =
    "#if defined(__clang__)\n"
    "#define ACE_LOOP_PRAGMA(x) _Pragma(#x)\n"
    "#define ACE_LOOP_UNROLL ACE_LOOP_PRAGMA(unroll)\n"
    "#define ACE_LOOP_UNROLL_N(n) ACE_LOOP_PRAGMA(unroll n)\n"
    "#else\n"
    "#define ACE_LOOP_UNROLL\n"
    "#define ACE_LOOP_UNROLL_N(n)\n"
    "#endif\n"
    "inline float k_f16_to_f32(ushort h) {\n"
    "    uint sign = ((uint)(h & 0x8000u)) << 16;\n"
    "    uint exp = (h >> 10) & 0x1Fu;\n"
    "    uint man = h & 0x3FFu;\n"
    "    if (exp == 0u) {\n"
    "        if (man == 0u) return as_float(sign);\n"
    "        float v = (float)man * 5.9604644775390625e-8f;\n"
    "        return sign ? -v : v;\n"
    "    }\n"
    "    if (exp == 31u) return as_float(sign | (man != 0u ? 0x7FC00000u : 0x7F800000u) | (man << 13));\n"
    "    return as_float(sign | ((exp + 112u) << 23) | (man << 13));\n"
    "}\n"
    "inline ushort k_f32_to_f16(float f) {\n"
    "    uint u = as_uint(f);\n"
    "    uint sign = (u >> 16) & 0x8000u;\n"
    "    uint absu = u & 0x7FFFFFFFu;\n"
    "    if (absu >= 0x7F800000u) return (ushort)(sign | ((absu > 0x7F800000u) ? 0x7E00u : 0x7C00u));\n"
    "    if (absu < 0x38800000u) {\n"
    "        if (absu < 0x33000000u) return (ushort)sign;\n"
    "        uint e = absu >> 23;\n"
    "        uint mant = (absu & 0x7FFFFFu) | 0x800000u;\n"
    "        uint shift = 126u - e;\n"
    "        uint k = mant >> shift;\n"
    "        uint rem = mant & ((1u << shift) - 1u);\n"
    "        uint hval = 1u << (shift - 1u);\n"
    "        if (rem > hval || (rem == hval && (k & 1u))) k++;\n"
    "        return (ushort)(sign | k);\n"
    "    }\n"
    "    uint exp = (absu >> 23) - 112u;\n"
    "    uint mant = absu & 0x7FFFFFu;\n"
    "    uint m = mant >> 13;\n"
    "    uint rem = mant & 0x1FFFu;\n"
    "    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) m++;\n"
    "    if (m >= 1024u) { m = 0u; exp++; }\n"
    "    if (exp >= 31u) return (ushort)(sign | 0x7C00u);\n"
    "    return (ushort)(sign | (exp << 10) | m);\n"
    "}\n"
    "inline float k_bf16_to_f32(ushort h) { return as_float(((uint)h) << 16); }\n"
    "inline ushort k_f32_to_bf16(float f) {\n"
    "    uint u = as_uint(f);\n"
    "    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)((u >> 16) | 0x40u);\n"
    "    return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);\n"
    "}\n"
    "#define k_fma(a, b, c) fma((float)(a), (float)(b), (float)(c))\n"
    "#define k_ldg(p, i) ((p)[(i)])\n"
    "#define k_syncwarp() barrier(CLK_LOCAL_MEM_FENCE)\n"
    /* OpenCL 无独立的 device/system 两级 fence，均映射为全局内存写可见性屏障 */
    "#define k_threadfence() mem_fence(CLK_GLOBAL_MEM_FENCE)\n"
    "#define k_threadfence_system() mem_fence(CLK_GLOBAL_MEM_FENCE)\n"
    "#define k_f16x2_to_f32(h2, a, b) do { \\\n"
    "    unsigned int _h = (unsigned int)(h2); \\\n"
    "    (a) = k_f16_to_f32((ushort)(_h & 0xFFFFu)); \\\n"
    "    (b) = k_f16_to_f32((ushort)((_h >> 16) & 0xFFFFu)); \\\n"
    "} while (0)\n"
    "#define k_bf16x2_to_f32(h2, a, b) do { \\\n"
    "    unsigned int _h = (unsigned int)(h2); \\\n"
    "    (a) = k_bf16_to_f32((ushort)(_h & 0xFFFFu)); \\\n"
    "    (b) = k_bf16_to_f32((ushort)((_h >> 16) & 0xFFFFu)); \\\n"
    "} while (0)\n"
    "inline float k_f16x2_dot(uint a, uint b, float c) {\n"
    "    float a0 = k_f16_to_f32((ushort)(a & 0xFFFFu));\n"
    "    float a1 = k_f16_to_f32((ushort)((a >> 16) & 0xFFFFu));\n"
    "    float b0 = k_f16_to_f32((ushort)(b & 0xFFFFu));\n"
    "    float b1 = k_f16_to_f32((ushort)((b >> 16) & 0xFFFFu));\n"
    "    return c + a0 * b0 + a1 * b1;\n"
    "}\n";

/* 128-bit 向量访存（vload4/vstore4 支持任意地址空间，故用宏使调用点保留原指针限定符）。
 * vload4(i, p) 读 p + 4*i 起 4 个分量；对齐时编译为 128-bit 访存。 */
static const char* OCL_VECTOR_PREFIX =
    "#define k_vload4f(p, i, a, b, c, d) do { \\\n"
    "    float4 _vv = vload4((i), (p)); \\\n"
    "    (a) = _vv.x; (b) = _vv.y; (c) = _vv.z; (d) = _vv.w; \\\n"
    "} while (0)\n"
    "#define k_vstore4f(p, i, a, b, c, d) do { \\\n"
    "    float4 _vv = { (a), (b), (c), (d) }; \\\n"
    "    vstore4(_vv, (i), (p)); \\\n"
    "} while (0)\n"
    "#define k_vload4u(p, i, a, b, c, d) do { \\\n"
    "    uint4 _vv = vload4((i), (p)); \\\n"
    "    (a) = _vv.x; (b) = _vv.y; (c) = _vv.z; (d) = _vv.w; \\\n"
    "} while (0)\n"
    "#define k_vstore4u(p, i, a, b, c, d) do { \\\n"
    "    uint4 _vv = { (a), (b), (c), (d) }; \\\n"
    "    vstore4(_vv, (i), (p)); \\\n"
    "} while (0)\n"
    "#define k_vload4f_a(p, i, a, b, c, d) k_vload4f(p, i, a, b, c, d)\n"
    "#define k_vstore4f_a(p, i, a, b, c, d) k_vstore4f(p, i, a, b, c, d)\n"
    "#define k_vload4u_a(p, i, a, b, c, d) k_vload4u(p, i, a, b, c, d)\n"
    "#define k_vstore4u_a(p, i, a, b, c, d) k_vstore4u(p, i, a, b, c, d)\n"
    "#define k_vdot4_i8(a0, a1, a2, a3, b0, b1, b2, b3) \\\n"
    "    k_dot4_i8((a0), (b0), k_dot4_i8((a1), (b1), \\\n"
    "              k_dot4_i8((a2), (b2), k_dot4_i8((a3), (b3), 0))))\n";

/* warp 级归约：native 走 subgroup shuffle，fallback 因 wave=1 退化为恒等。
 * OpenCL C 不支持函数重载，故用 __typeof__ 宏实现泛型。 */
static const char* OCL_WARP_REDUCE_NATIVE =
    "#define _ACEG_OCL_WRED(NAME, OP) ({ __typeof__(v) _acew = (v); int _ws = k_wave_size(); \\n"
    "    if (_ws >= 64) { __typeof__(v) _t = k_shuffle_down(_acew, 32); _acew = (OP); } \\n"
    "    { __typeof__(v) _t = k_shuffle_down(_acew, 16); _acew = (OP); } \\n"
    "    { __typeof__(v) _t = k_shuffle_down(_acew, 8); _acew = (OP); } \\n"
    "    { __typeof__(v) _t = k_shuffle_down(_acew, 4); _acew = (OP); } \\n"
    "    { __typeof__(v) _t = k_shuffle_down(_acew, 2); _acew = (OP); } \\n"
    "    { __typeof__(v) _t = k_shuffle_down(_acew, 1); _acew = (OP); } \\n"
    "    _acew; })\n"
    "#define k_warp_reduce_sum(v) _ACEG_OCL_WRED(k_warp_reduce_sum, _acew + _t)\n"
    "#define k_warp_reduce_max(v) _ACEG_OCL_WRED(k_warp_reduce_max, fmax(_acew, _t))\n"
    "#define k_warp_reduce_min(v) _ACEG_OCL_WRED(k_warp_reduce_min, fmin(_acew, _t))\n";

static const char* OCL_WARP_REDUCE_FALLBACK =
    "#define k_warp_reduce_sum(v) (v)\n"
    "#define k_warp_reduce_max(v) (v)\n"
    "#define k_warp_reduce_min(v) (v)\n";

/* 固定宽度 subgroup 归约：与 CUDA/HIP 的 XOR butterfly 语义一致，
 * 使用端 v 为私有局部变量（与 OCL_WARP_REDUCE 同样的语句表达式约定）。
 * fallback 下 K_SHUFFLE_XOR_W 为恒等，归约退化为单 lane 恒等。 */
static const char* OCL_SUBGROUP_REDUCE =
    "#define _ACEG_OCL_SGRED(OP, FULL) ({ __typeof__(v) _acesg = (v); "
    "if ((w) <= k_wave_size()) { "
    "if ((w) == k_wave_size()) _acesg = (FULL); "
    "else for (int _aceo = (w) >> 1; _aceo > 0; _aceo >>= 1) { "
    "__typeof__(v) _acet = K_SHUFFLE_XOR_W(_acesg, _aceo, (w)); _acesg = (OP); } } _acesg; })\n"
    "#define k_subgroup_reduce_sum(v, w) _ACEG_OCL_SGRED(_acesg + _acet, sub_group_reduce_add(v))\n"
    "#define k_subgroup_reduce_max(v, w) _ACEG_OCL_SGRED(_acet > _acesg ? _acet : _acesg, sub_group_reduce_max(v))\n"
    "#define k_subgroup_reduce_min(v, w) _ACEG_OCL_SGRED(_acet < _acesg ? _acet : _acesg, sub_group_reduce_min(v))\n";

char* ocl_translate_code(const ocl_device_t* dev, const char* name, const char* src,
                         ace_dtype_t dtype, ace_dtype_t dtype2) {
    const dtype_info_t* type = ocl_dtype_info(&dev->dtype_table, dtype);
    const dtype_info_t* type2 = ocl_dtype_info(&dev->dtype_table, dtype2);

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

    /* 切分源码中的函数定义：辅助函数编译为 inline，入口函数为 __kernel */
    ace_src_func_t funcs[16];
    int nfuncs = ace_split_functions(src, funcs, 16);
    int entry_idx = -1;
    ace_find_entry_func(funcs, nfuncs, name, &entry_idx);

    const char* entry_sig = NULL;
    size_t entry_len = 0;
    if (entry_idx >= 0) {
        entry_sig = strchr(funcs[entry_idx].start, '(');
        if (entry_sig && entry_sig < funcs[entry_idx].end)
            entry_len = (size_t)(funcs[entry_idx].end - entry_sig);
        else
            entry_sig = NULL;
    }
    if (!entry_sig) { entry_sig = strchr(src, '('); entry_len = entry_sig ? strlen(entry_sig) : 0; }

    size_t helpers_len = ace_device_lib_size("inline ") + 64;
    for (int i = 0; i < nfuncs; i++) {
        if (i == entry_idx) continue;
        helpers_len += (size_t)(funcs[i].end - funcs[i].start) * 2 + 64;
    }
    char* helpers = (char*)malloc(helpers_len + 256);
    helpers[0] = '\0';
    /* 先注入全局设备函数库（跨 ACE_KERNEL 复用的公共 helper 与顶层类型声明），
     * 再注入内核本地 helper：本地 helper 可引用设备库类型，反向无需依赖。 */
    ace_device_lib_emit("inline ", helpers, helpers_len);
    /* 辅助函数：指针参数加 __global 限定符（OpenCL C 要求显式地址空间） */
    for (int i = 0; i < nfuncs; i++) {
        if (i == entry_idx) continue;
        const char* hs = funcs[i].start;
        while (hs < funcs[i].end && (*hs == ' ' || *hs == '\t' || *hs == '\n' || *hs == '\r')) hs++;
        const char* he = funcs[i].end;
        /* 类型声明块（name 为空）原样注入，不加 inline / 地址空间限定 */
        if (!funcs[i].name[0]) {
            strncat(helpers, hs, (size_t)(he - hs));
            strcat(helpers, "\n");
            continue;
        }
        strcat(helpers, "inline ");
        const char* lp = hs;
        while (lp < he && *lp != '(') lp++;
        if (lp < he) {
            strncat(helpers, hs, (size_t)(lp + 1 - hs));
            const char* rp = lp + 1;
            while (rp < he && *rp != ')') {
                if (*rp == '*' && rp > lp + 1 && rp[-1] != '*' && rp[1] != '*') strcat(helpers, " __global");
                char ch[2] = {*rp, '\0'}; strcat(helpers, ch);
                rp++;
            }
            if (rp < he) { char ch[2] = {*rp, '\0'}; strcat(helpers, ch); rp++; }
            strncat(helpers, rp, (size_t)(he - rp));
        } else {
            strncat(helpers, hs, (size_t)(he - hs));
        }
        strcat(helpers, "\n");
    }
    /* 注入全局设备函数库（跨 ACE_KERNEL 复用的公共 helper） */
    ace_device_lib_emit("inline ", helpers + strlen(helpers), helpers_len - strlen(helpers));

    /* 构建基础代码框架 */
    size_t body_len = (size_t)(body_end - body_start);
    size_t total_len = strlen(name) + body_len + strlen(helpers) + 24576 +
                       strlen(type->extension) + strlen(type2->extension) + strlen(type->k_zero) +
                       strlen(OCL_VECTOR_PREFIX) + strlen(OCL_SUBGROUP_REDUCE);
    char* out = (char*)malloc(total_len);

    char conv_macros[1024];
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
    char conv_macros2[512];
    if (type2->fn_to_f32 && type2->fn_from_f32) {
        snprintf(conv_macros2, sizeof(conv_macros2),
                 "#define k_to_float2(x) %s((x))\n"
                 "#define k_from_float2(x) %s((x))\n",
                 type2->fn_to_f32, type2->fn_from_f32);
    } else {
        snprintf(conv_macros2, sizeof(conv_macros2),
                 "#define k_to_float2(x) ((float)(x))\n"
                 "#define k_from_float2(x) ((T2)(x))\n");
    }
    strncat(conv_macros, conv_macros2, sizeof(conv_macros) - strlen(conv_macros) - 1);

    char ext_all[512];
    snprintf(ext_all, sizeof(ext_all), "%s", type->extension);
    if (type2->extension && type2->extension[0] && strcmp(type->extension, type2->extension) != 0) {
        strncat(ext_all, type2->extension, sizeof(ext_all) - strlen(ext_all) - 1);
    }

    snprintf(out, total_len,
        "%s"
        "%s\n%s\n%s\n"
        "#define T %s\n"
        "#define T2 %s\n"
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
        "#define ACE_SHARED(type, name, count) __local type name[count] __attribute__((aligned(16)))\n"
        "%s%s%s%s%s%s"
        "/*ACE_OPS*/\n"
        "%s",
        ext_all,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        type->name,
        type2->name,
        conv_macros,
        OCL_ATOMIC_PREFIX,
        use_subgroups ? OCL_WAVE_PREFIX_NATIVE : OCL_WAVE_PREFIX_FALLBACK,
        OCL_MIXED_PREFIX,
        use_subgroups ? OCL_WARP_REDUCE_NATIVE : OCL_WARP_REDUCE_FALLBACK,
        OCL_SUBGROUP_REDUCE,
        OCL_VECTOR_PREFIX,
        helpers
    );
    free(helpers);

    /* 处理入口函数参数列表，添加 __global 限定符 */
    const char* params_start = entry_sig;
    const char* params_end = params_start ? strchr(params_start, ')') : NULL;
    if (params_start && params_end) {
        strcat(out, "__kernel void ");
        strcat(out, name);
        const char* p = params_start;
        while (p <= params_end) {
            if (*p == '*' && p > params_start && *(p-1) != '*' && *(p+1) != '*')
                strcat(out, " __global");
            char ch[2] = {*p, '\0'};
            strcat(out, ch);
            p++;
        }
        strcat(out, "\n");
    }

    /* 追加入口函数体 */
    const char* entry_body = entry_sig ? strchr(entry_sig, '{') : body_start;
    if (!entry_body) entry_body = body_start;
    strcat(out, entry_body);
    strcat(out, "\n");

    /* 非原生支持时注入类型定义（T 与 T2 各自注入，去重；紧跟扩展 pragma 之后） */
    const dtype_info_t* emul_types[2] = { type, type2 };
    for (int ei = 0; ei < 2; ei++) {
        const dtype_info_t* et = emul_types[ei];
        if (!et->needs_emulation || !et->type_def || !et->type_def[0]) continue;
        if (ei == 1 && type->type_def && strcmp(type->type_def, et->type_def) == 0) continue;
        size_t prefix_len = strlen(ext_all);
        size_t new_len = strlen(out) + strlen(et->type_def) + 10;
        char* temp = (char*)malloc(new_len);
        if (temp) {
            strncpy(temp, out, prefix_len);
            temp[prefix_len] = '\0';
            strcat(temp, et->type_def);
            strcat(temp, "\n");
            strcat(temp, out + prefix_len);
            free(out);
            out = temp;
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
                            char* insert_pos = strstr(out, "/*ACE_OPS*/");
                            if (!insert_pos) insert_pos = strstr(out, "__kernel");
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