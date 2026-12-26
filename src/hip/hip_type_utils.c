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
#include "../ace_gpu_primitives.h"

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
    "#define K_WAVE_SIZE warpSize\n"
    "#define K_WAVE_ACTIVE_MASK() __activemask()\n"
    "#define K_SHUFFLE(v, lane) __shfl((v), (lane))\n"
    "#define K_SHUFFLE_UP(v, d) __shfl_up((v), (d))\n"
    "#define K_SHUFFLE_DOWN(v, d) __shfl_down((v), (d))\n"
    "#define K_SHUFFLE_XOR(v, m) __shfl_xor((v), (m))\n"
    "#define K_BALLOT(pred) __ballot((pred))\n"
    /* 显式舍入原语：HIP clang 的 __fmul_rn/__fadd_rn 在无 OCML 宏时退化为普通
     * 乘法/加法，会被默认的 -ffp-contract=fast 融合成 FMA，破坏按位可复现性。
     * 与 CUDA 语义一致，这里用 contract(off) 包装，保证独立舍入。 */
    "static __device__ __forceinline__ float k_ace_fmul_rn(float a, float b) {\n"
    "#pragma clang fp contract(off)\n"
    "    return a * b;\n"
    "}\n"
    "static __device__ __forceinline__ float k_ace_fadd_rn(float a, float b) {\n"
    "#pragma clang fp contract(off)\n"
    "    return a + b;\n"
    "}\n"
    "static __device__ __forceinline__ float k_ace_fsub_rn(float a, float b) {\n"
    "#pragma clang fp contract(off)\n"
    "    return a - b;\n"
    "}\n"
    "#define __fmul_rn(a, b) k_ace_fmul_rn((a), (b))\n"
    "#define __fadd_rn(a, b) k_ace_fadd_rn((a), (b))\n"
    "#define __fsub_rn(a, b) k_ace_fsub_rn((a), (b))\n"
    /* 固定宽度 subgroup 原语：gfx906 wave=64 时可显式指定 32-lane 子组 */
    "#define K_SHUFFLE_W(v, lane, w) __shfl((v), (lane), (w))\n"
    "#define K_SHUFFLE_UP_W(v, d, w) __shfl_up((v), (d), (w))\n"
    "#define K_SHUFFLE_DOWN_W(v, d, w) __shfl_down((v), (d), (w))\n"
    "#define K_SHUFFLE_XOR_W(v, m, w) __shfl_xor((v), (m), (w))\n"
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
    "#define k_reduce_sum(v, w) do { auto _acegr = (v); int _acegws = k_wave_size(); " \
    "if (_acegws >= 32 && (BSIZE % _acegws) == 0) { " \
    "if (_acegws >= 64) { auto _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 32); _acegr = _acegr + _acegn; } " \
    "{ auto _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 16); _acegr = _acegr + _acegn; } " \
    "{ auto _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 8); _acegr = _acegr + _acegn; } " \
    "{ auto _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 4); _acegr = _acegr + _acegn; } " \
    "{ auto _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 2); _acegr = _acegr + _acegn; } " \
    "{ auto _acegn = _acegr; _acegn = k_shuffle_down(_acegr, 1); _acegr = _acegr + _acegn; } " \
    "if ((LID % _acegws) == 0) (w)[LID / _acegws] = _acegr; __syncthreads(); " \
    "if (LID == 0) { int _acegnw = BSIZE / _acegws; auto _acegt = (w)[0]; " \
    "for (int _acegi = 1; _acegi < _acegnw; _acegi++) _acegt = _acegt + (w)[_acegi]; (w)[0] = _acegt; } " \
    "__syncthreads(); " \
    "} else { (w)[LID] = _acegr; __syncthreads(); " \
    "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n) (w)[LID]+=(w)[LID+_h]; __syncthreads(); _n=_h; } } } while(0)\n" \
    "#define k_reduce_max(v, w) do { auto _acegr = (v); int _acegws = k_wave_size(); " \
    "if (_acegws >= 32 && (BSIZE % _acegws) == 0) { " \
    "if (_acegws >= 64) { auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 32); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 16); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 8); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 4); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 2); if (_acegt > _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 1); if (_acegt > _acegr) _acegr = _acegt; } " \
    "if ((LID % _acegws) == 0) (w)[LID / _acegws] = _acegr; __syncthreads(); " \
    "if (LID == 0) { int _acegnw = BSIZE / _acegws; auto _acegt = (w)[0]; " \
    "for (int _acegi = 1; _acegi < _acegnw; _acegi++) { if ((w)[_acegi] > _acegt) _acegt = (w)[_acegi]; } (w)[0] = _acegt; } " \
    "__syncthreads(); " \
    "} else { (w)[LID] = _acegr; __syncthreads(); " \
    "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID]<(w)[LID+_h]) (w)[LID]=(w)[LID+_h]; __syncthreads(); _n=_h; } } } while(0)\n" \
    "#define k_reduce_min(v, w) do { auto _acegr = (v); int _acegws = k_wave_size(); " \
    "if (_acegws >= 32 && (BSIZE % _acegws) == 0) { " \
    "if (_acegws >= 64) { auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 32); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 16); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 8); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 4); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 2); if (_acegt < _acegr) _acegr = _acegt; } " \
    "{ auto _acegt = _acegr; _acegt = k_shuffle_down(_acegr, 1); if (_acegt < _acegr) _acegr = _acegt; } " \
    "if ((LID % _acegws) == 0) (w)[LID / _acegws] = _acegr; __syncthreads(); " \
    "if (LID == 0) { int _acegnw = BSIZE / _acegws; auto _acegt = (w)[0]; " \
    "for (int _acegi = 1; _acegi < _acegnw; _acegi++) { if ((w)[_acegi] < _acegt) _acegt = (w)[_acegi]; } (w)[0] = _acegt; } " \
    "__syncthreads(); " \
    "} else { (w)[LID] = _acegr; __syncthreads(); " \
    "for (int _n=BSIZE; _n>1; ) { int _h=(_n+1)>>1; if (LID<_h && LID+_h<_n && (w)[LID+_h]<(w)[LID]) (w)[LID]=(w)[LID+_h]; __syncthreads(); _n=_h; } } } while(0)\n" \
    "#define k_prefix_scan(v, w) do { auto _acegv = (v); int _acegws = k_wave_size(); " \
    "if (_acegws >= 32 && (BSIZE % _acegws) == 0 && (BSIZE / _acegws) <= _acegws) { " \
    "int _aceglane = LID % _acegws; int _acegwid = LID / _acegws; int _acegnw = BSIZE / _acegws; " \
    "auto _acegt = _acegv; " \
    "for (int _acegd = 1; _acegd < _acegws; _acegd <<= 1) { auto _acegn = _acegt; _acegn = k_shuffle_up(_acegt, _acegd); if (_aceglane >= _acegd) _acegt = _acegt + _acegn; } " \
    "if (_aceglane == _acegws - 1) (w)[_acegwid] = _acegt; __syncthreads(); " \
    "if (_acegwid == 0) { auto _acegw = (w)[LID]; if (LID >= _acegnw) _acegw = _acegw - _acegw; " \
    "for (int _acegd = 1; _acegd < _acegnw; _acegd <<= 1) { auto _acegn = _acegw; _acegn = k_shuffle_up(_acegw, _acegd); if (LID >= _acegd) _acegw = _acegw + _acegn; } " \
    "if (LID < _acegnw) (w)[LID] = _acegw; } __syncthreads(); " \
    "auto _acegb = _acegt; _acegb = _acegb - _acegb; if (_acegwid > 0) _acegb = (w)[_acegwid - 1]; __syncthreads(); " \
    "if (_acegwid > 0) _acegt = _acegt + _acegb; (w)[LID] = _acegt; __syncthreads(); " \
    "} else { (w)[LID]=(v); __syncthreads(); " \
    "for (int _o=1; _o<BSIZE; _o<<=1) { T _t=(LID>=_o)?(w)[LID-_o]:(T)0; __syncthreads(); " \
    "if (LID>=_o) (w)[LID]=(w)[LID]+_t; __syncthreads(); } } } while(0)\n";

/* 可移植 int8x4 点积累加：支持 dot4 的架构走硬件指令，其余标量展开 */
static const char* HIP_DOT4_PREFIX =
    "#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)\n"
    "#define k_dot4_i8(a, b, c) __builtin_amdgcn_sdot4((int)(a), (int)(b), (c), false)\n"
    "#else\n"
    "__device__ inline int _acegDot4i8(int a, int b, int c) {\n"
    "    int s = c;\n"
    "    s += (int)(signed char)(a & 255) * (int)(signed char)(b & 255);\n"
    "    s += (int)(signed char)((a >> 8) & 255) * (int)(signed char)((b >> 8) & 255);\n"
    "    s += (int)(signed char)((a >> 16) & 255) * (int)(signed char)((b >> 16) & 255);\n"
    "    s += (int)(signed char)((a >> 24) & 255) * (int)(signed char)((b >> 24) & 255);\n"
    "    return s;\n"
    "}\n"
    "#define k_dot4_i8(a, b, c) _acegDot4i8((int)(a), (int)(b), (c))\n"
    "#endif\n";

char* hip_translate_code(const hip_device_t* dev, const char* name, const char* src, ace_dtype_t dtype,
                         ace_dtype_t dtype2, const ace_compile_config_t* config) {
    const dtype_info_t* type = hip_dtype_info(&dev->dtype_table, dtype);
    const dtype_info_t* type2 = hip_dtype_info(&dev->dtype_table, dtype2);

    char lb_attr[64] = "";
    if (config && config->max_threads > 0)
        snprintf(lb_attr, sizeof(lb_attr), " __launch_bounds__(%d)", config->max_threads);

    const char* body_start = strchr(src, '{');
    const char* body_end = strrchr(src, '}');

    if (!body_start || !body_end) {
        char* out = (char*)malloc(256);
        snprintf(out, 256, "extern \"C\" __global__ void %s() {}\n", name);
        return out;
    }

    /* 切分源码中的函数定义：辅助函数编译为 __device__ inline，入口函数为 kernel */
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
    if (!entry_sig) {
        entry_sig = strchr(src, '(');
        entry_len = entry_sig ? strlen(entry_sig) : 0;
    }

    size_t helpers_len = ace_device_lib_size("__device__ inline ") + 64;
    for (int i = 0; i < nfuncs; i++) {
        if (i == entry_idx) continue;
        helpers_len += (size_t)(funcs[i].end - funcs[i].start) + 32;
    }
    char* helpers = (char*)malloc(helpers_len);
    helpers[0] = '\0';
    /* 先注入全局设备函数库（跨 ACE_KERNEL 复用的公共 helper 与顶层类型声明），
     * 再注入内核本地 helper：本地 helper 可引用设备库类型，反向无需依赖。 */
    ace_device_lib_emit("__device__ inline ", helpers, helpers_len);
    for (int i = 0; i < nfuncs; i++) {
        if (i == entry_idx) continue;
        const char* hs = funcs[i].start;
        while (hs < funcs[i].end && (*hs == ' ' || *hs == '\t' || *hs == '\n' || *hs == '\r')) hs++;
        /* 类型声明块（name 为空）原样注入，不加 __device__ 限定符 */
        if (funcs[i].name[0]) strcat(helpers, "__device__ inline ");
        strncat(helpers, hs, (size_t)(funcs[i].end - hs));
        strcat(helpers, "\n");
    }

    size_t total_len = strlen(name) + entry_len + strlen(helpers) + 24576 +
                       strlen(type->headers) + strlen(type2->headers) + strlen(type->k_zero) +
                       strlen(lb_attr) + strlen(ACE_GPU_VECTOR_PREFIX) +
                       strlen(ACE_GPU_SUBGROUP_PREFIX) + 64;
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

    char hdr_all[1024];
    snprintf(hdr_all, sizeof(hdr_all), "#include <hip/hip_fp16.h>\n%s", type->headers);
    if (type2->headers && type2->headers[0] && strcmp(type->headers, type2->headers) != 0) {
        strncat(hdr_all, type2->headers, sizeof(hdr_all) - strlen(hdr_all) - 1);
    }

    snprintf(out, total_len,
        "%s"
        "%s\n%s\n%s\n"
        "#define T %s\n"
        "#define T2 %s\n"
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
        "#define ACE_SHARED(type, name, count) __shared__ __align__(16) type name[count]\n"
        "%s%s%s%s%s%s%s"
        "/*ACE_OPS*/\n"
        "%s"
        "extern \"C\" __global__ void%s %s%.*s\n",
        hdr_all,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        type->name,
        type2->name,
        conv_macros,
        HIP_ATOMIC_PREFIX,
        HIP_WAVE_PREFIX,
        ACE_GPU_MIXED_PREFIX,
        ACE_GPU_WARP_REDUCE,
        ACE_GPU_SUBGROUP_PREFIX,
        ACE_GPU_VECTOR_PREFIX,
        HIP_DOT4_PREFIX,
        helpers,
        lb_attr,
        name, (int)entry_len, entry_sig
    );
    free(helpers);

    const dtype_info_t* emul_types[2] = { type, type2 };
    for (int ei = 0; ei < 2; ei++) {
        const dtype_info_t* et = emul_types[ei];
        if (!et->needs_emulation || !et->type_def || !et->type_def[0]) continue;
        if (ei == 1 && type->type_def && strcmp(type->type_def, et->type_def) == 0) continue;
        char* insert_pos = strstr(out, et->headers);
        if (insert_pos) {
            insert_pos += strlen(et->headers);
            size_t prefix_len = insert_pos - out;
            size_t new_len = strlen(out) + strlen(et->type_def) + 10;
            char* temp = (char*)malloc(new_len);
            if (temp) {
                strncpy(temp, out, prefix_len);
                temp[prefix_len] = '\0';
                strcat(temp, et->type_def);
                strcat(temp, "\n");
                strcat(temp, insert_pos);
                free(out);
                out = temp;
            }
        }
    }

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
                        if (op && op->inject) {
                            char* insert_pos = strstr(out, "/*ACE_OPS*/");
                            if (!insert_pos) insert_pos = strstr(out, "extern \"C\"");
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
