/**
 * @file cuda_type_utils.c
 * @brief CUDA 类型辅助工具 - 基于设备级别类型表
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include "ace.h"
#include "cuda_backend.h"
#include "cuda_kernel_ops_table.h"
#include "../ace_gemm_dsl.h"
#include "../ace_gemv_dsl.h"

/* 原子操作前缀：T 为内核 dtype 别名，ATOMIC 为对应的原子内建函数 */
static const char* CUDA_ATOMIC_PREFIX =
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

/* warp/subgroup 原语前缀：映射到 CUDA warp 内建（warpSize 运行时常量） */
static const char* CUDA_WAVE_PREFIX =
    "#define K_WAVE_SIZE warpSize\n"
    "#define K_WAVE_ACTIVE_MASK() __activemask()\n"
    "#define K_SHUFFLE(v, lane) __shfl_sync(0xffffffffu, (v), (lane))\n"
    "#define K_SHUFFLE_UP(v, d) __shfl_up_sync(0xffffffffu, (v), (d))\n"
    "#define K_SHUFFLE_DOWN(v, d) __shfl_down_sync(0xffffffffu, (v), (d))\n"
    "#define K_SHUFFLE_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))\n"
    "#define K_BALLOT(pred) __ballot_sync(0xffffffffu, (pred))\n"
    "#define _ACEG_U2F(u) __uint_as_float(u)\n"
    "#define _ACEG_DEVICE __device__\n"
    /* 小写别名：与 CPU 后端 k_* 函数命名统一，DSL 内核可跨后端写同一份代码 */
    "#define k_wave_size() K_WAVE_SIZE\n"
    "#define k_wave_active_mask() K_WAVE_ACTIVE_MASK()\n"
    "#define k_shuffle(v, lane) K_SHUFFLE(v, lane)\n"
    "#define k_shuffle_up(v, d) K_SHUFFLE_UP(v, d)\n"
    "#define k_shuffle_down(v, d) K_SHUFFLE_DOWN(v, d)\n"
    "#define k_shuffle_xor(v, m) K_SHUFFLE_XOR(v, m)\n"
    "#define k_ballot(pred) K_BALLOT(pred)\n"
    /* 向量访存辅助：连续 4 分量块（标量分量展开，编译器自动向量化） */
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

static const char* CUDA_GEMM_PREFIX =
    "#define ACE_GEMM_SHARED __shared__\n"
    "#define ACE_GEMM_SYNC __syncthreads()\n"
    "#define ACE_GEMM_OPEN do {\n"
    "#define ACE_GEMM_CLOSE } while(0)\n"
    "#define ACE_GEMM_UNROLL _Pragma(\"unroll 2\")\n";

char* cuda_translate_code(const cuda_device_t* dev, const char* name, const char* src, ace_dtype_t dtype) {
    const dtype_info_t* type = cuda_dtype_info(&dev->dtype_table, dtype);
    
    const char* body_start = strchr(src, '{');
    const char* body_end = strrchr(src, '}');

    if (!body_start || !body_end) {
        char* out = (char*)malloc(256);
        snprintf(out, 256, "extern \"C\" __global__ void %s() {}\n", name);
        return out;
    }

    size_t body_len = body_end - body_start - 1;
    int is_int8_gemm = strstr(src, ", 1)") != NULL;

    /* 构建基础代码框架 */
    size_t total_len = strlen(name) + body_len + 4096 +
                       strlen(type->headers) + strlen(type->k_zero) +
                       strlen(type->k_one) + strlen(type->k_neg_one) +
                       strlen(type->name) + strlen(CUDA_ATOMIC_PREFIX) +
                       strlen(CUDA_WAVE_PREFIX) + strlen(CUDA_GEMM_PREFIX) +
                       strlen(((dtype == ACE_DTYPE_FLOAT16 && dev->compute_major >= 7) ||
                               (dtype == ACE_DTYPE_BFLOAT16 &&
                                (dev->compute_major > 8 || (dev->compute_major == 8 && dev->compute_minor >= 0))))
                                   ? ACE_GEMM_DSL_CUDA_TC : ACE_GEMM_DSL_GPU) +
                       strlen(ACE_GEMV_Q8_DSL_C) + strlen(ACE_GEMV_Q4K_DSL_C) + strlen(ACE_GEMV_Q4_0_DSL_C) +
                       strlen(ACE_GEMV_QUANT_DSL_C);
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
        "%s%s%s%s%s%s%s%s"
        "extern \"C\" __global__ void %s%s\n",
        type->headers,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        type->name,
        conv_macros,
        CUDA_ATOMIC_PREFIX,
        CUDA_WAVE_PREFIX,
        CUDA_GEMM_PREFIX,
        ((((dtype == ACE_DTYPE_FLOAT16 && dev->compute_major >= 7) ||
           (dtype == ACE_DTYPE_BFLOAT16 &&
            (dev->compute_major > 8 || (dev->compute_major == 8 && dev->compute_minor >= 0)))) &&
          !is_int8_gemm)) ? ACE_GEMM_DSL_CUDA_TC : ACE_GEMM_DSL_GPU,
        ACE_GEMV_Q8_DSL_C,
        ACE_GEMV_Q4K_DSL_C,
        ACE_GEMV_Q4_0_DSL_C,
        ACE_GEMV_QUANT_DSL_C,
        name, strchr(src, '(')
    );

    /* 非原生支持时注入类型定义 */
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

    /* 扫描并注入内核操作 */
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
                        const kernel_op_t* op = cuda_find_kernel_op(func_name);
                        if (op && op->inject) {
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