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

char* ocl_translate_code(const ocl_device_t* dev, const char* name, const char* src, ace_dtype_t dtype) {
    const dtype_info_t* type = ocl_dtype_info(&dev->dtype_table, dtype);
    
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
        "#define ACE_SHARED(type, name, count) __local type name[count]\n",
        type->extension,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        type->name,
        conv_macros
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