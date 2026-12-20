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
        "float", "double", "int", "uint", "bool",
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

    /* 构建 buffers */
    char buffers[2048] = "";
    int buf_idx = 0;
    for (int i = 0; i < n_params && buf_idx < *n_buffers; i++) {
        if (params[i].is_buffer) {
            char buf_decl[256];
            snprintf(buf_decl, sizeof(buf_decl),
                "layout(binding = %d, std430) buffer B%d { %s d%d[]; };\n",
                buf_idx, buf_idx, type->name, buf_idx);
            strcat(buffers, buf_decl);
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

    /* 构建基础 GLSL 代码 */
    size_t len = 8192 + strlen(buffers) + strlen(push_constants) + strlen(pc_access) +
                 strlen(type->extensions) + strlen(type->type_def) + strlen(shared_decls) +
                 strlen(conversion_macros) + strlen(body);
    char* out = (char*)malloc(len);

    snprintf(out, len,
        "#version 450\n"
        "%s"
        "%s"
        "layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;\n"
        "#define T %s\n"
        "%s"
        "%s"
        "%s"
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
        "%s"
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
        "%s\n%s\n%s\n"
        "void ace_barrier() { memoryBarrierShared(); barrier(); }\n"
        "%s\n"
        "void main() {\n"
        "%s"
        "}\n",
        type->extensions,
        type->type_def,
        type->name,
        buffers,
        push_constants,
        pc_access,
        conversion_macros,
        type->k_zero,
        type->k_one,
        type->k_neg_one,
        shared_decls,
        body
    );

    free(body);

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