/**
 * @file opencl_dtype_table.c
 * @brief OpenCL 数据类型表实现 - 设备级别
 */
#include "opencl_dtype_table.h"
#include <string.h>

/* 类型定义和转换函数 */
static const char* FP16_DEF =
    "/* FP16 模拟类型定义和转换函数 */\n"
    "float f16_to_f32(ushort x) {\n"
    "    uint sign = (x >> 15u) & 0x1u;\n"
    "    uint exp = (x >> 10u) & 0x1Fu;\n"
    "    uint man = x & 0x3FFu;\n"
    "    if (exp == 0u) return sign != 0u ? -0.0f : 0.0f;\n"
    "    if (exp == 31u) return sign != 0u ? -1.0f/0.0f : 1.0f/0.0f;\n"
    "    uint result = (sign << 31u) | ((exp + 112u) << 23u) | (man << 13u);\n"
    "    return as_float(result);\n"
    "}\n"
    "ushort f32_to_f16(float x) {\n"
    "    uint u = as_uint(x);\n"
    "    uint sign = (u >> 16u) & 0x8000u;\n"
    "    uint e = (u >> 23u) & 0xFFu;\n"
    "    uint man = (u >> 13u) & 0x3FFu;\n"
    "    if ((u & 0x7FFFFFFFu) == 0u) return sign;\n"
    "    if (e == 0xFFu) return sign | 0x7C00u;\n"
    "    /* signed exponent; the old unsigned -112u wrapped on underflow and\n"
    "     * wrongly turned small values (e.g. GDN readout ~1e-6) into +/-inf. */\n"
    "    int E = (int)e - 127 + 15;  /* FP16 biased exponent */\n"
    "    if (E > 30) return sign | 0x7C00u;\n"
    "    if (E <= 0) {\n"
    "        if (E < -10) return sign;  /* below half of min subnormal -> 0 */\n"
    "        uint m = man | 0x400u;     /* subnormal: implicit leading bit */\n"
    "        return sign | (m >> (1 - E));\n"
    "    }\n"
    "    return sign | ((uint)E << 10u) | man;\n"
    "}\n";

static const char* BF16_DEF =
    "/* BF16 模拟类型定义和转换函数 */\n"
    "float bf16_to_f32(ushort x) {\n"
    "    uint sign = (x >> 15u) & 0x1u;\n"
    "    uint exp = (x >> 7u) & 0xFFu;\n"
    "    uint man = x & 0x7Fu;\n"
    "    if (exp == 0u) return sign != 0u ? -0.0f : 0.0f;\n"
    "    if (exp == 255u) return sign != 0u ? -1.0f/0.0f : 1.0f/0.0f;\n"
    "    uint result = (sign << 31u) | (exp << 23u) | (man << 16u);\n"
    "    return as_float(result);\n"
    "}\n"
    "ushort f32_to_bf16(float x) {\n"
    "    uint u = as_uint(x);\n"
    "    uint sign = (u >> 16u) & 0x8000u;\n"
    "    uint exp = (u >> 23u) & 0xFFu;\n"
    "    uint man = (u >> 16u) & 0x7Fu;\n"
    "    if ((u & 0x7FFFFFFFu) == 0u) return sign;\n"
    "    if (exp == 255u) return sign | 0x7F80u;\n"
    "    return sign | (exp << 7u) | man;\n"
    "}\n";

void ocl_dtype_table_init(ocl_dtype_table_t* table, const ocl_device_extensions_t* exts) {
    if (!table || !exts) return;
    
    table->exts = *exts;

    int native_fp16 = exts->has_fp16;
    int native_fp64 = exts->has_fp64;
    int native_int64 = exts->has_int64;
    int native_int8 = exts->has_int8 && exts->has_8bit_storage;
    int native_int16 = exts->has_int16 && exts->has_16bit_storage;

    table->entries[ACE_DTYPE_FLOAT32] = (dtype_info_t){
        .dtype = ACE_DTYPE_FLOAT32, .name = "float", .extension = "",
        .type_def = "", .k_zero = "#define K_ZERO (float)0",
        .k_one = "#define K_ONE (float)1", .k_neg_one = "#define K_NEG_ONE (float)-1",
        .size = 4, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_FLOAT64] = (dtype_info_t){
        .dtype = ACE_DTYPE_FLOAT64, .name = "double",
        .extension = native_fp64 ? "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" : "",
        .type_def = "", .k_zero = "#define K_ZERO (double)0",
        .k_one = "#define K_ONE (double)1", .k_neg_one = "#define K_NEG_ONE (double)-1",
        .size = 8, .needs_emulation = !native_fp64
    };
    table->entries[ACE_DTYPE_INT32] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT32, .name = "int", .extension = "",
        .type_def = "", .k_zero = "#define K_ZERO (int)0",
        .k_one = "#define K_ONE (int)1", .k_neg_one = "#define K_NEG_ONE (int)-1",
        .size = 4, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_INT64] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT64, .name = "long", .extension = "",
        .type_def = "", .k_zero = "#define K_ZERO (long)0",
        .k_one = "#define K_ONE (long)1", .k_neg_one = "#define K_NEG_ONE (long)-1",
        .size = 8, .needs_emulation = !native_int64
    };
    table->entries[ACE_DTYPE_FLOAT16] = (dtype_info_t){
        .dtype = ACE_DTYPE_FLOAT16, .name = native_fp16 ? "half" : "ushort",
        .extension = native_fp16 ? "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n" : "",
        .type_def = native_fp16 ? "" : FP16_DEF,
        .k_zero = native_fp16 ? "#define K_ZERO ((half)0)" : "#define K_ZERO (ushort)0x0000",
        .k_one = native_fp16 ? "#define K_ONE ((half)1)" : "#define K_ONE (ushort)0x3C00",
        .k_neg_one = native_fp16 ? "#define K_NEG_ONE ((half)-1)" : "#define K_NEG_ONE (ushort)0xBC00",
        .fn_to_f32 = native_fp16 ? "(float)" : "f16_to_f32",
        .fn_from_f32 = native_fp16 ? "(half)" : "f32_to_f16",
        .size = 2, .needs_emulation = !native_fp16
    };
    table->entries[ACE_DTYPE_BFLOAT16] = (dtype_info_t){
        .dtype = ACE_DTYPE_BFLOAT16, .name = "ushort", .extension = "",
        .type_def = BF16_DEF,
        .k_zero = "#define K_ZERO (ushort)0x0000",
        .k_one = "#define K_ONE (ushort)0x3F80", .k_neg_one = "#define K_NEG_ONE (ushort)0xBF80",
        .fn_to_f32 = "bf16_to_f32", .fn_from_f32 = "f32_to_bf16",
        .size = 2, .needs_emulation = 1
    };
    table->entries[ACE_DTYPE_INT8] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT8, .name = "char", .extension = "",
        .type_def = "", .k_zero = "#define K_ZERO (char)0",
        .k_one = "#define K_ONE (char)1", .k_neg_one = "#define K_NEG_ONE (char)-1",
        .size = 1, .needs_emulation = !native_int8
    };
    table->entries[ACE_DTYPE_UINT8] = (dtype_info_t){
        .dtype = ACE_DTYPE_UINT8, .name = "uchar", .extension = "",
        .type_def = "", .k_zero = "#define K_ZERO (uchar)0",
        .k_one = "#define K_ONE (uchar)1", .k_neg_one = "#define K_NEG_ONE (uchar)-1",
        .size = 1, .needs_emulation = !native_int8
    };
    table->entries[ACE_DTYPE_INT16] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT16, .name = "short", .extension = "",
        .type_def = "", .k_zero = "#define K_ZERO (short)0",
        .k_one = "#define K_ONE (short)1", .k_neg_one = "#define K_NEG_ONE (short)-1",
        .size = 2, .needs_emulation = !native_int16
    };
    table->entries[ACE_DTYPE_BOOL] = (dtype_info_t){
        .dtype = ACE_DTYPE_BOOL, .name = "bool", .extension = "",
        .type_def = "", .k_zero = "#define K_ZERO false",
        .k_one = "#define K_ONE true", .k_neg_one = "#define K_NEG_ONE true",
        .size = 1, .needs_emulation = 0
    };
}