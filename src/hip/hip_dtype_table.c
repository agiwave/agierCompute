/**
 * @file hip_dtype_table.c
 * @brief HIP 数据类型表实现
 */
#include "hip_dtype_table.h"
#include <string.h>

void hip_dtype_table_init(hip_dtype_table_t* table) {
    if (!table) return;

    table->entries[ACE_DTYPE_FLOAT32] = (dtype_info_t){
        .dtype = ACE_DTYPE_FLOAT32, .name = "float", .headers = "",
        .type_def = "", .k_zero = "#define K_ZERO float(0)",
        .k_one = "#define K_ONE float(1)", .k_neg_one = "#define K_NEG_ONE float(-1)",
        .size = 4, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_FLOAT64] = (dtype_info_t){
        .dtype = ACE_DTYPE_FLOAT64, .name = "double", .headers = "",
        .type_def = "", .k_zero = "#define K_ZERO double(0)",
        .k_one = "#define K_ONE double(1)", .k_neg_one = "#define K_NEG_ONE double(-1)",
        .size = 8, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_INT32] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT32, .name = "int", .headers = "",
        .type_def = "", .k_zero = "#define K_ZERO int(0)",
        .k_one = "#define K_ONE int(1)", .k_neg_one = "#define K_NEG_ONE int(-1)",
        .size = 4, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_INT64] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT64, .name = "long long", .headers = "",
        .type_def = "", .k_zero = "#define K_ZERO (long long)0",
        .k_one = "#define K_ONE (long long)1", .k_neg_one = "#define K_NEG_ONE (long long)-1",
        .size = 8, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_FLOAT16] = (dtype_info_t){
        .dtype = ACE_DTYPE_FLOAT16, .name = "__half",
        .headers = "#include <hip/hip_fp16.h>\n",
        .type_def = "",
        .k_zero = "#define K_ZERO __float2half(0.0f)",
        .k_one = "#define K_ONE __float2half(1.0f)",
        .k_neg_one = "#define K_NEG_ONE __float2half(-1.0f)",
        .fn_to_f32 = "__half2float", .fn_from_f32 = "__float2half",
        .size = 2, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_BFLOAT16] = (dtype_info_t){
        .dtype = ACE_DTYPE_BFLOAT16, .name = "__hip_bfloat16",
        .headers = "#include <hip/hip_bf16.h>\n",
        .type_def = "",
        .k_zero = "#define K_ZERO __float2bfloat16(0.0f)",
        .k_one = "#define K_ONE __float2bfloat16(1.0f)",
        .k_neg_one = "#define K_NEG_ONE __float2bfloat16(-1.0f)",
        .fn_to_f32 = "__bfloat162float", .fn_from_f32 = "__float2bfloat16",
        .size = 2, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_INT8] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT8, .name = "signed char", .headers = "",
        .type_def = "", .k_zero = "#define K_ZERO (signed char)0",
        .k_one = "#define K_ONE (signed char)1", .k_neg_one = "#define K_NEG_ONE (signed char)-1",
        .size = 1, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_UINT8] = (dtype_info_t){
        .dtype = ACE_DTYPE_UINT8, .name = "unsigned char", .headers = "",
        .type_def = "", .k_zero = "#define K_ZERO (unsigned char)0",
        .k_one = "#define K_ONE (unsigned char)1", .k_neg_one = "#define K_NEG_ONE (unsigned char)-1",
        .size = 1, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_INT16] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT16, .name = "short", .headers = "",
        .type_def = "", .k_zero = "#define K_ZERO (short)0",
        .k_one = "#define K_ONE (short)1", .k_neg_one = "#define K_NEG_ONE (short)-1",
        .size = 2, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_BOOL] = (dtype_info_t){
        .dtype = ACE_DTYPE_BOOL, .name = "bool", .headers = "",
        .type_def = "", .k_zero = "#define K_ZERO false",
        .k_one = "#define K_ONE true", .k_neg_one = "#define K_NEG_ONE true",
        .size = 1, .needs_emulation = 0
    };
}
