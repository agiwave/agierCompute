/**
 * @file hip_dtype_table.h
 * @brief HIP 数据类型表
 */
#ifndef HIP_DTYPE_TABLE_H
#define HIP_DTYPE_TABLE_H

#include "ace.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    const char* headers;
    const char* type_def;
    const char* k_zero;
    const char* k_one;
    const char* k_neg_one;
    const char* fn_to_f32;
    const char* fn_from_f32;
    size_t size;
    int needs_emulation;
} dtype_info_t;

typedef struct {
    dtype_info_t entries[ACE_DTYPE_BOOL + 1];
} hip_dtype_table_t;

void hip_dtype_table_init(hip_dtype_table_t* table);

static inline const dtype_info_t* hip_dtype_info(const hip_dtype_table_t* table, ace_dtype_t dtype) {
    if (!table || dtype < 0 || dtype > ACE_DTYPE_BOOL) return &table->entries[0];
    return &table->entries[dtype];
}

#ifdef __cplusplus
}
#endif

#endif /* HIP_DTYPE_TABLE_H */
