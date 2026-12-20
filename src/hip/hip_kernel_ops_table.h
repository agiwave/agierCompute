/**
 * @file hip_kernel_ops_table.h
 * @brief HIP 内核操作表
 */
#ifndef HIP_KERNEL_OPS_TABLE_H
#define HIP_KERNEL_OPS_TABLE_H

#include "hip_dtype_table.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*op_inject_fn)(char* buf, const dtype_info_t* type);

typedef struct {
    const char* name;
    op_inject_fn inject;
} kernel_op_t;

const kernel_op_t* hip_get_kernel_ops_table(void);
const kernel_op_t* hip_find_kernel_op(const char* name);

#ifdef __cplusplus
}
#endif

#endif /* HIP_KERNEL_OPS_TABLE_H */
