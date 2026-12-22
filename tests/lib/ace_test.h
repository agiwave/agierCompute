/**
 * @file ace_test.h
 * @brief AgierCompute lightweight test harness
 *
 * The harness supports two kinds of tests:
 *  - device tests: run once for every available device (CPU/CUDA/OpenCL/HIP/Vulkan)
 *  - global tests: run once without a device
 */
#ifndef ACE_TEST_H
#define ACE_TEST_H

#include "ace.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ACE_TEST_PASS 0
#define ACE_TEST_FAIL 1
#define ACE_TEST_SKIP 2

typedef int (*ace_test_fn_t)(ace_device_t dev, void* user_data);

typedef struct {
    const char* name;
    ace_test_fn_t run;
    void* user_data;
} ace_test_case_t;

/* Record a failure message for the currently running case. */
void ace_test_failf(const char* file, int line, const char* fmt, ...);

/* Last recorded failure message for the currently running case. */
const char* ace_test_last_failure(void);

/* Monotonic clock in milliseconds (per-case timing in the runner). */
double ace_test_ms(void);

/* Run every case once for every available device. Returns 0 if all passed. */
int ace_test_run_devices(const char* suite, ace_test_case_t* cases, size_t count);

/* Run every case once without a device. Returns 0 if all passed. */
int ace_test_run_once(const char* suite, ace_test_case_t* cases, size_t count);

const char* ace_test_type_name(ace_device_type_t type);

/* Assertion helpers usable in both C and C++ test files. */
#define ACE_TEST_CHECK(cond) do { \
    if (!(cond)) { \
        ace_test_failf(__FILE__, __LINE__, "check failed: %s", #cond); \
        return ACE_TEST_FAIL; \
    } \
} while (0)

#define ACE_TEST_CHECK_MSG(cond, ...) do { \
    if (!(cond)) { \
        ace_test_failf(__FILE__, __LINE__, __VA_ARGS__); \
        return ACE_TEST_FAIL; \
    } \
} while (0)

#define ACE_TEST_NEAR(actual, expected, eps) do { \
    double _ace_actual = (double)(actual); \
    double _ace_expected = (double)(expected); \
    double _ace_diff = _ace_actual - _ace_expected; \
    if (!(_ace_diff <= (double)(eps) && -_ace_diff <= (double)(eps))) { \
        ace_test_failf(__FILE__, __LINE__, \
                       "not near: actual=%g expected=%g eps=%g", \
                       _ace_actual, _ace_expected, (double)(eps)); \
        return ACE_TEST_FAIL; \
    } \
} while (0)

#ifdef __cplusplus
}
#endif

#endif /* ACE_TEST_H */
