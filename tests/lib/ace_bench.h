/**
 * @file ace_bench.h
 * @brief Portable monotonic millisecond timer for manual benchmarks.
 */
#ifndef ACE_BENCH_H
#define ACE_BENCH_H

#ifdef _WIN32
#include <windows.h>
static inline double ace_bench_ms(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static inline double ace_bench_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
#endif

#endif /* ACE_BENCH_H */
