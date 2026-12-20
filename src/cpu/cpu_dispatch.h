/**
 * @file cpu_dispatch.h
 * @brief CPU backend kernel dispatch registration (internal)
 */
#ifndef ACE_CPU_DISPATCH_H
#define ACE_CPU_DISPATCH_H

#ifdef __cplusplus
extern "C" {
#endif

void cpu_dispatch_register(void);
void cpu_dispatch_unregister(void);

/* Enable block-level dispatch when a kernel uses ACE_SHARED/BARRIER. */
void cpu_dispatch_set_blocked(int blocked);

#ifdef __cplusplus
}
#endif

#endif /* ACE_CPU_DISPATCH_H */
