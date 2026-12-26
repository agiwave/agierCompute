/**
 * @file cuda_device.c
 * @brief CUDA backend device management
 */
#include "cuda_backend.h"

#ifdef CUDA_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <nvrtc.h>

ace_error_t cuda_init(ace_backend_info_t* info) {
    (void)info;
    CUresult err = cuInit(0);
    if (err != CUDA_SUCCESS) {
        printf("[CUDA] cuInit failed: %d\n", err);
        return ACE_ERROR_BACKEND;
    }

#ifdef NVRTC_AVAILABLE
    int major, minor;
    nvrtcVersion(&major, &minor);
    printf("[CUDA] Backend initialized (NVRTC %d.%d)\n", major, minor);
#else
    printf("[CUDA] Backend initialized (no NVRTC)\n");
#endif

    return ACE_OK;
}

void cuda_shutdown(ace_backend_info_t* info) {
    /* CUDA driver cleanup is automatic */
    (void)info;
}

ace_error_t cuda_device_count(int* count) {
    int c = 0;
    CUresult err = cuDeviceGetCount(&c);
    *count = (err == CUDA_SUCCESS) ? c : 0;
    return ACE_OK;
}

ace_error_t cuda_device_get(int idx, void** dev) {
    cuda_device_t* d = (cuda_device_t*)calloc(1, sizeof(*d));
    if (!d) return ACE_ERROR_MEM;

    if (cuDeviceGet(&d->device, idx) != CUDA_SUCCESS) {
        free(d);
        return ACE_ERROR_DEVICE;
    }

    cuDeviceGetName(d->name, sizeof(d->name), d->device);
    cuDeviceTotalMem(&d->total_mem, d->device);
    cuDeviceGetAttribute(&d->sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d->device);
    cuDeviceGetAttribute(&d->max_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, d->device);
    int max_shared = 0;
    cuDeviceGetAttribute(&max_shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, d->device);
    d->max_shared_memory = (size_t)(max_shared > 0 ? max_shared : 0);
    cuDeviceGetAttribute(&d->compute_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d->device);
    cuDeviceGetAttribute(&d->compute_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d->device);

    CUresult ctx_err;
#if CUDA_VERSION >= 13000
    ctx_err = cuCtxCreate(&d->context, NULL, 0, d->device);
#else
    ctx_err = cuCtxCreate(&d->context, 0, d->device);
#endif
    if (ctx_err != CUDA_SUCCESS) {
        free(d);
        return ACE_ERROR_DEVICE;
    }

    /* 初始化设备级别的类型表 */
    cuda_dtype_table_init(&d->dtype_table, d->compute_major, d->compute_minor);

    /* 初始化内核缓存 */
    memset(&d->kernel_cache, 0, sizeof(d->kernel_cache));

    *dev = d;
    return ACE_OK;
}

void cuda_device_release(void* dev) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (d) {
        /* 释放内核缓存 */
        for (int i = 0; i < KERNEL_CACHE_SIZE; i++) {
            cuda_kernel_t* k = d->kernel_cache.buckets[i];
            while (k) {
                cuda_kernel_t* next = k->next;
                if (k->module) cuModuleUnload(k->module);
                free(k->name);
                free(k);
                k = next;
            }
        }
        if (d->context) cuCtxDestroy(d->context);
        free(d);
    }
}

ace_error_t cuda_device_props(void* dev, void* props) {
    cuda_device_t* d = (cuda_device_t*)dev;
    ace_device_props_t* p = (ace_device_props_t*)props;
    if (!d || !p) return ACE_ERROR_DEVICE;

    memset(p, 0, sizeof(*p));
    p->type = ACE_BACKEND_DEVICE_CUDA;
    strncpy(p->name, d->name, sizeof(p->name) - 1);
    strcpy(p->vendor, "NVIDIA");
    snprintf(p->arch, sizeof(p->arch), "sm_%d%d", d->compute_major, d->compute_minor);
    p->total_memory = d->total_mem;
    p->max_threads = d->max_threads;
    p->compute_units = d->sm_count;
    p->max_shared_memory = d->max_shared_memory;
    p->warp_size = 32;
    p->compute_major = d->compute_major;
    p->compute_minor = d->compute_minor;

    int v = 0;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_INTEGRATED, d->device) == CUDA_SUCCESS)
        p->integrated = v ? 1 : 0;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, d->device) == CUDA_SUCCESS &&
        v > 0)
        p->max_shared_memory_optin = (size_t)v;
    else
        p->max_shared_memory_optin = p->max_shared_memory;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, d->device) == CUDA_SUCCESS &&
        v > 0)
        p->max_shared_memory_per_cu = (size_t)v;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, d->device) == CUDA_SUCCESS)
        p->max_threads_per_cu = v;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, d->device) == CUDA_SUCCESS && v > 0)
        p->l2_cache_size = (size_t)v;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, d->device) == CUDA_SUCCESS && v > 0)
        p->memory_bus_width = (size_t)v;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, d->device) == CUDA_SUCCESS && v > 0)
        p->clock_rate_khz = v;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, d->device) == CUDA_SUCCESS)
        p->pci_domain = v;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, d->device) == CUDA_SUCCESS)
        p->pci_bus = v;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, d->device) == CUDA_SUCCESS)
        p->pci_device = v;
    return ACE_OK;
}

ace_error_t cuda_device_memory_info(void* dev, size_t* free_bytes, size_t* total_bytes) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    cuCtxSetCurrent(d->context);
    size_t f = 0, t = 0;
    if (cuMemGetInfo(&f, &t) != CUDA_SUCCESS) return ACE_ERROR_IO;
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return ACE_OK;
}

#endif /* CUDA_AVAILABLE */
