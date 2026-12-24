/**
 * @file hip_device.c
 * @brief HIP backend device management
 */
#include "hip_backend.h"

#ifdef HIP_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HIPRTC_AVAILABLE
#include <hip/hiprtc.h>
#endif

ace_error_t hip_init(ace_backend_info_t* info) {
    (void)info;
    hipError_t err = hipInit(0);
    if (err != hipSuccess) {
        printf("[HIP] hipInit failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_BACKEND;
    }

#ifdef HIPRTC_AVAILABLE
    int major = 0, minor = 0;
    hiprtcVersion(&major, &minor);
    printf("[HIP] Backend initialized (hipRTC %d.%d)\n", major, minor);
#else
    printf("[HIP] Backend initialized (no hipRTC)\n");
#endif

    return ACE_OK;
}

void hip_shutdown(ace_backend_info_t* info) {
    (void)info;
}

ace_error_t hip_device_count(int* count) {
    if (!count) return ACE_ERROR_INVALID;
    int c = 0;
    hipError_t err = hipGetDeviceCount(&c);
    *count = (err == hipSuccess) ? c : 0;
    return ACE_OK;
}

ace_error_t hip_device_get(int idx, void** dev) {
    hip_device_t* d = (hip_device_t*)calloc(1, sizeof(*d));
    if (!d) return ACE_ERROR_MEM;

    hipError_t err = hipGetDeviceProperties(&d->props, idx);
    if (err != hipSuccess) {
        printf("[HIP] hipGetDeviceProperties(%d) failed: %s\n", idx, hipGetErrorString(err));
        free(d);
        return ACE_ERROR_DEVICE;
    }

    err = hipSetDevice(idx);
    if (err != hipSuccess) {
        printf("[HIP] hipSetDevice(%d) failed: %s\n", idx, hipGetErrorString(err));
        free(d);
        return ACE_ERROR_DEVICE;
    }

    d->device_id = idx;
    snprintf(d->name, sizeof(d->name), "%s", d->props.name);
    snprintf(d->gcn_arch, sizeof(d->gcn_arch), "%s", d->props.gcnArchName);
    d->total_mem = d->props.totalGlobalMem;
    d->compute_units = d->props.multiProcessorCount;
    d->max_threads = d->props.maxThreadsPerBlock;

    hip_dtype_table_init(&d->dtype_table);
    memset(&d->kernel_cache, 0, sizeof(d->kernel_cache));

    *dev = d;
    return ACE_OK;
}

void hip_device_release(void* dev) {
    hip_device_t* d = (hip_device_t*)dev;
    if (d) {
        for (int i = 0; i < KERNEL_CACHE_SIZE; i++) {
            hip_kernel_t* k = d->kernel_cache.buckets[i];
            while (k) {
                hip_kernel_t* next = k->next;
                if (k->module) hipModuleUnload(k->module);
                free(k->name);
                free(k);
                k = next;
            }
        }
        free(d);
    }
}

ace_error_t hip_device_props(void* dev, void* props) {
    hip_device_t* d = (hip_device_t*)dev;
    ace_device_props_t* p = (ace_device_props_t*)props;
    if (!d || !p) return ACE_ERROR_DEVICE;

    p->type = ACE_BACKEND_DEVICE_HIP;
    strncpy(p->name, d->name, sizeof(p->name) - 1);
    p->name[sizeof(p->name) - 1] = '\0';
    strcpy(p->vendor, "AMD");
    p->total_memory = d->total_mem;
    p->max_threads = d->max_threads;
    p->compute_units = d->compute_units;
    p->max_shared_memory = (size_t)d->props.sharedMemPerBlock;
    p->warp_size = (size_t)(d->props.warpSize > 0 ? d->props.warpSize : 64);
    return ACE_OK;
}

#endif /* HIP_AVAILABLE */
