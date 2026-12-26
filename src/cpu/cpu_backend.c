/**
 * @file cpu_backend.c
 * @brief CPU 后端 - 静态内核直接执行
 *
 * CPU 后端不做动态编译。内核定义时通过 ACE_KERNEL 注册 CPU 静态函数，
 * 内核启动时按线程 ID 循环调用该函数。
 */
#include "ace.h"
#include "../ace_backend_api.h"
#include "cpu_dispatch.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _WIN32
    #include <windows.h>
#else
    #include <unistd.h>
    #ifdef __linux__
        #include <sys/sysinfo.h>
    #endif
#endif

#ifdef ACE_CPU_USE_OPENMP
#include <omp.h>
#endif

/* ============================================================================
 * 内部结构
 * ============================================================================ */

typedef struct {
    ace_device_props_t props;
} cpu_device_t;

/* ============================================================================
 * 设备管理
 * ============================================================================ */

static size_t cpu_total_memory(void) {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return (size_t)ms.ullTotalPhys;
    return (size_t)1ULL << 30;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return (size_t)pages * (size_t)page_size;
    }
    return (size_t)1ULL << 30;
#endif
}

static int cpu_compute_units(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

static void cpu_barrier_impl(void) {
#ifdef ACE_CPU_USE_OPENMP
    if (omp_in_parallel()) {
        #pragma omp barrier
    }
#endif
}

static ace_error_t cpu_init(ace_backend_info_t* info) {
    (void)info;
    cpu_dispatch_register();
    ace_cpu_set_barrier(cpu_barrier_impl);
    printf("[CPU] Backend initialized (static kernel execution)\n");
    return ACE_OK;
}

static void cpu_shutdown(ace_backend_info_t* info) {
    (void)info;
    cpu_dispatch_unregister();
    ace_cpu_set_barrier(NULL);
}

static ace_error_t cpu_device_count(int* count) {
    if (!count) return ACE_ERROR_INVALID;
    *count = 1;
    return ACE_OK;
}

static ace_error_t cpu_device_get(int idx, void** dev) {
    if (!dev) return ACE_ERROR_INVALID;
    if (idx != 0) return ACE_ERROR_DEVICE;

    cpu_device_t* d = (cpu_device_t*)calloc(1, sizeof(*d));
    if (!d) return ACE_ERROR_MEM;

    strcpy(d->props.name, "CPU");
    strcpy(d->props.vendor, "Generic");
    strcpy(d->props.arch, "cpu");
    d->props.type = ACE_DEVICE_CPU;
    d->props.total_memory = cpu_total_memory();
    d->props.compute_units = cpu_compute_units();
    d->props.max_threads = 256;
    d->props.max_shared_memory = 256u * 1024u;
    d->props.max_shared_memory_optin = d->props.max_shared_memory;
    d->props.max_shared_memory_per_cu = d->props.max_shared_memory;
    d->props.max_threads_per_cu = d->props.max_threads;
    d->props.warp_size = 1;
    d->props.integrated = 1;

    *dev = d;
    return ACE_OK;
}

static void cpu_device_release(void* dev) {
    free(dev);
}

static ace_error_t cpu_device_props(void* dev, void* props) {
    if (!dev || !props) return ACE_ERROR_DEVICE;
    cpu_device_t* d = (cpu_device_t*)dev;
    ace_device_props_t* p = (ace_device_props_t*)props;
    *p = d->props;
    return ACE_OK;
}

static ace_error_t cpu_device_memory_info(void* dev, size_t* free_bytes, size_t* total_bytes) {
    (void)dev;
    size_t total = cpu_total_memory();
    size_t free_b = total;
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) free_b = (size_t)ms.ullAvailPhys;
#elif defined(__linux__)
    struct sysinfo si;
    if (sysinfo(&si) == 0) free_b = (size_t)si.freeram * (size_t)si.mem_unit;
#endif
    if (free_bytes) *free_bytes = free_b;
    if (total_bytes) *total_bytes = total;
    return ACE_OK;
}

/* ============================================================================
 * 内存管理
 * ============================================================================ */

static ace_error_t cpu_mem_alloc(void* dev, size_t size, void** ptr) {
    (void)dev;
    if (!ptr) return ACE_ERROR_INVALID;
    *ptr = calloc(1, size ? size : 1);
    return *ptr ? ACE_OK : ACE_ERROR_MEM;
}

static void cpu_mem_free(void* dev, void* ptr) {
    (void)dev;
    free(ptr);
}

static ace_error_t cpu_mem_write(void* dev, void* dst, const void* src, size_t size) {
    (void)dev;
    if (!dst || !src) return ACE_ERROR_INVALID;
    memcpy(dst, src, size);
    return ACE_OK;
}

static ace_error_t cpu_mem_read(void* dev, void* dst, const void* src, size_t size) {
    (void)dev;
    if (!dst || !src) return ACE_ERROR_INVALID;
    memcpy(dst, src, size);
    return ACE_OK;
}

static ace_error_t cpu_mem_copy(void* dev, void* dst, const void* src,
                                size_t dst_offset, size_t src_offset, size_t size) {
    (void)dev;
    if (!dst || !src) return ACE_ERROR_INVALID;
    memcpy((unsigned char*)dst + dst_offset, (const unsigned char*)src + src_offset, size);
    return ACE_OK;
}

static ace_error_t cpu_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size) {
    (void)dev;
    if (!dst) return ACE_ERROR_INVALID;
    memset((unsigned char*)dst + offset, value, size);
    return ACE_OK;
}

static ace_error_t cpu_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                                   const void* src, size_t src_offset, size_t src_pitch,
                                   size_t width, size_t height) {
    (void)dev;
    if (!dst || !src) return ACE_ERROR_INVALID;
    for (size_t r = 0; r < height; r++) {
        memcpy((unsigned char*)dst + dst_offset + r * dst_pitch,
               (const unsigned char*)src + src_offset + r * src_pitch, width);
    }
    return ACE_OK;
}

static ace_error_t cpu_finish(void* dev) {
    (void)dev;
    /* CPU 执行是同步的 */
    return ACE_OK;
}

/* ============================================================================
 * 内核执行
 * ============================================================================ */

static ace_error_t cpu_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                                      ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    if (!dev || !kernel_def || !cfg) return ACE_ERROR_INVALID;

    if (!kernel_def->cpu_launch) {
        fprintf(stderr, "[CPU] Kernel '%s' has no CPU entry (define it with C++ ACE_KERNEL)\n",
                kernel_def->name ? kernel_def->name : "(unknown)");
        return ACE_ERROR_LAUNCH;
    }

    int needs_block = 0;
    if (kernel_def->src) {
        needs_block = (strstr(kernel_def->src, "BARRIER(") != NULL) ||
                      (strstr(kernel_def->src, "ACE_SHARED(") != NULL);
    }
    cpu_dispatch_set_blocked(needs_block);
    ace_error_t err = kernel_def->cpu_launch((ace_dtype_t)kernel_def->dtype, cfg, args, sizes, n);
    cpu_dispatch_set_blocked(0);
    return err;
}

/* ============================================================================
 * 流与扩展内存操作（CPU 后端同步执行，用不透明句柄表示流以满足通用流契约）
 * ============================================================================ */

static ace_error_t cpu_stream_create(void* dev, void** stream) {
    (void)dev;
    if (!stream) return ACE_ERROR_INVALID;
    *stream = (void*)(uintptr_t)1;
    return ACE_OK;
}

static void cpu_stream_destroy(void* stream) { (void)stream; }
static ace_error_t cpu_stream_sync(void* stream) { (void)stream; return ACE_OK; }
static ace_error_t cpu_stream_query(void* stream) { (void)stream; return ACE_OK; }
static ace_error_t cpu_stream_is_capturing(void* stream, int* capturing) {
    (void)stream;
    if (capturing) *capturing = 0;
    return ACE_OK;
}
static ace_error_t cpu_stream_wait_event(void* stream, void* event, unsigned int flags) {
    (void)stream; (void)event; (void)flags; return ACE_OK;
}
static ace_error_t cpu_stream_launch_host_func(void* stream, void (*fn)(void*), void* user_data) {
    (void)stream;
    if (fn) fn(user_data);
    return ACE_OK;
}
static ace_error_t cpu_stream_create_with_priority(void* dev, int priority, void** stream) {
    (void)priority;
    return cpu_stream_create(dev, stream);
}

static const ace_stream_ops_t cpu_stream_ops = {
    .create = cpu_stream_create,
    .destroy = cpu_stream_destroy,
    .sync = cpu_stream_sync,
    .wait_event = cpu_stream_wait_event,
    .query = cpu_stream_query,
    .is_capturing = cpu_stream_is_capturing,
    .launch_host_func = cpu_stream_launch_host_func,
    .create_with_priority = cpu_stream_create_with_priority,
};

static ace_error_t cpu_mem_write_async(void* dev, void* dst, const void* src,
                                       size_t size, void* stream) {
    (void)stream;
    return cpu_mem_write(dev, dst, src, size);
}
static ace_error_t cpu_mem_read_async(void* dev, void* dst, const void* src,
                                      size_t size, void* stream) {
    (void)stream;
    return cpu_mem_read(dev, dst, src, size);
}
static ace_error_t cpu_mem_copy_async(void* dev, void* dst, const void* src,
                                      size_t dst_offset, size_t src_offset,
                                      size_t size, void* stream) {
    (void)stream;
    return cpu_mem_copy(dev, dst, src, dst_offset, src_offset, size);
}
static ace_error_t cpu_mem_alloc_async(void* dev, size_t size, void** ptr, void* stream) {
    (void)stream;
    return cpu_mem_alloc(dev, size, ptr);
}
static void cpu_mem_free_async(void* dev, void* ptr, void* stream) {
    (void)stream;
    cpu_mem_free(dev, ptr);
}
static ace_error_t cpu_mem_memset_async(void* dev, void* dst, size_t offset, int value,
                                        size_t size, void* stream) {
    (void)stream;
    return cpu_mem_memset(dev, dst, offset, value, size);
}
static ace_error_t cpu_mem_copy_2d_async(void* dev, void* dst, size_t dst_offset,
                                         size_t dst_pitch, const void* src, size_t src_offset,
                                         size_t src_pitch, size_t width, size_t height,
                                         void* stream) {
    (void)stream;
    return cpu_mem_copy_2d(dev, dst, dst_offset, dst_pitch, src, src_offset, src_pitch,
                           width, height);
}
static ace_error_t cpu_mem_copy_peer_async(void* dst_dev, void* dst, size_t dst_offset,
                                           void* src_dev, const void* src, size_t src_offset,
                                           size_t size, void* stream) {
    (void)dst_dev; (void)src_dev; (void)stream;
    if (!dst || !src) return ACE_ERROR_INVALID;
    memmove((unsigned char*)dst + dst_offset, (const unsigned char*)src + src_offset, size);
    return ACE_OK;
}
static ace_error_t cpu_host_alloc(void* dev, size_t size, unsigned int flags,
                                  void** host_ptr, void** dev_ptr) {
    (void)dev;
    if (!host_ptr) return ACE_ERROR_INVALID;
    *host_ptr = calloc(1, size ? size : 1);
    if (!*host_ptr) return ACE_ERROR_MEM;
    if (dev_ptr) *dev_ptr = (flags & ACE_HOST_ALLOC_MAPPED) ? *host_ptr : NULL;
    return ACE_OK;
}
static void cpu_host_free(void* dev, void* host_ptr) {
    (void)dev;
    free(host_ptr);
}
static ace_error_t cpu_host_register(void* dev, void* host_ptr, size_t size,
                                     unsigned int flags, void** dev_ptr) {
    (void)dev; (void)size;
    if (!host_ptr) return ACE_ERROR_INVALID;
    if (dev_ptr) *dev_ptr = (flags & ACE_HOST_ALLOC_MAPPED) ? host_ptr : NULL;
    return ACE_OK;
}
static ace_error_t cpu_host_unregister(void* dev, void* host_ptr) {
    (void)dev; (void)host_ptr;
    return ACE_OK;
}
static ace_error_t cpu_buffer_native_ptr(void* buf_ptr, void** native) {
    if (!native) return ACE_ERROR_INVALID;
    *native = buf_ptr;
    return ACE_OK;
}
static ace_error_t cpu_wrap_native(void* dev, void* native_ptr, size_t size, void** buf_out) {
    (void)dev; (void)size;
    if (!buf_out || !native_ptr) return ACE_ERROR_INVALID;
    *buf_out = native_ptr;
    return ACE_OK;
}

static const ace_mem_ext_ops_t cpu_mem_ext_ops = {
    .write_async = cpu_mem_write_async,
    .read_async = cpu_mem_read_async,
    .copy_async = cpu_mem_copy_async,
    .alloc_async = cpu_mem_alloc_async,
    .free_async = cpu_mem_free_async,
    .host_alloc = cpu_host_alloc,
    .host_free = cpu_host_free,
    .buffer_native_ptr = cpu_buffer_native_ptr,
    .wrap_native = cpu_wrap_native,
    .memset_async = cpu_mem_memset_async,
    .copy_2d_async = cpu_mem_copy_2d_async,
    .copy_peer_async = cpu_mem_copy_peer_async,
    .host_register = cpu_host_register,
    .host_unregister = cpu_host_unregister,
};

/* ============================================================================
 * 后端注册
 * ============================================================================ */

static ace_backend_ops_t cpu_ops = {
    .init = cpu_init,
    .shutdown = cpu_shutdown,
    .device_count = cpu_device_count,
    .device_get = cpu_device_get,
    .device_release = cpu_device_release,
    .device_props = cpu_device_props,
    .device_memory_info = cpu_device_memory_info,
    .mem_alloc = cpu_mem_alloc,
    .mem_free = cpu_mem_free,
    .mem_write = cpu_mem_write,
    .mem_read = cpu_mem_read,
    .mem_copy = cpu_mem_copy,
    .mem_memset = cpu_mem_memset,
    .mem_copy_2d = cpu_mem_copy_2d,
    .finish = cpu_finish,
    .kernel_launch = cpu_kernel_launch,
    .streams = &cpu_stream_ops,
    .mem_ext = &cpu_mem_ext_ops,
};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_CPU, "CPU", &cpu_ops)
