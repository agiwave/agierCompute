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
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _WIN32
    #include <windows.h>
#else
    #include <unistd.h>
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
    d->props.type = ACE_DEVICE_CPU;
    d->props.total_memory = cpu_total_memory();
    d->props.compute_units = cpu_compute_units();
    d->props.max_threads = 256;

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

/* 切片：CPU 的 buf->ptr 就是裸地址，视图对象里只存偏移后的地址。
 * size 由 core 另外保存，这里留 0。 */
static ace_error_t cpu_mem_slice(void* dev, void* base_ptr, size_t offset, size_t size,
                                 void** out_ptr) {
    (void)dev; (void)size;
    if (!base_ptr || !out_ptr) return ACE_ERROR_INVALID;
    *out_ptr = (unsigned char*)base_ptr + offset;
    return ACE_OK;
}

static void cpu_mem_slice_free(void* dev, void* ptr) {
    (void)dev; (void)ptr;   /* 切片地址不是分配起点，不能 free */
}

/* 外部内存零拷贝导入：CPU 的 buf->ptr 就是裸地址，所以视图就是调用方的指针
 * 本身，不分配任何东西（对齐由核心层按 dtype 先判过）。 */
static ace_error_t cpu_mem_wrap(void* dev, void* external_ptr, size_t size,
                                void** out_ptr) {
    (void)dev; (void)size;
    if (!external_ptr || !out_ptr) return ACE_ERROR_INVALID;
    *out_ptr = external_ptr;
    return ACE_OK;
}

/* 只回收视图（CPU 没有视图对象）；free_external=1 表示调用方把所有权交出来了，
 * 此时由 ace 释放，ptr 必须是分配起点。 */
static void cpu_mem_wrap_free(void* dev, void* view_ptr, int free_external) {
    (void)dev;
    if (free_external) free(view_ptr);
}

/* 能力：主机地址（malloc 或 hipHostMalloc 之类锁页内存）+ 可以交出所有权；
 * 设备地址在 CPU 上没有意义，F_DEVICE 返回 NOT_SUPPORTED。 */
static const ace_mem_ext_ops_t cpu_mem_ext_ops = {
    .wrap_caps = ACE_CAPF_WRAP_HOST | ACE_CAPF_WRAP_FREE,
    .wrap = cpu_mem_wrap,
    .wrap_free = cpu_mem_wrap_free,
};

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
                      (strstr(kernel_def->src, "ACE_SHARED(") != NULL) ||
                      (strstr(kernel_def->src, "k_gemm_tile(") != NULL) ||
                      /* 分组 GEMM 内部复用 k_gemm_tile，同样需要块级共享内存 */
                      (strstr(kernel_def->src, "k_gemm_grouped(") != NULL);
    }
    cpu_dispatch_set_blocked(needs_block);
    ace_error_t err = kernel_def->cpu_launch((ace_dtype_t)kernel_def->dtype, cfg, args, sizes, n);
    cpu_dispatch_set_blocked(0);
    return err;
}

static ace_error_t cpu_stream_create(void* dev, void** stream) {
    (void)dev;
    if (!stream) return ACE_ERROR_INVALID;
    *stream = calloc(1, 1);
    return *stream ? ACE_OK : ACE_ERROR_MEM;
}
static void cpu_stream_destroy(void* stream) { free(stream); }
static ace_error_t cpu_stream_sync(void* stream) { (void)stream; return ACE_OK; }

static ace_error_t cpu_event_create(void* dev, int flags, void** event) {
    (void)dev; (void)flags;
    if (!event) return ACE_ERROR_INVALID;
    *event = calloc(1, 1);
    return *event ? ACE_OK : ACE_ERROR_MEM;
}
static void cpu_event_destroy(void* event) { free(event); }
static ace_error_t cpu_event_record(void* stream, void* event) {
    (void)stream; (void)event; return ACE_OK;
}
static ace_error_t cpu_event_sync(void* event) { (void)event; return ACE_OK; }

static const ace_stream_ops_t cpu_stream_ops = {
    .create = cpu_stream_create,
    .destroy = cpu_stream_destroy,
    .sync = cpu_stream_sync,
};
static const ace_event_ops_t cpu_event_ops = {
    .create = cpu_event_create,
    .destroy = cpu_event_destroy,
    .record = cpu_event_record,
    .sync = cpu_event_sync,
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
    .mem_alloc = cpu_mem_alloc,
    .mem_free = cpu_mem_free,
    .mem_write = cpu_mem_write,
    .mem_read = cpu_mem_read,
    .mem_copy = cpu_mem_copy,
    .mem_slice = cpu_mem_slice,
    .mem_slice_free = cpu_mem_slice_free,
    .finish = cpu_finish,
    .kernel_launch = cpu_kernel_launch,
    .streams = &cpu_stream_ops,
    .events = &cpu_event_ops,
    .mem_ext = &cpu_mem_ext_ops,
};

/* 内置内核注册入口（cpu_builtin_kernels.c） */
void cpu_register_builtin_kernels(void);

ACE_BACKEND_API void ace_backend_init_extra(void) {
    cpu_register_builtin_kernels();
}

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_CPU, "CPU", &cpu_ops)
