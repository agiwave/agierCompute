/**
 * @file cuda_backend.c
 * @brief CUDA backend entry point
 */
#include "cuda_backend.h"

#ifdef CUDA_AVAILABLE

/* Backend ops table */
static ace_backend_ops_t cuda_ops;

static void cuda_ops_init(void) {
    cuda_ops.init = cuda_init;
    cuda_ops.shutdown = cuda_shutdown;
    cuda_ops.device_count = cuda_device_count;
    cuda_ops.device_get = cuda_device_get;
    cuda_ops.device_release = cuda_device_release;
    cuda_ops.device_props = cuda_device_props;
    cuda_ops.device_memory_info = cuda_device_memory_info;
    cuda_ops.mem_alloc = cuda_mem_alloc;
    cuda_ops.mem_free = cuda_mem_free;
    cuda_ops.mem_write = cuda_mem_write;
    cuda_ops.mem_read = cuda_mem_read;
    cuda_ops.mem_copy = cuda_mem_copy;
    cuda_ops.mem_memset = cuda_mem_memset;
    cuda_ops.mem_copy_2d = cuda_mem_copy_2d;
    cuda_ops.finish = cuda_finish;
    cuda_ops.kernel_launch = cuda_kernel_launch;
    cuda_ops.kernel_launch_async = cuda_kernel_launch_async;
    cuda_ops.device_type = ACE_BACKEND_DEVICE_CUDA;
    cuda_ops.backend_name = "CUDA";
    cuda_register_ext_ops(&cuda_ops);
}

void cuda_register_ext_ops(ace_backend_ops_t* ops) {
    ops->streams = cuda_get_stream_ops();
    ops->events = cuda_get_event_ops();
    ops->graphs = cuda_get_graph_ops();
    ops->mem_ext = cuda_get_mem_ext_ops();
    ops->native = cuda_get_native_ops();
    ops->kernel_launch_async = cuda_kernel_launch_async;
}

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_CUDA, "CUDA", &cuda_ops)

ACE_BACKEND_API void ace_backend_init_extra(void) {
    cuda_ops_init();
}

#else

/* CUDA SDK not available - provide stub */
static ace_backend_ops_t cuda_ops = {0};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_CUDA, "CUDA (unavailable)", &cuda_ops)

#endif /* CUDA_AVAILABLE */
