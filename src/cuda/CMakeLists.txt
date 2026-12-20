# =============================================================================
# AgierCompute CUDA Backend
# =============================================================================
# 只需要 CUDA 开发头文件和驱动/NVRTC 库；不需要 nvcc，
# 后端通过 CUDA Driver API + NVRTC 在运行时编译内核。

set(CUDAToolkit_ROOT "" CACHE PATH "CUDA Toolkit installation prefix (e.g. /usr/local/cuda)")

# 自动搜索 /usr/local/cuda-* 版本目录
file(GLOB _cuda_versioned_dirs LIST_DIRECTORIES true /usr/local/cuda-*)

find_path(CUDA_INCLUDE_DIR cuda.h
    HINTS
        ${CUDAToolkit_ROOT}
        $ENV{CUDA_HOME}
        $ENV{CUDA_PATH}
        ${_cuda_versioned_dirs}
        /usr/local/cuda
        /usr/local
        /usr
    PATH_SUFFIXES include
)

find_path(NVRTC_INCLUDE_DIR nvrtc.h
    HINTS
        ${NVRTC_INCLUDE_DIR}
        ${CUDA_INCLUDE_DIR}
        ${CUDAToolkit_ROOT}
        $ENV{CUDA_HOME}
        $ENV{CUDA_PATH}
        ${_cuda_versioned_dirs}
        /usr/local/cuda
        /usr
    PATH_SUFFIXES include
)

find_library(CUDA_DRIVER_LIBRARY cuda
    HINTS
        ${CUDAToolkit_ROOT}
        $ENV{CUDA_HOME}
        $ENV{CUDA_PATH}
        ${_cuda_versioned_dirs}
        /usr/local/cuda
        /usr
        ${CUDA_INCLUDE_DIR}/..
    PATH_SUFFIXES lib64 lib lib/x64
)

find_library(NVRTC_LIBRARY nvrtc
    HINTS
        ${CUDAToolkit_ROOT}
        $ENV{CUDA_HOME}
        $ENV{CUDA_PATH}
        ${_cuda_versioned_dirs}
        /usr/local/cuda
        /usr
        ${NVRTC_INCLUDE_DIR}/..
        ${CUDA_INCLUDE_DIR}/..
    PATH_SUFFIXES lib64 lib lib/x64
)

if(CUDA_INCLUDE_DIR AND CUDA_DRIVER_LIBRARY)
    add_library(ace_be_cuda SHARED
        cuda_backend.c
        cuda_device.c
        cuda_memory.c
        cuda_kernel.c
        cuda_runtime_ext.c
        cuda_type_utils.c
        cuda_dtype_table.c
        cuda_kernel_ops_table.c
    )

    target_include_directories(ace_be_cuda
        PRIVATE
            ${PROJECT_SOURCE_DIR}/include
            ${PROJECT_SOURCE_DIR}/src
            ${CUDA_INCLUDE_DIR}
            ${NVRTC_INCLUDE_DIR}
    )

    target_compile_definitions(ace_be_cuda PRIVATE
        ACE_BACKEND_EXPORTS
        CUDA_AVAILABLE=1
    )

    if(NVRTC_INCLUDE_DIR AND NVRTC_LIBRARY)
        target_compile_definitions(ace_be_cuda PRIVATE
            NVRTC_AVAILABLE=1
            ACE_CUDA_INCLUDE_DIR="${NVRTC_INCLUDE_DIR}"
        )
        target_link_libraries(ace_be_cuda PRIVATE ${NVRTC_LIBRARY})
    else()
        message(WARNING "NVRTC not found - CUDA runtime compilation disabled")
    endif()

    target_link_libraries(ace_be_cuda PRIVATE ${CUDA_DRIVER_LIBRARY} ace_core)

    set_target_properties(ace_be_cuda PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        OUTPUT_NAME ace_be_cuda
        EXPORT_NAME ace_be_cuda
    )

    install(TARGETS ace_be_cuda
        EXPORT ${PROJECT_NAME}Targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

    message(STATUS "CUDA found: ${CUDA_INCLUDE_DIR} (driver: ${CUDA_DRIVER_LIBRARY})")
else()
    message(STATUS "CUDA Toolkit not found - CUDA backend disabled")
    add_library(ace_be_cuda INTERFACE)
endif()
