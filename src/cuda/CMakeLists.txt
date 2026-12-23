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
        cuda_builtin_kernels.c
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

    # 内置内核静态编译：若找到 nvcc，则在构建期把 cuda_builtin_gdn_step.cu
    # 编译为多架构 fatbin 并嵌入 libace_be_cuda.so，运行时直接 cuModuleLoadData，
    # 不走 NVRTC。找不到 nvcc 时退回后端自有源码的 NVRTC 路径（仍为后端实现）。
    find_program(NVCC_EXECUTABLE NAMES nvcc
        HINTS
            ${CUDA_INCLUDE_DIR}/..
            ${CUDA_INCLUDE_DIR}/../bin
            ${_cuda_versioned_dirs}
            /usr/local/cuda
            /usr/local/cuda/bin
            $ENV{CUDA_HOME}
            $ENV{CUDA_PATH}
    )
    if(NVCC_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_gdn_step.cu")
        set(CUDA_BUILTIN_FATBIN "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_gdn_step.fatbin")
        set(CUDA_BUILTIN_HEADER "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_gdn_step_fatbin.h")
        add_custom_command(
            OUTPUT "${CUDA_BUILTIN_HEADER}"
            COMMAND "${NVCC_EXECUTABLE}" -fatbin -std=c++17
                -gencode arch=compute_75,code=sm_75
                -gencode arch=compute_80,code=sm_80
                -gencode arch=compute_86,code=sm_86
                -gencode arch=compute_89,code=sm_89
                -gencode arch=compute_90,code=sm_90
                -gencode arch=compute_86,code=compute_86
                -o "${CUDA_BUILTIN_FATBIN}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_gdn_step.cu"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${CUDA_BUILTIN_FATBIN}"
                "-DOUTPUT=${CUDA_BUILTIN_HEADER}"
                "-DSYMBOL=g_cuda_builtin_gdn_step_fatbin"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_gdn_step.cu"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling CUDA builtin GDN kernel (fatbin)"
            VERBATIM
        )
        target_sources(ace_be_cuda PRIVATE "${CUDA_BUILTIN_HEADER}")
        target_include_directories(ace_be_cuda PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
        target_compile_definitions(ace_be_cuda PRIVATE ACE_CUDA_STATIC_BUILTIN=1)
        message(STATUS "CUDA static builtin kernels: enabled (${NVCC_EXECUTABLE})")

        # 内置量化 GEMV（builtin_gemv / builtin_gemv_batch）：同样静态编译为 fatbin。
        set(CUDA_GEMV_FATBIN "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_gemv.fatbin")
        set(CUDA_GEMV_HEADER "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_gemv_fatbin.h")
        add_custom_command(
            OUTPUT "${CUDA_GEMV_HEADER}"
            COMMAND "${NVCC_EXECUTABLE}" -fatbin -std=c++17
                -gencode arch=compute_75,code=sm_75
                -gencode arch=compute_80,code=sm_80
                -gencode arch=compute_86,code=sm_86
                -gencode arch=compute_89,code=sm_89
                -gencode arch=compute_90,code=sm_90
                -gencode arch=compute_86,code=compute_86
                -o "${CUDA_GEMV_FATBIN}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_gemv.cu"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${CUDA_GEMV_FATBIN}"
                "-DOUTPUT=${CUDA_GEMV_HEADER}"
                "-DSYMBOL=g_cuda_builtin_gemv_fatbin"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_gemv.cu"
                "${PROJECT_SOURCE_DIR}/src/gemv_quant_device.h"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling CUDA builtin GEMV kernel (fatbin)"
            VERBATIM
        )
        target_sources(ace_be_cuda PRIVATE "${CUDA_GEMV_HEADER}")

        # 内置 GQA+int8-KV 注意力（builtin_attention）：静态编译为 fatbin。
        set(CUDA_ATTN_FATBIN "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_attention.fatbin")
        set(CUDA_ATTN_HEADER "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_attention_fatbin.h")
        add_custom_command(
            OUTPUT "${CUDA_ATTN_HEADER}"
            COMMAND "${NVCC_EXECUTABLE}" -fatbin -std=c++17
                -gencode arch=compute_75,code=sm_75
                -gencode arch=compute_80,code=sm_80
                -gencode arch=compute_86,code=sm_86
                -gencode arch=compute_89,code=sm_89
                -gencode arch=compute_90,code=sm_90
                -gencode arch=compute_86,code=compute_86
                -o "${CUDA_ATTN_FATBIN}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_attention.cu"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${CUDA_ATTN_FATBIN}"
                "-DOUTPUT=${CUDA_ATTN_HEADER}"
                "-DSYMBOL=g_cuda_builtin_attention_fatbin"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_attention.cu"
                "${PROJECT_SOURCE_DIR}/src/attention_device.h"
                "${PROJECT_SOURCE_DIR}/src/attention_flash_device.h"
                "${PROJECT_SOURCE_DIR}/src/gemv_quant_device.h"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling CUDA builtin attention kernel (fatbin)"
            VERBATIM
        )
        target_sources(ace_be_cuda PRIVATE "${CUDA_ATTN_HEADER}")

        # QSA indexer（builtin_qsa_block_score / builtin_qsa_block_topk）：
        # 静态编译为 fatbin，单独一个 TU。
        set(CUDA_QSA_FATBIN "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_qsa.fatbin")
        set(CUDA_QSA_HEADER "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_qsa_fatbin.h")
        add_custom_command(
            OUTPUT "${CUDA_QSA_HEADER}"
            COMMAND "${NVCC_EXECUTABLE}" -fatbin -std=c++17
                -gencode arch=compute_75,code=sm_75
                -gencode arch=compute_80,code=sm_80
                -gencode arch=compute_86,code=sm_86
                -gencode arch=compute_89,code=sm_89
                -gencode arch=compute_90,code=sm_90
                -gencode arch=compute_86,code=compute_86
                -o "${CUDA_QSA_FATBIN}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_qsa.cu"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${CUDA_QSA_FATBIN}"
                "-DOUTPUT=${CUDA_QSA_HEADER}"
                "-DSYMBOL=g_cuda_builtin_qsa_fatbin"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_qsa.cu"
                "${PROJECT_SOURCE_DIR}/src/qsa_select_device.h"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling CUDA builtin QSA indexer kernel (fatbin)"
            VERBATIM
        )
        target_sources(ace_be_cuda PRIVATE "${CUDA_QSA_HEADER}")

        # 内置 MoE 路由 top-k softmax（builtin_topk_softmax）：静态编译为 fatbin。
        set(CUDA_MOE_FATBIN "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_moe.fatbin")
        set(CUDA_MOE_HEADER "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_moe_fatbin.h")
        add_custom_command(
            OUTPUT "${CUDA_MOE_HEADER}"
            COMMAND "${NVCC_EXECUTABLE}" -fatbin -std=c++17
                -gencode arch=compute_75,code=sm_75
                -gencode arch=compute_80,code=sm_80
                -gencode arch=compute_86,code=sm_86
                -gencode arch=compute_89,code=sm_89
                -gencode arch=compute_90,code=sm_90
                -gencode arch=compute_86,code=compute_86
                -o "${CUDA_MOE_FATBIN}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_moe.cu"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${CUDA_MOE_FATBIN}"
                "-DOUTPUT=${CUDA_MOE_HEADER}"
                "-DSYMBOL=g_cuda_builtin_moe_fatbin"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda_builtin_moe.cu"
                "${PROJECT_SOURCE_DIR}/src/moe_device.h"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling CUDA builtin MoE kernel (fatbin)"
            VERBATIM
        )
        target_sources(ace_be_cuda PRIVATE "${CUDA_MOE_HEADER}")
    else()
        message(STATUS "nvcc not found - CUDA builtin kernels use NVRTC source path")
    endif()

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
