# =============================================================================
# AgierCompute HIP Backend
# =============================================================================

set(HIP_ROOT_DIR "" CACHE PATH "ROCm/HIP installation prefix (e.g. /opt/rocm)")

find_path(HIP_INCLUDE_DIR hip/hip_runtime.h
    HINTS
        ${HIP_ROOT_DIR}
        $ENV{ROCM_PATH}
        $ENV{HIP_PATH}
        /opt/rocm
        /usr/local
        /usr
    PATH_SUFFIXES include
)

find_library(HIP_RUNTIME_LIBRARY amdhip64
    HINTS
        ${HIP_ROOT_DIR}
        $ENV{ROCM_PATH}
        $ENV{HIP_PATH}
        /opt/rocm
        /usr/local
        /usr
        ${HIP_INCLUDE_DIR}/..
    PATH_SUFFIXES lib lib64
)

find_path(HIPRTC_INCLUDE_DIR hip/hiprtc.h
    HINTS
        ${HIP_INCLUDE_DIR}
        ${HIP_ROOT_DIR}
        $ENV{ROCM_PATH}
        $ENV{HIP_PATH}
        /opt/rocm
        /usr
    PATH_SUFFIXES include
)

find_library(HIPRTC_LIBRARY hiprtc
    HINTS
        ${HIP_ROOT_DIR}
        $ENV{ROCM_PATH}
        $ENV{HIP_PATH}
        /opt/rocm
        /usr/local
        /usr
        ${HIP_INCLUDE_DIR}/..
    PATH_SUFFIXES lib lib64
)

if(HIP_INCLUDE_DIR AND HIP_RUNTIME_LIBRARY)
    add_library(ace_be_hip SHARED
        hip_backend.c
        hip_device.c
        hip_memory.c
        hip_kernel.c
        hip_runtime_ext.c
        hip_type_utils.c
        hip_dtype_table.c
        hip_kernel_ops_table.c
        hip_builtin_kernels.c
        hip_builtin_blas.c
    )

    target_include_directories(ace_be_hip
        PRIVATE
            ${PROJECT_SOURCE_DIR}/include
            ${PROJECT_SOURCE_DIR}/src
            ${HIP_INCLUDE_DIR}
    )

    target_compile_definitions(ace_be_hip PRIVATE
        ACE_BACKEND_EXPORTS
        HIP_AVAILABLE=1
        __HIP_PLATFORM_AMD__=1
    )

    target_link_libraries(ace_be_hip PRIVATE ${HIP_RUNTIME_LIBRARY} ace_core)

    get_filename_component(HIP_LIBRARY_DIR "${HIP_RUNTIME_LIBRARY}" DIRECTORY)
    set(_hip_rpath_dirs "${HIP_LIBRARY_DIR}")

    # 内置内核静态编译：若找到 hipcc，则在构建期把 hip_builtin_gdn_step.cpp
    # 编译为多架构 hsaco 并嵌入 libace_be_hip.so，运行时直接 hipModuleLoadData，
    # 不走 HIPRTC。找不到 hipcc 时退回后端自有源码的 HIPRTC 路径（仍为后端实现）。
    find_program(HIPCC_EXECUTABLE NAMES hipcc
        HINTS
            ${HIP_INCLUDE_DIR}/../bin
            ${HIP_ROOT_DIR}
            ${HIP_ROOT_DIR}/bin
            $ENV{ROCM_PATH}
            $ENV{ROCM_PATH}/bin
            $ENV{HIP_PATH}
            $ENV{HIP_PATH}/bin
            /opt/rocm
            /opt/rocm/bin
            /usr/local
            /usr/local/bin
    )
    if(HIPCC_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_gdn_step.cpp")
        set(HIP_BUILTIN_HSACO "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_gdn_step.hsaco")
        set(HIP_BUILTIN_HEADER "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_gdn_step_hsaco.h")
        add_custom_command(
            OUTPUT "${HIP_BUILTIN_HEADER}"
            COMMAND "${HIPCC_EXECUTABLE}" --genco -O3 --std=c++17
                --offload-arch=gfx906
                --offload-arch=gfx908
                --offload-arch=gfx90a
                -o "${HIP_BUILTIN_HSACO}"
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_gdn_step.cpp"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${HIP_BUILTIN_HSACO}"
                "-DOUTPUT=${HIP_BUILTIN_HEADER}"
                "-DSYMBOL=g_hip_builtin_gdn_step_hsaco"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_gdn_step.cpp"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling HIP builtin GDN kernel (hsaco)"
            VERBATIM
        )
        # 内置 GDN 多 token 扫描（builtin_gdn_scan）：刻意单独一个 TU、单独一个
        # hsaco。和单步内核同 TU 时，其他内核的寄存器压力改变 ptxas 的指令排布，
        # 同一段语句实测慢 1.5 倍（2.45 vs 1.59 us/token）。拆开即可拿回。
        set(HIP_GDN_SCAN_HSACO "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_gdn_scan.hsaco")
        set(HIP_GDN_SCAN_HEADER "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_gdn_scan_hsaco.h")
        add_custom_command(
            OUTPUT "${HIP_GDN_SCAN_HEADER}"
            COMMAND "${HIPCC_EXECUTABLE}" --genco -O3 --std=c++17
                --offload-arch=gfx906
                --offload-arch=gfx908
                --offload-arch=gfx90a
                -o "${HIP_GDN_SCAN_HSACO}"
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_gdn_scan.cpp"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${HIP_GDN_SCAN_HSACO}"
                "-DOUTPUT=${HIP_GDN_SCAN_HEADER}"
                "-DSYMBOL=g_hip_builtin_gdn_scan_hsaco"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_gdn_scan.cpp"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling HIP builtin GDN scan kernel (hsaco)"
            VERBATIM
        )
        target_sources(ace_be_hip PRIVATE "${HIP_BUILTIN_HEADER}" "${HIP_GDN_SCAN_HEADER}")
        target_include_directories(ace_be_hip PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
        target_compile_definitions(ace_be_hip PRIVATE ACE_HIP_STATIC_BUILTIN=1)
        message(STATUS "HIP static builtin kernels: enabled (${HIPCC_EXECUTABLE})")

        # 内置量化 GEMV（builtin_gemv / builtin_gemv_batch）：同样静态编译为 hsaco。
        set(HIP_GEMV_HSACO "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_gemv.hsaco")
        set(HIP_GEMV_HEADER "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_gemv_hsaco.h")
        add_custom_command(
            OUTPUT "${HIP_GEMV_HEADER}"
            COMMAND "${HIPCC_EXECUTABLE}" --genco -O3 --std=c++17
                --offload-arch=gfx906
                --offload-arch=gfx908
                --offload-arch=gfx90a
                -o "${HIP_GEMV_HSACO}"
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_gemv.cpp"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${HIP_GEMV_HSACO}"
                "-DOUTPUT=${HIP_GEMV_HEADER}"
                "-DSYMBOL=g_hip_builtin_gemv_hsaco"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_gemv.cpp"
                "${PROJECT_SOURCE_DIR}/src/gemv_quant_device.h"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling HIP builtin GEMV kernel (hsaco)"
            VERBATIM
        )
        target_sources(ace_be_hip PRIVATE "${HIP_GEMV_HEADER}")

        # 内置 GQA+int8-KV 注意力（builtin_attention）：静态编译为 hsaco。
        set(HIP_ATTN_HSACO "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_attention.hsaco")
        set(HIP_ATTN_HEADER "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_attention_hsaco.h")
        add_custom_command(
            OUTPUT "${HIP_ATTN_HEADER}"
            COMMAND "${HIPCC_EXECUTABLE}" --genco -O3 --std=c++17
                --offload-arch=gfx906
                --offload-arch=gfx908
                --offload-arch=gfx90a
                -o "${HIP_ATTN_HSACO}"
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_attention.cpp"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${HIP_ATTN_HSACO}"
                "-DOUTPUT=${HIP_ATTN_HEADER}"
                "-DSYMBOL=g_hip_builtin_attention_hsaco"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_attention.cpp"
                "${PROJECT_SOURCE_DIR}/src/attention_device.h"
                "${PROJECT_SOURCE_DIR}/src/attention_flash_device.h"
                "${PROJECT_SOURCE_DIR}/src/gemv_quant_device.h"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling HIP builtin attention kernel (hsaco)"
            VERBATIM
        )
        target_sources(ace_be_hip PRIVATE "${HIP_ATTN_HEADER}")

        # 内置 MoE 路由 top-k softmax（builtin_topk_softmax）：静态编译为 hsaco。
        set(HIP_MOE_HSACO "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_moe.hsaco")
        set(HIP_MOE_HEADER "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_moe_hsaco.h")
        add_custom_command(
            OUTPUT "${HIP_MOE_HEADER}"
            COMMAND "${HIPCC_EXECUTABLE}" --genco -O3 --std=c++17
                --offload-arch=gfx906
                --offload-arch=gfx908
                --offload-arch=gfx90a
                -o "${HIP_MOE_HSACO}"
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_moe.cpp"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${HIP_MOE_HSACO}"
                "-DOUTPUT=${HIP_MOE_HEADER}"
                "-DSYMBOL=g_hip_builtin_moe_hsaco"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_moe.cpp"
                "${PROJECT_SOURCE_DIR}/src/moe_device.h"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling HIP builtin MoE kernel (hsaco)"
            VERBATIM
        )
        target_sources(ace_be_hip PRIVATE "${HIP_MOE_HEADER}")

        # 自研稠密 GEMM（builtin_gemm 稠密权重格式）：静态编译为 hsaco。
        set(HIP_GEMM_HSACO "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_gemm.hsaco")
        set(HIP_GEMM_HEADER "${CMAKE_CURRENT_BINARY_DIR}/hip_builtin_gemm_hsaco.h")
        add_custom_command(
            OUTPUT "${HIP_GEMM_HEADER}"
            COMMAND "${HIPCC_EXECUTABLE}" --genco -O3 --std=c++17
                --offload-arch=gfx906
                --offload-arch=gfx908
                --offload-arch=gfx90a
                -o "${HIP_GEMM_HSACO}"
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_gemm.cpp"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${HIP_GEMM_HSACO}"
                "-DOUTPUT=${HIP_GEMM_HEADER}"
                "-DSYMBOL=g_hip_builtin_gemm_hsaco"
                -P "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/hip_builtin_gemm.cpp"
                "${PROJECT_SOURCE_DIR}/src/gemm_dense_device.h"
                "${PROJECT_SOURCE_DIR}/cmake/bin2c.cmake"
            COMMENT "Static-compiling HIP builtin dense GEMM kernel (hsaco)"
            VERBATIM
        )
        target_sources(ace_be_hip PRIVATE "${HIP_GEMM_HEADER}")
    else()
        message(STATUS "hipcc not found - HIP builtin kernels use HIPRTC source path")
    endif()

    # 可选加速：rocBLAS 互操作（builtin_blas_gemm）。找到就链接并注册，
    # 否则该内核不注册，调用方用 ace_blas_gemm_available() 判断后回退。
    find_path(ROCBLAS_INCLUDE_DIR rocblas/rocblas.h
        HINTS ${HIP_INCLUDE_DIR} ${HIP_ROOT_DIR} $ENV{ROCM_PATH} /opt/rocm
        PATH_SUFFIXES include)
    find_library(ROCBLAS_LIBRARY rocblas
        HINTS ${HIP_ROOT_DIR} $ENV{ROCM_PATH} /opt/rocm
              ${HIP_INCLUDE_DIR}/..
        PATH_SUFFIXES lib lib64)
    if(ROCBLAS_INCLUDE_DIR AND ROCBLAS_LIBRARY)
        target_include_directories(ace_be_hip PRIVATE ${ROCBLAS_INCLUDE_DIR})
        target_compile_definitions(ace_be_hip PRIVATE ACE_HIP_ROCBLAS=1)
        target_link_libraries(ace_be_hip PRIVATE ${ROCBLAS_LIBRARY})
        get_filename_component(_rocblas_dir "${ROCBLAS_LIBRARY}" DIRECTORY)
        list(APPEND _hip_rpath_dirs "${_rocblas_dir}")
        message(STATUS "HIP rocBLAS interop: enabled (${ROCBLAS_LIBRARY})")
    else()
        message(STATUS "HIP rocBLAS interop: disabled (rocBLAS not found)")
    endif()

    if(HIPRTC_INCLUDE_DIR AND HIPRTC_LIBRARY)
        target_include_directories(ace_be_hip PRIVATE ${HIPRTC_INCLUDE_DIR})
        target_compile_definitions(ace_be_hip PRIVATE
            HIPRTC_AVAILABLE=1
            ACE_HIP_INCLUDE_DIR="${HIP_INCLUDE_DIR}"
        )
        target_link_libraries(ace_be_hip PRIVATE ${HIPRTC_LIBRARY})
        get_filename_component(HIPRTC_LIBRARY_DIR "${HIPRTC_LIBRARY}" DIRECTORY)
        list(APPEND _hip_rpath_dirs "${HIPRTC_LIBRARY_DIR}")
    else()
        message(WARNING "hipRTC not found - HIP runtime compilation disabled")
    endif()

    list(REMOVE_DUPLICATES _hip_rpath_dirs)

    set_target_properties(ace_be_hip PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        OUTPUT_NAME ace_be_hip
        EXPORT_NAME ace_be_hip
        BUILD_RPATH "${_hip_rpath_dirs}"
        INSTALL_RPATH "${_hip_rpath_dirs}"
    )

    install(TARGETS ace_be_hip
        EXPORT ${PROJECT_NAME}Targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

    message(STATUS "HIP found: ${HIP_INCLUDE_DIR} (runtime: ${HIP_RUNTIME_LIBRARY})")
else()
    message(STATUS "HIP not found - HIP backend disabled")
    add_library(ace_be_hip INTERFACE)
endif()
