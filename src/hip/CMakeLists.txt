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
