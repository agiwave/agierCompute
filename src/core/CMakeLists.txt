# =============================================================================
# AgierCompute Core Engine
# =============================================================================

add_library(ace_core SHARED
    engine_backend.c
    engine_device.c
    engine_memory.c
    engine_kernel.c
    engine_builtin.c
    engine_runtime.c
    engine_cpu.c
    engine_cpu_ops.c
    engine_moe.c
)

target_include_directories(ace_core
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

# engine_moe.c 调用 include/ace_llm.h 里的算子封装（该头是 C++ 头：ACE_KERNEL
# 用到了 C++ 写法），因此按 C++ 编译；对外的声明仍是 C（internal 头里有
# extern "C"）。
set_source_files_properties(engine_moe.c PROPERTIES LANGUAGE CXX)

target_compile_definitions(ace_core PRIVATE
    ACE_CORE_EXPORTS
)

# 链接系统库
if(UNIX)
    target_link_libraries(ace_core PRIVATE m)
endif()

set_target_properties(ace_core PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    OUTPUT_NAME ace_core
    EXPORT_NAME ace_core
)

# 安装
install(TARGETS ace_core
    EXPORT ${PROJECT_NAME}Targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
