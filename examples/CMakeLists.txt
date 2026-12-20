# =============================================================================
# AgierCompute Examples
# =============================================================================
#
# 示例程序:
#   example_device_enum.c  - 设备枚举示例
#   example_user_kernels.c - 用户自定义内核示例
#   demo.cpp               - C++ 示例
# =============================================================================

# 1. 设备枚举示例
add_executable(example_device_enum example_device_enum.c)
target_include_directories(example_device_enum PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(example_device_enum PRIVATE ace_core)

# 使用 ACE_KERNEL，按 C++ 编译以支持 CPU 后端统一内核
set_source_files_properties(example_user_kernels.c PROPERTIES LANGUAGE CXX)

# 2. 用户自定义内核示例
add_executable(example_user_kernels example_user_kernels.c)
target_include_directories(example_user_kernels PRIVATE ${PROJECT_SOURCE_DIR}/include)
if(WIN32)
    target_link_libraries(example_user_kernels PRIVATE ace_core)
else()
    target_link_libraries(example_user_kernels PRIVATE ace_core m)
endif()

# 3. C++ Demo
add_executable(demo demo.cpp)
target_include_directories(demo PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(demo PRIVATE ace_core)

# 4. 运行时扩展示例（stream/event/graph/native 直通）
add_executable(example_runtime_native example_runtime_native.c)
target_include_directories(example_runtime_native PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(example_runtime_native PRIVATE ace_core m)

# 5. 高级运行时示例（多流/Graph 重放/统一内存/P2P）
# 使用 ACE_KERNEL，按 C++ 编译
add_executable(example_runtime_advanced example_runtime_advanced.c)
set_source_files_properties(example_runtime_advanced.c PROPERTIES LANGUAGE CXX)
target_include_directories(example_runtime_advanced PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(example_runtime_advanced PRIVATE ace_core m)

# =============================================================================
# CTest 配置（示例程序测试）
# =============================================================================

add_test(NAME Example_DeviceEnum COMMAND example_device_enum)
set_tests_properties(Example_DeviceEnum PROPERTIES LABELS "Example" TIMEOUT 60)

add_test(NAME Example_UserKernels COMMAND example_user_kernels)
set_tests_properties(Example_UserKernels PROPERTIES LABELS "Example" TIMEOUT 60)

add_test(NAME Demo_CPP COMMAND demo)
set_tests_properties(Demo_CPP PROPERTIES LABELS "Example" TIMEOUT 120)

add_test(NAME Example_RuntimeAdvanced COMMAND example_runtime_advanced)
set_tests_properties(Example_RuntimeAdvanced PROPERTIES LABELS "Example" TIMEOUT 120)