# =============================================================================
# AgierCompute Test Suite
# =============================================================================
#
# Test architecture:
#   test_api.c     - C API contract tests (compiled as C)
#   test_memory.c  - device memory tests (compiled as C)
#   test_kernel.c  - user kernel/launch tests (compiled as C++ for CPU backend)
#   test_dtype.c   - data type x operation matrix (compiled as C++)
#   benchmark.c    - bandwidth benchmark (not a CTest test)
# =============================================================================

add_library(ace_test STATIC lib/ace_test.c)
target_include_directories(ace_test
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/lib
)

# ACE_KERNEL requires C++ for the CPU backend implementation.
set_source_files_properties(
    test_kernel.c
    test_dtype.c
    test_multidevice.c
    test_llm_kernels.c
    test_portability.c
    benchmark.c
    bench_gemm.c
    bench_gemv_quant.c
    bench_attention.c
    test_qwen4_kernels.c
    test_mixed_dtype.c
    test_device_lib.c
    test_gateway.c
    test_native_interop.c
    bench_qwen4.c
    bench_vec_gemv.c
    PROPERTIES LANGUAGE CXX
)

# 1. C API contract tests
add_executable(test_api test_api.c)
target_link_libraries(test_api PRIVATE ace_core ace_test)

# 2. Device memory tests
add_executable(test_memory test_memory.c)
target_link_libraries(test_memory PRIVATE ace_core ace_test)

# 3. Kernel execution tests
add_executable(test_kernel test_kernel.c)
if(WIN32)
    target_link_libraries(test_kernel PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_kernel PRIVATE ace_core ace_test m)
endif()

# 4. Data type x operation matrix
add_executable(test_dtype test_dtype.c)
if(WIN32)
    target_link_libraries(test_dtype PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_dtype PRIVATE ace_core ace_test m)
endif()

# 5. Representative LLM kernels
add_executable(test_llm_kernels test_llm_kernels.c)
if(WIN32)
    target_link_libraries(test_llm_kernels PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_llm_kernels PRIVATE ace_core ace_test m)
endif()

# 6. Multi-device copy and launch tests
add_executable(test_multidevice test_multidevice.c)
if(WIN32)
    target_link_libraries(test_multidevice PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_multidevice PRIVATE ace_core ace_test m)
endif()

# 7. Portability tests (warp/subgroup + atomics, compiled as C++)
add_executable(test_portability test_portability.c)
if(WIN32)
    target_link_libraries(test_portability PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_portability PRIVATE ace_core ace_test m)
endif()

# 8. Bandwidth benchmark (manual)
add_executable(benchmark benchmark.c)
if(WIN32)
    target_link_libraries(benchmark PRIVATE ace_core)
else()
    target_link_libraries(benchmark PRIVATE ace_core m)
endif()

# 9. 原内置内核移出后的性能测试用例（manual，非 CTest）
#    bench_gemm        : tiled GEMM（FP32/FP16/BF16）、INT8 GEMM、MoE 分组 GEMM
#    bench_gemv_quant  : 量化 GEMV（Q8_PACKED / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K）
add_executable(bench_gemm bench_gemm.c)
if(WIN32)
    target_link_libraries(bench_gemm PRIVATE ace_core)
else()
    target_link_libraries(bench_gemm PRIVATE ace_core m)
endif()

add_executable(bench_gemv_quant bench_gemv_quant.c)
if(WIN32)
    target_link_libraries(bench_gemv_quant PRIVATE ace_core)
else()
    target_link_libraries(bench_gemv_quant PRIVATE ace_core m)
endif()

# =============================================================================
# CTest
# =============================================================================

add_test(NAME API_Test COMMAND test_api)
set_tests_properties(API_Test PROPERTIES LABELS "Core;API" TIMEOUT 60)

add_test(NAME Memory_Test COMMAND test_memory)
set_tests_properties(Memory_Test PROPERTIES LABELS "Core;Memory" TIMEOUT 120)

add_test(NAME Kernel_Test COMMAND test_kernel)
set_tests_properties(Kernel_Test PROPERTIES LABELS "Core;Kernel" TIMEOUT 300)

add_test(NAME Data_Type_Test COMMAND test_dtype)
set_tests_properties(Data_Type_Test PROPERTIES LABELS "Core;DataType" TIMEOUT 300)

add_test(NAME LLM_Kernel_Test COMMAND test_llm_kernels)
set_tests_properties(LLM_Kernel_Test PROPERTIES LABELS "Core;LLM" TIMEOUT 300)

add_test(NAME MultiDevice_Test COMMAND test_multidevice)
set_tests_properties(MultiDevice_Test PROPERTIES LABELS "Core;MultiDevice" TIMEOUT 300)

add_test(NAME Portability_Test COMMAND test_portability)
set_tests_properties(Portability_Test PROPERTIES LABELS "Core;Portability" TIMEOUT 300)

add_executable(test_qwen4_kernels test_qwen4_kernels.c)
if(WIN32)
    target_link_libraries(test_qwen4_kernels PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_qwen4_kernels PRIVATE ace_core ace_test m)
endif()
add_test(NAME Qwen4_Kernel_Test COMMAND test_qwen4_kernels)
set_tests_properties(Qwen4_Kernel_Test PROPERTIES LABELS "Core;LLM;Qwen4" TIMEOUT 300)

add_executable(test_mixed_dtype test_mixed_dtype.c)
if(WIN32)
    target_link_libraries(test_mixed_dtype PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_mixed_dtype PRIVATE ace_core ace_test m)
endif()
add_test(NAME Mixed_Dtype_Test COMMAND test_mixed_dtype)
set_tests_properties(Mixed_Dtype_Test PROPERTIES LABELS "Core;DataType;Mixed" TIMEOUT 300)

add_executable(test_device_lib test_device_lib.c)
if(WIN32)
    target_link_libraries(test_device_lib PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_device_lib PRIVATE ace_core ace_test m)
endif()
add_test(NAME Device_Lib_Test COMMAND test_device_lib)
set_tests_properties(Device_Lib_Test PROPERTIES LABELS "Core;Kernel;DeviceLib" TIMEOUT 300)

# Unified launch gateway test: hot-kernel routing + native fallback + stats.
add_executable(test_gateway test_gateway.c)
target_compile_definitions(test_gateway PRIVATE
    ACE_TEST_BACKEND_DIR="${PROJECT_BINARY_DIR}/lib")
if(WIN32)
    target_link_libraries(test_gateway PRIVATE ace_core)
else()
    target_link_libraries(test_gateway PRIVATE ace_core m)
endif()
add_test(NAME Gateway_Test COMMAND test_gateway)
set_tests_properties(Gateway_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 120)

# Native interop test (HIP): verify external stream/pointer wrapping and async custom launch.
find_path(_TEST_HIP_INCLUDE hip/hip_runtime.h HINTS /opt/rocm /usr/local /usr PATH_SUFFIXES include)
find_library(_TEST_HIP_RT amdhip64 HINTS /opt/rocm/lib /usr/local/lib /usr/lib)
if(_TEST_HIP_INCLUDE AND _TEST_HIP_RT)
  add_executable(test_native_interop test_native_interop.c)
  target_include_directories(test_native_interop PRIVATE ${_TEST_HIP_INCLUDE} ${PROJECT_SOURCE_DIR}/include)
  target_compile_definitions(test_native_interop PRIVATE TEST_NATIVE_INTEROP_HIP=1 __HIP_PLATFORM_AMD__=1)
  target_link_libraries(test_native_interop PRIVATE ace_core ace_test ${_TEST_HIP_RT})
  add_test(NAME Native_Interop_Test COMMAND test_native_interop)
  set_tests_properties(Native_Interop_Test PROPERTIES LABELS "Core;Runtime;HIP" TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

add_executable(bench_qwen4 bench_qwen4.c)
if(WIN32)
    target_link_libraries(bench_qwen4 PRIVATE ace_core)
else()
    target_link_libraries(bench_qwen4 PRIVATE ace_core m)
endif()

add_executable(bench_vec_gemv bench_vec_gemv.c)
if(WIN32)
    target_link_libraries(bench_vec_gemv PRIVATE ace_core)
else()
    target_link_libraries(bench_vec_gemv PRIVATE ace_core m)
endif()

add_executable(bench_attention bench_attention.c)
if(WIN32)
    target_link_libraries(bench_attention PRIVATE ace_core)
else()
    target_link_libraries(bench_attention PRIVATE ace_core m)
endif()

# =============================================================================
# Custom targets
# =============================================================================

add_custom_target(test-quick
    COMMAND ${CMAKE_CTEST_COMMAND} -L "API|Memory" --output-on-failure
    DEPENDS test_api test_memory
    COMMENT "Running quick API and memory tests..."
)

add_custom_target(test-all
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS test_api test_memory test_kernel test_dtype test_llm_kernels test_multidevice
            test_portability test_qwen4_kernels test_mixed_dtype test_device_lib
    COMMENT "Running all tests..."
)
if(TARGET test_native_interop)
  add_dependencies(test-all test_native_interop)
endif()

add_custom_target(test-benchmark
    COMMAND benchmark
    COMMAND bench_gemm
    COMMAND bench_gemv_quant
    COMMAND bench_qwen4
    COMMAND bench_vec_gemv
    COMMAND bench_attention
    DEPENDS benchmark bench_gemm bench_gemv_quant bench_qwen4 bench_vec_gemv bench_attention
    COMMENT "Running benchmarks..."
)
