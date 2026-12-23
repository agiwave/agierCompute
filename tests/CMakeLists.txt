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
    test_moe.c
    test_moe_ops.c
    test_llm_ops.c
    test_async.c
    test_portability.c
    test_gemm.c
    test_gemm_int8.c
    test_gemm_grouped.c
    test_gemv_q8.c
    test_gemv_q4k.c
    test_gemv_q4_0.c
    test_gemv_q5k.c
    test_gemv_q6k.c
    test_gemv_q8_0.c
    bench_gemm.c
    bench_gemv_q8.c
    bench_gemv_q8_0.c
    bench_gemv_q4k.c
    bench_gdn_step.c
    bench_attention.c
    benchmark.c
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

# 5b. MoE routing builtin kernel (builtin_topk_softmax)
add_executable(test_moe test_moe.c)
if(WIN32)
    target_link_libraries(test_moe PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_moe PRIVATE ace_core ace_test m)
endif()

# 5c. Async stream execution for builtin kernels
add_executable(test_async test_async.c)
if(WIN32)
    target_link_libraries(test_async PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_async PRIVATE ace_core ace_test m)
endif()

# 5d. MoE device ops (route/tile_alloc/gather/combine) and INT8 GEMM
add_executable(test_moe_ops test_moe_ops.c)
if(WIN32)
    target_link_libraries(test_moe_ops PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_moe_ops PRIVATE ace_core ace_test m)
endif()

# 5e. Reusable LLM operator header (include/ace_llm.h)
add_executable(test_llm_ops test_llm_ops.c)
if(WIN32)
    target_link_libraries(test_llm_ops PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_llm_ops PRIVATE ace_core ace_test m)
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

# 8. Portable tiled GEMM (compiled as C++)
add_executable(test_gemm test_gemm.c)
if(WIN32)
    target_link_libraries(test_gemm PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_gemm PRIVATE ace_core ace_test m)
endif()

# 8c. Portable INT8-input GEMM (compiled as C++)
add_executable(test_gemm_int8 test_gemm_int8.c)
if(WIN32)
    target_link_libraries(test_gemm_int8 PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_gemm_int8 PRIVATE ace_core ace_test m)
endif()

# 8d. Portable MoE grouped GEMM (compiled as C++)
add_executable(test_gemm_grouped test_gemm_grouped.c)
if(WIN32)
    target_link_libraries(test_gemm_grouped PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_gemm_grouped PRIVATE ace_core ace_test m)
endif()

# 8b. Portable quantized Q8 GEMV (compiled as C++)
add_executable(test_gemv_q8 test_gemv_q8.c)
if(WIN32)
    target_link_libraries(test_gemv_q8 PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_gemv_q8 PRIVATE ace_core ace_test m)
endif()

# 8c. Portable quantized Q4_K GEMV (compiled as C++)
add_executable(test_gemv_q4k test_gemv_q4k.c)

# 8d. Portable quantized Q4_0 GEMV (compiled as C++)
add_executable(test_gemv_q4_0 test_gemv_q4_0.c)
if(WIN32)
    target_link_libraries(test_gemv_q4_0 PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_gemv_q4_0 PRIVATE ace_core ace_test m)
endif()

# 8e. Portable quantized Q5_K GEMV (compiled as C++)
add_executable(test_gemv_q5k test_gemv_q5k.c)
if(WIN32)
    target_link_libraries(test_gemv_q5k PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_gemv_q5k PRIVATE ace_core ace_test m)
endif()

# 8f. Portable quantized Q6_K GEMV (compiled as C++)
add_executable(test_gemv_q6k test_gemv_q6k.c)
if(WIN32)
    target_link_libraries(test_gemv_q6k PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_gemv_q6k PRIVATE ace_core ace_test m)
endif()

# 8g. Portable quantized Q8_0 GEMV (compiled as C++)
add_executable(test_gemv_q8_0 test_gemv_q8_0.c)
if(WIN32)
    target_link_libraries(test_gemv_q8_0 PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_gemv_q8_0 PRIVATE ace_core ace_test m)
endif()
if(WIN32)
    target_link_libraries(test_gemv_q4k PRIVATE ace_core ace_test)
else()
    target_link_libraries(test_gemv_q4k PRIVATE ace_core ace_test m)
endif()

# 9. GEMM throughput benchmark (manual)
add_executable(bench_gemm bench_gemm.c)
if(WIN32)
    target_link_libraries(bench_gemm PRIVATE ace_core)
else()
    target_link_libraries(bench_gemm PRIVATE ace_core m)
endif()

# 9b. Q8 GEMV throughput benchmark (manual)
add_executable(bench_gemv_q8 bench_gemv_q8.c)
if(WIN32)
    target_link_libraries(bench_gemv_q8 PRIVATE ace_core)
else()
    target_link_libraries(bench_gemv_q8 PRIVATE ace_core m)
endif()

# 9b2. Q8_0 (GGUF block) GEMV throughput benchmark (manual)
add_executable(bench_gemv_q8_0 bench_gemv_q8_0.c)
if(WIN32)
    target_link_libraries(bench_gemv_q8_0 PRIVATE ace_core)
else()
    target_link_libraries(bench_gemv_q8_0 PRIVATE ace_core m)
endif()

# 9c. Q4_K GEMV throughput benchmark (manual)
add_executable(bench_gemv_q4k bench_gemv_q4k.c)
if(WIN32)
    target_link_libraries(bench_gemv_q4k PRIVATE ace_core)
else()
    target_link_libraries(bench_gemv_q4k PRIVATE ace_core m)
endif()

# 9d. GDN step throughput benchmark (manual): legacy vs builtin kernel
add_executable(bench_gdn_step bench_gdn_step.c)
if(WIN32)
    target_link_libraries(bench_gdn_step PRIVATE ace_core)
else()
    target_link_libraries(bench_gdn_step PRIVATE ace_core m)
endif()

# 9e. Attention throughput benchmark (manual): legacy vs builtin_attention
add_executable(bench_attention bench_attention.c)
if(WIN32)
    target_link_libraries(bench_attention PRIVATE ace_core)
else()
    target_link_libraries(bench_attention PRIVATE ace_core m)
endif()

# 9f. MoE grouped GEMM / FFN chain throughput benchmark (manual, C++ for ace_llm.h)
add_executable(bench_moe_gemm bench_moe_gemm.c)
set_source_files_properties(bench_moe_gemm.c PROPERTIES LANGUAGE CXX)
if(WIN32)
    target_link_libraries(bench_moe_gemm PRIVATE ace_core)
else()
    target_link_libraries(bench_moe_gemm PRIVATE ace_core m)
endif()

# 9g. Qwen4 (q4_lite) shape-parity benchmark vs Strata-gfx906 (manual)
add_executable(bench_strata bench_strata.c)
if(WIN32)
    target_link_libraries(bench_strata PRIVATE ace_core)
else()
    target_link_libraries(bench_strata PRIVATE ace_core m)
endif()

# 9h. Qwen4 end-to-end decode token benchmark (manual, C++ for ace_llm.h)
add_executable(bench_qwen4_decode bench_qwen4_decode.c)
set_source_files_properties(bench_qwen4_decode.c PROPERTIES LANGUAGE CXX)
if(WIN32)
    target_link_libraries(bench_qwen4_decode PRIVATE ace_core)
else()
    target_link_libraries(bench_qwen4_decode PRIVATE ace_core m)
endif()

# 9i. Qwen4 MTP / speculative verification window benchmark (manual, C++ for ace_llm.h)
add_executable(bench_qwen4_mtp bench_qwen4_mtp.c)
set_source_files_properties(bench_qwen4_mtp.c PROPERTIES LANGUAGE CXX)
if(WIN32)
    target_link_libraries(bench_qwen4_mtp PRIVATE ace_core)
else()
    target_link_libraries(bench_qwen4_mtp PRIVATE ace_core m)
endif()

# 9j. PLE 表留在锁页主机内存、按行随机取（manual，不是 CTest）
#     测的是 ace_buffer_wrap(F_DEVICE) + hipHostMalloc 这条零拷贝路径：需要 HIP 才能
#     拿到锁页内存，没有 HIP 时目标照建（输出 "not run"），保证这个基准永远可编译。
add_executable(bench_ple_wrap bench_ple_wrap.c)
set_source_files_properties(bench_ple_wrap.c PROPERTIES LANGUAGE CXX)
target_link_libraries(bench_ple_wrap PRIVATE ace_core)
if(HIP_INCLUDE_DIR AND HIP_RUNTIME_LIBRARY)
    target_include_directories(bench_ple_wrap PRIVATE ${HIP_INCLUDE_DIR})
    target_compile_definitions(bench_ple_wrap PRIVATE ACE_BENCH_PLE_HIP=1 __HIP_PLATFORM_AMD__=1)
    target_link_libraries(bench_ple_wrap PRIVATE ${HIP_RUNTIME_LIBRARY})
endif()
if(NOT WIN32)
    target_link_libraries(bench_ple_wrap PRIVATE m)
endif()

# 9j. Qwen4 end-to-end prefill (M-row) benchmark (manual, C++ for ace_llm.h)
add_executable(bench_qwen4_prefill bench_qwen4_prefill.c)
set_source_files_properties(bench_qwen4_prefill.c PROPERTIES LANGUAGE CXX)
if(WIN32)
    target_link_libraries(bench_qwen4_prefill PRIVATE ace_core)
else()
    target_link_libraries(bench_qwen4_prefill PRIVATE ace_core m)
endif()

# 9k. MoE 段：真实 GGUF 专家张量 + Strata 的 routing trace（manual，C++ for ace_llm.h）
add_executable(bench_moe_gguf bench_moe_gguf.c)
set_source_files_properties(bench_moe_gguf.c PROPERTIES LANGUAGE CXX)
if(WIN32)
    target_link_libraries(bench_moe_gguf PRIVATE ace_core)
else()
    target_link_libraries(bench_moe_gguf PRIVATE ace_core m)
endif()

# 10. Bandwidth benchmark (manual)
add_executable(benchmark benchmark.c)
if(WIN32)
    target_link_libraries(benchmark PRIVATE ace_core)
else()
    target_link_libraries(benchmark PRIVATE ace_core m)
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

add_test(NAME MoE_TopK_Test COMMAND test_moe)
set_tests_properties(MoE_TopK_Test PROPERTIES LABELS "Core;LLM" TIMEOUT 300)

add_test(NAME MoE_Ops_Test COMMAND test_moe_ops)
set_tests_properties(MoE_Ops_Test PROPERTIES LABELS "Core;LLM" TIMEOUT 300)

add_test(NAME LLM_Ops_Test COMMAND test_llm_ops)
set_tests_properties(LLM_Ops_Test PROPERTIES LABELS "Core;LLM" TIMEOUT 300)

add_test(NAME Async_Stream_Test COMMAND test_async)
set_tests_properties(Async_Stream_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 300)

add_test(NAME MultiDevice_Test COMMAND test_multidevice)
set_tests_properties(MultiDevice_Test PROPERTIES LABELS "Core;MultiDevice" TIMEOUT 300)

add_test(NAME Portability_Test COMMAND test_portability)
set_tests_properties(Portability_Test PROPERTIES LABELS "Core;Portability" TIMEOUT 300)

add_test(NAME GEMM_Test COMMAND test_gemm)
add_test(NAME GEMM_INT8_Test COMMAND test_gemm_int8)
add_test(NAME GEMM_GROUPED_Test COMMAND test_gemm_grouped)
set_tests_properties(GEMM_Test PROPERTIES LABELS "Core;GEMM" TIMEOUT 300)
set_tests_properties(GEMM_INT8_Test PROPERTIES LABELS "Core;GEMM" TIMEOUT 300)
set_tests_properties(GEMM_GROUPED_Test PROPERTIES LABELS "Core;GEMM" TIMEOUT 300)

add_test(NAME GEMV_Q8_Test COMMAND test_gemv_q8)
set_tests_properties(GEMV_Q8_Test PROPERTIES LABELS "Core;GEMM" TIMEOUT 300)

add_test(NAME GEMV_Q4K_Test COMMAND test_gemv_q4k)
set_tests_properties(GEMV_Q4K_Test PROPERTIES LABELS "Core;GEMM" TIMEOUT 300)

add_test(NAME GEMV_Q4_0_Test COMMAND test_gemv_q4_0)
set_tests_properties(GEMV_Q4_0_Test PROPERTIES LABELS "Core;GEMM" TIMEOUT 300)

add_test(NAME GEMV_Q5K_Test COMMAND test_gemv_q5k)
set_tests_properties(GEMV_Q5K_Test PROPERTIES LABELS "Core;GEMM" TIMEOUT 300)

add_test(NAME GEMV_Q6K_Test COMMAND test_gemv_q6k)
set_tests_properties(GEMV_Q6K_Test PROPERTIES LABELS "Core;GEMM" TIMEOUT 300)

add_test(NAME GEMV_Q8_0_Test COMMAND test_gemv_q8_0)
set_tests_properties(GEMV_Q8_0_Test PROPERTIES LABELS "Core;GEMM" TIMEOUT 300)

# 公开头文件与格式表快照（docs/WEIGHT_LAYOUT_SPEC.md §8）：任何对 include/ 的
# 改动或 ace_dtype_t / ace_dtype_pack_t 的改动都必须显式 --update 并写进提交说明。
find_program(ACE_PYTHON3 NAMES python3 python)
if(ACE_PYTHON3)
    add_test(NAME API_Snapshot_Check
             COMMAND ${ACE_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_api_snapshot.py)
    set_tests_properties(API_Snapshot_Check PROPERTIES LABELS "Core;API" TIMEOUT 60)
else()
    message(STATUS "python3 未找到：跳过 API_Snapshot_Check")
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
    DEPENDS test_api test_memory test_kernel test_dtype test_llm_kernels test_moe test_moe_ops test_llm_ops test_async test_multidevice test_portability test_gemm test_gemv_q8 test_gemv_q4k
    COMMENT "Running all tests..."
)

add_custom_target(test-benchmark
    COMMAND benchmark
    DEPENDS benchmark
    COMMENT "Running benchmarks..."
)
