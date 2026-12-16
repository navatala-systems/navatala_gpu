# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd
#
# Runtime test suite. Linked against the gpu_runtime target built by the
# parent CMakeLists. Each test is a small driver program that exits 0 on
# success; tests gracefully skip when no GPU backend is available at runtime
# rather than failing the suite, so the same binaries are usable on CI hosts
# without a GPU.

if(NOT TARGET gpu_runtime)
    message(FATAL_ERROR "runtime/tests must be built via the runtime CMakeLists.txt "
                        "(missing target gpu_runtime)")
endif()

set(GPU_RUNTIME_TESTS
    test_device_selection
    test_events
    test_graphs
    test_kernel_execution
    test_program_cache
    test_memory_resources
    test_stream_pool
    test_device_buffer
)

foreach(test_name IN LISTS GPU_RUNTIME_TESTS)
    add_executable(${test_name} ${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE gpu_runtime)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

include(ffi_controls.cmake)

# Host-only HIP GEMM dispatch controls. They need no GPU, ROCm or rocBLAS.
add_executable(test_hip_gemm_dispatch test_hip_gemm_dispatch.cpp)
target_include_directories(test_hip_gemm_dispatch PRIVATE ../src ../include)
add_test(NAME HipGemmDispatch COMMAND test_hip_gemm_dispatch)
add_executable(test_rocblas_tensile_lookup test_rocblas_tensile_lookup.cpp)
target_include_directories(test_rocblas_tensile_lookup PRIVATE ../src)
add_test(NAME HipGemmTensileLookup COMMAND test_rocblas_tensile_lookup)
set_tests_properties(HipGemmTensileLookup PROPERTIES SKIP_RETURN_CODE 77)

# The production rocBLAS adapter compiled against host doubles of HIP and rocBLAS.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test_rocblas_dispatch test_rocblas_dispatch.cpp ../src/gpu_library_hip_blas.cpp)
    target_compile_features(test_rocblas_dispatch PRIVATE cxx_std_20)
    target_include_directories(test_rocblas_dispatch BEFORE PRIVATE fake_rocblas ../include)
    target_link_libraries(test_rocblas_dispatch PRIVATE ${CMAKE_DL_LIBS})
    add_test(NAME HipGemmRocBlasDispatchHost COMMAND test_rocblas_dispatch)

    # The GEMM FFI entry points with the kernel registry and device handles
    # replaced by host doubles.
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_executable(test_gemm_ffi_host test_gemm_ffi_host.cpp)
        target_compile_features(test_gemm_ffi_host PRIVATE cxx_std_20)
        target_compile_definitions(test_gemm_ffi_host PRIVATE
            GPU_RUNTIME_HAVE_HIP=0 GPU_RUNTIME_HAVE_CUDA=0 NAVATALA_GPU_HAVE_HIP_TRANSFORMER_REGISTRY=1)
        target_include_directories(test_gemm_ffi_host BEFORE PRIVATE fake_registry ../src ../include)
        target_compile_options(test_gemm_ffi_host PRIVATE -ffunction-sections -fdata-sections)
        target_link_options(test_gemm_ffi_host PRIVATE -Wl,--gc-sections)
        target_link_libraries(test_gemm_ffi_host PRIVATE pthread)
        add_test(NAME HipGemmFfiHost COMMAND test_gemm_ffi_host)
    endif()
endif()


# Convenience: build all tests in one shot.
add_custom_target(gpu_runtime_tests
    DEPENDS ${GPU_RUNTIME_TESTS}
)
