# SPDX-License-Identifier: Apache-2.0
add_executable(community_runtime_refusals refusals.cpp)
target_compile_features(community_runtime_refusals PRIVATE cxx_std_17)
target_compile_definitions(community_runtime_refusals PRIVATE GPU_RUNTIME_HAVE_CUDA=$<BOOL:${GPU_RUNTIME_HAVE_CUDA}>)
target_link_libraries(community_runtime_refusals PRIVATE navatala_gpu::runtime)
add_test(NAME community_runtime_refusals COMMAND community_runtime_refusals)
if(GPU_RUNTIME_HAVE_CUDA AND driver MATCHES "/stubs/")
    # The toolkit ships the link stub without its SONAME symlink. Supply it
    # only in the refusal test build directory, never in the runtime package.
    set(stub_dir "${CMAKE_CURRENT_BINARY_DIR}/stubs")
    file(MAKE_DIRECTORY "${stub_dir}")
    file(CREATE_LINK "${driver}" "${stub_dir}/libcuda.so.1" SYMBOLIC)
    target_link_options(community_runtime_refusals PRIVATE "LINKER:-rpath-link,${stub_dir}")
    set_tests_properties(community_runtime_refusals PROPERTIES ENVIRONMENT "LD_LIBRARY_PATH=${stub_dir}")
endif()

# Compile the same runtime sources against the same SDK declarations. Only
# this test executable links a host implementation of the vendor calls.
get_target_property(runtime_dir navatala_gpu_runtime SOURCE_DIR)
get_target_property(sources navatala_gpu_runtime SOURCES)
list(TRANSFORM sources PREPEND "${runtime_dir}/")
string(TOLOWER "${NAVATALA_GPU_BACKEND}" backend)
add_library(community_test_driver SHARED "${backend}_driver.cpp")
if(GPU_RUNTIME_HAVE_HIP)
    # Older headers declare the public spelling (possibly a macro alias).
    # Newer headers define it inline. Probe the mock definition without
    # linking a vendor library, including when reconfiguring with a new SDK.
    function(check_hip_test_driver)
        include(CheckCXXSourceCompiles)
        set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
        set(CMAKE_CXX_STANDARD 17)
        set(CMAKE_REQUIRED_INCLUDES "${sdk_headers}")
        set(CMAKE_REQUIRED_DEFINITIONS -D__HIP_PLATFORM_AMD__=1)
        unset(community_can_mock_hip_properties CACHE)
        check_cxx_source_compiles([=[
            #include <hip/hip_runtime.h>
            hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int) { return hipSuccess; }
        ]=] community_can_mock_hip_properties)
        if(NOT community_can_mock_hip_properties)
            target_compile_definitions(community_test_driver PRIVATE COMMUNITY_HIP_INLINE_PROPERTIES=1)
        endif()
    endfunction()
    check_hip_test_driver()
endif()
add_executable(community_runtime_replay replay.cpp ${sources})
foreach(target IN ITEMS community_test_driver community_runtime_replay)
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_compile_definitions(${target} PRIVATE $<TARGET_PROPERTY:navatala_gpu_runtime,COMPILE_DEFINITIONS>)
    target_include_directories(${target} SYSTEM PRIVATE "${sdk_headers}")
endforeach()
target_include_directories(community_runtime_replay PRIVATE "${runtime_dir}/include" "${runtime_dir}/runtime"
    "${runtime_dir}/runtime/${backend}")
target_link_libraries(community_runtime_replay PRIVATE community_test_driver navatala_gpu::host
    OpenSSL::Crypto Threads::Threads)
add_test(NAME community_runtime_replay COMMAND community_runtime_replay)
