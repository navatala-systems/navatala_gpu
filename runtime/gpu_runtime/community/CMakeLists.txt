# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
project(navatala_gpu VERSION 0.4.0 LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
set(NAVATALA_GPU_BACKEND "" CACHE STRING "Community device backend (HIP or CUDA)")
set_property(CACHE NAVATALA_GPU_BACKEND PROPERTY STRINGS HIP CUDA)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Community runtime requires Linux")
endif()
if(TARGET navatala_gpu::runtime OR TARGET navatala_gpu::host)
    message(FATAL_ERROR "Community package already selected")
endif()
set(GPU_RUNTIME_HAVE_HIP OFF)
set(GPU_RUNTIME_HAVE_CUDA OFF)
if(NAVATALA_GPU_BACKEND STREQUAL "HIP")
    set(GPU_RUNTIME_HAVE_HIP ON)
    find_path(community_hip_headers hip/hip_runtime.h HINTS "${ROCM_PATH}" ENV ROCM_PATH /opt/rocm PATH_SUFFIXES include REQUIRED)
    find_library(community_hip_driver amdhip64 HINTS "${ROCM_PATH}" ENV ROCM_PATH /opt/rocm PATH_SUFFIXES lib lib64 REQUIRED)
    set(sdk_headers "${community_hip_headers}")
    set(driver "${community_hip_driver}")
    set(vendor_sources runtime/hip/sealed_hip_ffi.cpp runtime/hip/sealed_hip_memory.cpp
        runtime/hip/sealed_hip_loader.cpp runtime/hip/sealed_hip_graph.cpp)
    set(vendor_defs __HIP_PLATFORM_AMD__=1 GPU_RUNTIME_SEALED_HIP_FFI=1)
elseif(NAVATALA_GPU_BACKEND STREQUAL "CUDA")
    set(GPU_RUNTIME_HAVE_CUDA ON)
    find_path(community_cuda_headers cuda.h HINTS "${CUDAToolkit_ROOT}" ENV CUDA_PATH /usr/local/cuda
        PATH_SUFFIXES include REQUIRED)
    find_library(community_cuda_driver cuda HINTS "${CUDAToolkit_ROOT}" ENV CUDA_PATH /usr/local/cuda
        PATH_SUFFIXES lib64 lib lib64/stubs lib/stubs REQUIRED)
    set(sdk_headers "${community_cuda_headers}")
    set(driver "${community_cuda_driver}")
    set(vendor_sources runtime/cuda/community_cuda.cpp runtime/cuda/sealed_cuda_memory.cpp
        runtime/cuda/sealed_cuda_loader.cpp runtime/cuda/sealed_cuda_graph.cpp)
    set(vendor_defs GPU_RUNTIME_SEALED_HIP_FFI=0)
else()
    message(FATAL_ERROR "Select exactly one NAVATALA_GPU_BACKEND (HIP or CUDA)")
endif()
find_package(OpenSSL 3 REQUIRED COMPONENTS Crypto)
find_package(Threads REQUIRED)
set(GPU_RUNTIME_SEALED_HOST_TESTS "${BUILD_TESTING}")
add_subdirectory(host)
add_library(navatala_gpu_runtime SHARED ${vendor_sources}
    runtime/sealed_graph_plan.cpp runtime/sealed_value_snapshot.cpp)
add_library(navatala_gpu::runtime ALIAS navatala_gpu_runtime)
target_compile_features(navatala_gpu_runtime PRIVATE cxx_std_17)
target_compile_definitions(navatala_gpu_runtime PUBLIC NAVATALA_GPU_COMMUNITY=1
    NAVATALA_GPU_VERSION_MAJOR=0 NAVATALA_GPU_VERSION_MINOR=4 NAVATALA_GPU_VERSION_PATCH=0
    NAVATALA_GPU_COMMUNITY_${NAVATALA_GPU_BACKEND}=1
    PRIVATE GPU_RUNTIME_HAVE_HIP=$<BOOL:${GPU_RUNTIME_HAVE_HIP}>
    GPU_RUNTIME_HAVE_CUDA=$<BOOL:${GPU_RUNTIME_HAVE_CUDA}>
    GPU_RUNTIME_SEALED_EXACT=1 GPU_RUNTIME_NAVATALA_FFI_STUB=0 ${vendor_defs})
target_include_directories(navatala_gpu_runtime PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE runtime)
target_include_directories(navatala_gpu_runtime SYSTEM PRIVATE "${sdk_headers}")
target_link_libraries(navatala_gpu_runtime PRIVATE navatala_gpu_host OpenSSL::Crypto
    "${driver}" Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(navatala_gpu_runtime PROPERTIES
    EXPORT_NAME runtime SOVERSION 0 VERSION "${PROJECT_VERSION}"
    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/exec.map")
target_link_options(navatala_gpu_runtime PRIVATE "LINKER:--no-undefined"
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/exec.map")
if(BUILD_TESTING)
    add_subdirectory(tests/device)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME community_offline_parameters COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_offline.py")
endif()
set(pkgdir "${CMAKE_INSTALL_LIBDIR}/cmake/navatala_gpu")
configure_package_config_file(cmake/navatala_gpuConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/navatala_gpuConfig.cmake" INSTALL_DESTINATION "${pkgdir}"
    PATH_VARS CMAKE_INSTALL_BINDIR)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/navatala_gpuConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
install(TARGETS navatala_gpu_runtime EXPORT navatala_gpuTargets LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/navatala_gpu DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT navatala_gpuTargets NAMESPACE navatala_gpu:: DESTINATION "${pkgdir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/navatala_gpuConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/navatala_gpuConfigVersion.cmake" DESTINATION "${pkgdir}")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/navatala_gpu")
install(PROGRAMS tools/navatala_gpu_package.py DESTINATION "${CMAKE_INSTALL_BINDIR}"
    RENAME navatala_gpu_package)
install(FILES tools/navatala_gpu_binary_metadata.py DESTINATION "${CMAKE_INSTALL_BINDIR}")
