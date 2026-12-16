# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
project(navatala_gpu_host LANGUAGES CXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Community host requires Linux")
endif()
if(TARGET GpuRuntime::SealedHost OR GPU_RUNTIME_SEALED_HOST_RELEASE OR
   GPU_RUNTIME_SEALED_HOST_LOCAL_DEV OR GPU_RUNTIME_SEALED_HIP_PROFILING OR
   GPU_RUNTIME_SEALED_HOST_PROFILING OR GPU_RUNTIME_SEALED_CUDA_PROFILING)
    message(FATAL_ERROR "Community requires an exclusive host purpose")
endif()
get_cmake_property(community_variables VARIABLES)
foreach(variable IN LISTS community_variables)
    if(variable MATCHES "^GPU_RUNTIME_SEALED_OWNER_")
        message(FATAL_ERROR "Community requires an exclusive host purpose")
    endif()
endforeach()
if(NOT DEFINED GPU_RUNTIME_HAVE_HIP AND NOT GPU_RUNTIME_HAVE_CUDA)
    set(GPU_RUNTIME_HAVE_HIP ON)
endif()
if((GPU_RUNTIME_HAVE_CUDA AND GPU_RUNTIME_HAVE_HIP) OR
   (NOT GPU_RUNTIME_HAVE_CUDA AND NOT GPU_RUNTIME_HAVE_HIP))
    message(FATAL_ERROR "Community host requires exactly one of CUDA or HIP")
endif()
include(GNUInstallDirs)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(nlohmann_json CONFIG REQUIRED)
add_library(navatala_gpu_host STATIC
    Crypto.cpp PackageAdmission.cpp ../runtime/sealed_admission.cpp)
if(GPU_RUNTIME_HAVE_HIP)
    target_sources(navatala_gpu_host PRIVATE ../runtime/hip/sealed_hip_code_object.cpp)
endif()
add_library(navatala_gpu::host ALIAS navatala_gpu_host)
set_target_properties(navatala_gpu_host PROPERTIES EXPORT_NAME host POSITION_INDEPENDENT_CODE ON)
target_compile_features(navatala_gpu_host PUBLIC cxx_std_17)
target_compile_options(navatala_gpu_host PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(navatala_gpu_host PUBLIC NAVATALA_GPU_COMMUNITY=1
    PRIVATE GPU_RUNTIME_SEALED_HOST_COMMUNITY=1
    GPU_RUNTIME_HAVE_CUDA=$<BOOL:${GPU_RUNTIME_HAVE_CUDA}>
    GPU_RUNTIME_HAVE_HIP=$<BOOL:${GPU_RUNTIME_HAVE_HIP}>)
target_include_directories(navatala_gpu_host PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../runtime")
target_link_libraries(navatala_gpu_host PUBLIC OpenSSL::Crypto PRIVATE nlohmann_json::nlohmann_json)

install(TARGETS navatala_gpu_host EXPORT navatala_gpuTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES include/navatala_gpu/host/Crypto.hpp
              include/navatala_gpu/host/PackageAdmission.hpp
              include/navatala_gpu/host/ExecutionAdmission.hpp
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/navatala_gpu/host")

option(GPU_RUNTIME_SEALED_HOST_TESTS "Build CPU-only community tests" OFF)
if(GPU_RUNTIME_SEALED_HOST_TESTS)
    enable_testing()
    add_executable(community_package_test ../tests/community_package.cpp)
    target_link_libraries(community_package_test PRIVATE navatala_gpu_host nlohmann_json::nlohmann_json)
    target_compile_definitions(community_package_test PRIVATE
        GPU_RUNTIME_HAVE_CUDA=$<BOOL:${GPU_RUNTIME_HAVE_CUDA}> GPU_RUNTIME_HAVE_HIP=$<BOOL:${GPU_RUNTIME_HAVE_HIP}>)
    add_test(NAME community_package COMMAND community_package_test)
endif()
