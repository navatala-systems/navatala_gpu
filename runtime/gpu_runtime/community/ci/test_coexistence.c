// SPDX-License-Identifier: Apache-2.0
#include <stddef.h>

#if defined(EXEC_FIRST) || defined(EXEC_ONLY)
#include <navatala_gpu/exec.h>
#endif

#if defined(EXEC_ONLY)
#if defined(NAVATALA_GPU_FFI_ABI_VERSION) || defined(NAVATALA_FFI_H) || defined(NAVATALA_NOEXCEPT)
#error "execution header provided legacy names"
#endif
#else
#include <navatala/navatala_ffi.h>
#if defined(NAVATALA_GPU_EXEC_ABI_VERSION) && !defined(EXEC_FIRST)
#error "legacy header provided execution names"
#endif

#if defined(CHECK_EXEC) && !defined(EXEC_FIRST)
#include <navatala_gpu/exec.h>
#endif
#endif

#if defined(__cplusplus) && defined(CHECK_EXEC)
#include <navatala_gpu/host/PackageAdmission.hpp>
#include <type_traits>
#endif

#ifdef __cplusplus
#define ABI_ASSERT static_assert
#define ABI_ALIGN alignof
#else
#define ABI_ASSERT _Static_assert
#define ABI_ALIGN _Alignof
#endif

/* These volatile address references force the linker to bind the symbols. */
#define LINK_SYMBOL(name) static __typeof__(&name) volatile link_##name = &name

ABI_ASSERT(NAVATALA_SUCCESS == 0 && NAVATALA_NOT_IMPLEMENTED == 5 && NAVATALA_INTERNAL_ERROR == 99,
    "public status values");

#if !defined(EXEC_ONLY)
ABI_ASSERT(NAVATALA_GPU_FFI_ABI_VERSION == 6, "legacy ABI version");
ABI_ASSERT(offsetof(NavatalaBackendCapabilities, name) == 4 &&
    offsetof(NavatalaBackendCapabilities, device_name) == 132 &&
    offsetof(NavatalaBackendCapabilities, driver_version) == 260, "legacy device layout");

LINK_SYMBOL(navatala_get_release_version);
LINK_SYMBOL(navatala_float_to_half);
LINK_SYMBOL(navatala_half_to_float);
LINK_SYMBOL(navatala_gpu_create_context);
LINK_SYMBOL(navatala_gpu_destroy_context);
LINK_SYMBOL(navatala_gpu_buffer_size);
#endif

#if defined(CHECK_EXEC)
ABI_ASSERT(NAVATALA_GPU_EXEC_ABI_VERSION == 15, "execution ABI version");
#ifdef EXPECT_EXEC_VERSION_MAJOR
ABI_ASSERT(NAVATALA_GPU_VERSION_MAJOR == EXPECT_EXEC_VERSION_MAJOR &&
    NAVATALA_GPU_VERSION_MINOR == EXPECT_EXEC_VERSION_MINOR &&
    NAVATALA_GPU_VERSION_PATCH == EXPECT_EXEC_VERSION_PATCH, "execution CMake and compile definitions disagree");
#endif
ABI_ASSERT(NAVATALA_GPU_EXEC_COMMUNITY_RECEIPT_BIT == UINT32_C(0x40000000), "execution receipt identity");
ABI_ASSERT(offsetof(NavatalaGpuExecIdentity, uuid) == 0 &&
    offsetof(NavatalaGpuExecIdentity, architecture) == 41 &&
    offsetof(NavatalaGpuExecIdentity, driver_version) == 76 &&
    sizeof(NavatalaGpuExecIdentity) == 80 &&
    ABI_ALIGN(NavatalaGpuExecIdentity) == ABI_ALIGN(int32_t), "execution identity layout");
ABI_ASSERT(offsetof(NavatalaGpuExecLifetime, context) == 0 &&
    offsetof(NavatalaGpuExecLifetime, session) == 8 &&
    offsetof(NavatalaGpuExecLifetime, epoch) == 16 &&
    sizeof(NavatalaGpuExecLifetime) == 24, "execution lifetime layout");
ABI_ASSERT(offsetof(NavatalaGpuExecLaunchShape, grid) == 0 &&
    offsetof(NavatalaGpuExecLaunchShape, block) == 12 &&
    offsetof(NavatalaGpuExecLaunchShape, shared_bytes) == 24 &&
    sizeof(NavatalaGpuExecLaunchShape) == 28, "execution launch layout");
#ifdef __cplusplus
static_assert(std::is_standard_layout_v<NavatalaGpuExecIdentity>);
static_assert(std::is_same_v<decltype(&navatala_gpu_exec_device_identity),
    NavatalaErrorCode (*)(int, NavatalaGpuExecIdentity*) noexcept>);
#if !defined(EXEC_ONLY)
static_assert(!std::is_same_v<NavatalaBackendCapabilities, NavatalaGpuExecIdentity>);
#endif
static auto volatile link_admission = &GpuRuntime::ExecutionHost::admitPackage;
#else
_Static_assert(_Generic(&navatala_gpu_exec_device_identity,
    NavatalaErrorCode (*)(int, NavatalaGpuExecIdentity*): 1, default: 0), "execution identity signature");
#if !defined(EXEC_ONLY)
_Static_assert(_Generic((NavatalaGpuExecIdentity*)0, NavatalaBackendCapabilities*: 0, default: 1),
    "execution identity aliases the legacy capability type");
#endif
#endif
LINK_SYMBOL(navatala_gpu_exec_device_identity);
LINK_SYMBOL(navatala_gpu_exec_launch_receipt);
LINK_SYMBOL(navatala_gpu_exec_graph_identity);
#endif

int main(void) {
    return !(1
#if !defined(EXEC_ONLY)
        && link_navatala_get_release_version && link_navatala_float_to_half &&
        link_navatala_half_to_float && link_navatala_gpu_create_context &&
        link_navatala_gpu_destroy_context && link_navatala_gpu_buffer_size
#endif
#if defined(CHECK_EXEC)
        && link_navatala_gpu_exec_device_identity && link_navatala_gpu_exec_launch_receipt &&
        link_navatala_gpu_exec_graph_identity
#ifdef __cplusplus
        && link_admission
#endif
#endif
    );
}
