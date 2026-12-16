// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd

#include <navatala/navatala_ffi.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#if defined(NAVATALA_TEST_HAVE_HIP) && NAVATALA_TEST_HAVE_HIP
#include <hip/hip_runtime.h>
#if !defined(_WIN32)
#include <dirent.h>
#include <link.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#endif

namespace {

// Exit status that CTest reports as "Skipped" (see SKIP_RETURN_CODE).
constexpr int kSkipReturnCode = 77;

int set_env_value(const char* key, const char* value) {
#if defined(_WIN32)
    return _putenv_s(key, value);
#else
    return setenv(key, value, 1);
#endif
}

int unset_env_value(const char* key) {
#if defined(_WIN32)
    return _putenv_s(key, "");
#else
    return unsetenv(key);
#endif
}

struct Runtime {
    NavatalaGpuContext* ctx = nullptr;
    NavatalaGpuQueue* queue = nullptr;
    NavatalaBackend backend = NAVATALA_BACKEND_AUTO_FFI;

    Runtime() {
        const NavatalaBackend requested = requested_backend();
        if (navatala_gpu_create_context(requested, 0, &ctx) != NAVATALA_SUCCESS) {
            std::cerr << "failed to create context for backend " << backend_name(requested) << "\n";
            std::exit(2);
        }
        backend = navatala_gpu_context_get_backend(ctx);
        if (navatala_gpu_create_queue(ctx, -1, &queue) != NAVATALA_SUCCESS) {
            std::cerr << "failed to create queue for backend " << backend_name(backend) << "\n";
            std::exit(2);
        }
    }

    ~Runtime() {
        navatala_gpu_destroy_queue(queue);
        navatala_gpu_destroy_context(ctx);
    }

    static const char* backend_name(NavatalaBackend value) {
        switch (value) {
            case NAVATALA_BACKEND_CUDA_FFI: return "cuda";
            case NAVATALA_BACKEND_HIP_FFI: return "hip";
            case NAVATALA_BACKEND_METAL_FFI: return "metal";
            case NAVATALA_BACKEND_OPENCL_FFI: return "opencl";
            case NAVATALA_BACKEND_VULKAN_FFI: return "vulkan";
            case NAVATALA_BACKEND_AUTO_FFI: return "auto";
            default: return "unknown";
        }
    }

    static NavatalaBackend requested_backend() {
        const char* value = std::getenv("NAVATALA_GPU_TEST_BACKEND");
        if (!value || value[0] == '\0' || std::strcmp(value, "auto") == 0) {
            return NAVATALA_BACKEND_AUTO_FFI;
        }
        if (std::strcmp(value, "cuda") == 0) return NAVATALA_BACKEND_CUDA_FFI;
        if (std::strcmp(value, "hip") == 0 || std::strcmp(value, "rocm") == 0) {
            return NAVATALA_BACKEND_HIP_FFI;
        }
        if (std::strcmp(value, "metal") == 0) return NAVATALA_BACKEND_METAL_FFI;
        if (std::strcmp(value, "opencl") == 0) return NAVATALA_BACKEND_OPENCL_FFI;
        if (std::strcmp(value, "vulkan") == 0) return NAVATALA_BACKEND_VULKAN_FFI;
        std::cerr << "unknown NAVATALA_GPU_TEST_BACKEND=" << value << "\n";
        std::exit(2);
    }
};

struct EnvOverride {
    const char* name;
    std::string oldValue;
    bool hadOldValue;

    EnvOverride(const char* key, const char* value)
        : name(key)
    {
        const char* old = std::getenv(key);
        hadOldValue = old != nullptr;
        oldValue = old ? old : "";
        if (set_env_value(name, value) != 0) {
            std::cerr << "failed to set " << name << "\n";
            std::exit(2);
        }
    }

    ~EnvOverride() {
        if (hadOldValue) {
            set_env_value(name, oldValue.c_str());
        } else {
            unset_env_value(name);
        }
    }
};

struct Buffer {
    NavatalaGpuBuffer* handle = nullptr;

    Buffer(NavatalaGpuContext* ctx, size_t bytes) {
        if (navatala_gpu_create_buffer(ctx, bytes, &handle) != NAVATALA_SUCCESS) {
            std::cerr << "failed to create buffer\n";
            std::exit(2);
        }
    }

    ~Buffer() {
        navatala_gpu_destroy_buffer(handle);
    }
};

std::uint16_t h(unsigned value) {
    static const std::uint16_t lut[] = {
        0x0000, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600,
        0x4700, 0x4800, 0x4880, 0x4900, 0x4980, 0x4a00
    };
    return value < (sizeof(lut) / sizeof(lut[0])) ? lut[value] : 0;
}

bool near(float actual, float expected) {
    return std::fabs(actual - expected) <= 1.0e-4f;
}

void upload(NavatalaGpuBuffer* buffer, const void* data, size_t bytes, NavatalaGpuQueue* queue) {
    if (navatala_gpu_copy_h2d(buffer, data, bytes, queue) != NAVATALA_SUCCESS) {
        std::cerr << "copy_h2d failed\n";
        std::exit(2);
    }
}

void download(const NavatalaGpuBuffer* buffer, void* data, size_t bytes, NavatalaGpuQueue* queue) {
    if (navatala_gpu_copy_d2h(buffer, data, bytes, queue) != NAVATALA_SUCCESS) {
        std::cerr << "copy_d2h failed\n";
        std::exit(2);
    }
}

void test_transposed_alpha_beta(Runtime& rt) {
    // Logical A = [[1,2,3],[4,5,6]], stored transposed as [3,2].
    const std::vector<std::uint16_t> a = {
        h(1), h(4),
        h(2), h(5),
        h(3), h(6)
    };
    // Logical B = [[7,8],[9,10],[11,12]], stored transposed as [2,3].
    const std::vector<std::uint16_t> b = {
        h(7), h(9), h(11),
        h(8), h(10), h(12)
    };
    std::vector<float> c = {1.0f, 1.0f, 1.0f, 1.0f};
    Buffer db_a(rt.ctx, a.size() * sizeof(std::uint16_t));
    Buffer db_b(rt.ctx, b.size() * sizeof(std::uint16_t));
    Buffer db_c(rt.ctx, c.size() * sizeof(float));
    upload(db_a.handle, a.data(), a.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_b.handle, b.data(), b.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_c.handle, c.data(), c.size() * sizeof(float), rt.queue);

    const NavatalaErrorCode status = navatala_gpu_gemm_f16_f32_ex(
        db_a.handle, db_b.handle, db_c.handle,
        2, 2, 3, 0.5f, 2.0f,
        NAVATALA_MATRIX_OP_TRANSPOSE,
        NAVATALA_MATRIX_OP_TRANSPOSE,
        rt.queue);
    if (status != NAVATALA_SUCCESS) {
        std::cerr << "gemm_f16_f32_ex failed: " << status << "\n";
        std::exit(1);
    }

    download(db_c.handle, c.data(), c.size() * sizeof(float), rt.queue);
    const float expected[] = {31.0f, 34.0f, 71.5f, 79.0f};
    for (size_t i = 0; i < c.size(); ++i) {
        if (!near(c[i], expected[i])) {
            std::cerr << "transpose result mismatch at " << i
                      << ": got " << c[i] << ", expected " << expected[i] << "\n";
            std::exit(1);
        }
    }
}

void test_strided_batched(Runtime& rt) {
    const std::vector<std::uint16_t> a = {h(2), 0, h(3)};
    const std::vector<std::uint16_t> b = {h(4), 0, h(5)};
    std::vector<float> c = {1.0f, -99.0f, 1.0f};
    Buffer db_a(rt.ctx, a.size() * sizeof(std::uint16_t));
    Buffer db_b(rt.ctx, b.size() * sizeof(std::uint16_t));
    Buffer db_c(rt.ctx, c.size() * sizeof(float));
    upload(db_a.handle, a.data(), a.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_b.handle, b.data(), b.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_c.handle, c.data(), c.size() * sizeof(float), rt.queue);

    const NavatalaErrorCode status = navatala_gpu_gemm_f16_f32_strided_batched(
        db_a.handle, db_b.handle, db_c.handle,
        1, 1, 1, 1.0f, 1.0f,
        NAVATALA_MATRIX_OP_NONE,
        NAVATALA_MATRIX_OP_NONE,
        2, 2, 2, 2,
        rt.queue);
    if (status != NAVATALA_SUCCESS) {
        std::cerr << "strided batched GEMM failed: " << status << "\n";
        std::exit(1);
    }

    download(db_c.handle, c.data(), c.size() * sizeof(float), rt.queue);
    if (!near(c[0], 9.0f) || !near(c[1], -99.0f) || !near(c[2], 16.0f)) {
        std::cerr << "batched result mismatch: "
                  << c[0] << ", " << c[1] << ", " << c[2] << "\n";
        std::exit(1);
    }
}

void test_broadcast_input_batches(Runtime& rt) {
    const std::vector<std::uint16_t> a = {h(2)};
    const std::vector<std::uint16_t> b = {h(4), h(5)};
    std::vector<float> c = {1.0f, 1.0f};
    Buffer db_a(rt.ctx, a.size() * sizeof(std::uint16_t));
    Buffer db_b(rt.ctx, b.size() * sizeof(std::uint16_t));
    Buffer db_c(rt.ctx, c.size() * sizeof(float));
    upload(db_a.handle, a.data(), a.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_b.handle, b.data(), b.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_c.handle, c.data(), c.size() * sizeof(float), rt.queue);

    const NavatalaErrorCode status = navatala_gpu_gemm_f16_f32_strided_batched(
        db_a.handle, db_b.handle, db_c.handle,
        1, 1, 1, 1.0f, 1.0f,
        NAVATALA_MATRIX_OP_NONE,
        NAVATALA_MATRIX_OP_NONE,
        0, 1, 1, 2,
        rt.queue);
    if (status != NAVATALA_SUCCESS) {
        std::cerr << "broadcast input batched GEMM failed: " << status << "\n";
        std::exit(1);
    }

    download(db_c.handle, c.data(), c.size() * sizeof(float), rt.queue);
    if (!near(c[0], 9.0f) || !near(c[1], 11.0f)) {
        std::cerr << "broadcast input result mismatch: "
                  << c[0] << ", " << c[1] << "\n";
        std::exit(1);
    }

    const NavatalaErrorCode overlapping_c = navatala_gpu_gemm_f16_f32_strided_batched(
        db_a.handle, db_b.handle, db_c.handle,
        1, 1, 1, 1.0f, 1.0f,
        NAVATALA_MATRIX_OP_NONE,
        NAVATALA_MATRIX_OP_NONE,
        0, 1, 0, 2,
        rt.queue);
    if (overlapping_c != NAVATALA_OVERFLOW_ERROR) {
        std::cerr << "overlapping C batch stride should be rejected, got "
                  << overlapping_c << "\n";
        std::exit(1);
    }
}

// The test keeps its own copy of the architecture table so that it checks the
// runtime's decision instead of reusing it. Architectures listed here implement
// v_mfma_f32_32x32x8f16 (verified by compiling the MFMA kernels for each target).
bool test_arch_has_mfma_f16(const std::string& gcnArchName) {
    const std::string arch = gcnArchName.substr(0, gcnArchName.find(':'));
    return arch == "gfx908" || arch == "gfx90a" || arch == "gfx942" || arch == "gfx950";
}

#if defined(NAVATALA_TEST_HAVE_HIP) && NAVATALA_TEST_HAVE_HIP
std::string query_hip_arch(NavatalaGpuContext* ctx) {
    hipDeviceProp_t props;
    std::memset(&props, 0, sizeof(props));
    const int device = navatala_gpu_context_get_device_id(ctx);
    if (hipGetDeviceProperties(&props, device) != hipSuccess) {
        std::cerr << "hipGetDeviceProperties failed for device " << device << "\n";
        std::exit(2);
    }
    return props.gcnArchName;
}
#endif

#if defined(NAVATALA_TEST_HAVE_HIP) && NAVATALA_TEST_HAVE_HIP && !defined(_WIN32)
// The test keeps its own copy of rocBLAS's Tensile library search (rocBLAS
// tensile_host.cpp, ROCm 7.2.4) so that it checks the runtime's decision
// instead of reusing it. rocBLAS aborts the process on the first GEMM for an
// architecture without a library, so a wrong "yes" here shows up as a crash.
bool test_readable(const std::string& path) {
    return access(path.c_str(), R_OK) == 0;
}

bool test_usable_file(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 && test_readable(path);
}

std::string test_loaded_rocblas() {
    std::string found;
    dl_iterate_phdr(
        [](struct dl_phdr_info* info, size_t, void* data) -> int {
            if (info->dlpi_name && std::strstr(info->dlpi_name, "rocblas.")) {
                *static_cast<std::string*>(data) = info->dlpi_name;
            }
            return 0;
        },
        &found);
    return found;
}

std::string test_tensile_base() {
    if (const char* env = std::getenv("ROCBLAS_TENSILE_LIBPATH")) {
        return env;
    }
    const std::string so = test_loaded_rocblas();
    if (so.empty()) {
        // Statically linked rocBLAS: install directory, then executable-relative.
        const std::string installed = "/opt/rocm/lib/rocblas/library";
        if (test_readable(installed)) {
            return installed;
        }
        std::string exe;
        if (char* path = realpath("/proc/self/exe", nullptr)) {
            exe = path;
            free(path);
            exe = exe.substr(0, exe.rfind('/') + 1);
        }
        if (test_readable(exe + "rocblas/library")) return exe + "rocblas/library";
        if (test_readable(exe + "../../Tensile/library")) return exe + "../../Tensile/library";
        return installed;
    }
    const std::string dir = so.find('/') == std::string::npos ? "." : so.substr(0, so.rfind('/'));
    const char* suffixes[] = {"/../../Tensile/library", "/library", "/../rocblas/library",
                              "/../Tensile/library"};
    for (const char* suffix : suffixes) {
        if (test_readable(dir + suffix)) {
            return dir + suffix;
        }
    }
    return dir + "/rocblas/library";
}

// Code objects rocBLAS can load for this processor: "<sep><processor>.co" or
// ".hsaco", and "-xnack+"/"-xnack-" ".hsaco" builds unless the device's own
// XNACK mode is the opposite. Same directory as the library, non-empty
// regular files, nothing whose path contains "Experimental".
bool test_matching_object(const std::string& name, const std::string& processor,
                          const std::string& gcnArchName) {
    const size_t pos = name.rfind(processor);
    if (pos == std::string::npos || (pos != 0 && name[pos - 1] != '-' && name[pos - 1] != '_')) {
        return false;
    }
    const std::string suffix = name.substr(pos + processor.size());
    if (suffix == ".co" || suffix == ".hsaco") return true;
    if (suffix == "-xnack+.hsaco") return gcnArchName.find(":xnack-") == std::string::npos;
    if (suffix == "-xnack-.hsaco") return gcnArchName.find(":xnack+") == std::string::npos;
    return false;
}

bool test_has_code_object(const std::string& dir, const std::string& processor,
                          const std::string& gcnArchName) {
    DIR* d = opendir(dir.c_str());
    if (!d) {
        return false;
    }
    bool any = false;
    while (const dirent* entry = readdir(d)) {
        const std::string file = dir + "/" + entry->d_name;
        if (test_matching_object(entry->d_name, processor, gcnArchName) &&
            file.find("Experimental") == std::string::npos && test_usable_file(file)) {
            any = true;
            break;
        }
    }
    closedir(d);
    return any;
}

bool test_vendor_tensile_available(const std::string& gcnArchName, std::string* detail) {
#if !(defined(NAVATALA_TEST_HAVE_ROCBLAS) && NAVATALA_TEST_HAVE_ROCBLAS)
    // The runtime was built without rocBLAS: there is no vendor BLAS to use.
    *detail = "runtime built without rocBLAS";
    return false;
#endif
    const std::string arch = gcnArchName.substr(0, gcnArchName.find(':'));
    std::string base = test_tensile_base();
    if (base.empty()) {
        *detail = "empty Tensile library directory";
        return false;
    }
    if (test_readable(base + "/" + arch)) {
        base += "/" + arch;
    }
    const std::string candidates[] = {base + "/TensileLibrary_lazy_" + arch + ".dat",
                                      base + "/TensileLibrary_" + arch + ".dat",
                                      base + "/TensileLibrary.dat"};
    for (const std::string& candidate : candidates) {
        if (!test_readable(candidate)) {
            continue;
        }
        // rocBLAS commits to the first readable candidate.
        *detail = candidate;
        if (!test_usable_file(candidate)) {
            *detail += " (not a non-empty regular file)";
            return false;
        }
        if (!test_has_code_object(base, arch, gcnArchName)) {
            *detail += " (no usable " + arch + " code objects)";
            return false;
        }
        return true;
    }
    *detail = "no Tensile library for " + arch + " in " + base;
    return false;
}
#endif

bool any_backend_compiled() {
    for (NavatalaBackend backend : {NAVATALA_BACKEND_CUDA_FFI, NAVATALA_BACKEND_HIP_FFI,
                                    NAVATALA_BACKEND_METAL_FFI, NAVATALA_BACKEND_OPENCL_FFI,
                                    NAVATALA_BACKEND_VULKAN_FFI}) {
        if (navatala_is_backend_compiled(backend)) return true;
    }
    return false;
}

// On hardware without the matrix-core instruction a forced MFMA request must be
// refused with NOT_IMPLEMENTED and must not touch the output buffer.
void expect_forced_mfma_refused(Runtime& rt, const char* mode) {
    std::cout << "forced MFMA refusal on non-MFMA hardware: mode=" << mode << "\n";
    // Forced MFMA contradicts an inherited vendor-always setting; pin vendor
    // dispatch to auto so the result depends only on the architecture.
    EnvOverride vendor("NAVATALA_GPU_GEMM_VENDOR_MODE", "auto");
    EnvOverride impl("NAVATALA_GPU_GEMM_IMPL", "mfma");
    EnvOverride mfma_mode("NAVATALA_GPU_GEMM_MFMA_MODE", mode);

    const std::vector<std::uint16_t> a = {h(1), h(2), h(3), h(4)};
    const std::vector<std::uint16_t> b = {h(1), h(2), h(3), h(4)};
    const std::vector<float> sentinel = {1.5f, -2.5f, 3.25f, -4.75f};
    Buffer db_a(rt.ctx, a.size() * sizeof(std::uint16_t));
    Buffer db_b(rt.ctx, b.size() * sizeof(std::uint16_t));
    Buffer db_c(rt.ctx, sentinel.size() * sizeof(float));
    upload(db_a.handle, a.data(), a.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_b.handle, b.data(), b.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_c.handle, sentinel.data(), sentinel.size() * sizeof(float), rt.queue);

    const NavatalaErrorCode ex_status = navatala_gpu_gemm_f16_f32_ex(
        db_a.handle, db_b.handle, db_c.handle,
        2, 2, 2, 1.0f, 1.0f,
        NAVATALA_MATRIX_OP_NONE, NAVATALA_MATRIX_OP_NONE, rt.queue);
    const NavatalaErrorCode strided_status = navatala_gpu_gemm_f16_f32_strided_batched(
        db_a.handle, db_b.handle, db_c.handle,
        2, 2, 2, 1.0f, 1.0f,
        NAVATALA_MATRIX_OP_NONE, NAVATALA_MATRIX_OP_NONE,
        0, 0, 0, 1, rt.queue);
    if (ex_status != NAVATALA_NOT_IMPLEMENTED || strided_status != NAVATALA_NOT_IMPLEMENTED) {
        std::cerr << "forced MFMA on non-MFMA hardware must return NOT_IMPLEMENTED ("
                  << NAVATALA_NOT_IMPLEMENTED << "); got ex=" << ex_status
                  << " strided=" << strided_status << "\n";
        std::exit(1);
    }

    std::vector<float> after(sentinel.size());
    download(db_c.handle, after.data(), after.size() * sizeof(float), rt.queue);
    if (std::memcmp(after.data(), sentinel.data(), sentinel.size() * sizeof(float)) != 0) {
        std::cerr << "refused forced MFMA GEMM modified the output buffer\n";
        std::exit(1);
    }
}

void test_f32_gemm(Runtime& rt) {
    const std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};      // [2,3]
    const std::vector<float> b = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};   // [3,2]
    std::vector<float> c = {1.0f, 1.0f, 1.0f, 1.0f};
    Buffer db_a(rt.ctx, a.size() * sizeof(float));
    Buffer db_b(rt.ctx, b.size() * sizeof(float));
    Buffer db_c(rt.ctx, c.size() * sizeof(float));
    upload(db_a.handle, a.data(), a.size() * sizeof(float), rt.queue);
    upload(db_b.handle, b.data(), b.size() * sizeof(float), rt.queue);
    upload(db_c.handle, c.data(), c.size() * sizeof(float), rt.queue);

    const NavatalaErrorCode status = navatala_gpu_gemm_f32(
        db_a.handle, db_b.handle, db_c.handle, 2, 2, 3, 0.5f, 2.0f, rt.queue);
    if (status != NAVATALA_SUCCESS) {
        std::cerr << "gemm_f32 failed: " << status << "\n";
        std::exit(1);
    }
    download(db_c.handle, c.data(), c.size() * sizeof(float), rt.queue);
    const float expected[] = {31.0f, 34.0f, 71.5f, 79.0f};
    for (size_t i = 0; i < c.size(); ++i) {
        if (!near(c[i], expected[i])) {
            std::cerr << "F32 result mismatch at " << i
                      << ": got " << c[i] << ", expected " << expected[i] << "\n";
            std::exit(1);
        }
    }
}

// The F32 GEMM ABI refuses the MFMA implementation selector by design, so the
// F32 case runs only in suites that do not force MFMA.
void run_suite(Runtime& rt, const char* label, bool include_f32 = true) {
    std::cout << "running F16/F32 GEMM FFI suite: " << label
              << " backend=" << Runtime::backend_name(rt.backend) << "\n";
    test_transposed_alpha_beta(rt);
    test_strided_batched(rt);
    test_broadcast_input_batches(rt);
    if (include_f32) {
        test_f32_gemm(rt);
    }
}

// The two ways to force vendor BLAS: the implementation selector, or vendor
// dispatch mode "always" with automatic implementation selection.
struct VendorForcing {
    const char* label;
    const char* impl;
    const char* vendor_mode;
};

const VendorForcing kVendorForcings[] = {
    {"impl=vendor", "vendor", "auto"},
    {"vendor-mode=always", "auto", "always"},
};

// Where the vendor library cannot serve the device, a forced vendor request
// must be refused with NOT_IMPLEMENTED before any vendor call, for the regular
// (batch 1), strided-batched (batch 2) and F32 paths, and must not touch C.
void expect_forced_vendor_refused(Runtime& rt, const VendorForcing& forcing) {
    std::cout << "forced vendor refusal without vendor support: " << forcing.label << "\n";
    EnvOverride impl("NAVATALA_GPU_GEMM_IMPL", forcing.impl);
    EnvOverride vendor("NAVATALA_GPU_GEMM_VENDOR_MODE", forcing.vendor_mode);

    const std::vector<std::uint16_t> a = {h(1), h(2), h(3), h(4), h(5), h(6), h(7), h(8)};
    const std::vector<std::uint16_t> b = {h(1), h(2), h(3), h(4), h(5), h(6), h(7), h(8)};
    const std::vector<float> af = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> sentinel = {1.5f, -2.5f, 3.25f, -4.75f, 5.5f, -6.5f, 7.25f, -8.75f};
    Buffer db_a(rt.ctx, a.size() * sizeof(std::uint16_t));
    Buffer db_b(rt.ctx, b.size() * sizeof(std::uint16_t));
    Buffer db_af(rt.ctx, af.size() * sizeof(float));
    Buffer db_c(rt.ctx, sentinel.size() * sizeof(float));
    upload(db_a.handle, a.data(), a.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_b.handle, b.data(), b.size() * sizeof(std::uint16_t), rt.queue);
    upload(db_af.handle, af.data(), af.size() * sizeof(float), rt.queue);
    upload(db_c.handle, sentinel.data(), sentinel.size() * sizeof(float), rt.queue);

    const NavatalaErrorCode ex_status = navatala_gpu_gemm_f16_f32_ex(
        db_a.handle, db_b.handle, db_c.handle,
        2, 2, 2, 1.0f, 1.0f,
        NAVATALA_MATRIX_OP_NONE, NAVATALA_MATRIX_OP_NONE, rt.queue);
    const NavatalaErrorCode batched_status = navatala_gpu_gemm_f16_f32_strided_batched(
        db_a.handle, db_b.handle, db_c.handle,
        2, 2, 2, 1.0f, 1.0f,
        NAVATALA_MATRIX_OP_NONE, NAVATALA_MATRIX_OP_NONE,
        4, 4, 4, 2, rt.queue);
    const NavatalaErrorCode f32_status = navatala_gpu_gemm_f32(
        db_af.handle, db_af.handle, db_c.handle, 2, 2, 2, 1.0f, 1.0f, rt.queue);
    if (ex_status != NAVATALA_NOT_IMPLEMENTED || batched_status != NAVATALA_NOT_IMPLEMENTED ||
        f32_status != NAVATALA_NOT_IMPLEMENTED) {
        std::cerr << "forced vendor GEMM without vendor support must return NOT_IMPLEMENTED ("
                  << NAVATALA_NOT_IMPLEMENTED << "); got ex=" << ex_status
                  << " batched=" << batched_status << " f32=" << f32_status << "\n";
        std::exit(1);
    }

    std::vector<float> after(sentinel.size());
    download(db_c.handle, after.data(), after.size() * sizeof(float), rt.queue);
    if (std::memcmp(after.data(), sentinel.data(), sentinel.size() * sizeof(float)) != 0) {
        std::cerr << "refused forced vendor GEMM modified the output buffer\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    if (!any_backend_compiled()) {
        // Stub build: there is no GPU backend to exercise.
        std::cout << "no GPU backend compiled into this build; skipping\n";
        return kSkipReturnCode;
    }
    // A build with a GPU backend that cannot create a context is a failure.
    Runtime rt;
    // Inherited selectors must not turn any default suite into a forced one.
    // These hold for the rest of main(); forced suites override them locally.
    EnvOverride impl("NAVATALA_GPU_GEMM_IMPL", "auto");
    EnvOverride vendor("NAVATALA_GPU_GEMM_VENDOR_MODE", "auto");
    run_suite(rt, "default");
    if (rt.backend == NAVATALA_BACKEND_HIP_FFI) {
        bool mfma_hw = false;
#if defined(NAVATALA_TEST_HAVE_HIP) && NAVATALA_TEST_HAVE_HIP
        const std::string arch = query_hip_arch(rt.ctx);
        mfma_hw = test_arch_has_mfma_f16(arch);
        std::cout << "HIP device arch=" << arch << " mfma=" << (mfma_hw ? "yes" : "no") << "\n";
#else
        std::cerr << "HIP backend active but the test was built without HIP headers\n";
        return 2;
#endif
#if defined(NAVATALA_TEST_HAVE_HIP) && NAVATALA_TEST_HAVE_HIP && !defined(_WIN32)
        std::string vendor_detail;
        const bool vendor_hw = test_vendor_tensile_available(arch, &vendor_detail);
        std::cout << "HIP vendor BLAS for " << arch << ": " << (vendor_hw ? "yes" : "no")
                  << " (" << vendor_detail << ")\n";
        for (const VendorForcing& forcing : kVendorForcings) {
            if (vendor_hw) {
                EnvOverride impl("NAVATALA_GPU_GEMM_IMPL", forcing.impl);
                EnvOverride vendor("NAVATALA_GPU_GEMM_VENDOR_MODE", forcing.vendor_mode);
                run_suite(rt, forcing.label);
            } else {
                expect_forced_vendor_refused(rt, forcing);
            }
        }
        {
            // Automatic mode with a zero vendor threshold sends every case,
            // F32 included, to the vendor capability check: vendor BLAS where
            // it can serve the device, the portable path where it cannot.
            // After forced refusals this also shows that refusal does not
            // poison later automatic calls.
            EnvOverride impl("NAVATALA_GPU_GEMM_IMPL", "auto");
            EnvOverride vendor("NAVATALA_GPU_GEMM_VENDOR_MODE", "auto");
            EnvOverride threshold("NAVATALA_GPU_GEMM_VENDOR_THRESHOLD_FLOPS", "0");
            run_suite(rt, vendor_hw ? "auto-vendor-threshold-0" : "auto-threshold-0-after-vendor-refusal");
        }
#endif
        if (mfma_hw) {
            EnvOverride vendor("NAVATALA_GPU_GEMM_VENDOR_MODE", "auto");
            EnvOverride impl("NAVATALA_GPU_GEMM_IMPL", "mfma");
            {
                EnvOverride mode("NAVATALA_GPU_GEMM_MFMA_MODE", "cta64");
                run_suite(rt, "forced-mfma-cta64", false);
            }
            {
                EnvOverride mode("NAVATALA_GPU_GEMM_MFMA_MODE", "cta128");
                run_suite(rt, "forced-mfma-cta128", false);
            }
        } else {
            expect_forced_mfma_refused(rt, "cta64");
            expect_forced_mfma_refused(rt, "cta128");
            expect_forced_mfma_refused(rt, "split");
            // Refusal must not poison later default-mode calls.
            run_suite(rt, "default-after-refusal");
        }
    }
    return 0;
}
