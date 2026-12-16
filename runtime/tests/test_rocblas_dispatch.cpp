// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd

// Link the actual gpu_library_hip_blas.cpp with isolated host doubles.
// No device or vendor library is needed. This tests selection and arguments,
// not the arithmetic performed by a GPU.
#include "gpu_library_ops.h"
#include <rocblas/rocblas.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace GpuRuntime;
namespace fs = std::filesystem;
struct FakeHandle { hipStream_t stream = nullptr; };

namespace {
enum class Call { None, Single, Double, Mixed, Strided };
struct {
    int device = 0;
    const char* arch = "gfx1030:xnack-";
    bool failDevice = false, failProps = false, failStream = false, failCreate = false, failMode = false;
    int liveHandles = 0, streams = 0, gemms = 0;
    Call last = Call::None;
    rocblas_status result = rocblas_status_success;
} driver;

int checks = 0;
void check(bool ok, const char* what)
{
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

struct HostQueue final : Queue {
    void submit(Program&, const std::vector<Buffer*>&, std::uint32_t, std::uint32_t, std::uint32_t,
                std::uint32_t, std::uint32_t, std::uint32_t) override { std::abort(); }
    void memcpy(Buffer&, const Buffer&, size_t) override { std::abort(); }
    void memcpyOffset(Buffer&, size_t, const Buffer&, size_t, size_t) override { std::abort(); }
    void synchronize() override { std::abort(); }
    void* nativeHandle() override { return this; }
    void record(Event&) override { std::abort(); }
    void wait(Event&) override { std::abort(); }
    bool waitFor(Event&, std::uint64_t) override { std::abort(); }
    void wait(Event&, Queue&) override { std::abort(); }
} queue;

struct HostBuffer final : Buffer {
    alignas(double) unsigned char storage[4096]{};
    size_t sizeBytes() const override { return sizeof(storage); }
    MemoryKind memoryKind() const override { return MemoryKind::Device; }
    void* getDevicePointer() override { return storage; }
    void* getHostPointer() override { std::abort(); }
    void map(MapMode) override { std::abort(); }
    void unmap() override { std::abort(); }
    void* nativeHandle() const override { return nullptr; }
} a, b, c;

template<class Scalar>
rocblas_status record(Call call, rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
                      int m, int n, int k, const void* alpha, const void* lhs, int lda,
                      const void* rhs, int ldb, const void* beta, const void* out, int ldc)
{
    check(h->stream == &queue, "queue stream");
    check(ta == rocblas_operation_transpose && tb == rocblas_operation_none, "transpose flags");
    check(m == 3 && n == 5 && k == 7 && lda == 11 && ldb == 13 && ldc == 17, "matrix dimensions");
    check(lhs == a.storage && rhs == b.storage && out == c.storage, "buffer order");
    check(*static_cast<const Scalar*>(alpha) == 1.5 && *static_cast<const Scalar*>(beta) == -0.5,
          "host scalar values");
    driver.last = call;
    ++driver.gemms;
    return driver.result;
}

void checkMixed(rocblas_datatype lhs, rocblas_datatype rhs, rocblas_datatype oldType,
                rocblas_datatype outType, rocblas_datatype compute, const void* old, void* out,
                int ldc, int ldd, rocblas_gemm_algo algo, int solution, unsigned flags)
{
    check(lhs == rocblas_datatype_f16_r && rhs == rocblas_datatype_f16_r, "F16 operands");
    check(oldType == rocblas_datatype_f32_r && outType == oldType && compute == oldType, "F32 accumulation");
    check(old == out && ldc == ldd, "in-place C and D");
    check(algo == rocblas_gemm_algo_standard && solution == 0 && flags == 0, "standard GEMM");
}
} // namespace

hipError_t hipGetDevice(int* id)
{
    if (driver.failDevice) return hipErrorInvalidDevice;
    *id = driver.device;
    return hipSuccess;
}
hipError_t hipGetDeviceProperties(hipDeviceProp_t* props, int id)
{
    if (driver.failProps || id != driver.device) return hipErrorInvalidDevice;
    std::snprintf(props->gcnArchName, sizeof(props->gcnArchName), "%s", driver.arch);
    return hipSuccess;
}
rocblas_status rocblas_create_handle(rocblas_handle* h)
{
    if (driver.failCreate) return rocblas_status_internal_error;
    *h = new FakeHandle;
    ++driver.liveHandles;
    return rocblas_status_success;
}
rocblas_status rocblas_destroy_handle(rocblas_handle h)
{
    delete h;
    --driver.liveHandles;
    return rocblas_status_success;
}
rocblas_status rocblas_set_pointer_mode(rocblas_handle, rocblas_pointer_mode mode)
{
    check(mode == rocblas_pointer_mode_host, "host pointer mode");
    return driver.failMode ? rocblas_status_internal_error : rocblas_status_success;
}
rocblas_status rocblas_set_stream(rocblas_handle h, hipStream_t stream)
{
    ++driver.streams;
    if (driver.failStream) return rocblas_status_internal_error;
    h->stream = stream;
    return rocblas_status_success;
}
rocblas_status rocblas_sgemm(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
    int m, int n, int k, const float* alpha, const float* x, int lda, const float* y, int ldb,
    const float* beta, float* out, int ldc)
{
    return record<float>(Call::Single, h, ta, tb, m, n, k, alpha, x, lda, y, ldb, beta, out, ldc);
}
rocblas_status rocblas_dgemm(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
    int m, int n, int k, const double* alpha, const double* x, int lda, const double* y, int ldb,
    const double* beta, double* out, int ldc)
{
    return record<double>(Call::Double, h, ta, tb, m, n, k, alpha, x, lda, y, ldb, beta, out, ldc);
}
rocblas_status rocblas_gemm_ex(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
    int m, int n, int k, const void* alpha, const void* x, rocblas_datatype tx, int lda,
    const void* y, rocblas_datatype ty, int ldb, const void* beta,
    const void* old, rocblas_datatype tc, int ldc, void* out, rocblas_datatype td, int ldd,
    rocblas_datatype compute, rocblas_gemm_algo algo, int sol, unsigned flags)
{
    checkMixed(tx, ty, tc, td, compute, old, out, ldc, ldd, algo, sol, flags);
    return record<float>(Call::Mixed, h, ta, tb, m, n, k, alpha, x, lda, y, ldb, beta, out, ldc);
}
rocblas_status rocblas_gemm_strided_batched_ex(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
    int m, int n, int k, const void* alpha, const void* x, rocblas_datatype tx, int lda, rocblas_stride sx,
    const void* y, rocblas_datatype ty, int ldb, rocblas_stride sy, const void* beta,
    const void* old, rocblas_datatype tc, int ldc, rocblas_stride sc, void* out, rocblas_datatype td,
    int ldd, rocblas_stride sd, int batches, rocblas_datatype compute, rocblas_gemm_algo algo,
    int sol, unsigned flags)
{
    checkMixed(tx, ty, tc, td, compute, old, out, ldc, ldd, algo, sol, flags);
    check(sx == 64 && sy == 96 && sc == 128 && sd == 128 && batches == 4, "batch strides");
    return record<float>(Call::Strided, h, ta, tb, m, n, k, alpha, x, lda, y, ldb, beta, out, ldc);
}

namespace {
using Status = LibraryStatus;
void selectLibrary(const fs::path& dir)
{
    check(::setenv("ROCBLAS_TENSILE_LIBPATH", dir.c_str(), 1) == 0, "override");
}
void asset(const fs::path& path)
{
    std::ofstream file(path);
    file << 'x';
    file.close();
    check(file.good(), "write asset");
}

void run(const fs::path& dir)
{
    const auto missing = dir / "incomplete";
    fs::create_directory(missing);
    const char* index = "TensileLibrary_lazy_gfx1030.dat";
    const char* object = "TensileLibrary_gfx1030.co";
    asset(dir / index);
    asset(dir / object);
    selectLibrary(dir);

    GemmStridedParams p;
    p.transA = TransposeOp::Trans;
    p.m = 3; p.n = 5; p.k = 7; p.lda = 11; p.ldb = 13; p.ldc = 17;
    p.alpha = 1.5; p.beta = -0.5;
    p.strideA = 64; p.strideB = 96; p.strideC = 128;
    auto ops = createHipLibraryOps();
    check(ops != nullptr, "create handle");
    const auto call = [&](Call kind, Status expected, Call dispatch, const char* label) {
        const int before = driver.gemms;
        p.batchCount = kind == Call::Strided ? 4 : 1;
        const Status status = (kind == Call::Single || kind == Call::Double)
            ? ops->gemm(queue, p, a, b, c, kind == Call::Double ? DataType::Float64 : DataType::Float32)
            : ops->gemmF16F32(queue, p, a, b, c);
        check(status == expected, label);
        check(dispatch == Call::None ? driver.gemms == before
              : driver.gemms == before + 1 && driver.last == dispatch, "unexpected vendor dispatch");
    };
    selectLibrary(missing);
    call(Call::Single, Status::NotSupported, Call::None, "initial missing path does not bind");
    selectLibrary(dir);
    driver.failDevice = true;
    call(Call::Single, Status::NotSupported, Call::None, "HIP current device query");
    driver.failDevice = false;
    driver.failProps = true;
    call(Call::Mixed, Status::NotSupported, Call::None, "HIP properties query");
    driver.failProps = false;
    driver.device = 1;
    call(Call::Strided, Status::NotSupported, Call::None, "handle device mismatch");
    driver.device = 0;
    check(driver.streams == 0, "rejection before set_stream");
    driver.failStream = true;
    call(Call::Mixed, Status::ExecutionFailed, Call::None, "stream failure");
    driver.failStream = false;

    for (auto kind : {Call::Single, Call::Double, Call::Mixed, Call::Strided}) {
        for (auto result : {rocblas_status_success, rocblas_status_not_implemented,
                            rocblas_status_arch_mismatch, rocblas_status_internal_error,
                            rocblas_status_invalid_pointer}) {
            driver.result = result;
            const auto mapped = result == rocblas_status_success ? Status::Success :
                (result == rocblas_status_not_implemented || result == rocblas_status_arch_mismatch)
                    ? Status::NotSupported : Status::ExecutionFailed;
            call(kind, mapped, kind, "GEMM status mapping");
        }
    }
    driver.result = rocblas_status_success;
    p.strideB = -1;
    call(Call::Strided, Status::InvalidValue, Call::None, "negative stride");
    p.strideB = 96;
    p.m = static_cast<std::int64_t>(std::numeric_limits<rocblas_int>::max()) + 1;
    call(Call::Single, Status::InvalidValue, Call::None, "dimension overflow");
    p.m = 3;
    const int before = driver.gemms;
    check(ops->gemm(queue, p, a, b, c, DataType::Int32) == Status::NotSupported &&
          before == driver.gemms, "unsupported type");

    // A changed override cannot replace the first approved base, even across handles.
    selectLibrary(missing);
    call(Call::Strided, Status::NotSupported, Call::None, "refuse changed override despite positive cache");
    selectLibrary(dir);
    call(Call::Strided, Status::Success, Call::Strided, "recovery after restoring first override");
    selectLibrary(missing);
    asset(missing / index);
    call(Call::Mixed, Status::NotSupported, Call::None, "data without object");
    asset(missing / object);
    call(Call::Mixed, Status::NotSupported, Call::None, "refuse complete but different override");
    ops = createHipLibraryOps();
    check(ops != nullptr, "second handle");
    call(Call::Single, Status::NotSupported, Call::None, "second handle shares first base");
    selectLibrary(dir);
    call(Call::Single, Status::Success, Call::Single, "restore first override");
    driver.device = 1;
    call(Call::Double, Status::NotSupported, Call::None, "cached handle device mismatch");
    ops.reset();

    driver.arch = "gfx1032";
    ops = createHipLibraryOps();
    check(ops != nullptr, "unsupported-device handle exists");
    const int streams = driver.streams;
    for (auto kind : {Call::Mixed, Call::Strided, Call::Single, Call::Double, Call::Mixed})
        call(kind, Status::NotSupported, Call::None, "absent gfx1032 on reused handle");
    check(driver.streams == streams, "unsupported device touched stream");
    asset(missing / "TensileLibrary_lazy_gfx1032.dat");
    asset(missing / "TensileLibrary_gfx1032.co");
    selectLibrary(missing);
    call(Call::Mixed, Status::NotSupported, Call::None, "other base cannot serve missing device");
    selectLibrary(dir);
    asset(dir / "TensileLibrary_lazy_gfx1032.dat");
    asset(dir / "TensileLibrary_gfx1032.co");
    call(Call::Mixed, Status::Success, Call::Mixed, "missing lookup does not cache failure");
    ops.reset();
    driver.failCreate = true;
    check(!createHipLibraryOps(), "creation failure");
    driver.failCreate = false;
    driver.failMode = true;
    check(!createHipLibraryOps(), "pointer mode failure");
    check(driver.liveHandles == 0, "balanced handle lifetime");
}
} // namespace

int main()
{
    auto path = (fs::temp_directory_path() / "rocblas-dispatch-XXXXXX").string();
    if (!::mkdtemp(path.data())) return 2;
    int rc = 0;
    try {
        run(path);
        std::cout << "rocBLAS dispatch PASS (" << checks << " checks)\n";
    } catch (const std::exception& e) {
        std::cerr << "rocBLAS dispatch FAIL: " << e.what() << '\n';
        rc = 1;
    }
    fs::remove_all(path);
    return rc;
}
