// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd

#include "gpu_library_ops.h"
#include "hip_gemm_dispatch.h"
#include "rocblas_tensile_lookup.h"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>

#if !defined(_WIN32)
#include <link.h>
#include <stdlib.h>
#endif

namespace GpuRuntime {
namespace {

class UnsupportedLibraryOps : public LibraryOps {
public:
    // Stub builds intentionally report no BLAS/SparseLt capability so callers
    // fail loudly or select portable fallbacks instead of measuring a fake path.
    bool hasBlasSupport() const override { return false; }
    bool hasStructuredSparseSupport() const override { return false; }
    bool hasFftSupport() const override { return false; }
    bool hasSparseSupport() const override { return false; }
    bool hasSolverSupport() const override { return false; }
    bool hasSortReduceSupport() const override { return false; }

    LibraryStatus gemm(Queue&, const GemmParams&, Buffer&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus gemmBatched(
        Queue&, const GemmParams&, Buffer* const*, Buffer* const*, Buffer* const*,
        std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus gemmStridedBatched(
        Queue&, const GemmStridedParams&, Buffer&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus axpy(Queue&, const AxpyParams&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus dot(Queue&, const DotParams&, Buffer&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus nrm2(Queue&, const Nrm2Params&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus gemv(Queue&, const GemvParams&, Buffer&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus trsm(Queue&, const TrsmParams&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus syrk(Queue&, const SyrkParams&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus fft(Queue&, const FFTParams&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus fftInPlace(Queue&, const FFTParams&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus spMv(Queue&, const SpMVParams&, const SparseMatrixDescriptor&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus spMm(Queue&, const SpMMParams&, const SparseMatrixDescriptor&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus spGemm(
        Queue&, const SpGEMMParams&, const SparseMatrixDescriptor&,
        const SparseMatrixDescriptor&, SparseMatrixDescriptor&, std::int64_t&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus cholesky(Queue&, FillMode, Buffer&, std::int64_t, std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus lu(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t, std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus qr(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t, std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus svd(
        Queue&, Buffer&, Buffer&, Buffer&, Buffer&, std::int64_t, std::int64_t,
        std::int64_t, std::int64_t, std::int64_t, bool, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus syev(Queue&, EigMode, FillMode, Buffer&, Buffer&, std::int64_t, std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus syevd(Queue&, EigMode, FillMode, Buffer&, Buffer&, std::int64_t, std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus geev(
        Queue&, EigMode, EigMode, Buffer&, Buffer&, Buffer&, Buffer&, Buffer&,
        std::int64_t, std::int64_t, std::int64_t, std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus csrToCoo(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus cooToCsr(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus csrToCsc(
        Queue&, Buffer&, Buffer&, Buffer&, Buffer&, Buffer&, Buffer&,
        std::int64_t, std::int64_t, std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus cooSortByRow(Queue&, Buffer&, Buffer&, Buffer&, std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus cooSortByCol(Queue&, Buffer&, Buffer&, Buffer&, std::int64_t, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus csrValidate(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t, std::int64_t, Buffer&) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus sortRadixPairsU32(
        Queue&, const SortPairsParams&, Buffer&, Buffer&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }

    LibraryStatus reduceByKeyU32(
        Queue&, const ReduceByKeyParams&, Buffer&, Buffer&, Buffer&, Buffer&, Buffer&, DataType) override
    {
        return LibraryStatus::NotSupported;
    }
};

rocblas_operation toRocBlasOp(TransposeOp op)
{
    switch (op) {
        case TransposeOp::NoTrans:
            return rocblas_operation_none;
        case TransposeOp::Trans:
            return rocblas_operation_transpose;
        case TransposeOp::ConjTrans:
            return rocblas_operation_conjugate_transpose;
    }
    return rocblas_operation_none;
}

bool fitsRocBlasInt(std::int64_t value)
{
    return value >= 0 && value <= static_cast<std::int64_t>(std::numeric_limits<rocblas_int>::max());
}

bool fitsRocBlasStride(std::int64_t value)
{
    return value >= 0;
}

// Path of the loaded rocBLAS shared library, found the way rocBLAS finds itself
// (the last loaded object whose name contains "rocblas."). Empty if none.
std::string loadedRocBlasSharedObject()
{
    std::string found;
#if !defined(_WIN32)
    dl_iterate_phdr(
        [](struct dl_phdr_info* info, size_t, void* data) -> int {
            if (info->dlpi_name && std::strstr(info->dlpi_name, "rocblas.")) {
                *static_cast<std::string*>(data) = info->dlpi_name;
            }
            return 0;
        },
        &found);
#endif
    return found;
}

// Directory of the running executable with a trailing '/', as rocBLAS computes
// it for a statically linked library. Empty if unknown.
std::string executableDirectory()
{
    std::string dir;
#if !defined(_WIN32)
    if (char* path = realpath("/proc/self/exe", nullptr)) {
        if (char* slash = std::strrchr(path, '/')) {
            slash[1] = '\0';
            dir = path;
        }
        std::free(path);
    }
#endif
    return dir;
}

class HipRocBlasLibraryOps final : public UnsupportedLibraryOps {
public:
    HipRocBlasLibraryOps()
    {
        // rocBLAS binds the handle to the device current at creation.
        if (hipGetDevice(&handleDevice_) != hipSuccess) {
            handleDevice_ = -1;
        }
        if (rocblas_create_handle(&handle_) != rocblas_status_success) {
            handle_ = nullptr;
            return;
        }
        if (rocblas_set_pointer_mode(handle_, rocblas_pointer_mode_host) != rocblas_status_success) {
            rocblas_destroy_handle(handle_);
            handle_ = nullptr;
            return;
        }
        pointerModeHost_ = true;
    }

    ~HipRocBlasLibraryOps() override
    {
        if (handle_) {
            rocblas_destroy_handle(handle_);
        }
    }

    bool hasBlasSupport() const override { return handle_ != nullptr; }

    LibraryStatus gemm(
        Queue& queue,
        const GemmParams& params,
        Buffer& A,
        Buffer& B,
        Buffer& C,
        DataType dtype) override
    {
        if (!handle_) {
            return LibraryStatus::NotInitialized;
        }
        if (dtype != DataType::Float32 && dtype != DataType::Float64) {
            return LibraryStatus::NotSupported;
        }
        if (!fitsRocBlasInt(params.m) || !fitsRocBlasInt(params.n) || !fitsRocBlasInt(params.k) ||
            !fitsRocBlasInt(params.lda) || !fitsRocBlasInt(params.ldb) || !fitsRocBlasInt(params.ldc)) {
            return LibraryStatus::InvalidValue;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        const LibraryStatus vendorDevice = checkVendorDevice();
        if (vendorDevice != LibraryStatus::Success) {
            return vendorDevice;
        }
        hipStream_t stream = static_cast<hipStream_t>(queue.nativeHandle());
        if (stream != currentStream_) {
            if (rocblas_set_stream(handle_, stream) != rocblas_status_success) {
                return LibraryStatus::ExecutionFailed;
            }
            currentStream_ = stream;
        }

        if (!pointerModeHost_) {
            if (rocblas_set_pointer_mode(handle_, rocblas_pointer_mode_host) != rocblas_status_success) {
                return LibraryStatus::ExecutionFailed;
            }
            pointerModeHost_ = true;
        }

        const auto transA = toRocBlasOp(params.transA);
        const auto transB = toRocBlasOp(params.transB);
        const rocblas_int m = static_cast<rocblas_int>(params.m);
        const rocblas_int n = static_cast<rocblas_int>(params.n);
        const rocblas_int k = static_cast<rocblas_int>(params.k);
        const rocblas_int lda = static_cast<rocblas_int>(params.lda);
        const rocblas_int ldb = static_cast<rocblas_int>(params.ldb);
        const rocblas_int ldc = static_cast<rocblas_int>(params.ldc);

        rocblas_status status = rocblas_status_internal_error;
        if (dtype == DataType::Float32) {
            const float alpha = static_cast<float>(params.alpha);
            const float beta = static_cast<float>(params.beta);
            status = rocblas_sgemm(
                handle_,
                transA,
                transB,
                m,
                n,
                k,
                &alpha,
                static_cast<const float*>(A.getDevicePointer()),
                lda,
                static_cast<const float*>(B.getDevicePointer()),
                ldb,
                &beta,
                static_cast<float*>(C.getDevicePointer()),
                ldc);
        } else {
            const double alpha = params.alpha;
            const double beta = params.beta;
            status = rocblas_dgemm(
                handle_,
                transA,
                transB,
                m,
                n,
                k,
                &alpha,
                static_cast<const double*>(A.getDevicePointer()),
                lda,
                static_cast<const double*>(B.getDevicePointer()),
                ldb,
                &beta,
                static_cast<double*>(C.getDevicePointer()),
                ldc);
        }

        return rocblasGemmStatus(static_cast<int>(status));
    }

    LibraryStatus gemmF16F32(
        Queue& queue,
        const GemmStridedParams& params,
        Buffer& A,
        Buffer& B,
        Buffer& C) override
    {
        if (!handle_) {
            return LibraryStatus::NotInitialized;
        }
        if (!fitsRocBlasInt(params.m) || !fitsRocBlasInt(params.n) || !fitsRocBlasInt(params.k) ||
            !fitsRocBlasInt(params.lda) || !fitsRocBlasInt(params.ldb) || !fitsRocBlasInt(params.ldc) ||
            !fitsRocBlasInt(params.batchCount) ||
            !fitsRocBlasStride(params.strideA) || !fitsRocBlasStride(params.strideB) ||
            !fitsRocBlasStride(params.strideC)) {
            return LibraryStatus::InvalidValue;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        const LibraryStatus vendorDevice = checkVendorDevice();
        if (vendorDevice != LibraryStatus::Success) {
            return vendorDevice;
        }
        hipStream_t stream = static_cast<hipStream_t>(queue.nativeHandle());
        if (stream != currentStream_) {
            if (rocblas_set_stream(handle_, stream) != rocblas_status_success) {
                return LibraryStatus::ExecutionFailed;
            }
            currentStream_ = stream;
        }

        if (!pointerModeHost_) {
            if (rocblas_set_pointer_mode(handle_, rocblas_pointer_mode_host) != rocblas_status_success) {
                return LibraryStatus::ExecutionFailed;
            }
            pointerModeHost_ = true;
        }

        const auto transA = toRocBlasOp(params.transA);
        const auto transB = toRocBlasOp(params.transB);
        const rocblas_int m = static_cast<rocblas_int>(params.m);
        const rocblas_int n = static_cast<rocblas_int>(params.n);
        const rocblas_int k = static_cast<rocblas_int>(params.k);
        const rocblas_int lda = static_cast<rocblas_int>(params.lda);
        const rocblas_int ldb = static_cast<rocblas_int>(params.ldb);
        const rocblas_int ldc = static_cast<rocblas_int>(params.ldc);
        const rocblas_int batchCount = static_cast<rocblas_int>(params.batchCount);
        const float alpha = static_cast<float>(params.alpha);
        const float beta = static_cast<float>(params.beta);
        rocblas_status status = rocblas_status_internal_error;

        if (batchCount <= 1) {
            status = rocblas_gemm_ex(
                handle_,
                transA,
                transB,
                m,
                n,
                k,
                &alpha,
                A.getDevicePointer(),
                rocblas_datatype_f16_r,
                lda,
                B.getDevicePointer(),
                rocblas_datatype_f16_r,
                ldb,
                &beta,
                C.getDevicePointer(),
                rocblas_datatype_f32_r,
                ldc,
                C.getDevicePointer(),
                rocblas_datatype_f32_r,
                ldc,
                rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard,
                0,
                0);
        } else {
            status = rocblas_gemm_strided_batched_ex(
                handle_,
                transA,
                transB,
                m,
                n,
                k,
                &alpha,
                A.getDevicePointer(),
                rocblas_datatype_f16_r,
                lda,
                static_cast<rocblas_stride>(params.strideA),
                B.getDevicePointer(),
                rocblas_datatype_f16_r,
                ldb,
                static_cast<rocblas_stride>(params.strideB),
                &beta,
                C.getDevicePointer(),
                rocblas_datatype_f32_r,
                ldc,
                static_cast<rocblas_stride>(params.strideC),
                C.getDevicePointer(),
                rocblas_datatype_f32_r,
                ldc,
                static_cast<rocblas_stride>(params.strideC),
                batchCount,
                rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard,
                0,
                0);
        }

        return rocblasGemmStatus(static_cast<int>(status));
    }

private:
    // rocBLAS aborts the process, instead of returning a status, when the
    // device's architecture has no Tensile library. Answer before any rocBLAS
    // call that could load the library. rocBLAS picks the library for the
    // current HIP device and runs the GEMM on the handle's device, so both must
    // be the same device. Called with mutex_ held. A definite answer is cached
    // only on this handle while its library selection stays unchanged.
    LibraryStatus checkVendorDevice()
    {
        int device = -1;
        if (hipGetDevice(&device) != hipSuccess || device < 0 || device != handleDevice_) {
            return LibraryStatus::NotSupported;
        }
        // rocBLAS retains its first Tensile base across handles. Never approve
        // a different installation using assets that this process will not load.
        // A refused lookup does not select the process base. Under this lock an
        // approved handle and its device can only refer to that one directory.
        rocblas_tensile::Inputs inputs;
        inputs.envLibPath = std::getenv("ROCBLAS_TENSILE_LIBPATH");
        // Common path: the process selection is immutable after approval and
        // an absolute path cannot change meaning when the caller changes cwd.
        if (supported_ && absoluteBase_ &&
            (inputs.envLibPath ? overrideSet_ && overrideValue_ == inputs.envLibPath : !overrideSet_)) {
            return LibraryStatus::Success;
        }
        static std::mutex processMutex;
        static std::string retainedBase;
        static std::string retainedAbsolute;
        std::lock_guard<std::mutex> processLock(processMutex);
        if (!inputs.envLibPath) {
            static const auto sharedObject = loadedRocBlasSharedObject();
            static const auto executableDir = executableDirectory();
            inputs.sharedObject = sharedObject;
            inputs.executableDir = executableDir;
        }
        const auto base = rocblas_tensile::baseDirectory(inputs);
        if (base.empty()) return LibraryStatus::NotSupported;
        std::error_code error;
        const auto absolute = std::filesystem::absolute(base, error).string();
        if (error || absolute.empty() ||
            (!retainedBase.empty() && (retainedBase != base || retainedAbsolute != absolute))) {
            return LibraryStatus::NotSupported;
        }
        if (supported_) return LibraryStatus::Success;
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, device) != hipSuccess) {
            return LibraryStatus::NotSupported;
        }
        if (!rocblas_tensile::findIn(base, props.gcnArchName).available) {
            return LibraryStatus::NotSupported;
        }
        retainedBase = base;
        retainedAbsolute = absolute;
        absoluteBase_ = std::filesystem::path(base).is_absolute();
        overrideSet_ = inputs.envLibPath != nullptr;
        overrideValue_ = overrideSet_ ? inputs.envLibPath : "";
        supported_ = true;
        return LibraryStatus::Success;
    }

    rocblas_handle handle_ = nullptr;
    int handleDevice_ = -1;
    hipStream_t currentStream_ = nullptr;
    bool pointerModeHost_ = false;
    bool supported_ = false;
    bool absoluteBase_ = false;
    bool overrideSet_ = false;
    std::string overrideValue_;
    std::mutex mutex_;
};

} // namespace

std::unique_ptr<LibraryOps> createHipLibraryOps()
{
    auto ops = std::make_unique<HipRocBlasLibraryOps>();
    if (!ops->hasBlasSupport()) {
        return nullptr;
    }
    return ops;
}

} // namespace GpuRuntime
