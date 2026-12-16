// SPDX-License-Identifier: Apache-2.0
// Host-only FFI dispatch test. Include the real implementation to construct
// its opaque handles without initializing any native GPU backend.
#include "navatala_ffi_real.cpp"

#include <iostream>
#include <stdexcept>

namespace {
int registryRequests = 0;
}

bool NavatalaRegistry::tryGetKernelSource_hip_transformer(
    const std::string&, const std::string&, GpuRuntime::ProgramSource&) {
    ++registryRequests;
    return false;
}

namespace {
using namespace GpuRuntime;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

[[noreturn]] void unexpected() {
    // The FFI catches exceptions, so fail here even in tests expecting GPU_ERROR.
    std::cerr << "unexpected GPU operation in host FFI test\n";
    std::abort();
}

class HostBuffer final : public Buffer {
public:
    template<class T>
    explicit HostBuffer(const std::vector<T>& data) : bytes_(data.size() * sizeof(T)) {
        std::memcpy(bytes_.data(), data.data(), bytes_.size());
    }

    bool contains(const std::vector<float>& data) const {
        return bytes_.size() == data.size() * sizeof(float) &&
            std::memcmp(data.data(), bytes_.data(), bytes_.size()) == 0;
    }

    size_t sizeBytes() const override { return bytes_.size(); }
    MemoryKind memoryKind() const override { return MemoryKind::HostPinned; }
    void* getDevicePointer() override { unexpected(); }
    void* getHostPointer() override { return bytes_.data(); }
    void map(MapMode) override { ++maps; }
    void unmap() override {}
    void* nativeHandle() const override { unexpected(); }
    int maps = 0;

private:
    std::vector<std::byte> bytes_;
};

class HostQueue final : public Queue {
public:
    void submit(Program&, const std::vector<Buffer*>&, uint32_t, uint32_t, uint32_t,
                uint32_t, uint32_t, uint32_t) override { unexpected(); }
    void memcpy(Buffer&, const Buffer&, size_t) override { unexpected(); }
    void memcpyOffset(Buffer&, size_t, const Buffer&, size_t, size_t) override { unexpected(); }
    void synchronize() override {}
    void* nativeHandle() override { unexpected(); }
    void record(Event&) override { unexpected(); }
    void wait(Event&) override { unexpected(); }
    bool waitFor(Event&, uint64_t) override { unexpected(); }
    void wait(Event&, Queue&) override { unexpected(); }
};

class HostDevice final : public Device {
public:
    explicit HostDevice(const char* arch) : arch_(arch) {}
    std::unique_ptr<Queue> createQueue(StreamPriority) override { unexpected(); }
    std::unique_ptr<Buffer> createBuffer(size_t, MemoryKind) override { unexpected(); }
    std::unique_ptr<Program> createProgram(const ProgramSource&) override { unexpected(); }
    std::unique_ptr<Graph> createGraph() override { unexpected(); }
    std::unique_ptr<Event> createEvent() override { unexpected(); }
    std::string getName() const override { return "fixture AMD GPU"; }
    size_t getTotalMemory() const override { unexpected(); }
    std::string getComputeCapability() const override { return arch_; }
    bool supportsFeature(const std::string&) const override { unexpected(); }
    DeviceVersion getVersion() const override { unexpected(); }
    bool hasExtension(const std::string&) const override { unexpected(); }
    uint32_t getSubgroupSize() const override { unexpected(); }
    bool supportsAtomicOp(AtomicOpType, DataType) const override { unexpected(); }
    size_t getMaxSharedMemoryPerWorkgroup() const override { unexpected(); }
    uint32_t getMaxWorkgroupSize() const override { unexpected(); }
    std::vector<std::string> getSupportedExtensions() const override { unexpected(); }

private:
    std::string arch_;
};

class ScriptedLibrary final : public LibraryOps {
public:
    LibraryStatus status = LibraryStatus::NotSupported;
    int fp32Calls = 0;
    int mixedCalls = 0;
    GemmStridedParams mixedParams{};

    bool hasBlasSupport() const override { return true; }
    bool hasFftSupport() const override { return false; }
    bool hasSparseSupport() const override { return false; }
    bool hasSolverSupport() const override { return false; }
    bool hasSortReduceSupport() const override { return false; }

    LibraryStatus gemm(Queue&, const GemmParams&, Buffer&, Buffer&, Buffer&, DataType dtype) override {
        require(dtype == DataType::Float32, "wrong F32 dispatch");
        ++fp32Calls;
        return status;
    }

    LibraryStatus gemmF16F32(Queue&, const GemmStridedParams& params, Buffer&, Buffer&, Buffer&) override {
        mixedParams = params;
        ++mixedCalls;
        return status;
    }

    LibraryStatus gemmBatched(
        Queue&, const GemmParams&, Buffer* const*, Buffer* const*, Buffer* const*,
        std::int64_t, DataType) override { unexpected(); }
    LibraryStatus gemmStridedBatched(
        Queue&, const GemmStridedParams&, Buffer&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus axpy(Queue&, const AxpyParams&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus dot(Queue&, const DotParams&, Buffer&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus nrm2(Queue&, const Nrm2Params&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus gemv(Queue&, const GemvParams&, Buffer&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus trsm(Queue&, const TrsmParams&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus syrk(Queue&, const SyrkParams&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus fft(Queue&, const FFTParams&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus fftInPlace(Queue&, const FFTParams&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus spMv(Queue&, const SpMVParams&, const SparseMatrixDescriptor&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus spMm(Queue&, const SpMMParams&, const SparseMatrixDescriptor&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus spGemm(
        Queue&, const SpGEMMParams&, const SparseMatrixDescriptor&,
        const SparseMatrixDescriptor&, SparseMatrixDescriptor&, std::int64_t&, DataType) override { unexpected(); }
    LibraryStatus cholesky(Queue&, FillMode, Buffer&, std::int64_t, std::int64_t, DataType) override { unexpected(); }
    LibraryStatus lu(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t, std::int64_t, DataType) override { unexpected(); }
    LibraryStatus qr(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t, std::int64_t, DataType) override { unexpected(); }
    LibraryStatus svd(
        Queue&, Buffer&, Buffer&, Buffer&, Buffer&, std::int64_t, std::int64_t,
        std::int64_t, std::int64_t, std::int64_t, bool, DataType) override { unexpected(); }
    LibraryStatus syev(Queue&, EigMode, FillMode, Buffer&, Buffer&, std::int64_t, std::int64_t, DataType) override { unexpected(); }
    LibraryStatus syevd(Queue&, EigMode, FillMode, Buffer&, Buffer&, std::int64_t, std::int64_t, DataType) override { unexpected(); }
    LibraryStatus geev(
        Queue&, EigMode, EigMode, Buffer&, Buffer&, Buffer&, Buffer&, Buffer&,
        std::int64_t, std::int64_t, std::int64_t, std::int64_t, DataType) override { unexpected(); }
    LibraryStatus csrToCoo(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t) override { unexpected(); }
    LibraryStatus cooToCsr(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t) override { unexpected(); }
    LibraryStatus csrToCsc(
        Queue&, Buffer&, Buffer&, Buffer&, Buffer&, Buffer&, Buffer&,
        std::int64_t, std::int64_t, std::int64_t, DataType) override { unexpected(); }
    LibraryStatus cooSortByRow(Queue&, Buffer&, Buffer&, Buffer&, std::int64_t, DataType) override { unexpected(); }
    LibraryStatus cooSortByCol(Queue&, Buffer&, Buffer&, Buffer&, std::int64_t, DataType) override { unexpected(); }
    LibraryStatus csrValidate(Queue&, Buffer&, Buffer&, std::int64_t, std::int64_t, std::int64_t, Buffer&) override { unexpected(); }
    LibraryStatus sortRadixPairsU32(
        Queue&, const SortPairsParams&, Buffer&, Buffer&, Buffer&, Buffer&, DataType) override { unexpected(); }
    LibraryStatus reduceByKeyU32(
        Queue&, const ReduceByKeyParams&, Buffer&, Buffer&, Buffer&, Buffer&, Buffer&, DataType) override { unexpected(); }
};

template<class T>
NavatalaGpuBufferImpl makeBuffer(NavatalaGpuContextImpl& ctx, const std::vector<T>& values) {
    auto host = std::make_unique<HostBuffer>(values);
    const auto bytes = host->sizeBytes();
    return {std::move(host), &ctx, nullptr, bytes, true};
}

enum class Shape { F32, F16, Strided, StridedBothTransposed };

std::vector<uint16_t> half(const std::vector<int>& data) {
    std::vector<uint16_t> result;
    for (const int value : data) {
        const uint16_t magnitude[] = {0, 0x3c00, 0x4000, 0, 0x4400};
        require(value >= -4 && value <= 4 && value != 3 && value != -3, "missing half fixture value");
        result.push_back(magnitude[std::abs(value)] | (value < 0 ? 0x8000 : 0));
    }
    return result;
}

void check(Shape shape, const char* implementation, const char* vendorMode,
           LibraryStatus scripted, NavatalaErrorCode expectedStatus, int expectedCalls,
           const char* arch = "gfx1032:xnack-", int expectedRegistryRequests = 0) {
    require(setenv("NAVATALA_GPU_GEMM_IMPL", implementation, 1) == 0, "cannot set GEMM implementation");
    require(setenv("NAVATALA_GPU_GEMM_VENDOR_MODE", vendorMode, 1) == 0, "cannot set vendor mode");
    NavatalaGpuContextImpl ctx{};
    ctx.backend = NAVATALA_BACKEND_HIP_FFI;
    ctx.device = std::make_unique<HostDevice>(arch);
    registryRequests = 0;
    auto scriptedLibrary = std::make_unique<ScriptedLibrary>();
    auto* library = scriptedLibrary.get();
    library->status = scripted;
    ctx.library_ops = std::move(scriptedLibrary);
    NavatalaGpuQueueImpl queue{std::make_unique<HostQueue>(), &ctx};
    auto* queueHandle = reinterpret_cast<NavatalaGpuQueue*>(&queue);

    std::vector<int> inputA, inputB;
    std::vector<float> initial, expected;
    size_t rows = 2;
    if (shape == Shape::F32) {
        inputA = {1, -2, 3, 4, 0, -1};
        inputB = {2, -1, 4, 3, -2, 1};
        initial.assign(4, 3.0f);
        expected = {0, 4, 11, 3.5f};
    } else if (shape == Shape::F16) {
        rows = 1024; // Auto prefers a vendor call on this regular F16 path.
        for (size_t row = 0; row < rows; ++row) {
            inputA.insert(inputA.end(), {1, -2, 2});
            expected.insert(expected.end(), {1, 4.5f});
        }
        inputB = {2, -1, 4, 2, -2, 1};
        initial.assign(rows * 2, 3.0f);
    } else {
        inputA = {1, 2, -1, 4}; // Shared transposed A for both batches.
        if (shape == Shape::StridedBothTransposed) {
            inputB = {2, 4, 1, -2, -1, 2, 0, 1, -1, 2, 4, 0, -2};
        } else {
            inputB = {2, 1, -1, 4, -2, 2, 0, 1, 2, 0, -1, 4, -2};
        }
        initial = {3, 3, 3, 3, 3, 3, -19, -23, 3, 3, 3, 3, 3, 3};
        expected = {5, 7.5f, 4.5f, 16, 3, 9, -19, -23, 7, 5, 7, 5, 16, 2};
    }

    auto a = shape == Shape::F32 ? makeBuffer(ctx, std::vector<float>(inputA.begin(), inputA.end())) :
        makeBuffer(ctx, half(inputA));
    auto b = shape == Shape::F32 ? makeBuffer(ctx, std::vector<float>(inputB.begin(), inputB.end())) :
        makeBuffer(ctx, half(inputB));
    auto c = makeBuffer(ctx, initial);
    auto* aHandle = reinterpret_cast<NavatalaGpuBuffer*>(&a);
    auto* bHandle = reinterpret_cast<NavatalaGpuBuffer*>(&b);
    auto* cHandle = reinterpret_cast<NavatalaGpuBuffer*>(&c);
    const auto transposeB = shape == Shape::StridedBothTransposed
        ? NAVATALA_MATRIX_OP_TRANSPOSE : NAVATALA_MATRIX_OP_NONE;
    NavatalaErrorCode status;
    if (shape == Shape::F32) {
        status = navatala_gpu_gemm_f32(aHandle, bHandle, cHandle, rows, 2, 3, 0.5f, 2.0f, queueHandle);
    } else if (shape == Shape::F16) {
        status = navatala_gpu_gemm_f16_f32(aHandle, bHandle, cHandle, rows, 2, 3, 0.5f, 2.0f, queueHandle);
    } else {
        status = navatala_gpu_gemm_f16_f32_strided_batched(aHandle, bHandle, cHandle, rows, 3, 2, 0.5f, 2.0f,
            NAVATALA_MATRIX_OP_TRANSPOSE, transposeB, 0, 7, 8, 2, queueHandle);
    }

    require(status == expectedStatus, "unexpected GEMM FFI status");
    require(registryRequests == expectedRegistryRequests, "unexpected MFMA registry lookup");
    require(library->fp32Calls == (shape == Shape::F32 ? expectedCalls : 0), "unexpected vendor F32 call count");
    require(library->mixedCalls == (shape != Shape::F32 ? expectedCalls : 0), "unexpected vendor mixed call count");
    const auto& output = static_cast<const HostBuffer&>(*c.buffer);
    require(output.contains(status == NAVATALA_SUCCESS ? expected : initial),
            "incorrect portable result or mutation after refusal");
    require(output.maps == (status == NAVATALA_SUCCESS ? 2 : 0), "unexpected portable output access");
    const bool strided = shape == Shape::Strided || shape == Shape::StridedBothTransposed;
    if (strided && expectedCalls != 0) {
        const auto& params = library->mixedParams;
        const auto vendorTransposeA = shape == Shape::StridedBothTransposed ? TransposeOp::Trans : TransposeOp::NoTrans;
        require(params.m == 3 && params.n == 2 && params.k == 2 && params.batchCount == 2 &&
            params.transA == vendorTransposeA && params.transB == TransposeOp::Trans &&
            params.strideA == 7 && params.strideB == 0 && params.strideC == 8,
            "vendor strided adapter changed dimensions, transpose or stride");
    }
}
} // namespace

int main() {
    try {
        require(setenv("NAVATALA_GPU_GEMM_VENDOR_THRESHOLD_FLOPS", "0", 1) == 0, "cannot set test threshold");
        require(setenv("NAVATALA_GPU_GEMM_MFMA_MODE", "auto", 1) == 0, "cannot reset MFMA mode");
        for (const auto shape : {Shape::F32, Shape::F16, Shape::Strided, Shape::StridedBothTransposed}) {
            check(shape, "mfma", "auto", LibraryStatus::NotSupported, NAVATALA_NOT_IMPLEMENTED, 0);
            check(shape, "auto", "auto", LibraryStatus::NotSupported, NAVATALA_SUCCESS, 1);
            check(shape, "vendor", "auto", LibraryStatus::NotSupported, NAVATALA_NOT_IMPLEMENTED, 1);
            check(shape, "auto", "always", LibraryStatus::NotSupported, NAVATALA_NOT_IMPLEMENTED, 1);
            check(shape, "auto", "auto", LibraryStatus::ExecutionFailed, NAVATALA_GPU_ERROR, 1);
            check(shape, "vendor", "auto", LibraryStatus::InvalidValue, NAVATALA_GPU_ERROR, 1);
            check(shape, "auto", "always", LibraryStatus::ArchMismatch, NAVATALA_GPU_ERROR, 1);
        }
        // Prove the same request would reach the registry on an MFMA device.
        check(Shape::F16, "mfma", "auto", LibraryStatus::NotSupported, NAVATALA_NOT_IMPLEMENTED, 0, "gfx942", 1);
        std::cout << "29 CPU-only real GEMM FFI routing and fallback controls passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
