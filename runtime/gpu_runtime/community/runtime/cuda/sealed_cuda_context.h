#pragma once
#include <cuda.h>
#include <atomic>
#include <stdexcept>

namespace GpuRuntime::Sealed {
// Shared fail-closed context guard for owned memory, launch and graph work.
class CudaCurrent final {
public:
    CudaCurrent(CUcontext context, std::atomic<bool>& quarantine)
        : context_(context), quarantine_(quarantine) {
        check(cuCtxPushCurrent(context_), "CUDA context entry failed");
        active_ = true;
    }
    ~CudaCurrent() { if (active_) restore(); }
    CudaCurrent(const CudaCurrent&) = delete;
    CudaCurrent& operator=(const CudaCurrent&) = delete;
    void check(CUresult result, const char* message) {
        if (result != CUDA_SUCCESS) { quarantine_ = true; throw std::runtime_error(message); }
    }
    void close() {
        if (!restore()) throw std::runtime_error("CUDA context restoration failed");
    }
private:
    bool restore() noexcept {
        active_ = false;
        CUcontext popped = nullptr;
        const bool ok = cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == context_;
        if (!ok) quarantine_ = true;
        return ok;
    }
    CUcontext context_;
    std::atomic<bool>& quarantine_;
    bool active_{false};
};
}
