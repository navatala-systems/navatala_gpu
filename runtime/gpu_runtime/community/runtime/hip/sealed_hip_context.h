#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <stdexcept>

namespace GpuRuntime::Sealed {
// Fail-closed current-device guard. HIP has no owned context: the owner's
// device is selected per thread with hipSetDevice and the caller's selection is
// restored on exit. Any failure latches the shared per-device quarantine.
class HipCurrent final {
public:
    HipCurrent(int device, std::atomic<bool>& quarantine) : device_(device), quarantine_(quarantine) {
        check(hipGetDevice(&previous_), "HIP current device query failed");
        check(hipSetDevice(device_), "HIP device selection failed");
        active_ = true;
    }
    ~HipCurrent() { if (active_) restore(); }
    HipCurrent(const HipCurrent&) = delete;
    HipCurrent& operator=(const HipCurrent&) = delete;
    void check(hipError_t result, const char* message) {
        if (result != hipSuccess) { quarantine_ = true; throw std::runtime_error(message); }
    }
    void close() {
        if (!restore()) throw std::runtime_error("HIP device restoration failed");
    }
private:
    bool restore() noexcept {
        active_ = false;
        const bool ok = hipSetDevice(previous_) == hipSuccess;
        if (!ok) quarantine_ = true;
        return ok;
    }
    int device_;
    int previous_{0};
    std::atomic<bool>& quarantine_;
    bool active_{false};
};
}
