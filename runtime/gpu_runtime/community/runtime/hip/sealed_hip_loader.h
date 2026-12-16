// SPDX-License-Identifier: Apache-2.0
#ifndef NAVATALA_GPU_EXEC_HIP_LOADER_H_INCLUDED
#define NAVATALA_GPU_EXEC_HIP_LOADER_H_INCLUDED
#include "sealed_admission.h"
#include "sealed_pinned_host_staging.h"
#include "sealed_hip_code_object.h"
#include <hip/hip_runtime.h>
#include <atomic>
#include <memory>
#include <mutex>
#include <array>

namespace GpuRuntime::Sealed {
struct HipIdentity {
    std::string architecture;   // full target id as the runtime reports it (gcnArchName)
    std::string uuid;           // recorded device identity: uuid hex, or pci:<bus id> when the uuid is degenerate
    int driverVersion{0};
    std::string exposedOverride; // HSA_OVERRIDE_GFX_VERSION as seen by this process, empty when absent
};

class HipCurrent;

class HipOwner final : public std::enable_shared_from_this<HipOwner> {
public:
    static HipIdentity probe(int ordinal);
    static std::shared_ptr<HipOwner> create(int ordinal, const HipIdentity& expected,
                                            std::uint64_t session, std::uint64_t epoch);
    ~HipOwner();
    HipOwner(const HipOwner&) = delete;
    HipOwner& operator=(const HipOwner&) = delete;
    const HipIdentity& identity() const noexcept { return identity_; }
    int ordinal() const noexcept { return ordinal_; }
    bool quarantined() const noexcept { return closed_.load() || !quarantined_ || quarantined_->load(); }
    void quarantine() noexcept { if (quarantined_) *quarantined_ = true; }
    bool close(std::uint64_t session, std::uint64_t epoch) noexcept;
private:
    HipOwner(HipIdentity identity, std::uint64_t session, std::uint64_t epoch)
        : identity_(std::move(identity)), session_(session), epoch_(epoch) {}
    HipIdentity identity_;
    std::uint64_t session_, epoch_;
    bool registered_{false};
    int ordinal_{0};
    std::array<int, 8> launchLimits_{};
    // Bound once at registration; an unregistered candidate must not synchronize or retire a device owner.
    std::shared_ptr<std::atomic<bool>> quarantined_;
    std::atomic<bool> closed_{false};
    std::mutex mutex_;
    std::size_t pendingOperations_{0};
    std::uint64_t nextAllocation_{1};
    PinnedHostStaging pinnedStaging_;
    PinnedHostStaging::Checkout acquireStaging(std::size_t bytes, HipCurrent& current);
    friend class HipModule;
    friend class HipLoader;
    friend class HipBuffer;
    friend class HipQueue;
    friend class HipDownload;
    friend class HipGraph;
};

class HipModule final : public std::enable_shared_from_this<HipModule> {
public:
    ~HipModule();
    HipModule(const HipModule&) = delete;
    HipModule& operator=(const HipModule&) = delete;
    const std::string& abiSha256() const noexcept { return abiSha256_; }
    bool close(std::uint64_t session, std::uint64_t epoch) noexcept;
private:
    explicit HipModule(std::shared_ptr<HipOwner> owner) : owner_(std::move(owner)) {}
    std::shared_ptr<HipOwner> owner_;
    hipModule_t module_{nullptr};
    hipFunction_t function_{nullptr};
    std::string abiSha256_;
    std::string authority_, imageId_;
    bool abiBound_{false};
    std::vector<Argument> arguments_;
    int maximumThreads_{0}, staticSharedBytes_{0};
    friend class HipQueue;
    friend class HipLoader;
    friend class HipGraph;
};

class HipLoader final {
public:
    HipLoader(Admission admission, std::shared_ptr<HipOwner> owner);
    // The bytes are inspected as a bare AMDGPU ELF before any vendor call: no
    // bundle, exact target id, admitted ABI version, entry and descriptor present,
    // wavefront width equal to the admitted manifest's.
    std::shared_ptr<HipModule> load(const std::string& id, Kind kind, const std::vector<std::uint8_t>& bytes,
                                    std::uint64_t session, std::uint64_t epoch);
private:
    Admission admission_;
    std::shared_ptr<HipOwner> owner_;
};
} // namespace GpuRuntime::Sealed
#endif // NAVATALA_GPU_EXEC_HIP_LOADER_H_INCLUDED
