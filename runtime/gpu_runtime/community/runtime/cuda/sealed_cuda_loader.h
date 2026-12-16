// Private CUDA owner. No raw-handle accessor.
#pragma once
#include "sealed_admission.h"
#include "sealed_pinned_host_staging.h"
#include <cuda.h>
#include <atomic>
#include <memory>
#include <mutex>
#include <array>

namespace GpuRuntime::Sealed {
struct CudaIdentity {
    std::string architecture;
    std::string uuid;
    int driverVersion{0};
};

class CudaCurrent;

class CudaOwner final : public std::enable_shared_from_this<CudaOwner> {
public:
    static CudaIdentity probe(int ordinal);
    static std::shared_ptr<CudaOwner> create(int ordinal, const CudaIdentity& expected,
                                             std::uint64_t session, std::uint64_t epoch);
    static std::shared_ptr<CudaOwner> createInteractive(int ordinal, const CudaIdentity& expected,
                                             std::uint64_t session, std::uint64_t epoch);
    ~CudaOwner();
    CudaOwner(const CudaOwner&) = delete;
    CudaOwner& operator=(const CudaOwner&) = delete;
    const CudaIdentity& identity() const noexcept { return identity_; }
    bool interactive() const noexcept { return primary_; }
    int ordinal() const noexcept { return ordinal_; }
    bool quarantined() const noexcept { return closed_.load() || quarantined_->load(); }
    void quarantine() noexcept { *quarantined_ = true; }
    bool close(std::uint64_t session, std::uint64_t epoch) noexcept;
private:
    static std::shared_ptr<CudaOwner> createImpl(int ordinal, const CudaIdentity& expected,
        std::uint64_t session, std::uint64_t epoch, bool interactive);
    CudaOwner(CudaIdentity identity, std::uint64_t session, std::uint64_t epoch)
        : identity_(std::move(identity)), session_(session), epoch_(epoch) {}
    CudaIdentity identity_;
    std::uint64_t session_, epoch_;
    CUcontext context_{nullptr};
    bool primary_{false};
    CUdevice device_{};
    int ordinal_{0};
    std::array<int, 8> launchLimits_{};
    std::shared_ptr<std::atomic<bool>> quarantined_{std::make_shared<std::atomic<bool>>(false)};
    std::atomic<bool> closed_{false};
    std::mutex mutex_;
    std::size_t pendingOperations_{0};
    std::uint64_t nextAllocation_{1};
    PinnedHostStaging pinnedStaging_;
    PinnedHostStaging::Checkout acquireStaging(std::size_t bytes, CudaCurrent& current);
    friend class CudaGraph;
    friend class CudaBoundedGraph;
    friend class CudaModule;
    friend class CudaLoader;
    friend class CudaBuffer;
    friend class CudaQueue;
    friend class CudaDownload;
    friend class CudaSnapshotLease;
};

class CudaModule final : public std::enable_shared_from_this<CudaModule> {
public:
    ~CudaModule();
    CudaModule(const CudaModule&) = delete;
    CudaModule& operator=(const CudaModule&) = delete;
    const std::string& abiSha256() const noexcept { return abiSha256_; }
    bool close(std::uint64_t session, std::uint64_t epoch) noexcept;
private:
    explicit CudaModule(std::shared_ptr<CudaOwner> owner) : owner_(std::move(owner)) {}
    std::shared_ptr<CudaOwner> owner_;
    CUmodule module_{nullptr};
    CUfunction function_{nullptr};
    std::string abiSha256_;
    std::string authority_, imageId_;
    bool abiBound_{false};
    std::vector<Argument> arguments_;
    int maximumThreads_{0}, staticSharedBytes_{0};
    friend class CudaQueue;
    friend class CudaLoader;
    friend class CudaGraph;
};

class CudaLoader final {
public:
    CudaLoader(Admission admission, std::shared_ptr<CudaOwner> owner);
    std::shared_ptr<CudaModule> load(const std::string& id, Kind kind,
        const std::vector<std::uint8_t>& bytes, std::uint64_t session, std::uint64_t epoch);
private:
    Admission admission_;
    std::shared_ptr<CudaOwner> owner_;
};
} // namespace GpuRuntime::Sealed
