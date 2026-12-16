#pragma once
#include "sealed_cuda_loader.h"
#include "device_mem_telemetry_internal.h"
#include <array>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace GpuRuntime::Sealed {
class CudaQueue;
class CudaGraph;
class CudaBoundedGraph;
class CudaGraphWork {
public:
    virtual ~CudaGraphWork() = default;
protected:
    std::size_t pendingUses_{0};
    const CudaQueue* activeQueue_{nullptr};
    friend class CudaQueue;
};
class SnapshotPayload;
struct SnapshotDescriptor;

// Device-visible extent of one live allocation, for callers that must bind
// allocations to an externally supplied identity.
struct CudaAllocationExtent {
    std::uint64_t begin{}, end{}, allocationId{};
};

class CudaBuffer final {
public:
    static std::shared_ptr<CudaBuffer> allocate(std::shared_ptr<CudaOwner> owner,
        std::size_t bytes, std::uint64_t session, std::uint64_t epoch,
        LiveWorkspaceBudget* workspace = nullptr);
    ~CudaBuffer();
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;
    std::size_t size() const noexcept { return size_; }
    bool release(std::uint64_t session, std::uint64_t epoch) noexcept;
    // Succeeds only for live, quiescent allocations of this owner and lifetime;
    // `extents` must be empty on entry and receives one row per buffer, in order.
    static bool extents(const std::shared_ptr<CudaOwner>& owner,
        const std::vector<std::shared_ptr<CudaBuffer>>& buffers,
        std::uint64_t session, std::uint64_t epoch, std::vector<CudaAllocationExtent>& extents);
private:
    CudaBuffer(std::shared_ptr<CudaOwner> owner, std::size_t bytes)
        : owner_(std::move(owner)), size_(bytes) {}
    std::shared_ptr<CudaOwner> owner_;
    const std::size_t size_;
    CUdeviceptr pointer_{0};
    std::uint64_t allocationId_{0};
    std::size_t pendingUses_{0};
    const CudaQueue* activeQueue_{nullptr};
    friend class CudaQueue;
    friend class CudaGraph;
    friend class CudaBoundedGraph;
    friend class CudaSnapshotLease;
};

class CudaDownload final {
public:
    ~CudaDownload();
    CudaDownload(const CudaDownload&) = delete;
    CudaDownload& operator=(const CudaDownload&) = delete;
    bool ready() const noexcept { return state_.load() == 1; }
    bool completed() const noexcept { return state_.load() != 0; }
    std::size_t size() const noexcept { return size_; }
    std::vector<std::uint8_t> read() const;
    SnapshotPayload snapshot(const SnapshotDescriptor& descriptor,
        const std::string& expectedDescriptorSha256, std::uint64_t byteBudget,
        std::uint64_t session, std::uint64_t epoch) const;
    bool release() noexcept;
private:
    CudaDownload(std::shared_ptr<CudaOwner> owner, std::size_t bytes)
        : owner_(std::move(owner)), size_(bytes) {}
    std::shared_ptr<CudaOwner> owner_;
    std::size_t size_;
    PinnedHostStaging::Checkout staging_{nullptr};
    void* stagingAddress() const noexcept { return PinnedHostStaging::address(staging_); }
    bool pending_{false};
    std::atomic<unsigned> state_{0}; // Pending, ready, failed.
    friend class CudaQueue;
};

enum class CudaCompletion { Pending, Complete, Failed };
class CudaLaunchTicket final {
public:
    CudaCompletion status() const noexcept { return status_.load(); }
    const std::string& graphTopology() const noexcept { return graphTopology_; }
    const std::string& graphValues() const noexcept { return graphValues_; }
    std::vector<std::uint8_t> terminalBytes() const;
    bool releaseTerminal() noexcept { return !terminal_ || terminal_->release(); }
private:
    std::atomic<CudaCompletion> status_{CudaCompletion::Pending};
    std::string graphTopology_, graphValues_;
    std::shared_ptr<CudaDownload> terminal_;
    friend class CudaQueue;
};
// A by-value kernel argument of fixed size, stored 8-byte aligned in
// little-endian parameter-space byte order.
constexpr std::size_t cudaMaxFixedValueBytes = 288;
struct alignas(8) CudaFixedValue {
    std::array<std::uint8_t, cudaMaxFixedValueBytes> bytes{};
};
static_assert(sizeof(CudaFixedValue) == cudaMaxFixedValueBytes && alignof(CudaFixedValue) == 8,
              "CUDA fixed-size value layout");
using CudaKernelValue = std::variant<CUdeviceptr, std::uint32_t, CudaFixedValue>;
static_assert(sizeof(CUdeviceptr) == sizeof(std::uint64_t), "CUDA U64 argument width");
inline void* kernelParameter(CudaKernelValue& value) {
    return std::visit([](auto& item) -> void* {
        if constexpr (std::is_same_v<std::decay_t<decltype(item)>, CudaFixedValue>) return item.bytes.data();
        else return &item;
    }, value);
}
// Argument snapshot retained until the submission that uses it completes.
// Under quarantine the snapshot is abandoned for the life of the process rather
// than released, because the device may still read it.
class CudaKernelParameters final {
public:
    CudaKernelParameters(const CudaKernelParameters&) = delete;
    CudaKernelParameters& operator=(const CudaKernelParameters&) = delete;
    static std::shared_ptr<CudaKernelParameters> create(std::shared_ptr<CudaOwner> owner,
        std::vector<CudaKernelValue> values);
    void** data() noexcept { return pointers_.empty() ? nullptr : pointers_.data(); }
private:
    CudaKernelParameters(std::shared_ptr<CudaOwner> owner, std::vector<CudaKernelValue> values);
    static void retire(CudaKernelParameters* parameters) noexcept;
    std::shared_ptr<CudaOwner> owner_;
    std::vector<CudaKernelValue> values_;
    std::vector<void*> pointers_;
    CudaKernelParameters* abandonedNext_{nullptr};
};
// Fixed-size values travel as exact by-value bytes in `valueBytes` (empty for
// every other kind); `valueLayout` is an opaque tag the caller binds into its
// own identities and that the queue never interprets.
struct CudaBinding {
    std::shared_ptr<CudaBuffer> buffer;
    std::size_t offset{0}, bytes{0};
    ArgumentKind kind{ArgumentKind::Buffer};
    std::uint64_t value{0};
    std::vector<std::uint8_t> valueBytes{};
    std::string valueLayout{};
};
struct CudaLaunchShape {
    std::array<unsigned, 3> grid{}, block{};
    unsigned sharedBytes{0};
};

class CudaQueue final {
public:
    static std::unique_ptr<CudaQueue> create(std::shared_ptr<CudaOwner> owner,
        std::uint64_t session, std::uint64_t epoch);
    static bool contextIdle(const std::shared_ptr<CudaOwner>& owner);
    ~CudaQueue();
    CudaQueue(const CudaQueue&) = delete;
    CudaQueue& operator=(const CudaQueue&) = delete;
    void fill(const std::shared_ptr<CudaBuffer>& buffer, std::size_t offset,
        std::size_t count, std::uint8_t value, std::uint64_t session, std::uint64_t epoch);
    void copy(const std::shared_ptr<CudaBuffer>& source, std::size_t sourceOffset,
        const std::shared_ptr<CudaBuffer>& target, std::size_t targetOffset,
        std::size_t count, std::uint64_t session, std::uint64_t epoch);
    void upload(const std::shared_ptr<CudaBuffer>& target, std::size_t offset,
        const std::vector<std::uint8_t>& bytes, std::uint64_t session, std::uint64_t epoch);
    std::shared_ptr<CudaDownload> download(const std::shared_ptr<CudaBuffer>& source,
        std::size_t offset, std::size_t count, std::uint64_t session, std::uint64_t epoch);
    CudaCompletion poll(std::uint64_t session, std::uint64_t epoch);
    std::shared_ptr<CudaLaunchTicket> launch(const std::shared_ptr<CudaModule>& module, const CudaLaunchShape& shape,
        const std::vector<CudaBinding>& bindings, std::uint64_t session, std::uint64_t epoch,
        bool fixedValues = false);
    std::shared_ptr<CudaLaunchTicket> replay(const std::shared_ptr<CudaGraph>& graph,
        std::uint64_t session, std::uint64_t epoch);
    std::shared_ptr<CudaLaunchTicket> replay(const std::shared_ptr<CudaBoundedGraph>& graph,
        std::uint64_t session, std::uint64_t epoch);
    void cancel(std::uint64_t session, std::uint64_t epoch);
    bool close(std::uint64_t session, std::uint64_t epoch) noexcept;
private:
    enum class Operation { Fill, Copy, Upload, Download };
    struct Pending {
        std::vector<std::shared_ptr<CudaBuffer>> buffers;
        std::shared_ptr<CudaModule> module;
        std::shared_ptr<CudaKernelParameters> parameters;
        std::shared_ptr<CudaGraphWork> graph;
        std::shared_ptr<CudaLaunchTicket> launch;
        std::shared_ptr<CudaDownload> staging;
        bool download{false};
    };
    CudaQueue(std::shared_ptr<CudaOwner> owner, std::uint64_t session, std::uint64_t epoch)
        : owner_(std::move(owner)), session_(session), epoch_(epoch) {}
    std::shared_ptr<CudaDownload> enqueue(Operation operation,
        const std::shared_ptr<CudaBuffer>& source, std::size_t sourceOffset,
        const std::shared_ptr<CudaBuffer>& target, std::size_t targetOffset,
        std::size_t count, std::uint8_t value, const std::vector<std::uint8_t>* upload,
        std::uint64_t session, std::uint64_t epoch);
    void lifetime(std::uint64_t session, std::uint64_t epoch) const;
    struct PreparedKernel {
        std::vector<CudaKernelValue> values;
        std::vector<std::shared_ptr<CudaBuffer>> buffers;
    };
    static PreparedKernel prepareKernel(const std::shared_ptr<CudaOwner>& owner,
        const std::shared_ptr<CudaModule>& module, const CudaLaunchShape& shape,
        const std::vector<CudaBinding>& bindings, const CudaQueue* consumingQueue,
        bool fixedValues = false);
    friend class CudaGraph;
    std::shared_ptr<CudaOwner> owner_;
    const std::uint64_t session_, epoch_;
    CUstream stream_{nullptr};
    bool cancelled_{false};
    std::vector<Pending> pending_;
};
} // namespace GpuRuntime::Sealed
