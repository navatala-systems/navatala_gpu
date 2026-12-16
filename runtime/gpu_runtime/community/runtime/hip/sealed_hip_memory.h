// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sealed_hip_loader.h"
#include <array>
#include <type_traits>
#include <variant>
#include <vector>

namespace GpuRuntime::Sealed {
class HipQueue;
class HipGraph;
class HipCurrent;
class HipGraphWork {
public:
    virtual ~HipGraphWork() = default;
protected:
    std::size_t pendingUses_{0};
    const HipQueue* activeQueue_{nullptr};
    friend class HipQueue;
};

class HipBuffer final {
public:
    static std::shared_ptr<HipBuffer> allocate(std::shared_ptr<HipOwner> owner,
        std::size_t bytes, std::uint64_t session, std::uint64_t epoch);
    ~HipBuffer();
    HipBuffer(const HipBuffer&) = delete;
    HipBuffer& operator=(const HipBuffer&) = delete;
    std::size_t size() const noexcept { return size_; }
    bool release(std::uint64_t session, std::uint64_t epoch) noexcept;
private:
    HipBuffer(std::shared_ptr<HipOwner> owner, std::size_t bytes)
        : owner_(std::move(owner)), size_(bytes) {}
    std::shared_ptr<HipOwner> owner_;
    const std::size_t size_;
    std::uint64_t pointer_{0}; // device address; never exposed as a raw handle
    std::uint64_t allocationId_{0};
    std::size_t pendingUses_{0};
    const HipQueue* activeQueue_{nullptr};
    friend class HipQueue;
    friend class HipGraph;
};

class HipDownload final {
public:
    static constexpr std::size_t maxInlineBytes = 16;
    ~HipDownload();
    HipDownload(const HipDownload&) = delete;
    HipDownload& operator=(const HipDownload&) = delete;
    bool ready() const noexcept { return state_.load() == 1; }
    bool completed() const noexcept { return state_.load() != 0; }
    std::size_t size() const noexcept { return size_; }
    std::vector<std::uint8_t> read() const;
    bool release() noexcept;
private:
    HipDownload(std::shared_ptr<HipOwner> owner, std::size_t bytes)
        : owner_(std::move(owner)), size_(bytes) {}
    std::shared_ptr<HipOwner> owner_;
    std::size_t size_;
    PinnedHostStaging::Checkout staging_{nullptr};
    void* stagingAddress() const noexcept { return PinnedHostStaging::address(staging_); }
    std::array<std::uint8_t, maxInlineBytes> inlineBytes_{};
    bool inlineResult_{false};
    bool pending_{false};
    std::atomic<unsigned> state_{0}; // Pending, ready, failed.
    friend class HipQueue;
};

enum class HipCompletion { Pending, Complete, Failed };
class HipLaunchTicket final {
public:
    HipCompletion status() const noexcept { return status_.load(); }
    const std::string& graphTopology() const noexcept { return graphTopology_; }
    const std::string& graphValues() const noexcept { return graphValues_; }
private:
    std::atomic<HipCompletion> status_{HipCompletion::Pending};
    std::string graphTopology_, graphValues_;
    friend class HipQueue;
};
class HipMarker final {
public:
    ~HipMarker();
    HipCompletion status() const noexcept { return status_.load(); }
private:
    explicit HipMarker(std::shared_ptr<HipOwner> owner, const HipQueue* queue)
        : owner_(std::move(owner)), queue_(queue) {}
    std::shared_ptr<HipOwner> owner_;
    const HipQueue* queue_;
    hipEvent_t event_{nullptr};
    std::uint64_t sequence_{0}, precedingSequence_{0};
    std::atomic<HipCompletion> status_{HipCompletion::Pending};
    friend class HipQueue;
};
struct alignas(8) HipF64Value {
    std::array<std::uint8_t, 8> bytes{};
};
struct alignas(8) HipAggregateValue {
    std::array<std::uint8_t, 288> bytes{};
};
static_assert(sizeof(HipF64Value) == 8 && alignof(HipF64Value) == 8, "HIP F64 snapshot layout");
static_assert(sizeof(HipAggregateValue) == 288 && alignof(HipAggregateValue) == 8, "HIP aggregate snapshot layout");
using HipKernelValue = std::variant<std::uint64_t, std::uint32_t, HipF64Value, HipAggregateValue>;
static_assert(sizeof(hipDeviceptr_t) == sizeof(std::uint64_t), "HIP device pointer argument width");
inline void* kernelParameter(HipKernelValue& value) {
    return std::visit([](auto& item) -> void* {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, HipAggregateValue> || std::is_same_v<T, HipF64Value>)
            return item.bytes.data();
        else return &item;
    }, value);
}
// Addresses are fixed before dispatch. Quarantine abandons this entire owner,
// including the argument-pointer array, rather than retiring uncertain work.
class HipKernelParameters final {
public:
    HipKernelParameters(const HipKernelParameters&) = delete;
    HipKernelParameters& operator=(const HipKernelParameters&) = delete;
    static std::shared_ptr<HipKernelParameters> create(std::shared_ptr<HipOwner> owner,
        std::vector<HipKernelValue> values);
    void** data() noexcept { return pointers_.empty() ? nullptr : pointers_.data(); }
private:
    HipKernelParameters(std::shared_ptr<HipOwner> owner, std::vector<HipKernelValue> values);
    static void retire(HipKernelParameters* parameters) noexcept;
    std::shared_ptr<HipOwner> owner_;
    std::vector<HipKernelValue> values_;
    std::vector<void*> pointers_;
    HipKernelParameters* abandonedNext_{nullptr};
};
struct HipBinding {
    std::shared_ptr<HipBuffer> buffer;
    std::size_t offset{0}, bytes{0};
    ArgumentKind kind{ArgumentKind::Buffer};
    std::uint64_t value{0};
    std::string aggregateLayoutSha256{};
    std::vector<std::uint8_t> aggregateBytes{};
};
struct HipLaunchShape {
    std::array<unsigned, 3> grid{}, block{};
    unsigned sharedBytes{0};
};

class HipQueue final {
public:
    static std::unique_ptr<HipQueue> create(std::shared_ptr<HipOwner> owner,
        std::uint64_t session, std::uint64_t epoch);
    static bool contextIdle(const std::shared_ptr<HipOwner>& owner);
    ~HipQueue();
    HipQueue(const HipQueue&) = delete;
    HipQueue& operator=(const HipQueue&) = delete;
    void fill(const std::shared_ptr<HipBuffer>& buffer, std::size_t offset,
        std::size_t count, std::uint8_t value, std::uint64_t session, std::uint64_t epoch);
    void copy(const std::shared_ptr<HipBuffer>& source, std::size_t sourceOffset,
        const std::shared_ptr<HipBuffer>& target, std::size_t targetOffset,
        std::size_t count, std::uint64_t session, std::uint64_t epoch);
    void upload(const std::shared_ptr<HipBuffer>& target, std::size_t offset,
        const std::vector<std::uint8_t>& bytes, std::uint64_t session, std::uint64_t epoch);
    std::shared_ptr<HipDownload> download(const std::shared_ptr<HipBuffer>& source,
        std::size_t offset, std::size_t count, std::uint64_t session, std::uint64_t epoch);
    HipCompletion poll(std::uint64_t session, std::uint64_t epoch);
    std::shared_ptr<HipLaunchTicket> launch(const std::shared_ptr<HipModule>& module, const HipLaunchShape& shape,
        const std::vector<HipBinding>& bindings, std::uint64_t session, std::uint64_t epoch);
    std::shared_ptr<HipLaunchTicket> launchV16(const std::shared_ptr<HipModule>& module, const HipLaunchShape& shape,
        const std::vector<HipBinding>& bindings, std::uint64_t session, std::uint64_t epoch);
    std::shared_ptr<HipLaunchTicket> replay(const std::shared_ptr<HipGraph>& graph,
        std::uint64_t session, std::uint64_t epoch, std::shared_ptr<HipDownload>* readback = nullptr);
    std::shared_ptr<HipMarker> recordMarker(std::uint64_t session, std::uint64_t epoch);
    HipCompletion queryMarker(const std::shared_ptr<HipMarker>& marker,
        std::uint64_t session, std::uint64_t epoch);
    bool releaseMarker(const std::shared_ptr<HipMarker>& marker,
        std::uint64_t session, std::uint64_t epoch) noexcept;
    void cancel(std::uint64_t session, std::uint64_t epoch);
    bool close(std::uint64_t session, std::uint64_t epoch) noexcept;
private:
    enum class Operation { Fill, Copy, Upload, Download };
    struct Pending {
        std::uint64_t sequence{0};
        std::vector<std::shared_ptr<HipBuffer>> buffers;
        std::shared_ptr<HipModule> module;
        std::shared_ptr<HipGraphWork> graph;
        std::shared_ptr<HipLaunchTicket> launch;
        std::shared_ptr<HipDownload> staging;
        const void* graphReadback{nullptr};
        std::shared_ptr<HipKernelParameters> parameters;
        std::shared_ptr<HipMarker> marker;
        bool download{false};
    };
    HipQueue(std::shared_ptr<HipOwner> owner, std::uint64_t session, std::uint64_t epoch)
        : owner_(std::move(owner)), session_(session), epoch_(epoch) {}
    std::shared_ptr<HipDownload> enqueue(Operation operation,
        const std::shared_ptr<HipBuffer>& source, std::size_t sourceOffset,
        const std::shared_ptr<HipBuffer>& target, std::size_t targetOffset,
        std::size_t count, std::uint8_t value, const std::vector<std::uint8_t>* upload,
        std::uint64_t session, std::uint64_t epoch);
    void lifetime(std::uint64_t session, std::uint64_t epoch) const;
    std::shared_ptr<HipLaunchTicket> launchImpl(const std::shared_ptr<HipModule>& module, const HipLaunchShape& shape,
        const std::vector<HipBinding>& bindings, std::uint64_t session, std::uint64_t epoch, bool v16);
    struct PreparedKernel {
        std::vector<HipKernelValue> values;
        std::vector<std::shared_ptr<HipBuffer>> buffers;
    };
    static PreparedKernel prepareKernel(const std::shared_ptr<HipOwner>& owner,
        const std::shared_ptr<HipModule>& module, const HipLaunchShape& shape,
        const std::vector<HipBinding>& bindings, const HipQueue* consumingQueue, bool v16 = false);
    std::uint64_t reserveSequence(); // caller holds the owner lock
    void retirePrefix(std::size_t count, std::vector<Pending>& completed); // caller holds the owner lock
    friend class HipGraph;
    std::shared_ptr<HipOwner> owner_;
    const std::uint64_t session_, epoch_;
    hipStream_t stream_{nullptr};
    bool cancelled_{false};
    std::vector<Pending> pending_;
    std::uint64_t nextSequence_{1};
};
} // namespace GpuRuntime::Sealed
