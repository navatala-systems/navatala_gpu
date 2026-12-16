// SPDX-License-Identifier: Apache-2.0
#include "sealed_hip_memory.h"
#include "sealed_hip_context.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

namespace GpuRuntime::Sealed {
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
using Current = HipCurrent;
hipDeviceptr_t device(std::uint64_t address) { return reinterpret_cast<hipDeviceptr_t>(static_cast<std::uintptr_t>(address)); }
}

HipKernelParameters::HipKernelParameters(std::shared_ptr<HipOwner> owner, std::vector<HipKernelValue> values)
    : owner_(std::move(owner)), values_(std::move(values)) {
    pointers_.reserve(values_.size());
    for (auto& value : values_) pointers_.push_back(kernelParameter(value));
}

std::shared_ptr<HipKernelParameters> HipKernelParameters::create(std::shared_ptr<HipOwner> owner,
    std::vector<HipKernelValue> values) {
    require(bool(owner), "missing HIP parameter owner");
    return {new HipKernelParameters(std::move(owner), std::move(values)), &HipKernelParameters::retire};
}

void HipKernelParameters::retire(HipKernelParameters* parameters) noexcept {
    if (!parameters->owner_->quarantined()) { delete parameters; return; }
    // Intrusive, process-lifetime retention: no allocation or vendor call in this
    // failure path, and no static destructor can free the uncertain snapshot.
    static std::mutex mutex;
    static HipKernelParameters* abandoned = nullptr;
    std::lock_guard<std::mutex> lock(mutex);
    parameters->abandonedNext_ = abandoned;
    abandoned = parameters;
}

std::shared_ptr<HipBuffer> HipBuffer::allocate(std::shared_ptr<HipOwner> owner,
    std::size_t bytes, std::uint64_t session, std::uint64_t epoch) {
    require(bool(owner) && bytes != 0, "invalid HIP allocation request");
    auto buffer = std::shared_ptr<HipBuffer>(new HipBuffer(owner, bytes));
    {
        std::lock_guard<std::mutex> lock(owner->mutex_);
        require(!owner->quarantined() && session == owner->session_ && epoch == owner->epoch_,
                "HIP allocation lifetime refusal");
        require(owner->nextAllocation_ != std::numeric_limits<std::uint64_t>::max(), "HIP allocation identity overflow");
        buffer->allocationId_ = owner->nextAllocation_++;
        Current current(owner->ordinal_, *owner->quarantined_);
        void* pointer = nullptr;
        const auto allocated = hipMalloc(&pointer, bytes);
        if (allocated == hipErrorOutOfMemory) {
            current.close();
            throw std::bad_alloc();
        }
        current.check(allocated, "HIP allocation failed");
        buffer->pointer_ = reinterpret_cast<std::uintptr_t>(pointer);
        require(buffer->pointer_ != 0 && bytes <= std::numeric_limits<std::uint64_t>::max() - buffer->pointer_,
                "HIP allocation address overflow");
        current.close();
    }
    return buffer;
}

bool HipBuffer::release(std::uint64_t session, std::uint64_t epoch) noexcept {
    try {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        if (!pointer_ || owner_->quarantined() || pendingUses_ != 0 ||
            session != owner_->session_ || epoch != owner_->epoch_) return false;
        Current current(owner_->ordinal_, *owner_->quarantined_);
        current.check(hipFree(device(pointer_)), "HIP buffer release failed");
        pointer_ = 0;
        current.close();
        return true;
    } catch (...) { return false; }
}

HipBuffer::~HipBuffer() {
    if (pointer_ && !release(owner_->session_, owner_->epoch_)) owner_->quarantine();
}

HipMarker::~HipMarker() {
    if (event_) owner_->quarantine();
}

HipDownload::~HipDownload() {
    if (staging_ && !release()) owner_->quarantine();
}

bool HipDownload::release() noexcept {
    try {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        if (pending_ || owner_->quarantined() || state_.load() == 3) return false;
        owner_->pinnedStaging_.returnCheckout(staging_);
        state_ = 3;
        return true;
    } catch (...) { owner_->quarantine(); return false; }
}

std::vector<std::uint8_t> HipDownload::read() const {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    require(ready() && !owner_->quarantined(), "HIP download is not ready");
    if (!size_) return {};
    if (inlineResult_) return {inlineBytes_.data(), inlineBytes_.data() + size_};
    require(staging_ != nullptr, "HIP download staging is absent");
    const auto* bytes = static_cast<const std::uint8_t*>(stagingAddress());
    return {bytes, bytes + size_};
}

std::unique_ptr<HipQueue> HipQueue::create(std::shared_ptr<HipOwner> owner,
    std::uint64_t session, std::uint64_t epoch) {
    require(bool(owner), "missing HIP queue owner");
    auto queue = std::unique_ptr<HipQueue>(new HipQueue(owner, session, epoch));
    {
        std::lock_guard<std::mutex> lock(owner->mutex_);
        require(!owner->quarantined() && session == owner->session_ && epoch == owner->epoch_,
                "HIP queue lifetime refusal");
        Current current(owner->ordinal_, *owner->quarantined_);
        current.check(hipStreamCreateWithFlags(&queue->stream_, hipStreamNonBlocking), "HIP stream creation failed");
        current.close();
    }
    return queue;
}

bool HipQueue::contextIdle(const std::shared_ptr<HipOwner>& owner) {
    std::lock_guard<std::mutex> lock(owner->mutex_);
    return !owner->quarantined() && owner->pendingOperations_ == 0;
}

void HipQueue::lifetime(std::uint64_t session, std::uint64_t epoch) const {
    require(session == session_ && epoch == epoch_, "HIP queue stale lifetime");
}

std::uint64_t HipQueue::reserveSequence() {
    require(nextSequence_ != std::numeric_limits<std::uint64_t>::max(), "HIP queue sequence overflow");
    return nextSequence_++;
}

void HipQueue::retirePrefix(std::size_t count, std::vector<Pending>& completed) {
    require(count <= pending_.size() && completed.empty(), "invalid HIP completion prefix");
    completed.reserve(count);
    for (std::size_t i = 0; i < count; ++i) completed.push_back(std::move(pending_[i]));
    pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(count));
    for (auto& operation : completed) {
        --owner_->pendingOperations_;
        if (operation.graph && --operation.graph->pendingUses_ == 0) operation.graph->activeQueue_ = nullptr;
        for (auto& buffer : operation.buffers) if (buffer) {
            if (--buffer->pendingUses_ == 0) buffer->activeQueue_ = nullptr;
        }
        if (operation.staging) {
            if (operation.graphReadback && !cancelled_) {
                std::memcpy(operation.staging->inlineBytes_.data(), operation.graphReadback,
                            operation.staging->size_);
            }
            operation.staging->pending_ = false;
            operation.staging->state_ = operation.download && !cancelled_ ? 1 : 2;
        }
        if (operation.launch)
            operation.launch->status_ = cancelled_ ? HipCompletion::Failed : HipCompletion::Complete;
        if (operation.marker)
            operation.marker->status_ = cancelled_ ? HipCompletion::Failed : HipCompletion::Complete;
    }
}

std::shared_ptr<HipDownload> HipQueue::enqueue(Operation operation,
    const std::shared_ptr<HipBuffer>& source, std::size_t sourceOffset,
    const std::shared_ptr<HipBuffer>& target, std::size_t targetOffset,
    std::size_t count, std::uint8_t value, const std::vector<std::uint8_t>* upload,
    std::uint64_t session, std::uint64_t epoch) {
    Pending record; // Destruction must follow release of the owner mutex.
    {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        require(stream_ && !cancelled_ && !owner_->quarantined(), "HIP queue refuses submission");
        const auto validate = [&](const std::shared_ptr<HipBuffer>& buffer, std::size_t offset) {
            require(buffer && buffer->owner_.get() == owner_.get() && buffer->pointer_,
                    "HIP buffer owner or release mismatch");
            require(offset <= buffer->size_ && count <= buffer->size_ - offset, "HIP byte range exceeds allocation");
            require(!buffer->activeQueue_ || buffer->activeQueue_ == this, "HIP buffer is pending on another queue");
            require(buffer->pendingUses_ != std::numeric_limits<std::size_t>::max(), "HIP buffer use counter overflow");
        };
        if (operation == Operation::Copy || operation == Operation::Download) validate(source, sourceOffset);
        if (operation != Operation::Download) validate(target, targetOffset);
        if (operation == Operation::Copy && source == target && count) {
            const auto distance = sourceOffset > targetOffset ? sourceOffset - targetOffset : targetOffset - sourceOffset;
            require(distance >= count, "overlapping HIP copy ranges");
        }
        if (operation == Operation::Upload)
            require(upload && upload->size() == count, "HIP upload extent differs");
        record.download = operation == Operation::Download;
        if (operation == Operation::Upload || record.download)
            record.staging = std::shared_ptr<HipDownload>(new HipDownload(owner_, count));
        if (!count) {
            if (record.staging) record.staging->state_ = 1;
            return record.staging;
        }
        require(owner_->pendingOperations_ != std::numeric_limits<std::size_t>::max() &&
                pending_.size() < pending_.max_size(), "HIP operation counter overflow");
        pending_.reserve(pending_.size() + 1);
        record.buffers.push_back(source ? source : target);
        if (target && target != record.buffers[0]) record.buffers.push_back(target);
        Current current(owner_->ordinal_, *owner_->quarantined_);
        if (record.staging) {
            record.staging->staging_ = owner_->acquireStaging(count, current);
            if (upload) std::memcpy(record.staging->stagingAddress(), upload->data(), count);
        }
        // Retain operands before any async call: a failing submission may report
        // an earlier asynchronous error, so success cannot be assumed either way.
        record.sequence = reserveSequence();
        pending_.push_back(record);
        ++owner_->pendingOperations_;
        for (const auto& buffer : record.buffers) if (buffer) {
            ++buffer->pendingUses_; buffer->activeQueue_ = this;
        }
        if (record.staging) record.staging->pending_ = true;
        hipError_t result = hipSuccess;
        switch (operation) {
        case Operation::Fill:
            result = hipMemsetD8Async(device(target->pointer_ + targetOffset), value, count, stream_); break;
        case Operation::Copy:
            result = hipMemcpyDtoDAsync(device(target->pointer_ + targetOffset), device(source->pointer_ + sourceOffset), count, stream_); break;
        case Operation::Upload:
            result = hipMemcpyHtoDAsync(device(target->pointer_ + targetOffset), record.staging->stagingAddress(), count, stream_); break;
        case Operation::Download:
            result = hipMemcpyDtoHAsync(record.staging->stagingAddress(), device(source->pointer_ + sourceOffset), count, stream_); break;
        }
        current.check(result, "HIP asynchronous memory submission failed");
        current.close();
    }
    return record.staging;
}

void HipQueue::fill(const std::shared_ptr<HipBuffer>& buffer, std::size_t offset,
    std::size_t count, std::uint8_t value, std::uint64_t session, std::uint64_t epoch) {
    enqueue(Operation::Fill, {}, 0, buffer, offset, count, value, nullptr, session, epoch);
}
void HipQueue::copy(const std::shared_ptr<HipBuffer>& source, std::size_t sourceOffset,
    const std::shared_ptr<HipBuffer>& target, std::size_t targetOffset,
    std::size_t count, std::uint64_t session, std::uint64_t epoch) {
    enqueue(Operation::Copy, source, sourceOffset, target, targetOffset, count, 0, nullptr, session, epoch);
}
void HipQueue::upload(const std::shared_ptr<HipBuffer>& target, std::size_t offset,
    const std::vector<std::uint8_t>& bytes, std::uint64_t session, std::uint64_t epoch) {
    enqueue(Operation::Upload, {}, 0, target, offset, bytes.size(), 0, &bytes, session, epoch);
}
std::shared_ptr<HipDownload> HipQueue::download(const std::shared_ptr<HipBuffer>& source,
    std::size_t offset, std::size_t count, std::uint64_t session, std::uint64_t epoch) {
    return enqueue(Operation::Download, source, offset, {}, 0, count, 0, nullptr, session, epoch);
}

HipQueue::PreparedKernel HipQueue::prepareKernel(const std::shared_ptr<HipOwner>& owner,
    const std::shared_ptr<HipModule>& module, const HipLaunchShape& shape,
    const std::vector<HipBinding>& bindings, const HipQueue* consumingQueue, bool v16) {
    PreparedKernel record;
    auto& values = record.values;
    require(module && module->owner_ == owner && module->module_ && module->function_ &&
            module->abiBound_, "HIP launch requires owned admitted ABI");
    require(bindings.size() == module->arguments_.size(), "HIP argument count differs");
    std::uint64_t threads = 1;
    for (std::size_t i = 0; i < 3; ++i) {
        require(shape.grid[i] && shape.grid[i] <= static_cast<unsigned>(owner->launchLimits_[4+i]) &&
                shape.block[i] && shape.block[i] <= static_cast<unsigned>(owner->launchLimits_[1+i]),
                "HIP launch dimension exceeds device limit");
        require(threads <= static_cast<unsigned>(owner->launchLimits_[0]) / shape.block[i],
                "HIP block exceeds device thread limit");
        threads *= shape.block[i];
    }
    require(shape.sharedBytes <= static_cast<unsigned>(owner->launchLimits_[7]),
            "HIP shared memory exceeds device limit");
    values.reserve(bindings.size());
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto& binding = bindings[i]; const auto& arg = module->arguments_[i];
        const auto& buffer = binding.buffer;
        require(binding.kind == arg.kind, "HIP argument passing kind differs");
        require(v16 || (arg.kind == ArgumentKind::Buffer || arg.kind == ArgumentKind::U32 ||
                        arg.kind == ArgumentKind::U64 || arg.kind == ArgumentKind::F64),
                "this HIP launch ABI refuses aggregate or unknown value kinds");
        if (arg.kind != ArgumentKind::Aggregate)
            require(binding.aggregateLayoutSha256.empty() && binding.aggregateBytes.empty(),
                    "HIP non-aggregate argument carries aggregate state");
        if (arg.kind != ArgumentKind::Buffer) {
            require(!buffer && binding.offset == 0 && binding.bytes == 0, "HIP value argument carries buffer state");
            if (arg.kind == ArgumentKind::U32) {
                require(binding.value <= std::numeric_limits<std::uint32_t>::max(), "HIP U32 value overflow");
                values.emplace_back(std::in_place_index<1>, static_cast<std::uint32_t>(binding.value));
            } else if (arg.kind == ArgumentKind::U64) {
                values.emplace_back(std::in_place_index<0>, binding.value);
            } else if (arg.kind == ArgumentKind::F64) {
                HipF64Value raw;
                for (std::size_t byte = 0; byte < raw.bytes.size(); ++byte)
                    raw.bytes[byte] = static_cast<std::uint8_t>(binding.value >> (8 * byte));
                values.emplace_back(std::in_place_index<2>, raw);
            } else {
                bool aggregateLayout = arg.minimumBytes == 112 || arg.minimumBytes == 288;
                require(arg.kind == ArgumentKind::Aggregate && binding.value == 0 && aggregateLayout &&
                        arg.maximumBytes == arg.minimumBytes && arg.alignment == 8 &&
                        binding.aggregateBytes.size() == arg.minimumBytes &&
                        !arg.aggregateLayoutSha256.empty() &&
                        binding.aggregateLayoutSha256 == arg.aggregateLayoutSha256,
                        "HIP aggregate width or layout differs");
                HipAggregateValue raw;
                std::copy(binding.aggregateBytes.begin(), binding.aggregateBytes.end(), raw.bytes.begin());
                values.emplace_back(std::in_place_index<3>, raw);
            }
            continue;
        }
        require(binding.value == 0, "HIP buffer argument carries a scalar value");
        require(arg.memoryKind == 0, "HIP launch binding requires device memory");
        if (!buffer) {
            require(!arg.required && !binding.offset && !binding.bytes, "missing required HIP binding");
            values.emplace_back(std::in_place_index<0>, 0); continue;
        }
        require(buffer->owner_ == owner && buffer->pointer_, "HIP launch buffer owner or release mismatch");
        require(binding.offset <= buffer->size_ && binding.bytes <= buffer->size_ - binding.offset &&
                binding.bytes >= arg.minimumBytes && (!arg.maximumBytes || binding.bytes <= arg.maximumBytes),
                "HIP launch binding extent differs");
        require((buffer->pointer_ + binding.offset) % arg.alignment == 0, "HIP launch binding alignment differs");
        require(!consumingQueue || !buffer->activeQueue_ || buffer->activeQueue_ == consumingQueue, "HIP launch buffer pending on another queue");
        if (std::find(record.buffers.begin(), record.buffers.end(), buffer) == record.buffers.end()) {
            require(buffer->pendingUses_ != std::numeric_limits<std::size_t>::max(), "HIP buffer use counter overflow");
            record.buffers.push_back(buffer);
        }
        values.emplace_back(std::in_place_index<0>, buffer->pointer_ + binding.offset);
    }
    const bool valid = module->maximumThreads_ > 0 && threads <= static_cast<unsigned>(module->maximumThreads_) &&
        module->staticSharedBytes_ >= 0 && static_cast<unsigned>(module->staticSharedBytes_) <=
        static_cast<unsigned>(owner->launchLimits_[7]) - shape.sharedBytes;
    require(valid, "HIP launch exceeds function limit");
    return record;
}

std::shared_ptr<HipLaunchTicket> HipQueue::launch(const std::shared_ptr<HipModule>& module, const HipLaunchShape& shape,
    const std::vector<HipBinding>& bindings, std::uint64_t session, std::uint64_t epoch) {
    return launchImpl(module, shape, bindings, session, epoch, false);
}

std::shared_ptr<HipLaunchTicket> HipQueue::launchV16(const std::shared_ptr<HipModule>& module, const HipLaunchShape& shape,
    const std::vector<HipBinding>& bindings, std::uint64_t session, std::uint64_t epoch) {
    return launchImpl(module, shape, bindings, session, epoch, true);
}

std::shared_ptr<HipLaunchTicket> HipQueue::launchImpl(const std::shared_ptr<HipModule>& module, const HipLaunchShape& shape,
    const std::vector<HipBinding>& bindings, std::uint64_t session, std::uint64_t epoch, bool v16) {
    Pending record;
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    lifetime(session, epoch);
    require(stream_ && !cancelled_ && !owner_->quarantined(), "HIP queue refuses launch");
    auto prepared = prepareKernel(owner_, module, shape, bindings, this, v16);
    record.buffers = std::move(prepared.buffers);
    record.parameters = HipKernelParameters::create(owner_, std::move(prepared.values));
    require(owner_->pendingOperations_ != std::numeric_limits<std::size_t>::max() &&
            pending_.size() < pending_.max_size(), "HIP operation counter overflow");
    pending_.reserve(pending_.size() + 1);
    record.launch = std::make_shared<HipLaunchTicket>();
    Current launching(owner_->ordinal_, *owner_->quarantined_);
    record.module = module;
    record.sequence = reserveSequence();
    pending_.push_back(record);
    ++owner_->pendingOperations_;
    for (const auto& buffer : record.buffers) { ++buffer->pendingUses_; buffer->activeQueue_ = this; }
    launching.check(hipModuleLaunchKernel(module->function_, shape.grid[0], shape.grid[1], shape.grid[2],
        shape.block[0], shape.block[1], shape.block[2], shape.sharedBytes, stream_,
        record.parameters->data(), nullptr), "HIP kernel launch failed");
    launching.close();
    return record.launch;
}

HipCompletion HipQueue::poll(std::uint64_t session, std::uint64_t epoch) {
    std::vector<Pending> completed;
    HipCompletion result = HipCompletion::Pending;
    {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        require(stream_ != nullptr, "HIP queue is closed");
        if (owner_->quarantined()) {
            for (const auto& operation : pending_) {
                if (operation.launch) operation.launch->status_ = HipCompletion::Failed;
                if (operation.marker) operation.marker->status_ = HipCompletion::Failed;
            }
            return HipCompletion::Failed;
        }
        Current current(owner_->ordinal_, *owner_->quarantined_);
        const auto queried = hipStreamQuery(stream_);
        if (queried == hipErrorNotReady) { current.close(); return HipCompletion::Pending; }
        current.check(queried, "HIP stream query failed");
        current.close();
        retirePrefix(pending_.size(), completed);
        result = cancelled_ ? HipCompletion::Failed : HipCompletion::Complete;
    }
    return result;
}

std::shared_ptr<HipMarker> HipQueue::recordMarker(std::uint64_t session, std::uint64_t epoch) {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    lifetime(session, epoch);
    require(stream_ && !cancelled_ && !owner_->quarantined(), "HIP queue refuses marker");
    require(!pending_.empty() && !pending_.back().marker,
            "HIP marker needs one preceding unmarked submission");
    require(owner_->pendingOperations_ != std::numeric_limits<std::size_t>::max() &&
            pending_.size() < pending_.max_size(), "HIP marker counter overflow");
    auto marker = std::shared_ptr<HipMarker>(new HipMarker(owner_, this));
    marker->precedingSequence_ = pending_.back().sequence;
    pending_.reserve(pending_.size() + 1);
    Pending record;
    record.sequence = reserveSequence();
    marker->sequence_ = record.sequence;
    record.marker = marker;
    Current current(owner_->ordinal_, *owner_->quarantined_);
    current.check(hipEventCreateWithFlags(&marker->event_, hipEventDisableTiming), "HIP marker creation failed");
    pending_.push_back(record);
    ++owner_->pendingOperations_;
    current.check(hipEventRecord(marker->event_, stream_), "HIP marker record failed");
    current.close();
    return marker;
}

HipCompletion HipQueue::queryMarker(const std::shared_ptr<HipMarker>& marker,
    std::uint64_t session, std::uint64_t epoch) {
    std::vector<Pending> completed;
    HipCompletion result = HipCompletion::Pending;
    {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        require(marker && marker->queue_ == this && marker->event_ && stream_ && !owner_->quarantined(),
                "HIP marker lifetime mismatch");
        if (marker->status() != HipCompletion::Pending) return marker->status();
        Current current(owner_->ordinal_, *owner_->quarantined_);
        const auto queried = hipEventQuery(marker->event_);
        if (queried == hipErrorNotReady) { current.close(); return HipCompletion::Pending; }
        current.check(queried, "HIP marker query failed");
        current.close();
        const auto it = std::find_if(pending_.begin(), pending_.end(), [&](const Pending& record) {
            return record.marker == marker && record.sequence == marker->sequence_;
        });
        if (it == pending_.end() || it == pending_.begin() ||
            (it - 1)->sequence != marker->precedingSequence_) {
            owner_->quarantine();
            throw std::runtime_error("HIP marker completion lost its queue prefix");
        }
        retirePrefix(static_cast<std::size_t>(it - pending_.begin()) + 1, completed);
        result = marker->status();
    }
    return result;
}

bool HipQueue::releaseMarker(const std::shared_ptr<HipMarker>& marker,
    std::uint64_t session, std::uint64_t epoch) noexcept {
    try {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        if (!marker || marker->queue_ != this || marker->status() == HipCompletion::Pending ||
            !marker->event_ || owner_->quarantined()) return false;
        Current current(owner_->ordinal_, *owner_->quarantined_);
        current.check(hipEventDestroy(marker->event_), "HIP marker release failed");
        marker->event_ = nullptr;
        current.close();
        return true;
    } catch (...) { return false; }
}

void HipQueue::cancel(std::uint64_t session, std::uint64_t epoch) {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    lifetime(session, epoch);
    require(stream_ != nullptr, "HIP queue is closed");
    cancelled_ = true;
}

bool HipQueue::close(std::uint64_t session, std::uint64_t epoch) noexcept {
    try {
        if (poll(session, epoch) == HipCompletion::Pending) return false;
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        if (!pending_.empty() || owner_->quarantined() || !stream_) return false;
        Current current(owner_->ordinal_, *owner_->quarantined_);
        current.check(hipStreamDestroy(stream_), "HIP stream release failed");
        stream_ = nullptr;
        current.close();
        return true;
    } catch (...) { return false; }
}

HipQueue::~HipQueue() {
    if (stream_ && !close(session_, epoch_)) {
        owner_->quarantine();
        for (const auto& operation : pending_) {
            if (operation.launch) operation.launch->status_ = HipCompletion::Failed;
            if (operation.marker) operation.marker->status_ = HipCompletion::Failed;
        }
    }
}
} // namespace GpuRuntime::Sealed
