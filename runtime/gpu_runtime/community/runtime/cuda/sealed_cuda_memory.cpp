#include "sealed_cuda_memory.h"
#include "sealed_cuda_context.h"
#include "sealed_cuda_graph.h"
#include <algorithm>
#include <cstring>
#include <mutex>
#include <limits>
#include <new>
#include <stdexcept>

namespace GpuRuntime::Sealed {
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
using Current = CudaCurrent;
}

CudaKernelParameters::CudaKernelParameters(std::shared_ptr<CudaOwner> owner, std::vector<CudaKernelValue> values)
    : owner_(std::move(owner)), values_(std::move(values)) {
    pointers_.reserve(values_.size());
    for (auto& value : values_) pointers_.push_back(kernelParameter(value));
}

std::shared_ptr<CudaKernelParameters> CudaKernelParameters::create(std::shared_ptr<CudaOwner> owner,
    std::vector<CudaKernelValue> values) {
    require(bool(owner), "missing CUDA parameter owner");
    return {new CudaKernelParameters(std::move(owner), std::move(values)), &CudaKernelParameters::retire};
}

void CudaKernelParameters::retire(CudaKernelParameters* parameters) noexcept {
    if (!parameters->owner_->quarantined()) { delete parameters; return; }
    // Intrusive, process-lifetime ownership: no allocation or driver call in this
    // failure path, and no static destructor can free the uncertain snapshot.
    static std::mutex mutex;
    static CudaKernelParameters* abandoned = nullptr;
    std::lock_guard<std::mutex> lock(mutex);
    parameters->abandonedNext_ = abandoned;
    abandoned = parameters;
}

bool CudaBuffer::extents(const std::shared_ptr<CudaOwner>& owner,
    const std::vector<std::shared_ptr<CudaBuffer>>& buffers,
    std::uint64_t session, std::uint64_t epoch, std::vector<CudaAllocationExtent>& extents) {
    if (!owner || !extents.empty()) return false;
    std::lock_guard<std::mutex> lock(owner->mutex_);
    if (owner->quarantined() || owner->session_ != session || owner->epoch_ != epoch ||
        owner->pendingOperations_ != 0) return false;
    extents.reserve(buffers.size());
    for (const auto& buffer : buffers) {
        if (!buffer || buffer->owner_ != owner || !buffer->pointer_ || !buffer->allocationId_ ||
            !buffer->size_ || buffer->pendingUses_ != 0 || buffer->activeQueue_ ||
            buffer->size_ > std::numeric_limits<std::uint64_t>::max() - buffer->pointer_) return false;
        extents.push_back({buffer->pointer_, buffer->pointer_ + buffer->size_, buffer->allocationId_});
    }
    return true;
}

std::shared_ptr<CudaBuffer> CudaBuffer::allocate(std::shared_ptr<CudaOwner> owner,
    std::size_t bytes, std::uint64_t session, std::uint64_t epoch, LiveWorkspaceBudget* workspace) {
    require(bool(owner) && bytes != 0, "invalid CUDA allocation request");
    auto buffer = std::shared_ptr<CudaBuffer>(new CudaBuffer(owner, bytes));
    {
        std::lock_guard<std::mutex> lock(owner->mutex_);
        require(!owner->quarantined() && session == owner->session_ && epoch == owner->epoch_,
                "CUDA allocation lifetime refusal");
        require(owner->nextAllocation_ != std::numeric_limits<std::uint64_t>::max(), "CUDA allocation identity overflow");
        buffer->allocationId_ = owner->nextAllocation_++;
        Current current(owner->context_, *owner->quarantined_);
        if (workspace) {
            std::size_t total = 0;
            current.check(cuMemGetInfo(&workspace->liveFree, &total), "CUDA workspace memory query failed");
            require(workspace->liveFree <= total, "invalid device memory telemetry");
            workspace->admitted = liveWorkspaceBudget(
                workspace->liveFree, workspace->heldReserve, workspace->fractionPpm);
            if (bytes > workspace->admitted) {
                current.close();
                throw std::bad_alloc();
            }
        }
        CUdeviceptr pointer = 0;
        const auto allocated = cuMemAlloc(&pointer, bytes);
        if (workspace && allocated == CUDA_ERROR_OUT_OF_MEMORY) {
            current.close();
            throw std::bad_alloc();
        }
        current.check(allocated, "CUDA allocation failed");
        buffer->pointer_ = pointer;
        if (workspace) {
            std::size_t remaining = 0, total = 0;
            const auto checked = cuMemGetInfo(&remaining, &total);
            if (checked != CUDA_SUCCESS || remaining > total || remaining < workspace->heldReserve) {
                current.check(cuMemFree(pointer), "CUDA workspace rollback failed");
                buffer->pointer_ = 0;
                current.check(checked, "CUDA workspace reserve query failed");
                require(remaining <= total, "invalid device memory telemetry");
                current.close();
                throw std::bad_alloc();
            }
        }
        require(buffer->pointer_ != 0 && bytes <= std::numeric_limits<CUdeviceptr>::max() - buffer->pointer_,
                "CUDA allocation address overflow");
        current.close();
    }
    return buffer;
}

bool CudaBuffer::release(std::uint64_t session, std::uint64_t epoch) noexcept {
    try {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        if (!pointer_ || owner_->quarantined() || pendingUses_ != 0 ||
            session != owner_->session_ || epoch != owner_->epoch_) return false;
        Current current(owner_->context_, *owner_->quarantined_);
        current.check(cuMemFree(pointer_), "CUDA buffer release failed");
        pointer_ = 0;
        current.close();
        return true;
    } catch (...) { return false; }
}

CudaBuffer::~CudaBuffer() {
    if (pointer_ && !release(owner_->session_, owner_->epoch_)) owner_->quarantine();
}

std::vector<std::uint8_t> CudaLaunchTicket::terminalBytes() const {
    require(status() == CudaCompletion::Complete && terminal_, "terminal snapshot is not complete");
    return terminal_->read();
}

CudaDownload::~CudaDownload() {
    if (staging_ && !release()) owner_->quarantine();
}

bool CudaDownload::release() noexcept {
    try {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        if (pending_ || owner_->quarantined() || state_.load() == 3) return false;
        owner_->pinnedStaging_.returnCheckout(staging_);
        state_ = 3;
        return true;
    } catch (...) { owner_->quarantine(); return false; }
}

std::vector<std::uint8_t> CudaDownload::read() const {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    require(ready() && !owner_->quarantined(), "CUDA download is not ready");
    if (!size_) return {};
    require(staging_ != nullptr, "CUDA download staging is absent");
    const auto* bytes = static_cast<const std::uint8_t*>(stagingAddress());
    return {bytes, bytes + size_};
}

std::unique_ptr<CudaQueue> CudaQueue::create(std::shared_ptr<CudaOwner> owner,
    std::uint64_t session, std::uint64_t epoch) {
    require(bool(owner), "missing CUDA queue owner");
    auto queue = std::unique_ptr<CudaQueue>(new CudaQueue(owner, session, epoch));
    {
        std::lock_guard<std::mutex> lock(owner->mutex_);
        require(!owner->quarantined() && session == owner->session_ && epoch == owner->epoch_,
                "CUDA queue lifetime refusal");
        Current current(owner->context_, *owner->quarantined_);
        current.check(cuStreamCreate(&queue->stream_, CU_STREAM_NON_BLOCKING), "CUDA stream creation failed");
        current.close();
    }
    return queue;
}

bool CudaQueue::contextIdle(const std::shared_ptr<CudaOwner>& owner) {
    std::lock_guard<std::mutex> lock(owner->mutex_);
    return !owner->quarantined() && owner->pendingOperations_ == 0;
}

void CudaQueue::lifetime(std::uint64_t session, std::uint64_t epoch) const {
    require(session == session_ && epoch == epoch_, "CUDA queue stale lifetime");
}

std::shared_ptr<CudaDownload> CudaQueue::enqueue(Operation operation,
    const std::shared_ptr<CudaBuffer>& source, std::size_t sourceOffset,
    const std::shared_ptr<CudaBuffer>& target, std::size_t targetOffset,
    std::size_t count, std::uint8_t value, const std::vector<std::uint8_t>* upload,
    std::uint64_t session, std::uint64_t epoch) {
    Pending record; // Destruction must follow release of the owner mutex.
    {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        require(stream_ && !cancelled_ && !owner_->quarantined(), "CUDA queue refuses submission");
        const auto validate = [&](const std::shared_ptr<CudaBuffer>& buffer, std::size_t offset) {
            require(buffer && buffer->owner_.get() == owner_.get() && buffer->pointer_,
                    "CUDA buffer owner or release mismatch");
            require(offset <= buffer->size_ && count <= buffer->size_ - offset, "CUDA byte range exceeds allocation");
            require(!buffer->activeQueue_ || buffer->activeQueue_ == this, "CUDA buffer is pending on another queue");
            require(buffer->pendingUses_ != std::numeric_limits<std::size_t>::max(), "CUDA buffer use counter overflow");
        };
        if (operation == Operation::Copy || operation == Operation::Download) validate(source, sourceOffset);
        if (operation != Operation::Download) validate(target, targetOffset);
        if (operation == Operation::Copy && source == target && count) {
            const auto distance = sourceOffset > targetOffset ? sourceOffset - targetOffset : targetOffset - sourceOffset;
            require(distance >= count, "overlapping CUDA copy ranges");
        }
        if (operation == Operation::Upload)
            require(upload && upload->size() == count, "CUDA upload extent differs");
        record.download = operation == Operation::Download;
        if (operation == Operation::Upload || record.download)
            record.staging = std::shared_ptr<CudaDownload>(new CudaDownload(owner_, count));
        if (!count) {
            if (record.staging) record.staging->state_ = 1;
            return record.staging;
        }
        require(owner_->pendingOperations_ != std::numeric_limits<std::size_t>::max() &&
                pending_.size() < pending_.max_size(), "CUDA operation counter overflow");
        pending_.reserve(pending_.size() + 1);
        record.buffers.push_back(source ? source : target);
        if (target && target != record.buffers[0]) record.buffers.push_back(target);
        Current current(owner_->context_, *owner_->quarantined_);
        if (record.staging) {
            record.staging->staging_ = owner_->acquireStaging(count, current);
            if (upload) std::memcpy(record.staging->stagingAddress(), upload->data(), count);
        }
        // Retain operands before any async call: a failing submission may report
        // an earlier asynchronous error, so success cannot be assumed either way.
        pending_.push_back(record);
        ++owner_->pendingOperations_;
        for (const auto& buffer : record.buffers) if (buffer) {
            ++buffer->pendingUses_; buffer->activeQueue_ = this;
        }
        if (record.staging) record.staging->pending_ = true;
        CUresult result = CUDA_SUCCESS;
        switch (operation) {
        case Operation::Fill:
            result = cuMemsetD8Async(target->pointer_ + targetOffset, value, count, stream_); break;
        case Operation::Copy:
            result = cuMemcpyDtoDAsync(target->pointer_ + targetOffset, source->pointer_ + sourceOffset, count, stream_); break;
        case Operation::Upload:
            result = cuMemcpyHtoDAsync(target->pointer_ + targetOffset, record.staging->stagingAddress(), count, stream_); break;
        case Operation::Download:
            result = cuMemcpyDtoHAsync(record.staging->stagingAddress(), source->pointer_ + sourceOffset, count, stream_); break;
        }
        current.check(result, "CUDA asynchronous memory submission failed");
        current.close();
    }
    return record.staging;
}

void CudaQueue::fill(const std::shared_ptr<CudaBuffer>& buffer, std::size_t offset,
    std::size_t count, std::uint8_t value, std::uint64_t session, std::uint64_t epoch) {
    enqueue(Operation::Fill, {}, 0, buffer, offset, count, value, nullptr, session, epoch);
}
void CudaQueue::copy(const std::shared_ptr<CudaBuffer>& source, std::size_t sourceOffset,
    const std::shared_ptr<CudaBuffer>& target, std::size_t targetOffset,
    std::size_t count, std::uint64_t session, std::uint64_t epoch) {
    enqueue(Operation::Copy, source, sourceOffset, target, targetOffset, count, 0, nullptr, session, epoch);
}
void CudaQueue::upload(const std::shared_ptr<CudaBuffer>& target, std::size_t offset,
    const std::vector<std::uint8_t>& bytes, std::uint64_t session, std::uint64_t epoch) {
    enqueue(Operation::Upload, {}, 0, target, offset, bytes.size(), 0, &bytes, session, epoch);
}
std::shared_ptr<CudaDownload> CudaQueue::download(const std::shared_ptr<CudaBuffer>& source,
    std::size_t offset, std::size_t count, std::uint64_t session, std::uint64_t epoch) {
    return enqueue(Operation::Download, source, offset, {}, 0, count, 0, nullptr, session, epoch);
}

CudaQueue::PreparedKernel CudaQueue::prepareKernel(const std::shared_ptr<CudaOwner>& owner,
    const std::shared_ptr<CudaModule>& module, const CudaLaunchShape& shape,
    const std::vector<CudaBinding>& bindings, const CudaQueue* consumingQueue,
    bool fixedValues) {
    PreparedKernel record;
    auto& values = record.values;
    require(module && module->owner_ == owner && module->module_ && module->function_ &&
            module->abiBound_, "CUDA launch requires owned admitted ABI");
    require(bindings.size() == module->arguments_.size(), "CUDA argument count differs");
    std::uint64_t threads = 1;
    for (std::size_t i = 0; i < 3; ++i) {
        require(shape.grid[i] && shape.grid[i] <= static_cast<unsigned>(owner->launchLimits_[4+i]) &&
                shape.block[i] && shape.block[i] <= static_cast<unsigned>(owner->launchLimits_[1+i]),
                "CUDA launch dimension exceeds device limit");
        require(threads <= static_cast<unsigned>(owner->launchLimits_[0]) / shape.block[i],
                "CUDA block exceeds device thread limit");
        threads *= shape.block[i];
    }
    require(shape.sharedBytes <= static_cast<unsigned>(owner->launchLimits_[7]),
            "CUDA shared memory exceeds device limit");
    values.reserve(bindings.size());
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto& binding = bindings[i]; const auto& arg = module->arguments_[i];
        const auto& buffer = binding.buffer;
        require(binding.kind == arg.kind, "CUDA argument passing kind differs");
        // Legacy binary64 travels as scalar bits, while typed submissions carry exact bytes.
        const bool fixed = arg.kind != ArgumentKind::Buffer && arg.kind != ArgumentKind::U32 &&
                           arg.kind != ArgumentKind::U64 && (fixedValues || arg.kind != ArgumentKind::F64);
        require(fixedValues || !fixed, "CUDA fixed-size value argument needs a fixed-value submission");
        require(fixed || (binding.valueBytes.empty() && binding.valueLayout.empty()),
                "CUDA argument carries fixed-size value state");
        if (arg.kind != ArgumentKind::Buffer) {
            require(!buffer && binding.offset == 0 && binding.bytes == 0, "CUDA value argument carries buffer state");
            if (arg.kind == ArgumentKind::U32) {
                require(binding.value <= std::numeric_limits<std::uint32_t>::max(), "CUDA U32 value overflow");
                values.emplace_back(std::in_place_index<1>, static_cast<std::uint32_t>(binding.value));
            } else if (!fixed) {
                values.emplace_back(std::in_place_index<0>, static_cast<CUdeviceptr>(binding.value));
            } else {
                // Exact by-value bytes of the admitted width; no extent is inferred or padded.
                require(binding.value == 0 && arg.minimumBytes != 0 && arg.minimumBytes <= cudaMaxFixedValueBytes &&
                        arg.maximumBytes == arg.minimumBytes && arg.alignment == 8 &&
                        binding.valueBytes.size() == arg.minimumBytes,
                        "CUDA fixed-size value width differs");
                CudaFixedValue raw;
                std::copy(binding.valueBytes.begin(), binding.valueBytes.end(), raw.bytes.begin());
                values.emplace_back(std::in_place_index<2>, raw);
            }
            continue;
        }
        require(binding.value == 0, "CUDA buffer argument carries a scalar value");
        require(arg.memoryKind == 0, "CUDA launch binding requires device memory");
        if (!buffer) {
            require(!arg.required && !binding.offset && !binding.bytes, "missing required CUDA binding");
            values.emplace_back(std::in_place_index<0>, 0); continue;
        }
        require(buffer->owner_ == owner && buffer->pointer_, "CUDA launch buffer owner or release mismatch");
        require(binding.offset <= buffer->size_ && binding.bytes <= buffer->size_ - binding.offset &&
                binding.bytes >= arg.minimumBytes && (!arg.maximumBytes || binding.bytes <= arg.maximumBytes),
                "CUDA launch binding extent differs");
        require((buffer->pointer_ + binding.offset) % arg.alignment == 0, "CUDA launch binding alignment differs");
        require(!consumingQueue || !buffer->activeQueue_ || buffer->activeQueue_ == consumingQueue, "CUDA launch buffer pending on another queue");
        if (std::find(record.buffers.begin(), record.buffers.end(), buffer) == record.buffers.end()) {
            require(buffer->pendingUses_ != std::numeric_limits<std::size_t>::max(), "CUDA buffer use counter overflow");
            record.buffers.push_back(buffer);
        }
        values.emplace_back(std::in_place_index<0>, buffer->pointer_ + binding.offset);
    }
    const bool valid = module->maximumThreads_ > 0 && threads <= static_cast<unsigned>(module->maximumThreads_) &&
        module->staticSharedBytes_ >= 0 && static_cast<unsigned>(module->staticSharedBytes_) <=
        static_cast<unsigned>(owner->launchLimits_[7]) - shape.sharedBytes;
    require(valid, "CUDA launch exceeds function limit");
    return record;
}

std::shared_ptr<CudaLaunchTicket> CudaQueue::launch(const std::shared_ptr<CudaModule>& module, const CudaLaunchShape& shape,
    const std::vector<CudaBinding>& bindings, std::uint64_t session, std::uint64_t epoch, bool fixedValues) {
    Pending record;
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    lifetime(session, epoch);
    require(stream_ && !cancelled_ && !owner_->quarantined(), "CUDA queue refuses launch");
    auto prepared = prepareKernel(owner_, module, shape, bindings, this, fixedValues);
    record.buffers = std::move(prepared.buffers);
    record.parameters = CudaKernelParameters::create(owner_, std::move(prepared.values));
    require(owner_->pendingOperations_ != std::numeric_limits<std::size_t>::max() &&
            pending_.size() < pending_.max_size(), "CUDA operation counter overflow");
    pending_.reserve(pending_.size() + 1);
    record.launch = std::make_shared<CudaLaunchTicket>();
    Current launching(owner_->context_, *owner_->quarantined_);
    record.module = module;
    pending_.push_back(record);
    ++owner_->pendingOperations_;
    for (const auto& buffer : record.buffers) { ++buffer->pendingUses_; buffer->activeQueue_ = this; }
    launching.check(cuLaunchKernel(module->function_, shape.grid[0], shape.grid[1], shape.grid[2],
        shape.block[0], shape.block[1], shape.block[2], shape.sharedBytes, stream_,
        record.parameters->data(), nullptr), "CUDA kernel launch failed");
    launching.close();
    return record.launch;
}

CudaCompletion CudaQueue::poll(std::uint64_t session, std::uint64_t epoch) {
    std::vector<Pending> completed;
    CudaCompletion result = CudaCompletion::Pending;
    {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        require(stream_ != nullptr, "CUDA queue is closed");
        if (owner_->quarantined()) {
            for (const auto& operation : pending_)
                if (operation.launch) operation.launch->status_ = CudaCompletion::Failed;
            return CudaCompletion::Failed;
        }
        Current current(owner_->context_, *owner_->quarantined_);
        const auto queried = cuStreamQuery(stream_);
        if (queried == CUDA_ERROR_NOT_READY) { current.close(); return CudaCompletion::Pending; }
        current.check(queried, "CUDA stream query failed");
        current.close();
        for (auto& operation : pending_) {
            --owner_->pendingOperations_;
            if (operation.graph && --operation.graph->pendingUses_ == 0) operation.graph->activeQueue_ = nullptr;
            for (auto& buffer : operation.buffers) if (buffer) {
                if (--buffer->pendingUses_ == 0) buffer->activeQueue_ = nullptr;
            }
            if (operation.staging) {
                operation.staging->pending_ = false;
                operation.staging->state_ = operation.download && !cancelled_ ? 1 : 2;
            }
            if (operation.launch)
                operation.launch->status_ = cancelled_ ? CudaCompletion::Failed : CudaCompletion::Complete;
        }
        completed.swap(pending_);
        result = cancelled_ ? CudaCompletion::Failed : CudaCompletion::Complete;
    }
    return result;
}

void CudaQueue::cancel(std::uint64_t session, std::uint64_t epoch) {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    lifetime(session, epoch);
    require(stream_ != nullptr, "CUDA queue is closed");
    cancelled_ = true;
}

bool CudaQueue::close(std::uint64_t session, std::uint64_t epoch) noexcept {
    try {
        if (poll(session, epoch) == CudaCompletion::Pending) return false;
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        if (!pending_.empty() || owner_->quarantined() || !stream_) return false;
        Current current(owner_->context_, *owner_->quarantined_);
        current.check(cuStreamDestroy(stream_), "CUDA stream release failed");
        stream_ = nullptr;
        current.close();
        return true;
    } catch (...) { return false; }
}

CudaQueue::~CudaQueue() {
    if (stream_ && !close(session_, epoch_)) {
        owner_->quarantine();
        for (const auto& operation : pending_)
            if (operation.launch) operation.launch->status_ = CudaCompletion::Failed;
    }
}
} // namespace GpuRuntime::Sealed
