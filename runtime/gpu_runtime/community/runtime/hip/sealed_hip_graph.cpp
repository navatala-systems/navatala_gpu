// SPDX-License-Identifier: Apache-2.0
#include "sealed_hip_graph.h"
#include "sealed_hip_context.h"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>

namespace GpuRuntime::Sealed {
namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
hipDeviceptr_t device(std::uint64_t address) { return reinterpret_cast<hipDeviceptr_t>(static_cast<std::uintptr_t>(address)); }
}
struct HipGraph::State {
    struct Node {
        hipKernelNodeParams kernel{};
        hipMemsetParams fill{};
        struct { std::uint64_t source, target, bytes; } copy{};
        std::shared_ptr<HipKernelParameters> parameters;
        bool empty{false};
    };
    std::vector<HipGraphValue> resources;
    std::vector<std::uint8_t> fills;
    std::vector<Node> nodes;
    std::string digest;
    std::uint64_t readbackAddress{0};
};
HipGraph::HipGraph(std::shared_ptr<HipOwner> owner, GraphPlan plan,
    std::map<std::string, std::shared_ptr<HipModule>> modules, std::uint64_t session, std::uint64_t epoch,
    bool v16)
    : owner_(std::move(owner)), plan_(std::move(plan)), modules_(std::move(modules)), session_(session), epoch_(epoch),
      v16_(v16) {}

void HipGraph::lifetime(std::uint64_t session, std::uint64_t epoch) const {
    require(session == session_ && epoch == epoch_ && session == owner_->session_ && epoch == owner_->epoch_ &&
            !owner_->quarantined(), "HIP graph lifetime or quarantine refusal");
}

std::unique_ptr<HipGraph::State> HipGraph::prepare(const std::vector<HipGraphValue>& values,
    const std::vector<std::uint8_t>& fills) const {
    auto state = std::make_unique<State>();
    state->resources = values;
    state->fills = fills;
    std::map<std::uint64_t, HipBinding> bound;
    std::vector<GraphValue> observed;
    for (const auto& value : values) {
        const auto& binding = value.binding;
        const auto& buffer = binding.buffer;
        require(bound.emplace(value.coordinate, binding).second, "duplicate HIP graph resource");
        require(v16_ || (binding.kind == ArgumentKind::Buffer || binding.kind == ArgumentKind::U32 ||
                         binding.kind == ArgumentKind::U64 || binding.kind == ArgumentKind::F64),
                "this HIP graph ABI refuses aggregate or unknown value kinds");
        if (binding.kind != ArgumentKind::Aggregate)
            require(binding.aggregateLayoutSha256.empty() && binding.aggregateBytes.empty(),
                    "HIP graph non-aggregate carries aggregate state");
        if (binding.kind != ArgumentKind::Buffer) {
            require(!buffer && !binding.offset && !binding.bytes, "HIP graph value carries buffer state");
            observed.push_back({value.coordinate, 0, 0, 0,
                binding.kind == ArgumentKind::Aggregate ? binding.aggregateBytes.size() :
                    binding.kind == ArgumentKind::U32 ? 4U : 8U,
                binding.kind, binding.value, binding.aggregateLayoutSha256, binding.aggregateBytes});
            continue;
        }
        require(binding.value == 0, "HIP graph buffer carries scalar payload");
        require(buffer && buffer->owner_ == owner_ && buffer->pointer_, "HIP graph buffer owner or release mismatch");
        require(binding.offset <= buffer->size_ && binding.bytes <= buffer->size_ - binding.offset,
                "HIP graph resource exceeds allocation");
        observed.push_back({value.coordinate, buffer->allocationId_, buffer->size_, binding.offset, binding.bytes});
    }
    state->digest = plan_.valuesDigest(observed, fills);
    if (const auto& view = plan_.readback()) {
        const auto& binding = bound.at(view->resource);
        const auto offset = binding.offset + view->offset;
        require(offset <= std::numeric_limits<std::uint64_t>::max() - binding.buffer->pointer_,
                "HIP graph readback address overflow");
        state->readbackAddress = binding.buffer->pointer_ + offset;
    }
    std::set<std::string> usedModules;
    state->nodes.resize(plan_.nodes().size());
    for (std::size_t i = 0; i < plan_.nodes().size(); ++i) {
        const auto& node = plan_.nodes()[i]; auto& prepared = state->nodes[i];
        std::vector<HipBinding> bindings;
        for (const auto& use : node.bindings) {
            if (!use.resource) { bindings.push_back({}); continue; }
            auto binding = bound.at(use.resource);
            if (binding.kind == ArgumentKind::Buffer) {
                binding.offset += use.offset; binding.bytes = use.bytes;
            }
            bindings.push_back(std::move(binding));
        }
        if (node.kind == GraphKind::Kernel) {
            const auto found = modules_.find(node.module);
            require(found != modules_.end(), "missing HIP graph module");
            const auto& module = found->second;
            require(module && module->imageId_ == node.module && module->authority_ == plan_.programsIdentity(),
                    "HIP graph module authority differs");
            for (const auto& argument : module->arguments_)
                require(argument.name != predicateArgumentName, "predicate-export kernel outside a bounded segment");
            auto kernel = HipQueue::prepareKernel(owner_, module, {node.grid, node.block, node.sharedBytes}, bindings, nullptr, v16_);
            prepared.parameters = HipKernelParameters::create(owner_, std::move(kernel.values));
            auto& p = prepared.kernel;
            p.func = module->function_;
            p.gridDim = dim3(node.grid[0], node.grid[1], node.grid[2]);
            p.blockDim = dim3(node.block[0], node.block[1], node.block[2]);
            p.sharedMemBytes = node.sharedBytes;
            p.kernelParams = prepared.parameters->data();
            p.extra = nullptr;
            usedModules.insert(node.module);
        } else {
            prepared.empty = bindings[0].bytes == 0;
            const auto address = [](const HipBinding& binding) { return binding.buffer->pointer_ + binding.offset; };
            if (node.kind == GraphKind::Fill) {
                prepared.fill.dst = device(address(bindings[0])); prepared.fill.value = fills[i];
                prepared.fill.elementSize = 1; prepared.fill.width = bindings[0].bytes; prepared.fill.height = 1;
                prepared.fill.pitch = 0;
            } else {
                prepared.copy = {address(bindings[0]), address(bindings[1]), bindings[0].bytes};
            }
        }
    }
    require(usedModules.size() == modules_.size(), "unused HIP graph module");
    return state;
}

std::shared_ptr<HipGraph> HipGraph::create(std::shared_ptr<HipOwner> owner, GraphPlan plan,
    std::map<std::string, std::shared_ptr<HipModule>> modules,
    const std::vector<HipGraphValue>& values, const std::vector<std::uint8_t>& fills,
    std::uint64_t session, std::uint64_t epoch) {
    return createImpl(std::move(owner), std::move(plan), std::move(modules), values, fills, session, epoch, false);
}

std::shared_ptr<HipGraph> HipGraph::createV16(std::shared_ptr<HipOwner> owner, GraphPlan plan,
    std::map<std::string, std::shared_ptr<HipModule>> modules,
    const std::vector<HipGraphValue>& values, const std::vector<std::uint8_t>& fills,
    std::uint64_t session, std::uint64_t epoch) {
    return createImpl(std::move(owner), std::move(plan), std::move(modules), values, fills, session, epoch, true);
}

std::shared_ptr<HipGraph> HipGraph::createImpl(std::shared_ptr<HipOwner> owner, GraphPlan plan,
    std::map<std::string, std::shared_ptr<HipModule>> modules,
    const std::vector<HipGraphValue>& values, const std::vector<std::uint8_t>& fills,
    std::uint64_t session, std::uint64_t epoch, bool v16) {
    require(bool(owner), "missing HIP graph owner");
    auto result = std::shared_ptr<HipGraph>(new HipGraph(std::move(owner), std::move(plan), std::move(modules), session, epoch, v16));
    {
        std::lock_guard<std::mutex> lock(result->owner_->mutex_);
        result->lifetime(session, epoch);
        require(result->owner_->identity().architecture == result->plan_.architecture(), "HIP graph target architecture differs");
        result->state_ = result->prepare(values, fills);
        HipCurrent current(result->owner_->ordinal_, *result->owner_->quarantined_);
        result->materialize(current);
        current.close();
    }
    return result;
}

void HipGraph::materialize(HipCurrent& current) {
    nodes_.resize(plan_.nodes().size());
    current.check(hipGraphCreate(&graph_, 0), "HIP graph creation failed");
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        const auto& node = plan_.nodes()[i]; const auto& p = state_->nodes[i];
        std::vector<hipGraphNode_t> dependencies;
        for (const auto predecessor : node.predecessors) dependencies.push_back(nodes_[predecessor]);
        const auto deps = dependencies.empty() ? nullptr : dependencies.data();
        hipError_t added;
        if (p.empty) added = hipGraphAddEmptyNode(&nodes_[i], graph_, deps, dependencies.size());
        else if (node.kind == GraphKind::Kernel)
            added = hipGraphAddKernelNode(&nodes_[i], graph_, deps, dependencies.size(), &p.kernel);
        else if (node.kind == GraphKind::Fill)
            added = hipGraphAddMemsetNode(&nodes_[i], graph_, deps, dependencies.size(), &p.fill);
        else added = hipGraphAddMemcpyNode1D(&nodes_[i], graph_, deps, dependencies.size(),
            device(p.copy.target), device(p.copy.source), p.copy.bytes, hipMemcpyDeviceToDevice);
        current.check(added, "HIP graph node creation failed");
    }
    if (const auto& view = plan_.readback()) {
        std::vector<bool> hasSuccessor(nodes_.size());
        for (const auto& node : plan_.nodes())
            for (const auto predecessor : node.predecessors) hasSuccessor[predecessor] = true;
        std::vector<hipGraphNode_t> leaves;
        for (std::size_t i = 0; i < nodes_.size(); ++i)
            if (!hasSuccessor[i]) leaves.push_back(nodes_[i]);
        readbackStaging_ = owner_->acquireStaging(view->bytes, current);
        hipGraphNode_t terminal{};
        current.check(hipGraphAddMemcpyNode1D(&terminal, graph_, leaves.data(), leaves.size(),
            PinnedHostStaging::address(readbackStaging_), device(state_->readbackAddress), view->bytes, hipMemcpyDeviceToHost),
            "HIP graph readback node creation failed");
    }
    current.check(hipGraphInstantiate(&executable_, graph_, nullptr, nullptr, 0), "HIP graph instantiation failed");
}

void HipGraph::updateLocked(HipCurrent& current, const State& replacement) {
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        const auto& p = replacement.nodes[i];
        if (p.empty) continue;
        hipError_t updated;
        if (plan_.nodes()[i].kind == GraphKind::Kernel)
            updated = hipGraphExecKernelNodeSetParams(executable_, nodes_[i], &p.kernel);
        else if (plan_.nodes()[i].kind == GraphKind::Fill)
            updated = hipGraphExecMemsetNodeSetParams(executable_, nodes_[i], &p.fill);
        else updated = hipGraphExecMemcpyNodeSetParams1D(executable_, nodes_[i], device(p.copy.target),
            device(p.copy.source), p.copy.bytes, hipMemcpyDeviceToDevice);
        current.check(updated, "HIP graph parameter update failed");
    }
}

void HipGraph::update(const std::vector<HipGraphValue>& values, const std::vector<std::uint8_t>& fills,
    std::uint64_t session, std::uint64_t epoch) {
    std::unique_ptr<State> replacement;
    {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        require(executable_ && !pendingUses_ && !hasReadback(), "HIP graph update while closed, pending or fixed");
        replacement = prepare(values, fills);
        if (replacement->digest == state_->digest) return;
        HipCurrent current(owner_->ordinal_, *owner_->quarantined_);
        updateLocked(current, *replacement);
        current.close();
        replacement.swap(state_);
    }
}

std::string HipGraph::valuesIdentity() const {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    require(state_ && executable_ && !owner_->quarantined(), "HIP graph identity unavailable");
    return state_->digest;
}

std::shared_ptr<HipLaunchTicket> HipQueue::replay(const std::shared_ptr<HipGraph>& graph,
    std::uint64_t session, std::uint64_t epoch, std::shared_ptr<HipDownload>* readback) {
    Pending record;
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    lifetime(session, epoch);
    require(stream_ && !cancelled_ && !owner_->quarantined(), "HIP queue refuses replay");
    require(graph && graph->owner_ == owner_ && graph->executable_ && graph->state_, "HIP graph owner or release mismatch");
    graph->lifetime(session, epoch);
    require(!graph->activeQueue_ || graph->activeQueue_ == this, "HIP graph pending on another queue");
    require(graph->hasReadback() == bool(readback), "HIP graph readback receipt mismatch");
    require(!readback || (!graph->pendingUses_ && graph->readbackStaging_), "HIP graph readback staging is busy");
    for (const auto& value : graph->state_->resources) {
        if (value.binding.kind != ArgumentKind::Buffer) continue;
        const auto& buffer = value.binding.buffer;
        require(buffer->pointer_ && (!buffer->activeQueue_ || buffer->activeQueue_ == this), "HIP graph buffer released or pending elsewhere");
        if (std::find(record.buffers.begin(), record.buffers.end(), buffer) == record.buffers.end()) {
            require(buffer->pendingUses_ != std::numeric_limits<std::size_t>::max(), "HIP graph buffer counter overflow");
            record.buffers.push_back(buffer);
        }
    }
    require(owner_->pendingOperations_ != std::numeric_limits<std::size_t>::max() &&
            graph->pendingUses_ != std::numeric_limits<std::size_t>::max() && pending_.size() < pending_.max_size(),
            "HIP graph pending counter overflow");
    record.graph = graph; record.launch = std::make_shared<HipLaunchTicket>();
    record.launch->graphTopology_ = graph->plan_.identity();
    record.launch->graphValues_ = graph->state_->digest;
    if (readback) {
        static_assert(GraphPlan::maxReadbackBytes == HipDownload::maxInlineBytes);
        record.staging = std::shared_ptr<HipDownload>(new HipDownload(owner_, graph->plan_.readback()->bytes));
        record.staging->inlineResult_ = true;
        record.download = true;
        record.graphReadback = PinnedHostStaging::address(graph->readbackStaging_);
    }
    pending_.reserve(pending_.size() + 1);
    HipCurrent current(owner_->ordinal_, *owner_->quarantined_);
    record.sequence = reserveSequence();
    pending_.push_back(record); ++owner_->pendingOperations_; ++graph->pendingUses_; graph->activeQueue_ = this;
    if (readback) record.staging->pending_ = true;
    for (const auto& buffer : record.buffers) { ++buffer->pendingUses_; buffer->activeQueue_ = this; }
    current.check(hipGraphLaunch(graph->executable_, stream_), "HIP graph replay failed");
    current.close();
    if (readback) *readback = record.staging;
    return record.launch;
}

bool HipGraph::close(std::uint64_t session, std::uint64_t epoch) noexcept {
    std::unique_ptr<State> released;
    std::map<std::string, std::shared_ptr<HipModule>> modules;
    try {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        if (pendingUses_ || weak_from_this().use_count() > 1 ||
            (!graph_ && !executable_ && !state_ && !readbackStaging_)) return false;
        if (graph_ || executable_) {
            HipCurrent current(owner_->ordinal_, *owner_->quarantined_);
            if (executable_) { current.check(hipGraphExecDestroy(executable_), "HIP executable graph release failed"); executable_ = nullptr; }
            if (graph_) { current.check(hipGraphDestroy(graph_), "HIP graph release failed"); graph_ = nullptr; }
            current.close();
        }
        owner_->pinnedStaging_.returnCheckout(readbackStaging_);
        released.swap(state_); modules.swap(modules_);
        return true;
    } catch (...) { return false; }
}
HipGraph::~HipGraph() {
    if ((graph_ || executable_ || state_ || readbackStaging_) && !close(session_, epoch_) && readbackStaging_)
        owner_->quarantine();
}
}
