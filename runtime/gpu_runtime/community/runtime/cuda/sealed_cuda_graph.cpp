#include "sealed_cuda_graph.h"
#include "sealed_cuda_context.h"
#include <algorithm>
#include <limits>
#include <set>
#include <type_traits>
#include <stdexcept>

namespace GpuRuntime::Sealed {
namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
// A plan whose value record can carry a layout tag and by-value bytes digests them;
// a plan without such fields never sees a fixed-size value.
template<class V, class = void> struct CarriesFixedValue : std::false_type {};
template<class V> struct CarriesFixedValue<V, std::void_t<decltype(V{0, 0, 0, 0, 0, ArgumentKind::Buffer, 0,
    std::declval<std::string>(), std::declval<std::vector<std::uint8_t>>()})>> : std::true_type {};
// Templated on the plan's value type so the branch the type cannot spell is discarded, not compiled.
template<class V> V observedFixedValue(std::uint64_t coordinate, const CudaBinding& binding) {
    if constexpr (CarriesFixedValue<V>::value) {
        if (!binding.valueLayout.empty())
            return {coordinate, 0, 0, 0, binding.valueBytes.size(), binding.kind, 0,
                    binding.valueLayout, binding.valueBytes};
        // Untagged by-value bytes are one scalar: little-endian payload, at most eight bytes.
        require(binding.valueBytes.size() <= 8, "CUDA graph untagged fixed-size value width");
        std::uint64_t scalar = 0;
        for (std::size_t i = binding.valueBytes.size(); i-- > 0;) scalar = scalar << 8 | binding.valueBytes[i];
        return {coordinate, 0, 0, 0, binding.valueBytes.size(), binding.kind, scalar, {}, {}};
    }
    else { (void)coordinate; (void)binding; throw std::runtime_error("CUDA graph plan has no fixed-size values"); }
}
}
struct CudaGraph::State {
    struct Node {
        CUDA_KERNEL_NODE_PARAMS kernel{};
        CUDA_MEMSET_NODE_PARAMS fill{};
        CUDA_MEMCPY3D copy{};
        std::shared_ptr<CudaKernelParameters> parameters;
        bool empty{false};
    };
    std::vector<CudaGraphValue> resources;
    std::vector<std::uint8_t> fills;
    std::vector<Node> nodes;
    std::string digest;
};
CudaGraph::CudaGraph(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
    std::map<std::string, std::shared_ptr<CudaModule>> modules, std::uint64_t session, std::uint64_t epoch,
    bool bodyOnly, bool fixedValues)
    : owner_(std::move(owner)), plan_(std::move(plan)), modules_(std::move(modules)), session_(session), epoch_(epoch),
      bodyOnly_(bodyOnly), fixedValues_(fixedValues) {}

void CudaGraph::lifetime(std::uint64_t session, std::uint64_t epoch) const {
    require(session == session_ && epoch == epoch_ && session == owner_->session_ && epoch == owner_->epoch_ &&
            !owner_->quarantined(), "CUDA graph lifetime or quarantine refusal");
}

std::unique_ptr<CudaGraph::State> CudaGraph::prepare(const std::vector<CudaGraphValue>& values,
    const std::vector<std::uint8_t>& fills) const {
    auto state = std::make_unique<State>();
    state->resources = values;
    state->fills = fills;
    std::map<std::uint64_t, CudaBinding> bound;
    std::vector<GraphValue> observed;
    for (const auto& value : values) {
        const auto& binding = value.binding;
        const auto& buffer = binding.buffer;
        require(bound.emplace(value.coordinate, binding).second, "duplicate CUDA graph resource");
        const bool fixed = binding.kind != ArgumentKind::Buffer && binding.kind != ArgumentKind::U32 &&
                           binding.kind != ArgumentKind::U64 && (fixedValues_ || binding.kind != ArgumentKind::F64);
        require(fixedValues_ || !fixed, "CUDA graph fixed-size value needs a fixed-value graph");
        require(fixed || (binding.valueBytes.empty() && binding.valueLayout.empty()),
                "CUDA graph value carries fixed-size value state");
        if (binding.kind != ArgumentKind::Buffer) {
            require(!buffer && !binding.offset && !binding.bytes, "CUDA graph value carries buffer state");
            if (fixed) {
                require(binding.value == 0 && !binding.valueBytes.empty() &&
                        binding.valueBytes.size() <= cudaMaxFixedValueBytes, "CUDA graph fixed-size value width");
                observed.push_back(observedFixedValue<GraphValue>(value.coordinate, binding));
            } else
                observed.push_back({value.coordinate, 0, 0, 0,
                    binding.kind == ArgumentKind::U32 ? 4U : 8U, binding.kind, binding.value});
            continue;
        }
        require(binding.value == 0, "CUDA graph buffer carries scalar payload");
        require(buffer && buffer->owner_ == owner_ && buffer->pointer_, "CUDA graph buffer owner or release mismatch");
        require(binding.offset <= buffer->size_ && binding.bytes <= buffer->size_ - binding.offset,
                "CUDA graph resource exceeds allocation");
        observed.push_back({value.coordinate, buffer->allocationId_, buffer->size_, binding.offset, binding.bytes});
    }
    state->digest = plan_.valuesDigest(observed, fills);
    std::set<std::string> usedModules;
    state->nodes.resize(plan_.nodes().size());
    for (std::size_t i = 0; i < plan_.nodes().size(); ++i) {
        const auto& node = plan_.nodes()[i]; auto& prepared = state->nodes[i];
        std::vector<CudaBinding> bindings;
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
            require(found != modules_.end(), "missing CUDA graph module");
            const auto& module = found->second;
            require(module && module->imageId_ == node.module && module->authority_ == plan_.programsIdentity(),
                    "CUDA graph module authority differs");
            auto kernel = CudaQueue::prepareKernel(owner_, module, {node.grid, node.block, node.sharedBytes}, bindings, nullptr,
                fixedValues_);
            prepared.parameters = CudaKernelParameters::create(owner_, std::move(kernel.values));
            auto& p = prepared.kernel;
            p.func = module->function_;
            p.gridDimX = node.grid[0]; p.gridDimY = node.grid[1]; p.gridDimZ = node.grid[2];
            p.blockDimX = node.block[0]; p.blockDimY = node.block[1]; p.blockDimZ = node.block[2];
            p.sharedMemBytes = node.sharedBytes;
            p.kernelParams = prepared.parameters->data();
            usedModules.insert(node.module);
        } else {
            prepared.empty = bindings[0].bytes == 0;
            const auto address = [](const CudaBinding& binding) { return binding.buffer->pointer_ + binding.offset; };
            if (node.kind == GraphKind::Fill) {
                prepared.fill.dst = address(bindings[0]); prepared.fill.value = fills[i];
                prepared.fill.elementSize = 1; prepared.fill.width = bindings[0].bytes; prepared.fill.height = 1;
            } else {
                auto& p = prepared.copy;
                p.srcMemoryType = CU_MEMORYTYPE_DEVICE; p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
                p.srcDevice = address(bindings[0]); p.dstDevice = address(bindings[1]);
                p.srcPitch = p.dstPitch = p.WidthInBytes = bindings[0].bytes;
                p.srcHeight = p.dstHeight = p.Height = p.Depth = 1;
            }
        }
    }
    require(usedModules.size() == modules_.size(), "unused CUDA graph module");
    return state;
}

std::shared_ptr<CudaGraph> CudaGraph::create(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
    std::map<std::string, std::shared_ptr<CudaModule>> modules,
    const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
    std::uint64_t session, std::uint64_t epoch, bool fixedValues) {
    return createImpl(std::move(owner), std::move(plan), std::move(modules), values, fills, session, epoch, false,
                      fixedValues);
}

std::shared_ptr<CudaGraph> CudaGraph::prepareBody(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
    std::map<std::string, std::shared_ptr<CudaModule>> modules,
    const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
    std::uint64_t session, std::uint64_t epoch) {
    return createImpl(std::move(owner), std::move(plan), std::move(modules), values, fills, session, epoch, true, false);
}

std::shared_ptr<CudaGraph> CudaGraph::createImpl(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
    std::map<std::string, std::shared_ptr<CudaModule>> modules,
    const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
    std::uint64_t session, std::uint64_t epoch, bool bodyOnly, bool fixedValues) {
    require(bool(owner), "missing CUDA graph owner");
    auto result = std::shared_ptr<CudaGraph>(new CudaGraph(std::move(owner), std::move(plan), std::move(modules), session, epoch, bodyOnly, fixedValues));
    {
        std::lock_guard<std::mutex> lock(result->owner_->mutex_);
        result->lifetime(session, epoch);
        require(result->plan_.architecture() == result->owner_->identity().architecture, "CUDA graph target architecture differs");
        result->state_ = result->prepare(values, fills);
        if (!bodyOnly) {
            CudaCurrent current(result->owner_->context_, *result->owner_->quarantined_);
            result->materialize(current);
            current.check(cuGraphInstantiate(&result->executable_, result->graph_, 0), "CUDA graph instantiation failed");
            current.close();
        }
    }
    return result;
}

void CudaGraph::materialize(CudaCurrent& current) {
    nodes_.resize(plan_.nodes().size());
    current.check(cuGraphCreate(&graph_, 0), "CUDA graph creation failed");
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        const auto& node = plan_.nodes()[i]; const auto& p = state_->nodes[i];
        std::vector<CUgraphNode> dependencies;
        for (const auto predecessor : node.predecessors) dependencies.push_back(nodes_[predecessor]);
        const auto deps = dependencies.empty() ? nullptr : dependencies.data();
        CUresult added;
        if (p.empty) added = cuGraphAddEmptyNode(&nodes_[i], graph_, deps, dependencies.size());
        else if (node.kind == GraphKind::Kernel)
            added = cuGraphAddKernelNode(&nodes_[i], graph_, deps, dependencies.size(), &p.kernel);
        else if (node.kind == GraphKind::Fill)
            added = cuGraphAddMemsetNode(&nodes_[i], graph_, deps, dependencies.size(), &p.fill, owner_->context_);
        else added = cuGraphAddMemcpyNode(&nodes_[i], graph_, deps, dependencies.size(), &p.copy, owner_->context_);
        current.check(added, "CUDA graph node creation failed");
    }
}

std::shared_ptr<CudaGraph> CudaGraph::prepareBodyLocked(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
    std::map<std::string, std::shared_ptr<CudaModule>> modules,
    const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
    std::uint64_t session, std::uint64_t epoch) {
    auto result = std::shared_ptr<CudaGraph>(new CudaGraph(std::move(owner), std::move(plan), std::move(modules), session, epoch, true, false));
    result->lifetime(session, epoch);
    require(result->plan_.architecture() == result->owner_->identity().architecture, "CUDA graph target architecture differs");
    result->state_ = result->prepare(values, fills);
    return result;
}

void CudaGraph::materializeBody(std::uint64_t session, std::uint64_t epoch) {
    std::unique_ptr<State> replacement;
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    lifetime(session, epoch);
    require(bodyOnly_ && state_ && !graph_ && !executable_, "CUDA body is closed or already materialized");
    replacement = prepare(state_->resources, state_->fills);
    replacement.swap(state_);
    CudaCurrent current(owner_->context_, *owner_->quarantined_);
    materialize(current);
    current.close();
}

void CudaGraph::update(const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
    std::uint64_t session, std::uint64_t epoch, bool fixedValues) {
    std::unique_ptr<State> replacement;
    {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        require(fixedValues == fixedValues_, "CUDA graph update surface differs from its creation");
        require(executable_ && !pendingUses_, "CUDA graph update while closed or pending");
        replacement = prepare(values, fills);
        if (replacement->digest == state_->digest) return;
        CudaCurrent current(owner_->context_, *owner_->quarantined_);
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            const auto& p = replacement->nodes[i];
            if (p.empty) continue;
            CUresult updated;
            if (plan_.nodes()[i].kind == GraphKind::Kernel)
                updated = cuGraphExecKernelNodeSetParams(executable_, nodes_[i], &p.kernel);
            else if (plan_.nodes()[i].kind == GraphKind::Fill)
                updated = cuGraphExecMemsetNodeSetParams(executable_, nodes_[i], &p.fill, owner_->context_);
            else updated = cuGraphExecMemcpyNodeSetParams(executable_, nodes_[i], &p.copy, owner_->context_);
            current.check(updated, "CUDA graph parameter update failed");
        }
        current.close();
        replacement.swap(state_);
    }
}

std::string CudaGraph::valuesIdentity() const {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    require(state_ && (bodyOnly_ || executable_) && !owner_->quarantined(), "CUDA graph identity unavailable");
    return state_->digest;
}

std::shared_ptr<CudaLaunchTicket> CudaQueue::replay(const std::shared_ptr<CudaGraph>& graph,
    std::uint64_t session, std::uint64_t epoch) {
    Pending record;
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    lifetime(session, epoch);
    require(stream_ && !cancelled_ && !owner_->quarantined(), "CUDA queue refuses replay");
    require(graph && graph->owner_ == owner_ && graph->executable_ && graph->state_, "CUDA graph owner or release mismatch");
    graph->lifetime(session, epoch);
    require(!graph->activeQueue_ || graph->activeQueue_ == this, "CUDA graph pending on another queue");
    for (const auto& value : graph->state_->resources) {
        if (value.binding.kind != ArgumentKind::Buffer) continue;
        const auto& buffer = value.binding.buffer;
        require(buffer->pointer_ && (!buffer->activeQueue_ || buffer->activeQueue_ == this), "CUDA graph buffer released or pending elsewhere");
        if (std::find(record.buffers.begin(), record.buffers.end(), buffer) == record.buffers.end()) {
            require(buffer->pendingUses_ != std::numeric_limits<std::size_t>::max(), "CUDA graph buffer counter overflow");
            record.buffers.push_back(buffer);
        }
    }
    require(owner_->pendingOperations_ != std::numeric_limits<std::size_t>::max() &&
            graph->pendingUses_ != std::numeric_limits<std::size_t>::max() && pending_.size() < pending_.max_size(),
            "CUDA graph pending counter overflow");
    record.graph = graph; record.launch = std::make_shared<CudaLaunchTicket>();
    record.launch->graphTopology_ = graph->plan_.identity();
    record.launch->graphValues_ = graph->state_->digest;
    pending_.reserve(pending_.size() + 1);
    CudaCurrent current(owner_->context_, *owner_->quarantined_);
    pending_.push_back(record); ++owner_->pendingOperations_; ++graph->pendingUses_; graph->activeQueue_ = this;
    for (const auto& buffer : record.buffers) { ++buffer->pendingUses_; buffer->activeQueue_ = this; }
    current.check(cuGraphLaunch(graph->executable_, stream_), "CUDA graph replay failed");
    current.close();
    return record.launch;
}

bool CudaGraph::close(std::uint64_t session, std::uint64_t epoch) noexcept {
    std::unique_ptr<State> released;
    std::map<std::string, std::shared_ptr<CudaModule>> modules;
    try {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        lifetime(session, epoch);
        if (pendingUses_ || weak_from_this().use_count() > 1 || (!graph_ && !executable_ && !state_)) return false;
        if (!graph_ && !executable_) {
            released.swap(state_); modules.swap(modules_);
            return true;
        }
        CudaCurrent current(owner_->context_, *owner_->quarantined_);
        if (executable_) { current.check(cuGraphExecDestroy(executable_), "CUDA executable graph release failed"); executable_ = nullptr; }
        if (graph_) { current.check(cuGraphDestroy(graph_), "CUDA graph release failed"); graph_ = nullptr; }
        current.close(); released.swap(state_); modules.swap(modules_);
        return true;
    } catch (...) { return false; }
}
CudaGraph::~CudaGraph() {
    if (graph_ || executable_ || state_) (void)close(session_, epoch_);
}
}
