// SPDX-License-Identifier: Apache-2.0
// Community CUDA driver interface. Stock bindings and exact-width values share
// one registry, device/manifest check, commit epoch and receipt authority.
#include "navatala_gpu/exec.h"
#include "sealed_commit_epoch.h"
#include "sealed_cuda_graph.h"
#include "sealed_value_snapshot.h"
#include "sealed_value_binding_error.h"

#if !NAVATALA_GPU_COMMUNITY || !GPU_RUNTIME_HAVE_CUDA || GPU_RUNTIME_HAVE_HIP
#error "Community CUDA requires the CUDA community purpose"
#endif

#include <type_traits>
#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

namespace {
using namespace GpuRuntime::Sealed;
constexpr std::uint32_t receiptVersion = 1U | NAVATALA_GPU_EXEC_COMMUNITY_RECEIPT_BIT;
struct Refusal { NavatalaErrorCode code; };
void require(bool ok, NavatalaErrorCode code = NAVATALA_INVALID_PARAM) {
    if (!ok) throw Refusal{code};
}
void requireSuccess(NavatalaErrorCode code) {
    require(code == NAVATALA_SUCCESS, code);
}
struct Owner {
    std::shared_ptr<CudaOwner> value;
    std::uint64_t session, epoch;
    CommitEpoch commitEpoch{};
};
template<class T> struct Child {
    T value;
    NavatalaGpuExecId owner{0};
};
struct ProgramSet {
    // Keep the admitted identities. A later execution receipt must not
    // reconstruct its package identity from whichever manifest a caller supplies.
    Manifest manifest;
    Admission admission;
    CudaIdentity device;
};
struct Program {
    std::shared_ptr<const ProgramSet> admitted;
    std::shared_ptr<CudaModule> module;
    std::string imageId;
};
struct Launch {
    std::shared_ptr<CudaOwner> owner;
    std::shared_ptr<CudaLaunchTicket> ticket;
    NavatalaGpuExecLaunchReceipt receipt{};
};
struct Graph {
    std::shared_ptr<const ProgramSet> admitted;
    std::shared_ptr<CudaGraph> value;
    std::string topology, artifactInventory, packageIdentity;
};
struct GraphLaunch {
    std::shared_ptr<CudaOwner> owner;
    std::shared_ptr<CudaLaunchTicket> ticket;
    NavatalaGpuExecGraphReceipt receipt{};
};
struct Registry {
    std::mutex mutex;
    NavatalaGpuExecId next{1};
    std::map<NavatalaGpuExecId, Owner> owners;
    std::map<NavatalaGpuExecId, Child<std::shared_ptr<CudaBuffer>>> buffers;
    std::map<NavatalaGpuExecId, Child<std::unique_ptr<CudaQueue>>> queues;
    std::map<NavatalaGpuExecId, Child<std::shared_ptr<CudaDownload>>> downloads;
    std::map<NavatalaGpuExecId, std::shared_ptr<const ProgramSet>> admissions;
    std::map<NavatalaGpuExecId, Child<std::shared_ptr<Program>>> programs;
    std::map<NavatalaGpuExecId, Child<Launch>> launches;
    std::map<NavatalaGpuExecId, Child<Graph>> graphs;
    std::map<NavatalaGpuExecId, Child<GraphLaunch>> graphLaunches;
    NavatalaGpuExecId reserve() {
        require(next != std::numeric_limits<NavatalaGpuExecId>::max(), NAVATALA_OVERFLOW_ERROR);
        return next++;
    }
};
Registry& registry() { static Registry result; return result; }
template<class F> NavatalaErrorCode boundary(F action) noexcept {
    try {
        std::lock_guard<std::mutex> lock(registry().mutex);
        action(); return NAVATALA_SUCCESS;
    } catch (const Refusal& failure) { return failure.code; }
      catch (const InvalidValueBinding&) { return NAVATALA_INVALID_PARAM; }
      catch (const std::bad_alloc&) { return NAVATALA_OUT_OF_MEMORY; }
      catch (...) { return NAVATALA_GPU_ERROR; }
}
Owner& owner(NavatalaGpuExecLifetime life) {
    auto it = registry().owners.find(life.context);
    require(it != registry().owners.end(), NAVATALA_INVALID_HANDLE);
    require(life.session == it->second.session && life.epoch == it->second.epoch, NAVATALA_INVALID_HANDLE);
    require(!it->second.value->quarantined(), NAVATALA_GPU_ERROR);
    return it->second;
}
template<class Map> auto& child(Map& values, NavatalaGpuExecId id, NavatalaGpuExecLifetime life) {
    auto it = values.find(id);
    require(it != values.end() && it->second.owner == life.context, NAVATALA_INVALID_HANDLE);
    return it->second.value;
}
template<class Map, class F> NavatalaGpuExecId insert(Map& values, NavatalaGpuExecId parent, F create) {
    const auto id = registry().reserve();
    auto it = values.try_emplace(id).first;
    // Reserve the handle record before any asynchronous operation is submitted.
    try { it->second.value = create(); it->second.owner = parent; }
    catch (...) { values.erase(it); throw; }
    return id;
}
template<std::size_t N> std::string bounded(const char (&text)[N]) {
    const auto* end = static_cast<const char*>(std::memchr(text, 0, N));
    require(end && end != text);
    return {text, end};
}
template<std::size_t N> void copyText(char (&out)[N], const std::string& text) {
    require(text.size() < N);
    std::memcpy(out, text.c_str(), text.size() + 1);
}
void range(const std::shared_ptr<CudaBuffer>& buffer, std::size_t offset, std::size_t count) {
    require(offset <= buffer->size() && count <= buffer->size() - offset);
}
std::string text(NavatalaGpuExecText value) {
    require((value.data || !value.size) && value.size <= std::string{}.max_size());
    return value.size ? std::string(value.data, value.size) : std::string{};
}
template<class T> void span(const T* values, std::size_t count) {
    require((values || !count) && count <= std::numeric_limits<std::size_t>::max() / sizeof(T));
}
class Digest {
public:
    void integer(std::uint64_t value) {
        for (unsigned i = 0; i < 8; ++i) bytes_.push_back(static_cast<std::uint8_t>(value >> (8*i)));
    }
    void string(const std::string& value) {
        integer(value.size()); bytes_.insert(bytes_.end(), value.begin(), value.end());
    }
    std::string finish() const { return sha256(bytes_); }
private:
    std::vector<std::uint8_t> bytes_;
};
std::vector<CudaGraphValue> graphValues(NavatalaGpuExecLifetime life, const NavatalaGpuExecGraphValue* values,
    std::size_t count, const NavatalaGpuExecGraphTypedValue* typedValues = nullptr, bool typed = false) {
    if (typed) span(typedValues, count); else span(values, count);
    std::vector<CudaGraphValue> result;
    require(count <= result.max_size()); result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto coordinate = typed ? typedValues[i].coordinate : values[i].coordinate;
        const auto binding = typed ? typedValues[i].binding.binding : values[i].binding;
        const auto kind = typed ? typedValues[i].binding.kind : 0U;
        const auto value = typed ? typedValues[i].binding.value : 0U;
        require(kind <= NAVATALA_GPU_EXEC_ARGUMENT_F64);
        if (kind == NAVATALA_GPU_EXEC_ARGUMENT_BUFFER) {
            require(value == 0);
            auto buffer = child(registry().buffers, binding.buffer, life);
            range(buffer, binding.offset, binding.bytes);
            result.push_back({coordinate, {std::move(buffer), binding.offset, binding.bytes}});
        } else {
            require(!binding.buffer && !binding.offset && !binding.bytes);
            require(kind != NAVATALA_GPU_EXEC_ARGUMENT_U32 || value <= std::numeric_limits<std::uint32_t>::max());
            result.push_back({coordinate, {nullptr, 0, 0, static_cast<ArgumentKind>(kind), value}});
        }
    }
    return result;
}
std::vector<std::uint8_t> graphFills(const std::uint8_t* fills, std::size_t count) {
    span(fills, count);
    require(count <= std::vector<std::uint8_t>{}.max_size());
    return count ? std::vector<std::uint8_t>(fills, fills + count) : std::vector<std::uint8_t>{};
}
struct ValueArguments {
    std::vector<CudaBinding> bindings;
    std::vector<std::uint64_t> scalarBits;
};

ValueArguments valueBindingsV16(NavatalaGpuExecLifetime life, const std::vector<Argument>& arguments,
    const NavatalaGpuExecValueBindingV16* values, std::size_t count) {
    span(values, count);
    require(count == arguments.size());
    std::vector<ValueReferenceV16> references;
    references.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& value = values[i];
        require(value.kind <= NAVATALA_GPU_EXEC_ARGUMENT_AGGREGATE_V16);
        references.push_back({value.binding.buffer, value.binding.offset, value.binding.bytes,
            static_cast<ArgumentKind>(value.kind), value.value_bytes, value.byte_count, text(value.layout_sha256)});
    }
    // Wire, byte-count and layout-digest checks; copies the caller's bytes before any other work.
    const auto snapshots = copyValueBindingsV16(arguments, references);
    ValueArguments result;
    result.bindings.reserve(count); result.scalarBits.reserve(count);
    for (const auto& snapshot : snapshots) {
        CudaBinding binding;
        binding.kind = snapshot.kind;
        if (snapshot.kind == ArgumentKind::Buffer) {
            if (snapshot.buffer) {
                binding.buffer = child(registry().buffers, snapshot.buffer, life);
                range(binding.buffer, snapshot.offset, snapshot.bytes);
            }
            binding.offset = snapshot.offset; binding.bytes = snapshot.bytes;
        } else if (snapshot.kind == ArgumentKind::F64 || snapshot.kind == ArgumentKind::Aggregate) {
            binding.valueBytes = snapshot.valueBytes;
            binding.valueLayout = snapshot.aggregateLayoutSha256;
        } else {
            binding.value = snapshot.scalarBits;
        }
        result.scalarBits.push_back(snapshot.scalarBits);
        result.bindings.push_back(std::move(binding));
    }
    return result;
}

std::vector<CudaGraphValue> graphValuesV16(NavatalaGpuExecLifetime life,
    const NavatalaGpuExecGraphTypedValueV16* values, std::size_t count,
    const std::vector<GraphResource>& resources) {
    span(values, count); require(count == resources.size());
    std::vector<Argument> arguments;
    std::vector<NavatalaGpuExecValueBindingV16> bindings;
    arguments.reserve(count); bindings.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& resource = resources[i];
        require(values[i].coordinate == resource.coordinate);
        Argument argument;
        argument.name = "resource" + std::to_string(i); argument.ordinal = i;
        argument.kind = resource.kind; argument.minimumBytes = argument.maximumBytes = resource.bytes;
        argument.alignment = resource.kind == ArgumentKind::Buffer ? 1 :
            resource.kind == ArgumentKind::Aggregate ? 8 : resource.bytes;
        argument.aggregateLayoutSha256 = resource.aggregateLayoutSha256;
        arguments.push_back(std::move(argument)); bindings.push_back(values[i].binding);
    }
    auto copied = valueBindingsV16(life, arguments, bindings.data(), bindings.size());
    std::vector<CudaGraphValue> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        result.push_back({values[i].coordinate, std::move(copied.bindings[i])});
    return result;
}

// Non-buffer rows are sorted by position. The stock wire has no aggregate
// layout field and cannot be used to bind an aggregate.
template<class Target, class Row>
void setKind(Target& target, const Row& row) {
    if constexpr (std::is_same_v<Row, NavatalaGpuExecArgumentKindV16> ||
                  std::is_same_v<Row, NavatalaGpuExecGraphResourceKindV16>) {
        require(row.kind >= NAVATALA_GPU_EXEC_ARGUMENT_U32 && row.kind <= NAVATALA_GPU_EXEC_ARGUMENT_AGGREGATE_V16);
        target.aggregateLayoutSha256 = text(row.layout_sha256);
        require(row.kind == NAVATALA_GPU_EXEC_ARGUMENT_AGGREGATE_V16 || target.aggregateLayoutSha256.empty());
    } else {
        require(row.kind >= NAVATALA_GPU_EXEC_ARGUMENT_U32 && row.kind <= NAVATALA_GPU_EXEC_ARGUMENT_F64);
    }
    target.kind = static_cast<ArgumentKind>(row.kind);
}

template<class Row>
GraphPlan graphPlan(const Admission& admission, const NavatalaGpuExecGraphDescriptor& descriptor,
    const Row* kinds, std::size_t kindCount) {
    span(kinds, kindCount);
    span(descriptor.resources, descriptor.resource_count); span(descriptor.nodes, descriptor.node_count);
    std::vector<GraphResource> resources;
    std::vector<GraphNode> nodes;
    require(descriptor.resource_count <= resources.max_size() && descriptor.node_count <= nodes.max_size());
    for (std::size_t i = 0; i < descriptor.resource_count; ++i)
        resources.push_back({descriptor.resources[i].coordinate, descriptor.resources[i].bytes});
    for (std::size_t i = 0; i < kindCount; ++i) {
        const auto& row = kinds[i];
        require(row.ordinal < resources.size() && (!i || kinds[i - 1].ordinal < row.ordinal));
        setKind(resources[row.ordinal], row);
    }
    for (std::size_t i = 0; i < descriptor.node_count; ++i) {
        const auto& input = descriptor.nodes[i];
        require(input.kind <= NAVATALA_GPU_EXEC_GRAPH_COPY);
        span(input.predecessors, input.predecessor_count); span(input.bindings, input.binding_count);
        GraphNode node;
        node.kind = static_cast<GraphKind>(input.kind); node.module = text(input.module);
        node.grid = {input.shape.grid[0], input.shape.grid[1], input.shape.grid[2]};
        node.block = {input.shape.block[0], input.shape.block[1], input.shape.block[2]};
        node.sharedBytes = input.shape.shared_bytes;
        require(input.predecessor_count <= node.predecessors.max_size() && input.binding_count <= node.bindings.max_size());
        if (input.predecessor_count) node.predecessors.assign(input.predecessors, input.predecessors + input.predecessor_count);
        for (std::size_t j = 0; j < input.binding_count; ++j)
            node.bindings.push_back({input.bindings[j].resource, input.bindings[j].offset, input.bindings[j].bytes});
        nodes.push_back(std::move(node));
    }
    return GraphPlan::admit(admission, resources, nodes);
}

std::vector<std::string> flags(const NavatalaGpuExecText* values, std::size_t count) {
    span(values, count);
    std::vector<std::string> result;
    require(count <= result.max_size()); result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) result.push_back(text(values[i]));
    return result;
}
Manifest manifest(const NavatalaGpuExecManifest& value) {
    Manifest result{text(value.package_id), text(value.build_record_sha256), text(value.projection_sha256),
                    text(value.profile), {}};
    span(value.images, value.image_count);
    require(value.image_count <= result.modules.max_size()); result.modules.reserve(value.image_count);
    for (std::size_t i = 0; i < value.image_count; ++i) {
        const auto& image = value.images[i];
        require(image.kind == NAVATALA_GPU_EXEC_CUBIN && image.ptx_absent <= 1);
        result.modules.push_back({text(image.id), Kind::Cubin, text(image.sha256), text(image.architecture),
            text(image.entry), text(image.abi_sha256), flags(image.compile_flags, image.compile_flag_count),
            text(image.inspection_sha256), text(image.inspected_artifact_sha256), image.ptx_absent == 1});
        require(image.abi_bound <= 1);
        span(image.arguments, image.argument_count);
        auto& module = result.modules.back();
        module.abiBound = image.abi_bound == 1;
        require(image.argument_count <= module.arguments.max_size());
        module.arguments.reserve(image.argument_count);
        for (std::size_t j = 0; j < image.argument_count; ++j) {
            const auto& arg = image.arguments[j];
            require(arg.required <= 1);
            module.arguments.push_back({text(arg.name), arg.ordinal, arg.role, arg.access, arg.memory_kind,
                arg.required == 1, arg.minimum_bytes, arg.maximum_bytes, arg.alignment, text(arg.params_layout),
                arg.scalar_count, arg.scalar_bytes});
        }
    }
    return result;
}
NavatalaGpuExecGraphReceipt graphIdentity(NavatalaGpuExecLifetime life, NavatalaGpuExecId queueId,
    NavatalaGpuExecId graphId, const CudaOwner& context, const Graph& graph) {
    const auto values = graph.value->valuesIdentity();
    NavatalaGpuExecGraphReceipt r{};
    r.version = receiptVersion; r.lowering = 2; r.completion = NAVATALA_GPU_EXEC_PENDING;
    r.lifetime = life; r.queue = queueId; r.graph = graphId;
    copyText(r.device.uuid, context.identity().uuid); copyText(r.device.architecture, context.identity().architecture);
    r.device.driver_version = context.identity().driverVersion;
    copyText(r.authority_sha256, graph.admitted->admission.identity());
    copyText(r.package_identity_sha256, graph.packageIdentity);
    copyText(r.build_record_sha256, graph.admitted->manifest.buildRecordSha256);
    copyText(r.projection_sha256, graph.admitted->manifest.projectionSha256);
    copyText(r.artifact_inventory_sha256, graph.artifactInventory);
    copyText(r.topology_sha256, graph.topology); copyText(r.values_sha256, values);
    return r;
}

template<class Row = NavatalaGpuExecArgumentKind>
void admitPrograms(int ordinal, const NavatalaGpuExecManifest* input,
    const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipeCount, NavatalaGpuExecId* output,
    const Row* kinds = nullptr, size_t kindCount = 0) {
    require(ordinal >= 0 && input && authority && output);
    require(!recipeCount, NAVATALA_NOT_IMPLEMENTED);
    (void)recipes;
    auto record = manifest(*input);
    span(kinds, kindCount);
    std::pair<std::uint64_t, std::uint64_t> previous{};
    for (size_t i = 0; i < kindCount; ++i) {
        const auto& row = kinds[i];
        const auto key = std::make_pair(row.image_ordinal, row.argument_ordinal);
        require(i == 0 || previous < key);
        require(row.image_ordinal < record.modules.size());
        auto& module = record.modules[row.image_ordinal];
        require(module.abiBound && row.argument_ordinal < module.arguments.size());
        setKind(module.arguments[row.argument_ordinal], row);
        previous = key;
    }
    // Validate the entire wire before the first driver call. The actual device
    // and the CUBIN target must both match the manifest architecture.
    auto admission = Admission::admitCommunity(record, text(authority->manifest_sha256),
        text(authority->architecture), flags(authority->compile_flags, authority->compile_flag_count));
    const auto device = CudaOwner::probe(ordinal);
    require(device.architecture == admission.architecture());
    auto result = std::make_shared<ProgramSet>(ProgramSet{std::move(record), std::move(admission), device});
    auto& state = registry();
    const auto id = state.reserve();
    state.admissions.emplace(id, std::move(result));
    *output = id;
}

template<class Row, class Values>
NavatalaErrorCode createGraph(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor, const NavatalaGpuExecId* programIds, size_t programCount,
    const Values* values, size_t valueCount, const uint8_t* fills, size_t fillCount,
    NavatalaGpuExecId* output, const Row* kinds, size_t kindCount) noexcept {
    return boundary([&] {
        auto context = owner(life).value;
        require(descriptor && output); span(programIds, programCount);
        const auto found = registry().admissions.find(admission);
        require(found != registry().admissions.end(), NAVATALA_INVALID_HANDLE);
        const auto& set = found->second;
        const auto& device = context->identity();
        require(device.uuid == set->device.uuid && device.architecture == set->device.architecture && device.driverVersion == set->device.driverVersion);
        auto plan = graphPlan(set->admission, *descriptor, kinds, kindCount);
        std::map<std::string, std::shared_ptr<CudaModule>> modules;
        for (std::size_t i = 0; i < programCount; ++i) {
            const auto& program = child(registry().programs, programIds[i], life);
            require(program->admitted == set && modules.emplace(program->imageId, program->module).second);
        }
        Digest inventory; inventory.string("navatala-sealed-graph-artifacts-v1"); inventory.integer(modules.size());
        for (const auto& module : modules) {
            const auto image = std::find_if(set->manifest.modules.begin(), set->manifest.modules.end(),
                [&](const Module& value) { return value.id == module.first; });
            require(image != set->manifest.modules.end());
            inventory.string(image->id); inventory.string(image->sha256); inventory.string(image->abiSha256);
        }
        constexpr bool fixed = std::is_same_v<Values, NavatalaGpuExecGraphTypedValueV16>;
        auto bindings = [&] {
            if constexpr (fixed) return graphValuesV16(life, values, valueCount, plan.resources());
            else if constexpr (std::is_same_v<Values, NavatalaGpuExecGraphTypedValue>)
                return graphValues(life, nullptr, valueCount, values, true);
            else return graphValues(life, values, valueCount);
        }();
        auto fillBytes = graphFills(fills, fillCount);
        Graph record{set, {}, plan.identity(), inventory.finish(),
            sha256({set->manifest.packageId.begin(), set->manifest.packageId.end()})};
        *output = insert(registry().graphs, life.context, [&] {
            record.value = CudaGraph::create(context, std::move(plan), std::move(modules), bindings,
                                             fillBytes, life.session, life.epoch, fixed);
            return std::move(record);
        });
    });
}

template<class Wire>
NavatalaErrorCode launchBound(NavatalaGpuExecLifetime life, NavatalaGpuExecId queueId,
    NavatalaGpuExecId programId, const NavatalaGpuExecLaunchShape* inputShape, const Wire* inputBindings,
    size_t count, NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        auto& context = owner(life);
        require(inputShape && output);
        requireSuccess(context.commitEpoch.admission(true));
        span(inputBindings, count);
        auto& queue = child(registry().queues, queueId, life);
        auto& program = child(registry().programs, programId, life);
        CudaLaunchShape shape{{inputShape->grid[0], inputShape->grid[1], inputShape->grid[2]},
            {inputShape->block[0], inputShape->block[1], inputShape->block[2]}, inputShape->shared_bytes};
        constexpr bool fixed = std::is_same_v<Wire, NavatalaGpuExecValueBindingV16>;
        ValueArguments values;
        if constexpr (fixed) {
            const auto* arguments = program->admitted->admission.arguments(program->imageId);
            require(arguments != nullptr);
            values = valueBindingsV16(life, *arguments, inputBindings, count);
        } else {
            values.bindings.reserve(count);
            values.scalarBits.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                NavatalaGpuExecValueBinding value{};
                if constexpr (std::is_same_v<Wire, NavatalaGpuExecBinding>) value.binding = inputBindings[i];
                else value = inputBindings[i];
                const auto& binding = value.binding;
                require(value.kind <= NAVATALA_GPU_EXEC_ARGUMENT_F64);
                require(value.kind == NAVATALA_GPU_EXEC_ARGUMENT_BUFFER ? value.value == 0 :
                    binding.buffer == 0 && binding.offset == 0 && binding.bytes == 0);
                require(value.kind != NAVATALA_GPU_EXEC_ARGUMENT_U32 || value.value <= UINT32_MAX);
                values.bindings.push_back({binding.buffer ? child(registry().buffers, binding.buffer, life) : nullptr,
                    binding.offset, binding.bytes, static_cast<ArgumentKind>(value.kind), value.value});
                values.scalarBits.push_back(value.value);
            }
        }
        const auto& bindings = values.bindings;
        std::vector<std::uint8_t> command;
        const auto integer = [&](std::uint64_t value) {
            for (unsigned i = 0; i < 8; ++i) command.push_back(static_cast<std::uint8_t>(value >> (8*i)));
        };
        const auto string = [&](const std::string& value) {
            integer(value.size()); command.insert(command.end(), value.begin(), value.end());
        };
        string("navatala-sealed-direct-launch-v1");
        string(program->admitted->admission.identity()); string(program->imageId);
        string(context.value->identity().uuid); string(context.value->identity().architecture);
        integer(context.value->identity().driverVersion);
        integer(life.context); integer(life.session); integer(life.epoch);
        integer(queueId); integer(programId);
        for (const auto value : shape.grid) integer(value);
        for (const auto value : shape.block) integer(value);
        integer(shape.sharedBytes); integer(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& binding = [&]() -> const NavatalaGpuExecBinding& {
                if constexpr (std::is_same_v<Wire, NavatalaGpuExecBinding>) return inputBindings[i];
                else return inputBindings[i].binding;
            }();
            integer(binding.buffer); integer(binding.offset); integer(binding.bytes);
        }
        if (std::any_of(bindings.begin(), bindings.end(), [](const auto& b) { return b.kind != ArgumentKind::Buffer; })) {
            string("navatala-sealed-direct-values-v1");
            for (std::size_t i = 0; i < bindings.size(); ++i) {
                integer(static_cast<std::uint32_t>(bindings[i].kind)); integer(values.scalarBits[i]);
            }
        }
        const auto aggregates = std::count_if(bindings.begin(), bindings.end(),
            [](const CudaBinding& binding) { return binding.kind == ArgumentKind::Aggregate; });
        if (aggregates) {
            string("navatala-sealed-direct-aggregate-values-v1"); integer(aggregates);
            for (std::size_t i = 0; i < bindings.size(); ++i) if (bindings[i].kind == ArgumentKind::Aggregate) {
                integer(i); string(bindings[i].valueLayout); integer(bindings[i].valueBytes.size());
                command.insert(command.end(), bindings[i].valueBytes.begin(), bindings[i].valueBytes.end());
            }
        }
        const auto occurrence = registry().reserve(); integer(occurrence);
        Launch record; record.owner = context.value;
        auto& receipt = record.receipt;
        receipt.version = receiptVersion; receipt.lowering = 1;
        receipt.completion = NAVATALA_GPU_EXEC_PENDING;
        receipt.lifetime = life; receipt.occurrence = occurrence;
        receipt.queue = queueId; receipt.program = programId;
        copyText(receipt.device.uuid, context.value->identity().uuid);
        copyText(receipt.device.architecture, context.value->identity().architecture);
        receipt.device.driver_version = context.value->identity().driverVersion;
        copyText(receipt.authority_sha256, program->admitted->admission.identity());
        copyText(receipt.build_record_sha256, program->admitted->manifest.buildRecordSha256);
        copyText(receipt.projection_sha256, program->admitted->manifest.projectionSha256);
        const auto& modules = program->admitted->manifest.modules;
        const auto module = std::find_if(modules.begin(), modules.end(),
            [&](const Module& value) { return value.id == program->imageId; });
        require(module != modules.end());
        copyText(receipt.artifact_sha256, module->sha256); copyText(receipt.abi_sha256, module->abiSha256);
        copyText(receipt.command_sha256, sha256(command));
        auto inserted = registry().launches.emplace(occurrence, Child<Launch>{std::move(record), life.context}).first;
        try { inserted->second.value.ticket = queue->launch(program->module, shape, bindings, life.session, life.epoch, fixed); }
        catch (...) { registry().launches.erase(inserted); throw; }
        context.commitEpoch.record(occurrence, CommitEpoch::Kind::Launch);
        *output = occurrence;
    });
}
} // namespace

extern "C" {
NavatalaErrorCode navatala_gpu_exec_graph_create(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor, const NavatalaGpuExecId* programs, size_t programCount,
    const NavatalaGpuExecGraphValue* values, size_t valueCount, const uint8_t* fills, size_t fillCount,
    NavatalaGpuExecId* output) noexcept {
    return createGraph<NavatalaGpuExecGraphResourceKind>(life, admission, descriptor, programs, programCount,
        values, valueCount, fills, fillCount, output, nullptr, 0);
}
NavatalaErrorCode navatala_gpu_exec_graph_create_typed(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor, const NavatalaGpuExecGraphResourceKind* kinds, size_t kindCount,
    const NavatalaGpuExecId* programs, size_t programCount, const NavatalaGpuExecGraphTypedValue* values,
    size_t valueCount, const uint8_t* fills, size_t fillCount, NavatalaGpuExecId* output) noexcept {
    return createGraph(life, admission, descriptor, programs, programCount, values, valueCount,
        fills, fillCount, output, kinds, kindCount);
}
NavatalaErrorCode navatala_gpu_exec_graph_create_typed_v16(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor, const NavatalaGpuExecGraphResourceKindV16* kinds, size_t kindCount,
    const NavatalaGpuExecId* programIds, size_t programCount, const NavatalaGpuExecGraphTypedValueV16* values,
    size_t valueCount, const uint8_t* fills, size_t fillCount, NavatalaGpuExecId* output) noexcept {
    return createGraph(life, admission, descriptor, programIds, programCount, values, valueCount,
        fills, fillCount, output, kinds, kindCount);
}
NavatalaErrorCode navatala_gpu_exec_graph_update(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    const NavatalaGpuExecGraphValue* values, size_t valueCount, const uint8_t* fills, size_t fillCount) noexcept {
    return boundary([&] {
        owner(life);
        auto& graph = child(registry().graphs, id, life);
        require(!graph.value->fixedValues());
        graph.value->update(graphValues(life, values, valueCount), graphFills(fills, fillCount), life.session, life.epoch);
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_update_typed(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    const NavatalaGpuExecGraphTypedValue* values, size_t valueCount, const uint8_t* fills, size_t fillCount) noexcept {
    return boundary([&] {
        owner(life);
        auto& graph = child(registry().graphs, id, life);
        require(!graph.value->fixedValues());
        graph.value->update(graphValues(life, nullptr, valueCount, values, true),
            graphFills(fills, fillCount), life.session, life.epoch);
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_update_typed_v16(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    const NavatalaGpuExecGraphTypedValueV16* values, size_t valueCount, const uint8_t* fills, size_t fillCount) noexcept {
    return boundary([&] {
        owner(life);
        auto& graph = child(registry().graphs, id, life);
        require(bool(graph.value) && graph.value->fixedValues());
        graph.value->update(graphValuesV16(life, values, valueCount, graph.value->resources()),
            graphFills(fills, fillCount), life.session, life.epoch, true);
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_identity(NavatalaGpuExecLifetime life, NavatalaGpuExecId queueId,
    NavatalaGpuExecId graphId, NavatalaGpuExecGraphReceipt* output) noexcept {
    return boundary([&] {
        const auto context = owner(life).value; require(output);
        child(registry().queues, queueId, life);
        const auto& graph = child(registry().graphs, graphId, life);
        *output = graphIdentity(life, queueId, graphId, *context, graph);
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_replay(NavatalaGpuExecLifetime life, NavatalaGpuExecId queueId,
    NavatalaGpuExecId graphId, NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        auto& state = owner(life); require(output);
        requireSuccess(state.commitEpoch.admission(true));
        auto context = state.value;
        auto& queue = child(registry().queues, queueId, life);
        auto& graph = child(registry().graphs, graphId, life);
        GraphLaunch launch; launch.owner = context;
        auto& r = launch.receipt;
        r = graphIdentity(life, queueId, graphId, *context, graph);
        r.occurrence = registry().reserve();
        Digest command; command.string("navatala-sealed-graph-replay-v1");
        command.string(r.authority_sha256); command.string(r.package_identity_sha256);
        command.string(r.artifact_inventory_sha256); command.string(r.topology_sha256); command.string(r.values_sha256);
        command.string(r.device.uuid); command.string(r.device.architecture); command.integer(r.device.driver_version);
        command.integer(life.context); command.integer(life.session); command.integer(life.epoch);
        command.integer(r.occurrence); command.integer(queueId); command.integer(graphId);
        copyText(r.command_sha256, command.finish());
        const auto id = r.occurrence;
        auto inserted = registry().graphLaunches.emplace(id, Child<GraphLaunch>{std::move(launch), life.context}).first;
        try {
            auto& record = inserted->second.value;
            record.ticket = queue->replay(graph.value, life.session, life.epoch);
            if (record.ticket->graphTopology() != record.receipt.topology_sha256 || record.ticket->graphValues() != record.receipt.values_sha256) {
                context->quarantine(); throw Refusal{NAVATALA_GPU_ERROR};
            }
        } catch (...) { registry().graphLaunches.erase(inserted); throw; }
        state.commitEpoch.record(id, CommitEpoch::Kind::GraphLaunch);
        *output = id;
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_receipt(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    NavatalaGpuExecGraphReceipt* output) noexcept {
    return boundary([&] {
        owner(life); require(output);
        const auto& launch = child(registry().graphLaunches, id, life);
        auto result = launch.receipt;
        result.completion = launch.ticket->status() == CudaCompletion::Complete ? NAVATALA_GPU_EXEC_COMPLETE :
            launch.ticket->status() == CudaCompletion::Failed ? NAVATALA_GPU_EXEC_FAILED : NAVATALA_GPU_EXEC_PENDING;
        *output = result;
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_receipt_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId id) noexcept {
    return boundary([&] {
        auto& epoch = owner(life).commitEpoch;
        const auto& launch = child(registry().graphLaunches, id, life);
        require(launch.ticket->status() != CudaCompletion::Pending, NAVATALA_TIMEOUT);
        require(launch.ticket->releaseTerminal(), NAVATALA_GPU_ERROR);
        registry().graphLaunches.erase(id);
        epoch.releaseHandle();
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId id) noexcept {
    return boundary([&] {
        auto context = owner(life).value;
        auto& graph = child(registry().graphs, id, life);
        const bool closed = graph.value->close(life.session, life.epoch);
        require(closed, context->quarantined() ? NAVATALA_GPU_ERROR : NAVATALA_TIMEOUT);
        registry().graphs.erase(id);
    });
}
NavatalaErrorCode navatala_gpu_exec_launch(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId program, const NavatalaGpuExecLaunchShape* shape,
    const NavatalaGpuExecBinding* bindings, size_t count, NavatalaGpuExecId* output) noexcept {
    return launchBound(life, queue, program, shape, bindings, count, output);
}
NavatalaErrorCode navatala_gpu_exec_launch_typed(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId program, const NavatalaGpuExecLaunchShape* shape,
    const NavatalaGpuExecValueBinding* bindings, size_t count, NavatalaGpuExecId* output) noexcept {
    return launchBound(life, queue, program, shape, bindings, count, output);
}
NavatalaErrorCode navatala_gpu_exec_launch_typed_v16(NavatalaGpuExecLifetime life, NavatalaGpuExecId queueId,
    NavatalaGpuExecId programId, const NavatalaGpuExecLaunchShape* inputShape,
    const NavatalaGpuExecValueBindingV16* inputBindings, size_t count, NavatalaGpuExecId* output) noexcept {
    return launchBound(life, queueId, programId, inputShape, inputBindings, count, output);
}
NavatalaErrorCode navatala_gpu_exec_launch_receipt(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    NavatalaGpuExecLaunchReceipt* output) noexcept {
    return boundary([&] {
        owner(life); require(output);
        const auto& value = child(registry().launches, id, life);
        auto result = value.receipt;
        result.completion = value.ticket->status() == CudaCompletion::Complete ? NAVATALA_GPU_EXEC_COMPLETE :
            value.ticket->status() == CudaCompletion::Failed ? NAVATALA_GPU_EXEC_FAILED : NAVATALA_GPU_EXEC_PENDING;
        *output = result;
    });
}
NavatalaErrorCode navatala_gpu_exec_launch_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId id) noexcept {
    return boundary([&] {
        auto& epoch = owner(life).commitEpoch;
        const auto& value = child(registry().launches, id, life);
        require(value.ticket->status() != CudaCompletion::Pending, NAVATALA_TIMEOUT);
        registry().launches.erase(id);
        epoch.releaseHandle();
    });
}
NavatalaErrorCode navatala_gpu_exec_programs_admit(int ordinal, const NavatalaGpuExecManifest* input,
    const NavatalaGpuExecCommunityAuthority* authority,
    NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        admitPrograms(ordinal, input, authority, nullptr, 0, output);
    });
}
NavatalaErrorCode navatala_gpu_exec_programs_admit_typed(int ordinal, const NavatalaGpuExecManifest* input,
    const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipeCount,
    const NavatalaGpuExecArgumentKind* kinds, size_t kindCount, NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        require(kinds && kindCount != 0);
        admitPrograms(ordinal, input, authority, recipes, recipeCount, output, kinds, kindCount);
    });
}
NavatalaErrorCode navatala_gpu_exec_programs_admit_typed_v16(int ordinal, const NavatalaGpuExecManifest* input,
    const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipeCount,
    const NavatalaGpuExecArgumentKindV16* kinds, size_t kindCount, NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        admitPrograms(ordinal, input, authority, recipes, recipeCount, output, kinds, kindCount);
    });
}
// HIP-only operations preserve caller outputs on CUDA.
NavatalaErrorCode navatala_gpu_exec_graph_create_with_readback_v1(NavatalaGpuExecLifetime, NavatalaGpuExecId,
    const NavatalaGpuExecGraphDescriptor*, const NavatalaGpuExecId*, size_t, const NavatalaGpuExecGraphValue*, size_t,
    const uint8_t*, size_t, const NavatalaGpuExecGraphBinding*, NavatalaGpuExecId*) noexcept {
    return NAVATALA_NOT_IMPLEMENTED;
}
NavatalaErrorCode navatala_gpu_exec_graph_readback_v1(NavatalaGpuExecLifetime, NavatalaGpuExecId,
    void*, size_t) noexcept { return NAVATALA_NOT_IMPLEMENTED; }
NavatalaErrorCode navatala_gpu_exec_marker_record_v17(NavatalaGpuExecLifetime, NavatalaGpuExecId,
    NavatalaGpuExecId*) noexcept { return NAVATALA_NOT_IMPLEMENTED; }
NavatalaErrorCode navatala_gpu_exec_marker_query_v17(NavatalaGpuExecLifetime, NavatalaGpuExecId,
    NavatalaGpuExecCompletion*) noexcept { return NAVATALA_NOT_IMPLEMENTED; }
NavatalaErrorCode navatala_gpu_exec_marker_release_v17(NavatalaGpuExecLifetime,
    NavatalaGpuExecId) noexcept { return NAVATALA_NOT_IMPLEMENTED; }
NavatalaErrorCode navatala_gpu_exec_programs_admit_hip(int, const NavatalaGpuExecManifest*, const NavatalaGpuExecCommunityAuthority*,
    const NavatalaGpuExecText*, size_t, const NavatalaGpuExecArgumentKind*, size_t,
    const NavatalaGpuExecHipImage*, size_t, NavatalaGpuExecId*) noexcept {
    return NAVATALA_NOT_IMPLEMENTED;
}
NavatalaErrorCode navatala_gpu_exec_programs_admit_hip_v16(int, const NavatalaGpuExecManifest*, const NavatalaGpuExecCommunityAuthority*,
    const NavatalaGpuExecText*, size_t, const NavatalaGpuExecArgumentKindV16*, size_t,
    const NavatalaGpuExecHipImage*, size_t, NavatalaGpuExecId*) noexcept {
    return NAVATALA_NOT_IMPLEMENTED;
}
NavatalaErrorCode navatala_gpu_exec_programs_release(NavatalaGpuExecId id) noexcept {
    return boundary([&] {
        auto& values = registry().admissions;
        auto it = values.find(id);
        require(it != values.end(), NAVATALA_INVALID_HANDLE);
        require(it->second.use_count() == 1, NAVATALA_TIMEOUT);
        values.erase(it);
    });
}
NavatalaErrorCode navatala_gpu_exec_program_load(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    NavatalaGpuExecText image_id, uint32_t kind, const void* bytes, size_t count, NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        auto& context = owner(life).value;
        const auto found = registry().admissions.find(id);
        require(found != registry().admissions.end(), NAVATALA_INVALID_HANDLE);
        require(kind == NAVATALA_GPU_EXEC_CUBIN && output && bytes && count);
        const auto& set = found->second;
        const auto& device = context->identity();
        require(device.uuid == set->device.uuid && device.architecture == set->device.architecture &&
                device.driverVersion == set->device.driverVersion);
        const auto name = text(image_id);
        std::vector<std::uint8_t> snapshot(count);
        std::memcpy(snapshot.data(), bytes, count);
        *output = insert(registry().programs, life.context, [&] {
            auto result = std::make_shared<Program>();
            result->admitted = set;
            result->imageId = name;
            CudaLoader loader(set->admission, context);
            result->module = loader.load(name, Kind::Cubin, snapshot, life.session, life.epoch);
            return result;
        });
    });
}
NavatalaErrorCode navatala_gpu_exec_program_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId id) noexcept {
    return boundary([&] {
        auto& context = owner(life).value;
        auto& result = child(registry().programs, id, life);
        require(result.use_count() == 1 && result->module.use_count() == 1, NAVATALA_TIMEOUT);
        const bool closed = result->module->close(life.session, life.epoch);
        require(closed, context->quarantined() ? NAVATALA_GPU_ERROR : NAVATALA_TIMEOUT);
        registry().programs.erase(id);
    });
}
NavatalaErrorCode navatala_gpu_exec_device_identity(int ordinal, NavatalaGpuExecIdentity* output) noexcept {
    return boundary([&] {
        require(output && ordinal >= 0);
        const auto identity = CudaOwner::probe(ordinal);
        NavatalaGpuExecIdentity result{};
        copyText(result.uuid, identity.uuid); copyText(result.architecture, identity.architecture);
        result.driver_version = identity.driverVersion;
        *output = result;
    });
}
NavatalaErrorCode navatala_gpu_exec_context_create(int ordinal, const NavatalaGpuExecIdentity* expected,
    uint64_t session, uint64_t epoch, NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        require(expected && output && ordinal >= 0 && session && epoch);
        CudaIdentity identity{bounded(expected->architecture), bounded(expected->uuid), expected->driver_version};
        require(identity.driverVersion > 0);
        auto& state = registry();
        const auto id = state.reserve();
        auto it = state.owners.try_emplace(id).first;
        try { it->second = {CudaOwner::create(ordinal, identity, session, epoch), session, epoch}; }
        catch (...) { state.owners.erase(it); throw; }
        *output = id;
    });
}
NavatalaErrorCode navatala_gpu_exec_context_release(NavatalaGpuExecLifetime life) noexcept {
    return boundary([&] {
        auto& value = owner(life).value;
        require(value.use_count() == 1, NAVATALA_TIMEOUT);
        require(value->close(life.session, life.epoch), NAVATALA_GPU_ERROR);
        registry().owners.erase(life.context);
    });
}
NavatalaErrorCode navatala_gpu_exec_epoch_configure(NavatalaGpuExecLifetime life,
    const NavatalaGpuExecEpochProtocol* protocol) noexcept {
    return boundary([&] {
        auto& state = owner(life);
        require(protocol);
        require(CudaQueue::contextIdle(state.value), NAVATALA_TIMEOUT);
        requireSuccess(state.commitEpoch.configure(*protocol));
    });
}
NavatalaErrorCode navatala_gpu_exec_epoch_stats(NavatalaGpuExecLifetime life,
    NavatalaGpuExecEpochStats* stats) noexcept {
    return boundary([&] {
        const auto& epoch = owner(life).commitEpoch;
        require(stats);
        require(epoch.configured(), NAVATALA_INVALID_HANDLE);
        *stats = epoch.stats();
    });
}
NavatalaErrorCode navatala_gpu_exec_epoch_commit(NavatalaGpuExecLifetime life,
    uint64_t expected) noexcept {
    return boundary([&] {
        auto& state = owner(life);
        auto& epoch = state.commitEpoch;
        requireSuccess(epoch.checkCut(expected));
        require(CudaQueue::contextIdle(state.value), NAVATALA_TIMEOUT);
        require(retireCommitEpochHandles(registry(), epoch) &&
            !state.value->quarantined(), NAVATALA_GPU_ERROR);
        epoch.advance();
    });
}
NavatalaErrorCode navatala_gpu_exec_buffer_allocate(NavatalaGpuExecLifetime life, size_t bytes,
    NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        auto& value = owner(life).value;
        require(output && bytes);
        *output = insert(registry().buffers, life.context, [&] {
            return CudaBuffer::allocate(value, bytes, life.session, life.epoch);
        });
    });
}
NavatalaErrorCode navatala_gpu_exec_buffer_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId buffer) noexcept {
    return boundary([&] {
        auto& value = owner(life).value;
        const bool released = child(registry().buffers, buffer, life)->release(life.session, life.epoch);
        require(released, value->quarantined() ? NAVATALA_GPU_ERROR : NAVATALA_TIMEOUT);
        registry().buffers.erase(buffer);
    });
}
NavatalaErrorCode navatala_gpu_exec_queue_create(NavatalaGpuExecLifetime life, NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        auto& value = owner(life).value;
        require(output);
        *output = insert(registry().queues, life.context, [&] {
            return CudaQueue::create(value, life.session, life.epoch);
        });
    });
}
NavatalaErrorCode navatala_gpu_exec_queue_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue) noexcept {
    return boundary([&] {
        auto& value = owner(life).value;
        const bool released = child(registry().queues, queue, life)->close(life.session, life.epoch);
        require(released, value->quarantined() ? NAVATALA_GPU_ERROR : NAVATALA_TIMEOUT);
        registry().queues.erase(queue);
    });
}
NavatalaErrorCode navatala_gpu_exec_queue_poll(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecCompletion* output) noexcept {
    return boundary([&] {
        owner(life); require(output);
        const auto status = child(registry().queues, queue, life)->poll(life.session, life.epoch);
        *output = status == CudaCompletion::Pending ? NAVATALA_GPU_EXEC_PENDING :
                  status == CudaCompletion::Complete ? NAVATALA_GPU_EXEC_COMPLETE : NAVATALA_GPU_EXEC_FAILED;
    });
}
NavatalaErrorCode navatala_gpu_exec_queue_cancel(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue) noexcept {
    return boundary([&] { owner(life); child(registry().queues, queue, life)->cancel(life.session, life.epoch); });
}
NavatalaErrorCode navatala_gpu_exec_memset(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId buffer, size_t offset, size_t bytes, uint8_t value) noexcept {
    return boundary([&] {
        auto& state = owner(life);
        requireSuccess(state.commitEpoch.admission(false));
        auto& b = child(registry().buffers, buffer, life); range(b, offset, bytes);
        child(registry().queues, queue, life)->fill(b, offset, bytes, value, life.session, life.epoch);
        state.commitEpoch.record();
    });
}
NavatalaErrorCode navatala_gpu_exec_copy(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId source, size_t source_offset, NavatalaGpuExecId destination,
    size_t destination_offset, size_t bytes) noexcept {
    return boundary([&] {
        auto& state = owner(life);
        requireSuccess(state.commitEpoch.admission(false));
        auto& src = child(registry().buffers, source, life);
        auto& dst = child(registry().buffers, destination, life);
        range(src, source_offset, bytes); range(dst, destination_offset, bytes);
        if (source == destination && bytes) {
            const auto distance = source_offset > destination_offset ? source_offset - destination_offset : destination_offset - source_offset;
            require(distance >= bytes);
        }
        child(registry().queues, queue, life)->copy(src, source_offset, dst, destination_offset, bytes, life.session, life.epoch);
        state.commitEpoch.record();
    });
}
NavatalaErrorCode navatala_gpu_exec_upload(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId destination, size_t offset, const void* bytes, size_t count) noexcept {
    return boundary([&] {
        auto& state = owner(life);
        requireSuccess(state.commitEpoch.admission(false)); require(bytes || !count);
        auto& dst = child(registry().buffers, destination, life); range(dst, offset, count);
        auto& q = child(registry().queues, queue, life);
        std::vector<std::uint8_t> snapshot(count);
        if (count) std::memcpy(snapshot.data(), bytes, count);
        q->upload(dst, offset, snapshot, life.session, life.epoch);
        state.commitEpoch.record();
    });
}
NavatalaErrorCode navatala_gpu_exec_download(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId source, size_t offset, size_t count, NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        auto& state = owner(life);
        requireSuccess(state.commitEpoch.admission(true)); require(output);
        auto& src = child(registry().buffers, source, life); range(src, offset, count);
        auto& q = child(registry().queues, queue, life);
        *output = insert(registry().downloads, life.context, [&] {
            return q->download(src, offset, count, life.session, life.epoch);
        });
        state.commitEpoch.record(*output, CommitEpoch::Kind::Download);
    });
}
NavatalaErrorCode navatala_gpu_exec_download_read(NavatalaGpuExecLifetime life, NavatalaGpuExecId download,
    void* output, size_t bytes) noexcept {
    return boundary([&] {
        owner(life);
        auto& value = child(registry().downloads, download, life);
        require((output || !bytes) && bytes == value->size());
        require(value->completed(), NAVATALA_TIMEOUT);
        require(value->ready(), NAVATALA_CANCELLED);
        const auto snapshot = value->read();
        if (bytes) std::memcpy(output, snapshot.data(), bytes);
    });
}
NavatalaErrorCode navatala_gpu_exec_download_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId download) noexcept {
    return boundary([&] {
        auto& epoch = owner(life).commitEpoch;
        auto& value = child(registry().downloads, download, life);
        require(value->completed(), NAVATALA_TIMEOUT);
        require(value->release(), NAVATALA_GPU_ERROR);
        registry().downloads.erase(download);
        epoch.releaseHandle();
    });
}
}
