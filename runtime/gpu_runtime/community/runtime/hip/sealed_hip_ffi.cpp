// SPDX-License-Identifier: Apache-2.0
// Community HIP entry points. The host supplies the verified manifest identity,
// target and compiler policy. HIP probes the selected device.
#include "navatala_gpu/exec.h"
#include "sealed_commit_epoch.h"
#include "sealed_hip_graph.h"
#include "sealed_value_snapshot.h"
#include "sealed_value_binding_error.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace {
using namespace GpuRuntime::Sealed;

constexpr std::uint32_t communityReceiptVersion = 1U | NAVATALA_GPU_EXEC_COMMUNITY_RECEIPT_BIT;
struct Refusal { NavatalaErrorCode code; };
void require(bool ok, NavatalaErrorCode code = NAVATALA_INVALID_PARAM) {
    if (!ok) throw Refusal{code};
}
void requireSuccess(NavatalaErrorCode code) {
    require(code == NAVATALA_SUCCESS, code);
}
struct Owner {
    std::shared_ptr<HipOwner> value;
    std::uint64_t session, epoch;
    CommitEpoch commitEpoch{};
};
template<class T> struct Child {
    T value;
    NavatalaGpuExecId owner{0};
};
struct DownloadChild : Child<std::shared_ptr<HipDownload>> {
    bool graphOwned{false};
};
struct ProgramSet {
    Manifest manifest;
    Admission admission;
    HipIdentity device;
};
struct Program {
    std::shared_ptr<const ProgramSet> admitted;
    std::shared_ptr<HipModule> module;
    std::string imageId;
};
struct Launch {
    std::shared_ptr<HipOwner> owner;
    std::shared_ptr<HipLaunchTicket> ticket;
    NavatalaGpuExecLaunchReceipt receipt{};
};
struct Graph {
    std::shared_ptr<const ProgramSet> admitted;
    std::shared_ptr<HipGraph> value;
    std::string topology, artifactInventory, packageIdentity;
    std::vector<GraphResource> resources{};
    bool v16{false};
};
struct GraphLaunch {
    std::shared_ptr<HipOwner> owner;
    std::shared_ptr<HipLaunchTicket> ticket;
    NavatalaGpuExecGraphReceipt receipt{};
    NavatalaGpuExecId readback{0};
};
struct Marker {
    NavatalaGpuExecId queue;
    std::shared_ptr<HipMarker> value;
};
struct Registry {
    std::mutex mutex;
    NavatalaGpuExecId next{1};
    std::map<NavatalaGpuExecId, Owner> owners;
    std::map<NavatalaGpuExecId, Child<std::shared_ptr<HipBuffer>>> buffers;
    std::map<NavatalaGpuExecId, Child<std::unique_ptr<HipQueue>>> queues;
    std::map<NavatalaGpuExecId, DownloadChild> downloads;
    std::map<NavatalaGpuExecId, std::shared_ptr<const ProgramSet>> admissions;
    std::map<NavatalaGpuExecId, Child<std::shared_ptr<Program>>> programs;
    std::map<NavatalaGpuExecId, Child<Launch>> launches;
    std::map<NavatalaGpuExecId, Child<Graph>> graphs;
    std::map<NavatalaGpuExecId, Child<GraphLaunch>> graphLaunches;
    std::map<NavatalaGpuExecId, Child<Marker>> markers;
    bool retireMarker(NavatalaGpuExecId id) {
        const auto found = markers.find(id);
        if (found == markers.end()) return true; // Explicitly released earlier.
        const auto queue = queues.find(found->second.value.queue);
        const auto context = owners.find(found->second.owner);
        if (queue == queues.end() || context == owners.end()) return false;
        if (!queue->second.value->releaseMarker(found->second.value.value,
                context->second.session, context->second.epoch)) return false;
        markers.erase(found);
        return true;
    }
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
std::shared_ptr<HipDownload>& externalDownload(Registry& state, NavatalaGpuExecId id,
                                              NavatalaGpuExecLifetime life) {
    const auto found = state.downloads.find(id);
    require(found != state.downloads.end() && found->second.owner == life.context &&
            !found->second.graphOwned, NAVATALA_INVALID_HANDLE);
    return found->second.value;
}
template<class Map, class F> NavatalaGpuExecId insert(Map& values, NavatalaGpuExecId parent, F create) {
    const auto id = registry().reserve();
    auto it = values.try_emplace(id).first;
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
void range(const std::shared_ptr<HipBuffer>& buffer, std::size_t offset, std::size_t count) {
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
std::vector<HipGraphValue> graphValues(NavatalaGpuExecLifetime life, const NavatalaGpuExecGraphValue* values,
    std::size_t count, const NavatalaGpuExecGraphTypedValue* typedValues = nullptr, bool typed = false) {
    if (typed) span(typedValues, count); else span(values, count);
    std::vector<HipGraphValue> result;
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
std::vector<HipBinding> valueBindingsV16(NavatalaGpuExecLifetime life,
    const std::vector<Argument>& arguments, const NavatalaGpuExecValueBindingV16* values, std::size_t count) {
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
    const auto snapshots = copyValueBindingsV16(arguments, references);
    std::vector<HipBinding> result;
    result.reserve(count);
    for (const auto& snapshot : snapshots) {
        HipBinding binding;
        binding.kind = snapshot.kind;
        if (snapshot.kind == ArgumentKind::Buffer) {
            if (snapshot.buffer) {
                binding.buffer = child(registry().buffers, snapshot.buffer, life);
                range(binding.buffer, snapshot.offset, snapshot.bytes);
            }
            binding.offset = snapshot.offset; binding.bytes = snapshot.bytes;
        } else {
            binding.value = snapshot.scalarBits;
            if (snapshot.kind == ArgumentKind::Aggregate) {
                binding.aggregateLayoutSha256 = snapshot.aggregateLayoutSha256;
                binding.aggregateBytes = snapshot.valueBytes;
            }
        }
        result.push_back(std::move(binding));
    }
    return result;
}
std::vector<HipGraphValue> graphValuesV16(NavatalaGpuExecLifetime life,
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
    std::vector<HipGraphValue> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        result.push_back({values[i].coordinate, std::move(copied[i])});
    return result;
}
std::vector<std::uint8_t> graphFills(const std::uint8_t* fills, std::size_t count) {
    span(fills, count);
    require(count <= std::vector<std::uint8_t>{}.max_size());
    return count ? std::vector<std::uint8_t>(fills, fills + count) : std::vector<std::uint8_t>{};
}
GraphPlan graphPlan(const Admission& admission, const NavatalaGpuExecGraphDescriptor& descriptor,
    const NavatalaGpuExecGraphResourceKind* kinds = nullptr, std::size_t kindCount = 0,
    const NavatalaGpuExecGraphResourceKindV16* kindsV16 = nullptr, bool v16 = false,
    std::optional<GraphBinding> readback = std::nullopt) {
    if (v16) span(kindsV16, kindCount); else span(kinds, kindCount);
    span(descriptor.resources, descriptor.resource_count); span(descriptor.nodes, descriptor.node_count);
    std::vector<GraphResource> resources;
    std::vector<GraphNode> nodes;
    require(descriptor.resource_count <= resources.max_size() && descriptor.node_count <= nodes.max_size());
    for (std::size_t i = 0; i < descriptor.resource_count; ++i)
        resources.push_back({descriptor.resources[i].coordinate, descriptor.resources[i].bytes});
    for (std::size_t i = 0; i < kindCount; ++i) {
        const auto ordinal = v16 ? kindsV16[i].ordinal : kinds[i].ordinal;
        const auto previous = i ? (v16 ? kindsV16[i-1].ordinal : kinds[i-1].ordinal) : 0;
        const auto kind = v16 ? kindsV16[i].kind : kinds[i].kind;
        require(ordinal < resources.size() && (!i || previous < ordinal));
        require((kind >= NAVATALA_GPU_EXEC_ARGUMENT_U32 && kind <= NAVATALA_GPU_EXEC_ARGUMENT_F64) ||
            (v16 && kind == NAVATALA_GPU_EXEC_ARGUMENT_AGGREGATE_V16));
        resources[ordinal].kind = static_cast<ArgumentKind>(kind);
        if (v16) {
            resources[ordinal].aggregateLayoutSha256 = text(kindsV16[i].layout_sha256);
            require(kind == NAVATALA_GPU_EXEC_ARGUMENT_AGGREGATE_V16 || resources[ordinal].aggregateLayoutSha256.empty());
        }
    }
    for (std::size_t i = 0; i < descriptor.node_count; ++i) {
        const auto& input = descriptor.nodes[i];
        require(input.kind != NAVATALA_GPU_EXEC_GRAPH_BOUNDED_IF, NAVATALA_NOT_IMPLEMENTED);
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
    return GraphPlan::admit(admission, resources, nodes, readback);
}
std::vector<std::string> flags(const NavatalaGpuExecText* values, std::size_t count) {
    span(values, count);
    std::vector<std::string> result;
    require(count <= result.max_size()); result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) result.push_back(text(values[i]));
    return result;
}
Manifest manifest(const NavatalaGpuExecManifest& value, const NavatalaGpuExecHipImage* hip, std::size_t hipCount) {
    Manifest result{text(value.package_id), text(value.build_record_sha256), text(value.projection_sha256),
                    text(value.profile), {}};
    span(value.images, value.image_count); span(hip, hipCount);
    require(value.image_count == hipCount && value.image_count <= result.modules.max_size());
    result.modules.reserve(value.image_count);
    for (std::size_t i = 0; i < value.image_count; ++i) {
        const auto& image = value.images[i];
        const auto& facts = hip[i];
        require(image.kind == NAVATALA_GPU_EXEC_HSACO && image.ptx_absent == 0);
        require(facts.image_ordinal == i && facts.bundle_absent <= 1 && facts.single_target <= 1);
        result.modules.push_back({text(image.id), Kind::Hsaco, text(image.sha256), text(image.architecture),
            text(image.entry), text(image.abi_sha256), flags(image.compile_flags, image.compile_flag_count),
            text(image.inspection_sha256), text(image.inspected_artifact_sha256), false});
        require(image.abi_bound <= 1);
        span(image.arguments, image.argument_count);
        auto& module = result.modules.back();
        module.abiBound = image.abi_bound == 1;
        module.bundleAbsent = facts.bundle_absent == 1;
        module.singleTarget = facts.single_target == 1;
        module.wavefrontSize = facts.wavefront_size;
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
    NavatalaGpuExecId graphId, const HipOwner& context, const Graph& graph) {

    require(bool(graph.value));
    const auto values = graph.value->valuesIdentity();
    NavatalaGpuExecGraphReceipt r{};
    r.version = communityReceiptVersion; r.lowering = 2; r.completion = NAVATALA_GPU_EXEC_PENDING;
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
std::string artifactInventory(const ProgramSet& set, const std::map<std::string, std::shared_ptr<HipModule>>& modules) {
    Digest inventory; inventory.string("navatala-sealed-graph-artifacts-v1"); inventory.integer(modules.size());
    for (const auto& module : modules) {
        const auto image = std::find_if(set.manifest.modules.begin(), set.manifest.modules.end(),
            [&](const Module& value) { return value.id == module.first; });
        require(image != set.manifest.modules.end());
        inventory.string(image->id); inventory.string(image->sha256); inventory.string(image->abiSha256);
    }
    return inventory.finish();
}

void admitPrograms(int ordinal, const NavatalaGpuExecManifest* input,
    const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipeCount,
    const NavatalaGpuExecArgumentKind* kinds, size_t kindCount,
    const NavatalaGpuExecHipImage* hip, size_t hipCount,
    NavatalaGpuExecId* output,
    const NavatalaGpuExecArgumentKindV16* kindsV16 = nullptr, bool v16 = false) {
    require(ordinal >= 0 && input && authority && output);
    require(!recipes && recipeCount == 0);
    auto record = manifest(*input, hip, hipCount);
    if (v16) span(kindsV16, kindCount); else span(kinds, kindCount);
    std::pair<std::uint64_t, std::uint64_t> previous{};
    for (size_t i = 0; i < kindCount; ++i) {
        const auto imageOrdinal = v16 ? kindsV16[i].image_ordinal : kinds[i].image_ordinal;
        const auto argumentOrdinal = v16 ? kindsV16[i].argument_ordinal : kinds[i].argument_ordinal;
        const auto kind = v16 ? kindsV16[i].kind : kinds[i].kind;
        const auto key = std::make_pair(imageOrdinal, argumentOrdinal);
        require(i == 0 || previous < key);
        require(imageOrdinal < record.modules.size());
        auto& module = record.modules[imageOrdinal];
        require(module.abiBound && argumentOrdinal < module.arguments.size());
        require((kind >= NAVATALA_GPU_EXEC_ARGUMENT_U32 && kind <= NAVATALA_GPU_EXEC_ARGUMENT_F64) ||
            (v16 && kind == NAVATALA_GPU_EXEC_ARGUMENT_AGGREGATE_V16));
        auto& argument = module.arguments[argumentOrdinal];
        argument.kind = static_cast<ArgumentKind>(kind);
        if (v16) {
            argument.aggregateLayoutSha256 = text(kindsV16[i].layout_sha256);
            require(kind == NAVATALA_GPU_EXEC_ARGUMENT_AGGREGATE_V16 || argument.aggregateLayoutSha256.empty());
        }
        previous = key;
    }

    const auto manifestSha256 = text(authority->manifest_sha256);
    const auto architecture = text(authority->architecture);
    const auto compilerFlags = flags(authority->compile_flags, authority->compile_flag_count);
    auto admission = Admission::admitCommunity(record, manifestSha256, architecture, compilerFlags);
    const auto device = HipOwner::probe(ordinal);
    require(device.architecture == architecture, NAVATALA_PERMISSION_DENIED);
    auto result = std::make_shared<ProgramSet>(ProgramSet{
        std::move(record), std::move(admission), device});
    auto& state = registry();
    const auto id = state.reserve();
    state.admissions.emplace(id, std::move(result));
    *output = id;
}
NavatalaErrorCode notImplemented() noexcept { return NAVATALA_NOT_IMPLEMENTED; }
}

extern "C" {
static NavatalaErrorCode createGraph(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor, const NavatalaGpuExecId* programIds, size_t programCount,
    const NavatalaGpuExecGraphValue* values, size_t valueCount, const uint8_t* fills, size_t fillCount,
    NavatalaGpuExecId* output, const NavatalaGpuExecGraphResourceKind* kinds, size_t kindCount,
    const NavatalaGpuExecGraphTypedValue* typedValues, bool typed,
    const NavatalaGpuExecGraphResourceKindV16* kindsV16 = nullptr,
    const NavatalaGpuExecGraphTypedValueV16* valuesV16 = nullptr, bool v16 = false,
    std::optional<GraphBinding> readback = std::nullopt) noexcept {
    return boundary([&] {
        auto context = owner(life).value;
        require(descriptor && output); span(programIds, programCount);
        const auto found = registry().admissions.find(admission);
        require(found != registry().admissions.end(), NAVATALA_INVALID_HANDLE);
        const auto& set = found->second;
        const auto& device = context->identity();
        require(device.uuid == set->device.uuid && device.architecture == set->device.architecture && device.driverVersion == set->device.driverVersion);
        const auto plan = graphPlan(set->admission, *descriptor, kinds, kindCount, kindsV16, v16, readback);
        std::map<std::string, std::shared_ptr<HipModule>> modules;
        for (std::size_t i = 0; i < programCount; ++i) {
            const auto& program = child(registry().programs, programIds[i], life);
            require(program->admitted == set && modules.emplace(program->imageId, program->module).second);
        }
        auto bindings = v16 ? graphValuesV16(life, valuesV16, valueCount, plan.resources())
                            : graphValues(life, values, valueCount, typedValues, typed);
        auto fillBytes = graphFills(fills, fillCount);
        Graph record{set, {}, plan.identity(), artifactInventory(*set, modules),
            sha256({set->manifest.packageId.begin(), set->manifest.packageId.end()})};
        if (v16) record.resources = plan.resources();
        record.v16 = v16;
        *output = insert(registry().graphs, life.context, [&] {
            record.value = v16 ? HipGraph::createV16(context, plan, std::move(modules), bindings, fillBytes, life.session, life.epoch)
                               : HipGraph::create(context, plan, std::move(modules), bindings, fillBytes, life.session, life.epoch);
            return std::move(record);
        });
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_create(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor, const NavatalaGpuExecId* programs, size_t programCount,
    const NavatalaGpuExecGraphValue* values, size_t valueCount, const uint8_t* fills, size_t fillCount,
    NavatalaGpuExecId* output) noexcept {
    return createGraph(life, admission, descriptor, programs, programCount, values, valueCount,
        fills, fillCount, output, nullptr, 0, nullptr, false);
}
NavatalaErrorCode navatala_gpu_exec_graph_create_with_readback_v1(NavatalaGpuExecLifetime life,
    NavatalaGpuExecId admission, const NavatalaGpuExecGraphDescriptor* descriptor,
    const NavatalaGpuExecId* programs, size_t programCount, const NavatalaGpuExecGraphValue* values,
    size_t valueCount, const uint8_t* fills, size_t fillCount, const NavatalaGpuExecGraphBinding* readback,
    NavatalaGpuExecId* output) noexcept {
    if (!readback || !readback->resource || !readback->bytes || readback->bytes > GraphPlan::maxReadbackBytes)
        return NAVATALA_INVALID_PARAM;
    return createGraph(life, admission, descriptor, programs, programCount, values, valueCount,
        fills, fillCount, output, nullptr, 0, nullptr, false, nullptr, nullptr, false,
        GraphBinding{readback->resource, readback->offset, readback->bytes});
}
NavatalaErrorCode navatala_gpu_exec_graph_create_typed(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor, const NavatalaGpuExecGraphResourceKind* kinds, size_t kindCount,
    const NavatalaGpuExecId* programs, size_t programCount, const NavatalaGpuExecGraphTypedValue* values,
    size_t valueCount, const uint8_t* fills, size_t fillCount, NavatalaGpuExecId* output) noexcept {
    return createGraph(life, admission, descriptor, programs, programCount, nullptr, valueCount,
        fills, fillCount, output, kinds, kindCount, values, true);
}
NavatalaErrorCode navatala_gpu_exec_graph_create_typed_v16(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor, const NavatalaGpuExecGraphResourceKindV16* kinds, size_t kindCount,
    const NavatalaGpuExecId* programs, size_t programCount, const NavatalaGpuExecGraphTypedValueV16* values,
    size_t valueCount, const uint8_t* fills, size_t fillCount, NavatalaGpuExecId* output) noexcept {
    return createGraph(life, admission, descriptor, programs, programCount, nullptr, valueCount,
        fills, fillCount, output, nullptr, kindCount, nullptr, false, kinds, values, true);
}
NavatalaErrorCode navatala_gpu_exec_graph_update(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    const NavatalaGpuExecGraphValue* values, size_t valueCount, const uint8_t* fills, size_t fillCount) noexcept {
    return boundary([&] {
        owner(life);
        auto& graph = child(registry().graphs, id, life);
        require(bool(graph.value) && !graph.v16);
        graph.value->update(graphValues(life, values, valueCount), graphFills(fills, fillCount), life.session, life.epoch);
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_update_typed(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    const NavatalaGpuExecGraphTypedValue* values, size_t valueCount, const uint8_t* fills, size_t fillCount) noexcept {
    return boundary([&] {
        owner(life);
        auto& graph = child(registry().graphs, id, life);
        require(bool(graph.value) && !graph.v16);
        graph.value->update(graphValues(life, nullptr, valueCount, values, true),
            graphFills(fills, fillCount), life.session, life.epoch);
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_update_typed_v16(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    const NavatalaGpuExecGraphTypedValueV16* values, size_t valueCount, const uint8_t* fills, size_t fillCount) noexcept {
    return boundary([&] {
        owner(life);
        auto& graph = child(registry().graphs, id, life);
        require(bool(graph.value) && graph.v16);
        graph.value->update(graphValuesV16(life, values, valueCount, graph.resources),
            graphFills(fills, fillCount), life.session, life.epoch);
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
        const bool withReadback = graph.value && graph.value->hasReadback();
        if (withReadback) requireSuccess(state.commitEpoch.admissionFor(2, 2));
        GraphLaunch launch; launch.owner = context;
        auto& r = launch.receipt;
        r = graphIdentity(life, queueId, graphId, *context, graph);
        r.occurrence = registry().reserve();
        const auto downloadId = withReadback ? registry().reserve() : 0;
        launch.readback = downloadId;
        Digest command;
        command.string("navatala-sealed-graph-replay-v1");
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
            if (withReadback) {
                auto& download = registry().downloads.try_emplace(downloadId).first->second;
                download.owner = life.context;
                download.graphOwned = true;
                record.ticket = queue->replay(graph.value, life.session, life.epoch, &download.value);
            }
            else record.ticket = queue->replay(graph.value, life.session, life.epoch);
            if (record.ticket->graphTopology() != record.receipt.topology_sha256 || record.ticket->graphValues() != record.receipt.values_sha256) {
                context->quarantine(); throw Refusal{NAVATALA_GPU_ERROR};
            }
        } catch (...) {
            if (withReadback) registry().downloads.erase(downloadId);
            registry().graphLaunches.erase(inserted);
            throw;
        }
        state.commitEpoch.record(id, CommitEpoch::Kind::GraphLaunch);
        if (withReadback) state.commitEpoch.record(downloadId, CommitEpoch::Kind::Download);
        *output = id;
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_receipt(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    NavatalaGpuExecGraphReceipt* output) noexcept {
    return boundary([&] {
        owner(life); require(output);
        const auto& launch = child(registry().graphLaunches, id, life);
        auto result = launch.receipt;
        result.completion = launch.ticket->status() == HipCompletion::Complete ? NAVATALA_GPU_EXEC_COMPLETE :
            launch.ticket->status() == HipCompletion::Failed ? NAVATALA_GPU_EXEC_FAILED : NAVATALA_GPU_EXEC_PENDING;
        *output = result;
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_receipt_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId id) noexcept {
    return boundary([&] {
        auto& epoch = owner(life).commitEpoch;
        const auto& launch = child(registry().graphLaunches, id, life);
        require(launch.ticket->status() != HipCompletion::Pending, NAVATALA_TIMEOUT);
        if (launch.readback) {
            const auto& download = child(registry().downloads, launch.readback, life);
            require(download->release(), NAVATALA_GPU_ERROR);
            registry().downloads.erase(launch.readback);
            epoch.releaseHandle();
        }
        registry().graphLaunches.erase(id);
        epoch.releaseHandle();
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_readback_v1(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    void* output, size_t bytes) noexcept {
    return boundary([&] {
        owner(life);
        const auto& launch = child(registry().graphLaunches, id, life);
        require(launch.readback, NAVATALA_INVALID_HANDLE);
        const auto& download = child(registry().downloads, launch.readback, life);
        require(output && bytes == download->size());
        require(download->completed(), NAVATALA_TIMEOUT);
        require(download->ready(), NAVATALA_CANCELLED);
        const auto result = download->read();
        std::memcpy(output, result.data(), bytes);
    });
}
NavatalaErrorCode navatala_gpu_exec_graph_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId id) noexcept {
    return boundary([&] {
        auto context = owner(life).value;
        auto& graph = child(registry().graphs, id, life);
        require(bool(graph.value));
        const bool closed = graph.value->close(life.session, life.epoch);
        require(closed, context->quarantined() ? NAVATALA_GPU_ERROR : NAVATALA_TIMEOUT);
        registry().graphs.erase(id);
    });
}
// A CUBIN admission cannot supply the mandatory HIP image facts.
NavatalaErrorCode navatala_gpu_exec_programs_admit(int, const NavatalaGpuExecManifest*, const NavatalaGpuExecCommunityAuthority*, NavatalaGpuExecId*) noexcept { return notImplemented(); }
NavatalaErrorCode navatala_gpu_exec_programs_admit_typed(int, const NavatalaGpuExecManifest*, const NavatalaGpuExecCommunityAuthority*, const NavatalaGpuExecText*, size_t, const NavatalaGpuExecArgumentKind*, size_t, NavatalaGpuExecId*) noexcept { return notImplemented(); }
NavatalaErrorCode navatala_gpu_exec_programs_admit_typed_v16(int, const NavatalaGpuExecManifest*, const NavatalaGpuExecCommunityAuthority*, const NavatalaGpuExecText*, size_t, const NavatalaGpuExecArgumentKindV16*, size_t, NavatalaGpuExecId*) noexcept { return notImplemented(); }

static NavatalaErrorCode launchBound(NavatalaGpuExecLifetime life, NavatalaGpuExecId queueId,
    NavatalaGpuExecId programId, const NavatalaGpuExecLaunchShape* inputShape,
    const NavatalaGpuExecBinding* inputBindings, const NavatalaGpuExecValueBinding* typedBindings,
    bool typed, size_t count, NavatalaGpuExecId* output,
    const NavatalaGpuExecValueBindingV16* bindingsV16 = nullptr, bool v16 = false) noexcept {
    return boundary([&] {
        auto& context = owner(life);
        require(inputShape && output);
        requireSuccess(context.commitEpoch.admission(true));
        if (v16) span(bindingsV16, count);
        else if (typed) span(typedBindings, count); else span(inputBindings, count);
        auto& queue = child(registry().queues, queueId, life);
        auto& program = child(registry().programs, programId, life);
        HipLaunchShape shape{{inputShape->grid[0], inputShape->grid[1], inputShape->grid[2]},
            {inputShape->block[0], inputShape->block[1], inputShape->block[2]}, inputShape->shared_bytes};
        std::vector<HipBinding> bindings;
        require(count <= bindings.max_size()); bindings.reserve(count);
        if (v16) {
            const auto* arguments = program->admitted->admission.arguments(program->imageId);
            require(arguments);
            bindings = valueBindingsV16(life, *arguments, bindingsV16, count);
        }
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
            const auto binding = v16 ? bindingsV16[i].binding : typed ? typedBindings[i].binding : inputBindings[i];
            if (!v16) {
                const auto kind = typed ? typedBindings[i].kind : 0U;
                const auto value = typed ? typedBindings[i].value : 0U;
                require(kind <= NAVATALA_GPU_EXEC_ARGUMENT_F64);
                require(kind == NAVATALA_GPU_EXEC_ARGUMENT_BUFFER ? value == 0 :
                    binding.buffer == 0 && binding.offset == 0 && binding.bytes == 0);
                require(kind != NAVATALA_GPU_EXEC_ARGUMENT_U32 || value <= std::numeric_limits<std::uint32_t>::max());
                bindings.push_back({binding.buffer ? child(registry().buffers, binding.buffer, life) : nullptr,
                    binding.offset, binding.bytes, static_cast<ArgumentKind>(kind), value});
            }
            integer(binding.buffer); integer(binding.offset); integer(binding.bytes);
        }
        if (std::any_of(bindings.begin(), bindings.end(), [](const auto& b) { return b.kind != ArgumentKind::Buffer; })) {
            string("navatala-sealed-direct-values-v1");
            for (const auto& binding : bindings) {
                integer(static_cast<std::uint32_t>(binding.kind)); integer(binding.value);
            }
        }
        const auto aggregates = std::count_if(bindings.begin(), bindings.end(),
            [](const HipBinding& binding) { return binding.kind == ArgumentKind::Aggregate; });
        if (aggregates) {
            string("navatala-sealed-direct-aggregate-values-v1"); integer(aggregates);
            for (std::size_t i = 0; i < bindings.size(); ++i) if (bindings[i].kind == ArgumentKind::Aggregate) {
                integer(i); string(bindings[i].aggregateLayoutSha256); integer(bindings[i].aggregateBytes.size());
                command.insert(command.end(), bindings[i].aggregateBytes.begin(), bindings[i].aggregateBytes.end());
            }
        }
        const auto occurrence = registry().reserve(); integer(occurrence);
        Launch record; record.owner = context.value;
        auto& receipt = record.receipt;
        receipt.version = communityReceiptVersion; receipt.lowering = 1;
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
        try {
            inserted->second.value.ticket = v16 ? queue->launchV16(program->module, shape, bindings, life.session, life.epoch)
                                               : queue->launch(program->module, shape, bindings, life.session, life.epoch);
        }
        catch (...) { registry().launches.erase(inserted); throw; }
        context.commitEpoch.record(occurrence, CommitEpoch::Kind::Launch);
        *output = occurrence;
    });
}
NavatalaErrorCode navatala_gpu_exec_launch(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId program, const NavatalaGpuExecLaunchShape* shape,
    const NavatalaGpuExecBinding* bindings, size_t count, NavatalaGpuExecId* output) noexcept {
    return launchBound(life, queue, program, shape, bindings, nullptr, false, count, output);
}
NavatalaErrorCode navatala_gpu_exec_launch_typed(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId program, const NavatalaGpuExecLaunchShape* shape,
    const NavatalaGpuExecValueBinding* bindings, size_t count, NavatalaGpuExecId* output) noexcept {
    return launchBound(life, queue, program, shape, nullptr, bindings, true, count, output);
}
NavatalaErrorCode navatala_gpu_exec_launch_typed_v16(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId program, const NavatalaGpuExecLaunchShape* shape,
    const NavatalaGpuExecValueBindingV16* bindings, size_t count, NavatalaGpuExecId* output) noexcept {
    return launchBound(life, queue, program, shape, nullptr, nullptr, false, count, output, bindings, true);
}
NavatalaErrorCode navatala_gpu_exec_launch_receipt(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    NavatalaGpuExecLaunchReceipt* output) noexcept {
    return boundary([&] {
        owner(life); require(output);
        const auto& value = child(registry().launches, id, life);
        auto result = value.receipt;
        result.completion = value.ticket->status() == HipCompletion::Complete ? NAVATALA_GPU_EXEC_COMPLETE :
            value.ticket->status() == HipCompletion::Failed ? NAVATALA_GPU_EXEC_FAILED : NAVATALA_GPU_EXEC_PENDING;
        *output = result;
    });
}
NavatalaErrorCode navatala_gpu_exec_launch_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId id) noexcept {
    return boundary([&] {
        auto& epoch = owner(life).commitEpoch;
        const auto& value = child(registry().launches, id, life);
        require(value.ticket->status() != HipCompletion::Pending, NAVATALA_TIMEOUT);
        registry().launches.erase(id);
        epoch.releaseHandle();
    });
}
NavatalaErrorCode navatala_gpu_exec_programs_admit_hip(int ordinal, const NavatalaGpuExecManifest* input,
    const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipeCount,
    const NavatalaGpuExecArgumentKind* kinds, size_t kindCount,
    const NavatalaGpuExecHipImage* hip, size_t hipCount,
    NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        require(hip && hipCount != 0);
        admitPrograms(ordinal, input, authority, recipes, recipeCount, kinds, kindCount,
                      hip, hipCount, output);
    });
}
NavatalaErrorCode navatala_gpu_exec_programs_admit_hip_v16(int ordinal, const NavatalaGpuExecManifest* input,
    const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipeCount,
    const NavatalaGpuExecArgumentKindV16* kinds, size_t kindCount,
    const NavatalaGpuExecHipImage* hip, size_t hipCount,
    NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        require(hip && hipCount != 0);
        admitPrograms(ordinal, input, authority, recipes, recipeCount, nullptr, kindCount,
                      hip, hipCount, output, kinds, true);
    });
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
        require(kind == NAVATALA_GPU_EXEC_HSACO && output && bytes && count);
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
            HipLoader loader(set->admission, context);
            result->module = loader.load(name, Kind::Hsaco, snapshot, life.session, life.epoch);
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
        const auto identity = HipOwner::probe(ordinal);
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
        HipIdentity identity{bounded(expected->architecture), bounded(expected->uuid), expected->driver_version, {}};
        require(identity.driverVersion > 0);
        auto& state = registry();
        const auto id = state.reserve();
        auto it = state.owners.try_emplace(id).first;
        try { it->second = {HipOwner::create(ordinal, identity, session, epoch), session, epoch}; }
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
        require(HipQueue::contextIdle(state.value), NAVATALA_TIMEOUT);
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
        require(HipQueue::contextIdle(state.value), NAVATALA_TIMEOUT);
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
            return HipBuffer::allocate(value, bytes, life.session, life.epoch);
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
            return HipQueue::create(value, life.session, life.epoch);
        });
    });
}
NavatalaErrorCode navatala_gpu_exec_queue_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue) noexcept {
    return boundary([&] {
        auto& value = owner(life).value;
        for (const auto& entry : registry().markers)
            require(entry.second.owner != life.context || entry.second.value.queue != queue, NAVATALA_TIMEOUT);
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
        *output = status == HipCompletion::Pending ? NAVATALA_GPU_EXEC_PENDING :
                  status == HipCompletion::Complete ? NAVATALA_GPU_EXEC_COMPLETE : NAVATALA_GPU_EXEC_FAILED;
    });
}
NavatalaErrorCode navatala_gpu_exec_marker_record_v17(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId* output) noexcept {
    return boundary([&] {
        auto& state = owner(life); require(output);
        // Ceiling before any submission; a refusal consumes nothing.
        requireSuccess(state.commitEpoch.admission(true));
        auto& q = child(registry().queues, queue, life);
        *output = insert(registry().markers, life.context, [&] {
            return Marker{queue, q->recordMarker(life.session, life.epoch)};
        });
        // Recorded only after success: a failed marker (e.g. empty queue) consumes nothing.
        state.commitEpoch.record(*output, CommitEpoch::Kind::Marker);
    });
}
NavatalaErrorCode navatala_gpu_exec_marker_query_v17(NavatalaGpuExecLifetime life, NavatalaGpuExecId id,
    NavatalaGpuExecCompletion* output) noexcept {
    return boundary([&] {
        owner(life); require(output);
        auto& marker = child(registry().markers, id, life);
        auto& q = child(registry().queues, marker.queue, life);
        const auto state = q->queryMarker(marker.value, life.session, life.epoch);
        *output = state == HipCompletion::Pending ? NAVATALA_GPU_EXEC_PENDING :
                  state == HipCompletion::Complete ? NAVATALA_GPU_EXEC_COMPLETE : NAVATALA_GPU_EXEC_FAILED;
    });
}
NavatalaErrorCode navatala_gpu_exec_marker_release_v17(NavatalaGpuExecLifetime life, NavatalaGpuExecId id) noexcept {
    return boundary([&] {
        auto& epoch = owner(life).commitEpoch;
        auto& marker = child(registry().markers, id, life);
        require(marker.value->status() != HipCompletion::Pending, NAVATALA_TIMEOUT);
        auto& q = child(registry().queues, marker.queue, life);
        require(q->releaseMarker(marker.value, life.session, life.epoch), NAVATALA_GPU_ERROR);
        registry().markers.erase(id);
        epoch.releaseHandle();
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
        requireSuccess(state.commitEpoch.admission(true));
        require(output);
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
        auto& value = externalDownload(registry(), download, life);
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
        auto& value = externalDownload(registry(), download, life);
        require(value->completed(), NAVATALA_TIMEOUT);
        require(value->release(), NAVATALA_GPU_ERROR);
        registry().downloads.erase(download);
        epoch.releaseHandle();
    });
}
}
