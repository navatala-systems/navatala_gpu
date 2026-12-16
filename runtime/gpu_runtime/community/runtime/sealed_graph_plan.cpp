// SPDX-License-Identifier: Apache-2.0
#include "sealed_graph_plan.h"
#include <algorithm>
#include <map>
#include <stdexcept>

namespace GpuRuntime::Sealed {
namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
class Digest {
public:
    void integer(std::uint64_t value) {
        for (unsigned i = 0; i < 8; ++i) bytes_.push_back(static_cast<std::uint8_t>(value >> (8*i)));
    }
    void text(const std::string& value) {
        integer(value.size()); bytes_.insert(bytes_.end(), value.begin(), value.end());
    }
    void raw(const std::vector<std::uint8_t>& value) {
        bytes_.insert(bytes_.end(), value.begin(), value.end());
    }
    std::string finish() const { return sha256(bytes_); }
    std::size_t size() const { return bytes_.size(); }
    std::string shapeFrom(std::size_t offset) const {
        Digest shape;
        shape.text("navatala-sealed-graph-shape-v1");
        shape.bytes_.insert(shape.bytes_.end(), bytes_.begin() + offset, bytes_.end());
        return shape.finish();
    }
private:
    std::vector<std::uint8_t> bytes_;
};
bool overlaps(std::uint64_t a, std::uint64_t an, std::uint64_t b, std::uint64_t bn) {
    return an && bn && (a <= b ? b-a < an : a-b < bn);
}
bool layoutDigest(const std::string& value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}
}

GraphPlan GraphPlan::admit(const Admission& programs, const std::vector<GraphResource>& resources,
                            const std::vector<GraphNode>& nodes, std::optional<GraphBinding> readback) {
    require(!nodes.empty(), "empty community graph");
    GraphPlan plan;
    plan.programsIdentity_ = programs.identity();
    plan.architecture_ = programs.architecture();
    plan.resources_ = resources; plan.nodes_ = nodes;
    std::map<std::uint64_t, std::uint64_t> extents;
    std::map<std::uint64_t, ArgumentKind> kinds;
    std::map<std::uint64_t, std::string> layouts;
    bool hasValues = false;
    bool hasAggregates = false;
    Digest digest; digest.text("navatala-sealed-graph-topology-v1"); digest.text(programs.identity());
    const auto shapeStart = digest.size();
    digest.integer(resources.size());
    for (const auto& resource : resources) {
        require(resource.coordinate && resource.bytes && extents.emplace(resource.coordinate, resource.bytes).second,
                "invalid or duplicate graph resource");
        require(resource.kind == ArgumentKind::Buffer || resource.kind == ArgumentKind::U32 ||
                resource.kind == ArgumentKind::U64 || resource.kind == ArgumentKind::F64 ||
                resource.kind == ArgumentKind::Aggregate, "unknown graph resource kind");
        if (resource.kind != ArgumentKind::Buffer) {
            if (resource.kind == ArgumentKind::Aggregate) {
                const bool admittedWidth = resource.bytes == 112U || resource.bytes == 288U;
                require(admittedWidth &&
                        layoutDigest(resource.aggregateLayoutSha256), "invalid graph aggregate layout");
                hasAggregates = true;
            } else {
                require(resource.bytes == (resource.kind == ArgumentKind::U32 ? 4U : 8U), "graph value width differs");
            }
            hasValues = true;
        }
        require(resource.kind == ArgumentKind::Aggregate || resource.aggregateLayoutSha256.empty(),
                "aggregate graph layout on another kind");
        kinds.emplace(resource.coordinate, resource.kind);
        layouts.emplace(resource.coordinate, resource.aggregateLayoutSha256);
        digest.integer(resource.coordinate); digest.integer(resource.bytes);
    }
    digest.integer(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto& node = nodes[i];
        require(node.kind == GraphKind::Kernel || node.kind == GraphKind::Fill || node.kind == GraphKind::Copy,
                "unsupported community graph node");
        plan.ancestors_.emplace_back();
        require(std::is_sorted(node.predecessors.begin(), node.predecessors.end()), "noncanonical graph edges");
        require(std::adjacent_find(node.predecessors.begin(), node.predecessors.end()) == node.predecessors.end(),
                "duplicate graph edge");
        digest.integer(static_cast<std::uint32_t>(node.kind)); digest.integer(node.predecessors.size());
        for (const auto predecessor : node.predecessors) {
            require(predecessor < i, "graph edge is not topologically ordered");
            plan.ancestors_.back().insert(predecessor);
            plan.ancestors_.back().insert(plan.ancestors_[predecessor].begin(), plan.ancestors_[predecessor].end());
            digest.integer(predecessor);
        }
        const std::vector<Argument>* arguments = nullptr;
        if (node.kind == GraphKind::Kernel) {
            arguments = programs.arguments(node.module);
            require(arguments && arguments->size() == node.bindings.size(), "graph kernel ABI is not bound");
            for (std::size_t axis = 0; axis < 3; ++axis)
                require(node.grid[axis] && node.block[axis], "zero graph kernel dimension");
        } else {
            require(node.module.empty() && node.sharedBytes == 0 &&
                    node.grid == std::array<std::uint32_t, 3>{} && node.block == std::array<std::uint32_t, 3>{},
                    "kernel fields on graph memory node");
            require(node.bindings.size() == (node.kind == GraphKind::Fill ? 1U : 2U), "graph memory binding count");
            if (node.kind == GraphKind::Copy)
                require(node.bindings[0].bytes == node.bindings[1].bytes, "graph copy extents differ");
        }
        digest.text(node.module);
        for (const auto dimension : node.grid) digest.integer(dimension);
        for (const auto dimension : node.block) digest.integer(dimension);
        digest.integer(node.sharedBytes); digest.integer(node.bindings.size());
        plan.writes_.emplace_back();
        for (std::size_t j = 0; j < node.bindings.size(); ++j) {
            const auto& binding = node.bindings[j];
            const auto resource = extents.find(binding.resource);
            const bool absent = !binding.resource && !binding.offset && !binding.bytes && arguments && !(*arguments)[j].required;
            require(absent || (resource != extents.end() && binding.offset <= resource->second &&
                    binding.bytes <= resource->second - binding.offset), "graph binding exceeds resource");
            const auto kind = absent ? ArgumentKind::Buffer : kinds.at(binding.resource);
            if (arguments) {
                const auto& arg = (*arguments)[j];
                require(kind == arg.kind, "graph argument passing kind differs");
                if (kind != ArgumentKind::Buffer)
                    require(binding.offset == 0 && binding.bytes == resource->second, "partial graph value binding");
                if (kind == ArgumentKind::Aggregate)
                    require(layouts.at(binding.resource) == arg.aggregateLayoutSha256,
                            "graph aggregate argument layout differs");
                require(arg.memoryKind == 0, "graph binding requires device memory");
                require(absent || (binding.bytes >= arg.minimumBytes &&
                        (!arg.maximumBytes || binding.bytes <= arg.maximumBytes)), "graph binding differs from ABI extent");
                plan.writes_.back().push_back(arg.access != 0);
            } else {
                require(kind == ArgumentKind::Buffer, "graph memory operation requires buffers");
                plan.writes_.back().push_back(node.kind == GraphKind::Fill || j == 1);
            }
            digest.integer(binding.resource); digest.integer(binding.offset); digest.integer(binding.bytes);
        }
    }
    if (hasValues) {
        digest.text("navatala-sealed-graph-resource-kinds-v1");
        digest.integer(resources.size());
        for (const auto& resource : resources) digest.integer(static_cast<std::uint32_t>(resource.kind));
    }
    if (hasAggregates) {
        digest.text("navatala-sealed-graph-aggregate-layouts-v1");
        digest.integer(std::count_if(resources.begin(), resources.end(),
            [](const GraphResource& resource) { return resource.kind == ArgumentKind::Aggregate; }));
        for (std::size_t i = 0; i < resources.size(); ++i) if (resources[i].kind == ArgumentKind::Aggregate) {
            digest.integer(i); digest.text(resources[i].aggregateLayoutSha256);
        }
    }
    if (readback) {
        const auto extent = extents.find(readback->resource);
        require(extent != extents.end() && kinds.at(readback->resource) == ArgumentKind::Buffer &&
                readback->bytes && readback->bytes <= maxReadbackBytes &&
                readback->offset <= extent->second && readback->bytes <= extent->second - readback->offset,
                "invalid graph readback view");
        plan.readback_ = readback;
        digest.text("navatala-sealed-graph-readback-v1");
        digest.integer(readback->resource); digest.integer(readback->offset); digest.integer(readback->bytes);
    }
    plan.identity_ = digest.finish();
    plan.shapeIdentity_ = digest.shapeFrom(shapeStart);
    // Verify logical-resource hazards before any allocation binding or vendor
    // call; later value checks additionally catch distinct coordinates aliasing.
    std::vector<GraphValue> logical;
    for (const auto& resource : resources)
        logical.push_back({resource.coordinate, resource.kind == ArgumentKind::Buffer ? resource.coordinate : 0,
            resource.kind == ArgumentKind::Buffer ? resource.bytes : 0, 0, resource.bytes, resource.kind, 0,
            resource.aggregateLayoutSha256, resource.kind == ArgumentKind::Aggregate
                ? std::vector<std::uint8_t>(resource.bytes, 0) : std::vector<std::uint8_t>{}});
    (void)plan.valuesDigest(logical, std::vector<std::uint8_t>(nodes.size(), 0));
    return plan;
}

std::string GraphPlan::valuesDigest(const std::vector<GraphValue>& values,
                                   const std::vector<std::uint8_t>& fillValues) const {
    require(values.size() == resources_.size() && fillValues.size() == nodes_.size(), "graph value inventory differs");
    std::map<std::uint64_t, GraphValue> bound;
    std::map<std::uint64_t, std::uint64_t> allocationExtents;
    Digest digest; digest.text("navatala-sealed-graph-values-v1"); digest.text(identity_);
    bool hasValues = false;
    bool hasAggregates = false;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& value = values[i];
        require(value.coordinate == resources_[i].coordinate && value.bytes == resources_[i].bytes &&
                value.kind == resources_[i].kind, "graph binding set, kind or extent changed");
        if (value.kind == ArgumentKind::Buffer) {
            require(value.aggregateLayoutSha256.empty() && value.aggregateBytes.empty(),
                    "graph buffer carries aggregate state");
            require(value.value == 0 && value.allocation && value.offset <= value.allocationBytes &&
                    value.bytes <= value.allocationBytes - value.offset, "graph buffer extent changed");
            const auto allocation = allocationExtents.emplace(value.allocation, value.allocationBytes);
            require(allocation.second || allocation.first->second == value.allocationBytes, "inconsistent allocation extent");
        } else {
            require(!value.allocation && !value.allocationBytes && !value.offset, "graph value carries allocation state");
            require(value.kind != ArgumentKind::U32 || value.value <= UINT32_MAX, "graph U32 value overflow");
            if (value.kind == ArgumentKind::Aggregate) {
                require(value.value == 0 && value.aggregateLayoutSha256 == resources_[i].aggregateLayoutSha256 &&
                        value.aggregateBytes.size() == value.bytes, "graph aggregate value layout or extent differs");
                hasAggregates = true;
            } else {
                require(value.aggregateLayoutSha256.empty() && value.aggregateBytes.empty(),
                        "graph scalar carries aggregate state");
            }
            hasValues = true;
        }
        bound.emplace(value.coordinate, value);
        digest.integer(value.coordinate); digest.integer(value.allocation); digest.integer(value.allocationBytes);
        digest.integer(value.offset); digest.integer(value.bytes);
    }
    if (hasValues) {
        digest.text("navatala-sealed-graph-scalar-values-v1"); digest.integer(values.size());
        for (const auto& value : values) {
            digest.integer(static_cast<std::uint32_t>(value.kind)); digest.integer(value.value);
        }
    }
    if (hasAggregates) {
        digest.text("navatala-sealed-graph-aggregate-values-v1");
        digest.integer(std::count_if(values.begin(), values.end(),
            [](const GraphValue& value) { return value.kind == ArgumentKind::Aggregate; }));
        for (std::size_t i = 0; i < values.size(); ++i) if (values[i].kind == ArgumentKind::Aggregate) {
            digest.integer(i); digest.text(values[i].aggregateLayoutSha256);
            digest.integer(values[i].aggregateBytes.size()); digest.raw(values[i].aggregateBytes);
        }
    }
    struct Access { std::uint64_t allocation, offset, bytes; bool write; };
    std::vector<std::vector<Access>> accesses;
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        const auto& node = nodes_[i];
        require(node.kind == GraphKind::Fill || fillValues[i] == 0, "fill value on non-fill graph node");
        digest.integer(fillValues[i]); accesses.emplace_back();
        for (std::size_t j = 0; j < node.bindings.size(); ++j) {
            const auto& binding = node.bindings[j];
            if (!binding.resource) continue;
            const auto& value = bound.at(binding.resource);
            if (value.kind != ArgumentKind::Buffer) continue;
            accesses.back().push_back({value.allocation, value.offset + binding.offset, binding.bytes, writes_[i][j]});
        }
        if (node.kind == GraphKind::Copy) {
            const auto& a = accesses.back()[0]; const auto& b = accesses.back()[1];
            require(a.allocation != b.allocation || !overlaps(a.offset, a.bytes, b.offset, b.bytes), "overlapping graph copy");
        }
        for (std::size_t previous = 0; previous < i; ++previous) {
            if (ancestors_[i].count(previous)) continue;
            for (const auto& a : accesses[previous]) for (const auto& b : accesses[i])
                require(a.allocation != b.allocation || !(a.write || b.write) ||
                        !overlaps(a.offset, a.bytes, b.offset, b.bytes), "unordered graph buffer conflict");
        }
    }
    return digest.finish();
}
} // namespace GpuRuntime::Sealed
