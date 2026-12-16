// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sealed_admission.h"
#include <array>
#include <optional>
#include <set>

namespace GpuRuntime::Sealed {
enum class GraphKind : std::uint32_t { Kernel, Fill, Copy, BoundedIf };
struct GraphResource {
    std::uint64_t coordinate, bytes;
    ArgumentKind kind{ArgumentKind::Buffer};
    std::string aggregateLayoutSha256{};
};
struct GraphBinding {
    std::uint64_t resource, offset, bytes;
};
struct GraphNode {
    GraphKind kind{GraphKind::Kernel};
    std::vector<std::size_t> predecessors;
    std::string module;
    std::array<std::uint32_t, 3> grid{}, block{};
    std::uint32_t sharedBytes{0};
    std::vector<GraphBinding> bindings;
};
// Filled from the runtime's owned allocation table, never accepted as proof of
// allocation from a C caller. Coordinates/types are fixed. Scalars have zero
// allocation fields and an exact-width value; buffers have no scalar payload.
struct GraphValue {
    std::uint64_t coordinate, allocation, allocationBytes, offset, bytes;
    ArgumentKind kind{ArgumentKind::Buffer};
    std::uint64_t value{0};
    std::string aggregateLayoutSha256{};
    std::vector<std::uint8_t> aggregateBytes{};
};
class GraphPlan final {
public:
    static constexpr std::size_t maxReadbackBytes = 16;
    static GraphPlan admit(const Admission& programs, const std::vector<GraphResource>& resources,
                           const std::vector<GraphNode>& nodes, std::optional<GraphBinding> readback = std::nullopt);
    const std::string& identity() const noexcept { return identity_; }
    // Shape identity excludes the manifest digest, avoiding recursive
    // package hashes. Execution identity above includes the manifest digest.
    const std::string& shapeIdentity() const noexcept { return shapeIdentity_; }
    const std::string& programsIdentity() const noexcept { return programsIdentity_; }
    const std::string& architecture() const noexcept { return architecture_; }
    const std::vector<GraphNode>& nodes() const noexcept { return nodes_; }
    const std::vector<GraphResource>& resources() const noexcept { return resources_; }
    const std::optional<GraphBinding>& readback() const noexcept { return readback_; }
    // The only update surface: no node, edge, kind, extent or binding-coordinate
    // changes. Digest covers values, not device-buffer content or completion.
    std::string valuesDigest(const std::vector<GraphValue>& values,
                             const std::vector<std::uint8_t>& fillValues) const;
private:
    GraphPlan() = default;
    std::string identity_;
    std::string shapeIdentity_;
    std::string programsIdentity_;
    std::string architecture_;
    std::vector<GraphResource> resources_;
    std::vector<GraphNode> nodes_;
    std::vector<std::vector<bool>> writes_;
    std::vector<std::set<std::size_t>> ancestors_;
    std::optional<GraphBinding> readback_;
};
} // namespace GpuRuntime::Sealed
