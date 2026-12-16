// SPDX-License-Identifier: Apache-2.0
// Community pre-dispatch byte transport. No vendor handle or caller pointer survives.
#pragma once
#include "sealed_admission.h"
#include <cstddef>

namespace GpuRuntime::Sealed {
struct ValueReferenceV16 {
    std::uint64_t buffer{0}, offset{0}, bytes{0};
    ArgumentKind kind{ArgumentKind::Buffer};
    const std::uint8_t* valueBytes{nullptr};
    std::size_t byteCount{0};
    std::string aggregateLayoutSha256{};
};
struct ValueSnapshotV16 {
    std::uint64_t buffer{0}, offset{0}, bytes{0};
    ArgumentKind kind{ArgumentKind::Buffer};
    std::uint64_t scalarBits{0};
    std::vector<std::uint8_t> valueBytes{};
    std::string aggregateLayoutSha256{};
};
// Only the runtime's allocation table can identify a buffer. This
// helper checks the wire and copies host value bytes before vendor dispatch.
std::vector<ValueSnapshotV16> copyValueBindingsV16(const std::vector<Argument>& arguments,
                                                const std::vector<ValueReferenceV16>& bindings);
} // namespace GpuRuntime::Sealed
