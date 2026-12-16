// SPDX-License-Identifier: Apache-2.0
#include "sealed_value_snapshot.h"
#include <limits>
#include "sealed_value_binding_error.h"

namespace GpuRuntime::Sealed {
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw InvalidValueBinding(message);
}
}

std::vector<ValueSnapshotV16> copyValueBindingsV16(const std::vector<Argument>& arguments,
                                                const std::vector<ValueReferenceV16>& bindings) {
    validateArgumentsV16(arguments);
    require(arguments.size() == bindings.size(), "value binding inventory differs");
    std::vector<ValueSnapshotV16> result;
    result.reserve(arguments.size());
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const auto& arg = arguments[i];
        const auto& binding = bindings[i];
        require(binding.kind == arg.kind, "value binding kind differs");
        ValueSnapshotV16 snapshot;
        snapshot.kind = binding.kind;
        if (binding.kind == ArgumentKind::Buffer) {
            require(!binding.valueBytes && !binding.byteCount && binding.aggregateLayoutSha256.empty(),
                    "buffer carries value bytes");
            const bool absent = !arg.required && !binding.buffer && !binding.offset && !binding.bytes;
            require(absent || (binding.buffer && binding.bytes >= arg.minimumBytes &&
                    (!arg.maximumBytes || binding.bytes <= arg.maximumBytes) &&
                    binding.offset <= std::numeric_limits<std::uint64_t>::max() - binding.bytes),
                    "buffer binding extent differs");
            snapshot.buffer = binding.buffer; snapshot.offset = binding.offset; snapshot.bytes = binding.bytes;
        } else {
            require(!binding.buffer && !binding.offset && !binding.bytes, "value carries buffer fields");
            require(binding.valueBytes && binding.byteCount == arg.minimumBytes,
                    "value byte extent differs");
            require(binding.aggregateLayoutSha256 == arg.aggregateLayoutSha256,
                    "value aggregate layout differs");
            snapshot.valueBytes.assign(binding.valueBytes, binding.valueBytes + binding.byteCount);
            if (binding.kind == ArgumentKind::Aggregate) {
                snapshot.aggregateLayoutSha256 = binding.aggregateLayoutSha256;
            } else {
                for (std::size_t byte = 0; byte < binding.byteCount; ++byte)
                    snapshot.scalarBits |= std::uint64_t(snapshot.valueBytes[byte]) << (8 * byte);
            }
        }
        result.push_back(std::move(snapshot));
    }
    return result;
}
} // namespace GpuRuntime::Sealed
