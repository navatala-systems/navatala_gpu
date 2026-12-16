// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <limits>
#include <optional>

namespace GpuRuntime::Sealed::Detail {

class OwnedExtentAccumulator final {
public:
    explicit constexpr OwnedExtentAccumulator(std::uint64_t root) noexcept : bytes_(root) {}

    constexpr bool add(std::uint64_t count, std::uint64_t width) noexcept {
        constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
        if (!valid_ || (width && count > maximum / width)) {
            valid_ = false;
            return false;
        }
        const auto bytes = count * width;
        if (bytes > maximum - bytes_) {
            valid_ = false;
            return false;
        }
        bytes_ += bytes;
        return true;
    }

    constexpr bool stringCapacity(std::uint64_t capacity) noexcept {
        if (capacity == std::numeric_limits<std::uint64_t>::max()) {
            valid_ = false;
            return false;
        }
        return add(capacity + 1U, 1U);
    }

    constexpr std::optional<std::uint64_t> result() const noexcept {
        return valid_ ? std::optional<std::uint64_t>(bytes_) : std::nullopt;
    }

private:
    std::uint64_t bytes_{};
    bool valid_{true};
};

} // namespace GpuRuntime::Sealed::Detail
