#pragma once

#include <cstddef>
#include <cstdint>

namespace GpuRuntime {

void noteDeviceMemAlloc(std::size_t bytes);
void noteDeviceMemFree(std::size_t bytes);

struct LiveWorkspaceBudget {
    std::size_t heldReserve;
    std::uint32_t fractionPpm;
    std::size_t liveFree{0};
    std::size_t admitted{0};
};

// Exact fixed-point floor. Splitting before multiplying keeps the calculation
// in range even when the reported free bytes approach SIZE_MAX.
inline std::size_t liveWorkspaceBudget(std::size_t liveFree, std::size_t heldReserve,
    std::uint32_t fractionPpm) noexcept {
    constexpr std::size_t million = 1000000;
    if (heldReserve >= liveFree || !fractionPpm || fractionPpm > million) return 0;
    const std::size_t fraction =
        (liveFree / million) * fractionPpm +
        static_cast<std::size_t>(std::uint64_t(liveFree % million) * fractionPpm / million);
    const auto unreserved = liveFree - heldReserve;
    return fraction < unreserved ? fraction : unreserved;
}

} // namespace GpuRuntime
