// SPDX-License-Identifier: Apache-2.0
// SHA-256 for local Community packages.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace GpuRuntime::ExecutionHost
{
using Digest = std::array<std::uint8_t, 32>;

// Throws std::runtime_error when EVP fails (callers are noexcept boundaries that turn it into a refusal).
Digest sha256(const std::uint8_t* bytes, std::size_t size);
std::string sha256Hex(const void* bytes, std::size_t size);
std::string sha256Hex(const std::string& text);

std::string hexOf(const std::uint8_t* bytes, std::size_t size);
bool lowerHex(std::string_view text, std::size_t length) noexcept;
}
