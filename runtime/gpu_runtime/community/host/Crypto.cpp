// SPDX-License-Identifier: Apache-2.0
#include <navatala_gpu/host/Crypto.hpp>

#include <openssl/evp.h>

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace GpuRuntime::ExecutionHost
{
namespace
{
int nibble(char c) noexcept
{
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}
}

Digest sha256(const std::uint8_t* bytes, std::size_t size)
{
    if (size != 0U && !bytes) throw std::runtime_error("sha256 of a null buffer");
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    Digest out{};
    unsigned int length = 0;
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1 ||
        (size != 0U && EVP_DigestUpdate(ctx.get(), bytes, size) != 1) ||
        EVP_DigestFinal_ex(ctx.get(), out.data(), &length) != 1 || length != out.size())
        throw std::runtime_error("sha256 failed");
    return out;
}

std::string sha256Hex(const void* bytes, std::size_t size)
{
    const auto digest = sha256(static_cast<const std::uint8_t*>(bytes), size);
    return hexOf(digest.data(), digest.size());
}

std::string sha256Hex(const std::string& text) { return sha256Hex(text.data(), text.size()); }

std::string hexOf(const std::uint8_t* bytes, std::size_t size)
{
    constexpr char digits[] = "0123456789abcdef";
    std::string out;
    for (std::size_t i = 0; i < size; ++i) {
        out.push_back(digits[bytes[i] >> 4]);
        out.push_back(digits[bytes[i] & 15U]);
    }
    return out;
}

bool lowerHex(std::string_view text, std::size_t length) noexcept
{
    return text.size() == length && std::all_of(text.begin(), text.end(), [](char c) { return nibble(c) >= 0; });
}
}
