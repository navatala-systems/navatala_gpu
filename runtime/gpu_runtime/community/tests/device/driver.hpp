// SPDX-License-Identifier: Apache-2.0
// One device, queue and graph. The fixture kernel copies one word between two buffers.
#pragma once
#include <cstdint>
#include <cstring>

namespace TestDriver
{
extern bool finished;
extern unsigned launches, replays;

struct Kernel
{
    void* in{};
    void* out{};
    void bind(void** args)
    {
        std::memcpy(&in, args[0], sizeof(in));
        std::memcpy(&out, args[1], sizeof(out));
    }
    void execute() const { std::memcpy(out, in, sizeof(std::uint32_t)); }
};
}
