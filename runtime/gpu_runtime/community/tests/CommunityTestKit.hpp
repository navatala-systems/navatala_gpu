// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <navatala_gpu/host/Crypto.hpp>

#include <string>

namespace GpuRuntime::ExecutionHost::TestKit
{
inline std::string labelSha(const char* label) { return sha256Hex(std::string(label)); }
}
