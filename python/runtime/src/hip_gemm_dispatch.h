// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd

#pragma once

#include "gpu_library_ops.h"
#include <string_view>

namespace GpuRuntime {

// Targets accepting v_mfma_f32_32x32x8f16 in ROCm 7.2.4. Feature
// suffixes such as :sramecc+:xnack- do not change the processor name.
constexpr bool hip_arch_supports_mfma_f16(std::string_view gcnArchName)
{
    const auto arch = gcnArchName.substr(0, gcnArchName.find(':'));
    return arch == "gfx908" || arch == "gfx90a" || arch == "gfx942" || arch == "gfx950";
}

// Only the GEMM operation's not_implemented and arch_mismatch statuses
// permit fallback. Use their ABI values for older headers without the latter.
constexpr LibraryStatus rocblasGemmStatus(int status)
{
    switch (status) {
    case 0: return LibraryStatus::Success;
    case 2:
    case 15: return LibraryStatus::NotSupported;
    default: return LibraryStatus::ExecutionFailed;
    }
}

} // namespace GpuRuntime
