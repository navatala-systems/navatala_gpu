// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd

#include "hip_gemm_dispatch.h"
#include <iostream>

int main()
{
    using namespace GpuRuntime;
    for (const auto* name : {"gfx908", "gfx908:sramecc+", "gfx90a:sramecc+:xnack-",
                             "gfx90a", "gfx942", "gfx942:xnack+", "gfx950"}) {
        if (!hip_arch_supports_mfma_f16(name)) return 1;
    }
    for (const auto* name : {"", ":gfx90a", "gfx90", "gfx90ax", "gfx9080", "gfx9-4-generic",
                             "gfx906", "gfx940", "gfx1030", "gfx1032:xnack-", "gfx1032",
                             "gfx1100", "gfx1201", "sm_86"}) {
        if (hip_arch_supports_mfma_f16(name)) return 2;
    }
    for (int code = -1; code <= 32; ++code) {
        const auto expected = code == 0 ? LibraryStatus::Success :
            (code == 2 || code == 15) ? LibraryStatus::NotSupported : LibraryStatus::ExecutionFailed;
        if (rocblasGemmStatus(code) != expected) return 3;
    }
    std::cout << "HIP MFMA architecture and rocBLAS GEMM status controls passed\n";
}
