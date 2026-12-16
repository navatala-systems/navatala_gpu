// SPDX-License-Identifier: Apache-2.0
#pragma once

// The vendor loaders are shared verbatim with the private runtime. Import
// only the C++ types and operations those implementation units consume.
// This header is never installed.
#include <navatala_gpu/host/ExecutionAdmission.hpp>

namespace GpuRuntime::Sealed {
using Execution::Admission;
using Execution::Argument;
using Execution::ArgumentKind;
using Execution::Kind;
using Execution::Manifest;
using Execution::Module;
using Execution::communityHipMachines;
using Execution::cudaCubinTarget;
using Execution::sha256;
using Execution::validateArgumentsV16;
}
