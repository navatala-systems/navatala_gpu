// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdexcept>

namespace GpuRuntime::Sealed {

// A caller supplied a malformed value binding. Keep this distinct from
// failures in the admitted argument roster or native execution.
class InvalidValueBinding : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

} // namespace GpuRuntime::Sealed
