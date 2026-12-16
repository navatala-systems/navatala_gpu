// Private pre-vendor-call inspection of an AMDGPU code object. Reads the ELF
// bytes only; never calls the HIP runtime. The packaging inspection receipts
// (llvm-readelf notes) are the authority for the target string and metadata;
// this check is the loader's own fail-closed gate on the exact bytes it loads.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace GpuRuntime::Sealed {
struct CodeObjectEntry {
    std::string name;
    bool descriptorPresent{false};   // <name>.kd symbol found
    bool wavefront32{false};         // ENABLE_WAVEFRONT_SIZE32 bit of the descriptor
};
struct CodeObjectInspection {
    std::uint32_t abiVersion{0};     // ELF e_ident[EI_ABIVERSION]; 4 is code-object version 6
    std::uint32_t machine{0};        // EF_AMDGPU_MACH value
    std::string targetId;            // e.g. gfx942:sramecc+:xnack-, derived from e_flags only
    std::vector<CodeObjectEntry> entries;
};
// Throws std::runtime_error on any bundle, non-AMDGPU ELF, malformed table or
// truncated section. Bundles are rejected by their magic before ELF parsing.
CodeObjectInspection inspectCodeObject(const std::vector<std::uint8_t>& bytes);
// Looks up one entry; throws when absent.
const CodeObjectEntry& codeObjectEntry(const CodeObjectInspection& inspection, const std::string& name);
} // namespace GpuRuntime::Sealed
