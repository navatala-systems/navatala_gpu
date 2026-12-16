#include "sealed_hip_code_object.h"
#include "../sealed_admission.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace GpuRuntime::Sealed {
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template<class T> T read(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    require(offset <= bytes.size() && sizeof(T) <= bytes.size() - offset, "code object is truncated");
    T value; std::memcpy(&value, bytes.data() + offset, sizeof(T)); return value;
}
constexpr std::uint16_t EM_AMDGPU = 224;
constexpr std::uint8_t ELFOSABI_AMDGPU_HSA = 64;
constexpr std::uint32_t EF_AMDGPU_MACH_MASK = 0x0ff;
constexpr std::uint32_t EF_AMDGPU_FEATURE_XNACK_MASK = 0x300, XNACK_ANY = 0x100, XNACK_OFF = 0x200, XNACK_ON = 0x300;
constexpr std::uint32_t EF_AMDGPU_FEATURE_SRAMECC_MASK = 0xc00, SRAMECC_ANY = 0x400, SRAMECC_OFF = 0x800, SRAMECC_ON = 0xc00;
// AMDHSA kernel descriptor: 64 bytes; compute_pgm_rsrc1 at 48, compute_pgm_rsrc2
// at 52, kernel_code_properties is the u16 at offset 56 and its bit 10 is
// ENABLE_WAVEFRONT_SIZE32 (AMDGPUUsage, "Kernel Descriptor for GFX6-GFX12").
constexpr std::size_t KERNEL_DESCRIPTOR_BYTES = 64, KERNEL_CODE_PROPERTIES_OFFSET = 56;
constexpr std::uint16_t ENABLE_WAVEFRONT_SIZE32 = 1U << 10;
std::string_view machName(std::uint32_t mach) {
    for (const auto& machine : communityHipMachines)
        if (machine.id == mach) return machine.name;
    return {};
}
}

CodeObjectInspection inspectCodeObject(const std::vector<std::uint8_t>& bytes) {
    static const char bundleMagic[] = "__CLANG_OFFLOAD_BUNDLE__";
    require(bytes.size() >= 64, "code object is too small");
    require(std::memcmp(bytes.data(), bundleMagic, sizeof(bundleMagic) - 1) != 0, "offload bundle rejected: admitted objects are bare ELFs");
    require(bytes[0] == 0x7f && bytes[1] == 'E' && bytes[2] == 'L' && bytes[3] == 'F', "not an ELF code object");
    require(bytes[4] == 2 && bytes[5] == 1, "code object is not ELF64 little-endian");
    require(bytes[7] == ELFOSABI_AMDGPU_HSA, "code object OS/ABI is not AMDGPU HSA");
    CodeObjectInspection result;
    result.abiVersion = bytes[8];
    require(read<std::uint16_t>(bytes, 18) == EM_AMDGPU, "code object machine is not AMDGPU");
    const auto flags = read<std::uint32_t>(bytes, 48);
    result.machine = flags & EF_AMDGPU_MACH_MASK;
    require((flags & ~(EF_AMDGPU_MACH_MASK | EF_AMDGPU_FEATURE_SRAMECC_MASK | EF_AMDGPU_FEATURE_XNACK_MASK)) == 0,
            "unknown AMDGPU target flags");
    const auto name = machName(result.machine);
    require(!name.empty(), "unknown AMDGPU machine in code object");
    result.targetId = name;
    const auto sramecc = flags & EF_AMDGPU_FEATURE_SRAMECC_MASK, xnack = flags & EF_AMDGPU_FEATURE_XNACK_MASK;
    require(sramecc != SRAMECC_ANY && xnack != XNACK_ANY, "code object leaves xnack or sramecc as any; the target must be fully specified");
    if (sramecc == SRAMECC_ON) result.targetId += ":sramecc+"; else if (sramecc == SRAMECC_OFF) result.targetId += ":sramecc-";
    if (xnack == XNACK_ON) result.targetId += ":xnack+"; else if (xnack == XNACK_OFF) result.targetId += ":xnack-";
    const auto sectionOffset = read<std::uint64_t>(bytes, 40);
    const auto sectionSize = read<std::uint16_t>(bytes, 58), sectionCount = read<std::uint16_t>(bytes, 60);
    require(sectionSize == 64 && sectionCount != 0, "unexpected section header layout");
    struct Section { std::uint32_t type, link; std::uint64_t offset, size, address, entrySize; std::uint32_t index; };
    std::vector<Section> sections;
    for (std::uint16_t i = 0; i < sectionCount; ++i) {
        require(sectionOffset <= bytes.size() && std::uint64_t(i) * 64 <= bytes.size() - sectionOffset, "section table is truncated");
        const auto base = sectionOffset + std::uint64_t(i) * 64;
        Section s{read<std::uint32_t>(bytes, base + 4), read<std::uint32_t>(bytes, base + 40), read<std::uint64_t>(bytes, base + 24),
                  read<std::uint64_t>(bytes, base + 32), read<std::uint64_t>(bytes, base + 16), read<std::uint64_t>(bytes, base + 56), i};
        sections.push_back(s);
    }
    const auto symtab = std::find_if(sections.begin(), sections.end(), [](const Section& s) { return s.type == 2; });
    require(symtab != sections.end() && symtab->entrySize == 24 && symtab->link < sections.size(), "code object has no symbol table");
    const auto& strtab = sections[symtab->link];
    require(strtab.type == 3, "symbol string table is invalid");
    require(strtab.offset <= bytes.size() && strtab.size <= bytes.size() - strtab.offset, "string table lies outside the file");
    require(symtab->offset <= bytes.size() && symtab->size <= bytes.size() - symtab->offset, "symbol table lies outside the file");
    const auto symbolName = [&](std::uint32_t nameOffset) {
        require(nameOffset < strtab.size, "symbol name offset exceeds string table");
        const auto start = strtab.offset + nameOffset;
        require(start < bytes.size(), "string table is truncated");
        const auto end = std::find(bytes.begin() + start, bytes.begin() + std::min<std::size_t>(bytes.size(), strtab.offset + strtab.size), std::uint8_t(0));
        require(end != bytes.end(), "unterminated symbol name");
        return std::string(bytes.begin() + start, end);
    };
    struct Descriptor { std::string name; std::uint64_t value; std::uint16_t section; std::uint64_t size; };
    std::vector<std::string> functions;
    std::vector<Descriptor> descriptors;
    require(symtab->size % 24 == 0, "symbol table size is not a multiple of the entry size");
    for (std::uint64_t i = 0; i < symtab->size / 24; ++i) {
        const auto base = symtab->offset + i * 24;
        const auto name = symbolName(read<std::uint32_t>(bytes, base));
        const auto info = read<std::uint8_t>(bytes, base + 4), type = static_cast<std::uint8_t>(info & 0xf);
        const auto shndx = read<std::uint16_t>(bytes, base + 6);
        const auto value = read<std::uint64_t>(bytes, base + 8), size = read<std::uint64_t>(bytes, base + 16);
        if (type == 2 && !name.empty()) functions.push_back(name);            // STT_FUNC
        if (type == 1 && name.size() > 3 && name.compare(name.size() - 3, 3, ".kd") == 0)  // STT_OBJECT descriptor
            descriptors.push_back({name.substr(0, name.size() - 3), value, shndx, size});
    }
    for (const auto& function : functions) {
        CodeObjectEntry entry; entry.name = function;
        // One symbol per name: a second function or descriptor of the same name
        // could pair a different width or entry than the one the HSA loader binds.
        require(std::count(functions.begin(), functions.end(), function) == 1, "duplicate function symbol");
        require(std::count_if(descriptors.begin(), descriptors.end(),
            [&](const Descriptor& d) { return d.name == function; }) <= 1, "duplicate kernel descriptor symbol");
        const auto descriptor = std::find_if(descriptors.begin(), descriptors.end(),
            [&](const Descriptor& d) { return d.name == function; });
        if (descriptor != descriptors.end()) {
            require(descriptor->size == KERNEL_DESCRIPTOR_BYTES && descriptor->section < sections.size(), "kernel descriptor has an unexpected size or section");
            const auto& section = sections[descriptor->section];
            require(section.offset <= bytes.size() && section.size <= bytes.size() - section.offset,
                    "kernel descriptor section lies outside the file");
            require(section.size >= KERNEL_DESCRIPTOR_BYTES && descriptor->value >= section.address &&
                    descriptor->value - section.address <= section.size - KERNEL_DESCRIPTOR_BYTES,
                    "kernel descriptor lies outside its section");
            const auto fileOffset = section.offset + (descriptor->value - section.address);
            const auto properties = read<std::uint16_t>(bytes, fileOffset + KERNEL_CODE_PROPERTIES_OFFSET);
            entry.descriptorPresent = true;
            entry.wavefront32 = (properties & ENABLE_WAVEFRONT_SIZE32) != 0;
        }
        result.entries.push_back(entry);
    }
    require(!result.entries.empty(), "code object exports no function");
    return result;
}

const CodeObjectEntry& codeObjectEntry(const CodeObjectInspection& inspection, const std::string& name) {
    const auto found = std::find_if(inspection.entries.begin(), inspection.entries.end(),
        [&](const CodeObjectEntry& e) { return e.name == name; });
    require(found != inspection.entries.end(), "admitted entry is absent from the code object");
    return *found;
}
} // namespace GpuRuntime::Sealed
