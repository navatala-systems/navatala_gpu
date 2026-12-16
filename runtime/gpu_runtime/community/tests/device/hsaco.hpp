// SPDX-License-Identifier: Apache-2.0
// Synthetic AMDGPU metadata for the host inspector. No native instructions.
#pragma once
#include <elf.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

inline std::vector<std::uint8_t> hipImage(std::uint32_t flags = 0x36, bool wave32 = true)
{
    struct Image
    {
        Elf64_Ehdr header;
        Elf64_Shdr sections[4];
        Elf64_Sym symbols[3];
        char names[16];
        std::uint8_t descriptor[64];
    } image{};
    auto& header = image.header;
    std::memcpy(header.e_ident, ELFMAG, SELFMAG);
    header.e_ident[EI_CLASS] = ELFCLASS64;
    header.e_ident[EI_DATA] = ELFDATA2LSB;
    header.e_ident[EI_OSABI] = 64;
    header.e_ident[EI_ABIVERSION] = 4;
    header.e_machine = EM_AMDGPU;
    header.e_flags = flags;
    header.e_shoff = offsetof(Image, sections);
    header.e_shentsize = sizeof(Elf64_Shdr);
    header.e_shnum = 4;
    auto& table = image.sections[1];
    table.sh_type = SHT_SYMTAB;
    table.sh_offset = offsetof(Image, symbols);
    table.sh_size = sizeof(image.symbols);
    table.sh_link = 2;
    table.sh_entsize = sizeof(Elf64_Sym);
    auto& strings = image.sections[2];
    strings.sh_type = SHT_STRTAB;
    strings.sh_offset = offsetof(Image, names);
    strings.sh_size = sizeof(image.names);
    std::memcpy(image.names, "\0copy\0copy.kd", 14);
    image.symbols[1].st_name = 1;
    image.symbols[1].st_info = STT_FUNC;
    image.symbols[2].st_name = 6;
    image.symbols[2].st_info = STT_OBJECT;
    image.symbols[2].st_shndx = 3;
    image.symbols[2].st_size = sizeof(image.descriptor);
    auto& data = image.sections[3];
    data.sh_type = SHT_PROGBITS;
    data.sh_offset = offsetof(Image, descriptor);
    data.sh_size = sizeof(image.descriptor);
    image.descriptor[57] = wave32 ? 4 : 0; // kernel_code_properties bit 10, wave32
    const auto* first = reinterpret_cast<const std::uint8_t*>(&image);
    return {first, first + sizeof(image)};
}
