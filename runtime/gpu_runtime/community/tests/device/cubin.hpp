// SPDX-License-Identifier: Apache-2.0
#pragma once
// Minimal host stand-in for a cubin: an ELF64/EM_CUDA header, a section table with the `.note.nv.tkinfo` SHT_NOTE
// that names the target (nvcc command shape), for ABI 8 the `.note.nv.cuinfo` SHT_NOTE that repeats the SM (the decoder
// requires it), and marker bytes. It is a labelled fixture, not toolchain output.
#include <cstdint>
#include <string>
#include <vector>

// SM encoded the way ABI `abi` encodes it. `extraFlags` is xor-ed into e_flags; `arch` overrides the tkinfo `-arch`
// token (default `sm_<sm>`); `command` replaces the whole ptxas command field when given.
inline std::vector<std::uint8_t> cubinImage(unsigned sm, std::uint8_t abi = 8, std::uint32_t extraFlags = 0,
                                            std::vector<std::uint8_t> tail = {1, 2, 3, 4}, std::string arch = "",
                                            std::string command = "", int accelerator = 0) {
    const auto put = [](std::vector<std::uint8_t>& out, std::uint64_t value, int width) {
        for (int i = 0; i < width; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    };
    if (arch.empty()) arch = "sm_" + std::to_string(sm);
    if (command.empty()) command = "-arch " + arch + " -m 64 ";
    std::string area = std::string(1, '\0') + "ptxas" + std::string(1, '\0');
    const auto toolkit = area.size();
    area += "Cuda compilation tools, release 13.0, V13.0.88" + std::string(1, '\0');
    const auto build = area.size();
    area += "Build fixture" + std::string(1, '\0');
    const auto commandAt = area.size();
    area += command + std::string(1, '\0');
    while (area.size() % 4) area.push_back('\0');
    std::vector<std::uint8_t> note;
    put(note, 12, 4); put(note, 24 + area.size(), 4); put(note, 2000, 4);
    for (char c : std::string("NVIDIA Corp") + std::string(1, '\0')) note.push_back(static_cast<std::uint8_t>(c));
    put(note, 2, 4); put(note, 0, 4); put(note, 1, 4); put(note, toolkit, 4); put(note, build, 4); put(note, commandAt, 4);
    note.insert(note.end(), area.begin(), area.end());
    std::vector<std::uint8_t> cuinfo;  // 12, 8, 1000, "NVIDIA Corp\0", u16 2, u16 SM, u32 0x82: the observed layout
    put(cuinfo, 12, 4); put(cuinfo, 8, 4); put(cuinfo, 1000, 4);
    for (char c : std::string("NVIDIA Corp") + std::string(1, '\0')) cuinfo.push_back(static_cast<std::uint8_t>(c));
    put(cuinfo, 2, 2); put(cuinfo, sm, 2); put(cuinfo, 0x82, 4);
    std::string names = std::string(1, '\0') + ".shstrtab" + std::string(1, '\0') + ".note.nv.tkinfo" + std::string(1, '\0') +
                              ".note.nv.cuinfo" + std::string(1, '\0') + ".nv.compat" + std::string(1, '\0');
    const auto textName = static_cast<std::uint32_t>(names.size());
    names += std::string(".text.copy") + char(0);
    std::vector<std::uint8_t> bytes(64, 0);
    const std::uint8_t ident[] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0x41, abi};
    for (std::size_t i = 0; i < sizeof(ident); ++i) bytes[i] = ident[i];
    bytes[18] = 190;  // EM_CUDA
    const std::uint32_t flags = (abi == 7 ? sm : (0x06000000U | (sm >= 100 ? 0x02U : 0x04U) | sm << 8)) ^ extraFlags;
    for (int i = 0; i < 4; ++i) bytes[48 + i] = static_cast<std::uint8_t>(flags >> (8 * i));
    const auto textAt = bytes.size();
    bytes.insert(bytes.end(), {1, 2, 3, 4});
    const std::uint64_t noteAt = bytes.size();
    bytes.insert(bytes.end(), note.begin(), note.end());
    const std::uint64_t cuinfoAt = bytes.size();
    bytes.insert(bytes.end(), cuinfo.begin(), cuinfo.end());
    const bool compat = abi == 8 && sm >= 90 && accelerator >= 0;
    const std::uint64_t compatAt = bytes.size();
    if (compat) bytes.insert(bytes.end(), {2, 9, static_cast<std::uint8_t>(accelerator), 0});
    const std::uint64_t namesAt = bytes.size();
    bytes.insert(bytes.end(), names.begin(), names.end());
    while (bytes.size() % 8) bytes.push_back(0);
    const std::uint64_t tableAt = bytes.size();
    const auto section = [&](std::uint32_t name, std::uint32_t kind, std::uint64_t offset, std::uint64_t size) {
        put(bytes, name, 4); put(bytes, kind, 4); put(bytes, 0, 8); put(bytes, 0, 8); put(bytes, offset, 8);
        put(bytes, size, 8); put(bytes, 0, 4); put(bytes, 0, 4); put(bytes, 1, 8); put(bytes, 0, 8);
    };
    bytes.insert(bytes.end(), 64, 0);  // SHT_NULL
    section(1, 3, namesAt, names.size());
    section(1 + 10, 7, noteAt, note.size());
    if (abi == 8) section(1 + 10 + 16, 7, cuinfoAt, cuinfo.size());
    for (int i = 0; i < 8; ++i) bytes[40 + i] = static_cast<std::uint8_t>(tableAt >> (8 * i));
    if (compat) section(1 + 10 + 16 + 16, 0x70000086, compatAt, 4);
    section(textName, 1, textAt, 4);
    bytes[58] = 64; bytes[60] = compat ? 6 : abi == 8 ? 5 : 4; bytes[62] = 1;
    bytes.insert(bytes.end(), tail.begin(), tail.end());
    return bytes;
}
