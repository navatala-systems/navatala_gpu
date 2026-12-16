# SPDX-License-Identifier: Apache-2.0
"""Observations for admitted bare GPU binaries, without backend fallback."""

import ctypes as C
import re
import struct

CUDA_CXX_STANDARD = "c++20"
MIN_CUDA_SM = 70

# LLVM 21 BinaryFormat/ELF.h EF_AMDGPU_MACH_AMDGCN_* concrete machine IDs.
HIP_MACHINES = {
    "gfx900": 0x2C, "gfx902": 0x2D, "gfx904": 0x2E, "gfx906": 0x2F,
    "gfx908": 0x30, "gfx909": 0x31, "gfx90a": 0x3F, "gfx90c": 0x32,
    "gfx942": 0x4C, "gfx950": 0x4F,
    "gfx1010": 0x33, "gfx1011": 0x34, "gfx1012": 0x35, "gfx1013": 0x42,
    "gfx1030": 0x36, "gfx1031": 0x37, "gfx1032": 0x38, "gfx1033": 0x39,
    "gfx1034": 0x3E, "gfx1035": 0x3D, "gfx1036": 0x45,
    "gfx1100": 0x41, "gfx1101": 0x46, "gfx1102": 0x47, "gfx1103": 0x44,
    "gfx1150": 0x43, "gfx1151": 0x4A, "gfx1152": 0x55, "gfx1153": 0x58,
    "gfx1200": 0x48, "gfx1201": 0x4E, "gfx1250": 0x49,
}


def hip_target_flags(architecture):
    """Exact e_flags in canonical feature order. An omitted feature means
    UNSUPPORTED (zero), never ANY, so equality checks also reject unknown bits."""
    if not isinstance(architecture, str):
        return None
    match = re.fullmatch(r"(gfx[0-9a-f]{3,4})(?::sramecc([+-]))?(?::xnack([+-]))?", architecture)
    if not match or match[1] not in HIP_MACHINES:
        return None
    chip, sramecc, xnack = match.groups()
    return (HIP_MACHINES[chip] | {None: 0, "-": 0x800, "+": 0xC00}[sramecc]
            | {None: 0, "-": 0x200, "+": 0x300}[xnack])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def elf_section_rows(data, machine):
    """Every section header, in section-table order, as (index, name, type, flags, info, payload). The payload is None for
    SHT_NOBITS (no file payload). Candidate rules that must see a NOBITS row read this, with the original index."""
    require(len(data) >= 64 and data[:7] == b"\x7fELF\x02\x01\x01", "expected bare little-endian ELF64")
    require(struct.unpack_from("<H", data, 18)[0] == machine, "incorrect ELF machine")
    offset = struct.unpack_from("<Q", data, 40)[0]
    size, count, strings = struct.unpack_from("<HHH", data, 58)
    require(size == 64 and 0 < strings < count and offset + size * count <= len(data),
            "invalid ELF section table")
    rows = [struct.unpack_from("<IIQQQQIIQQ", data, offset + size * i) for i in range(count)]
    table = rows[strings]
    require(table[1] == 3 and table[4] + table[5] <= len(data), "invalid ELF section-name table")
    names = data[table[4]:table[4] + table[5]]
    for index, (name, kind, flags, _, start, length, _, info, *_) in enumerate(rows):
        end = names.find(b"\0", name)
        require(end >= name, "invalid ELF section name")
        if kind != 8:  # SHT_NOBITS has no file payload.
            require(start + length <= len(data), "ELF section exceeds artifact")
        yield index, names[name:end], kind, flags, info, None if kind == 8 else memoryview(data)[start:start + length]


def elf_sections(data, machine):
    for _, name, kind, _, _, payload in elf_section_rows(data, machine):
        if payload is not None:  # SHT_NOBITS rows are not visible sections
            yield name, kind, payload


def amd_metadata(data):
    # AMDHSA code object v6 uses HSA OSABI 64 and ELF ABI version 4.
    require(len(data) >= 64 and data[7:9] == b"\x40\x04", "unsupported AMDHSA code object version")
    records = []
    for _, kind, payload in elf_sections(data, 224):
        if kind != 7:  # SHT_NOTE
            continue
        offset = 0
        while offset < len(payload):
            require(offset + 12 <= len(payload), "truncated ELF note")
            names, length, note_type = struct.unpack_from("<III", payload, offset)
            offset += 12
            start = offset + ((names + 3) & ~3)
            end = start + length
            next_note = (end + 3) & ~3
            require(next_note <= len(payload), "ELF note exceeds section")
            if note_type == 32 and bytes(payload[offset:offset + names]) == b"AMDGPU\0":
                records.append(payload[start:end])
            offset = next_note
    require(len(records) == 1, "missing or ambiguous AMDHSA metadata note")
    return decode_metadata(records[0])


def decode_metadata(data):
    """The MessagePack value subset used by the LLVM AMDHSA metadata map."""
    offset = 0

    def read(count):
        nonlocal offset
        require(offset + count <= len(data), "truncated AMDHSA metadata")
        result = data[offset:offset + count]
        offset += count
        return result

    def uint(count):
        return int.from_bytes(read(count), "big")

    def value(depth):
        require(depth < 32, "AMDHSA metadata nesting exceeds bound")
        tag = uint(1)
        if tag <= 127:
            return tag
        if tag >= 224:
            return tag - 256
        if tag in (0xC2, 0xC3):
            return tag == 0xC3
        if 0xCC <= tag <= 0xCF:
            return uint(1 << (tag - 0xCC))
        if 0xD0 <= tag <= 0xD3:
            return int.from_bytes(read(1 << (tag - 0xD0)), "big", signed=True)
        if 0xA0 <= tag < 0xC0 or tag in (0xD9, 0xDA, 0xDB):
            size = tag & 31 if tag < 0xC0 else uint(1 << (tag - 0xD9))
            return bytes(read(size)).decode("utf-8")
        if 0x90 <= tag < 0xA0 or tag in (0xDC, 0xDD):
            count = tag & 15 if tag < 0xA0 else uint(2 << (tag - 0xDC))
            require(count <= len(data) - offset, "invalid AMDHSA array size")
            return [value(depth + 1) for _ in range(count)]
        if 0x80 <= tag < 0x90 or tag in (0xDE, 0xDF):
            count = tag & 15 if tag < 0x90 else uint(2 << (tag - 0xDE))
            require(count <= (len(data) - offset) // 2, "invalid AMDHSA map size")
            out = {}
            for _ in range(count):
                key = value(depth + 1)
                require(isinstance(key, str) and key not in out, "invalid AMDHSA metadata key")
                out[key] = value(depth + 1)
            return out
        raise ValueError("unsupported AMDHSA MessagePack value")

    result = value(0)
    require(offset == len(data) and isinstance(result, dict), "invalid AMDHSA metadata root")
    return result


def _matches_hip_target(architecture, observed):
    # LLVM 24 spells the chip generation explicitly. Keep the two minor
    # characters verbatim (including leading zero or a hexadecimal stepping).
    chip = architecture.partition(":")[0]
    parts = re.fullmatch(r"gfx([1-9][0-9]?)([0-9][0-9a-f])", chip)
    if not parts:
        return False
    major, minor = parts.groups()
    return observed in (f"amdgcn-amd-amdhsa--{architecture}",
                        f"amdgpu{major}.{minor}-amd-amdhsa-unknown-{architecture}")


def inspect_hip(data, architecture, entry):
    metadata = amd_metadata(data)
    expected_flags = hip_target_flags(architecture)
    require(expected_flags is not None and struct.unpack_from("<I", data, 48)[0] == expected_flags
            and _matches_hip_target(architecture, metadata.get("amdhsa.target")),
            "AMDHSA target differs from the selected architecture")
    matches = [kernel for kernel in metadata["amdhsa.kernels"] if kernel.get(".name") == entry]
    require(len(matches) == 1 and matches[0].get(".symbol") == entry + ".kd", "incorrect AMDHSA entry")
    kernel = matches[0]
    arguments = []
    hidden = False
    for argument in kernel[".args"]:
        kind = argument[".value_kind"]
        if kind.startswith("hidden_"):
            hidden = True
            continue
        require(not hidden and kind in ("global_buffer", "by_value"), "unsupported AMDHSA parameter kind")
        arguments.append({"offset": argument[".offset"], "size": argument[".size"], "byPointer": kind == "global_buffer"})
    return {
        "parameters": arguments,
        "resources": {"vgpr": kernel[".vgpr_count"], "sgpr": kernel[".sgpr_count"],
                      "localBytes": kernel[".private_segment_fixed_size"],
                      "sharedBytes": kernel[".group_segment_fixed_size"], "laneWidth": kernel[".wavefront_size"],
                      "sgprSpills": kernel.get(".sgpr_spill_count"), "vgprSpills": kernel.get(".vgpr_spill_count"),
                      "dynamicStack": kernel.get(".uses_dynamic_stack")},
    }


def cuda_resources(report, compiler_log, entry):
    # NVIDIA's documented cuobjdump -res-usage fields are per function.
    functions = re.split(r"(?m)^\s*Function ([^:\s]+):\s*$", report)
    matches = [functions[i + 1] for i in range(1, len(functions), 2) if functions[i] == entry]
    require(len(matches) == 1, "missing or ambiguous CUDA resource report for selected entry")
    counts = {}
    for key in ("REG", "STACK", "SHARED", "LOCAL"):
        values = re.findall(rf"\b{key}:([0-9]+)\b", matches[0])
        require(len(values) == 1, f"missing or ambiguous CUDA {key} observation")
        counts[key] = int(values[0])
    sections = re.split(r"(?m)^ptxas info\s*:\s*Compiling entry function '([^']+)'[^\n]*\n", compiler_log)
    reports = [sections[i + 1] for i in range(1, len(sections), 2) if sections[i] == entry]
    require(len(reports) == 1, "missing CUDA compiler spill observation for selected entry")
    property_header = r"(?m)^ptxas info[ \t]*:[ \t]*Function properties for ([^\s]+)[ \t]*\r?$"
    selected = re.split(property_header, reports[0])
    entry_names = set(sections[1::2])
    require(selected[1::2].count(entry) == 1, "missing or ambiguous CUDA function properties for selected entry")
    properties = re.split(property_header, compiler_log)
    functions = properties[1::2]
    require(functions.count(entry) == 1, "missing or ambiguous CUDA function properties for selected entry")
    frame_pattern = r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
    require(not re.search(frame_pattern, properties[0]) and not re.search(frame_pattern, selected[0]),
            "CUDA frame observation has no function properties")
    entry_report = selected[2 + 2 * selected[1::2].index(entry)]
    entry_frame_observations = re.findall(frame_pattern, entry_report)
    require(len(entry_frame_observations) == 1, "CUDA stack observations disagree")
    entry_frame, spill_stores, spill_loads = map(int, entry_frame_observations[0])
    # A shared helper may be reported under an earlier entry in this compile.
    helpers = [(function, block) for function, block in zip(functions, properties[2::2])
               if function not in entry_names]
    for function, block in helpers:
        frames = re.findall(frame_pattern, block)
        require(len(frames) == 1, "CUDA stack observations disagree")
        _, stores, loads = map(int, frames[0])
        require(stores == loads == 0, f"CUDA callee spills in {function}")
    cumulative = re.findall(r"\b(\d+) bytes cumulative stack size\b", entry_report)
    # Older ptxas logs can omit the cumulative row for a sole entry.
    require(len(cumulative) == 1 or (not cumulative and not helpers),
            "missing or ambiguous CUDA cumulative stack observation for selected entry")
    stack = int(cumulative[0]) if cumulative else entry_frame
    require(entry_frame <= stack == counts["STACK"], "CUDA stack observations disagree")
    # ptxas and the live driver describe user bytes. Keep cuobjdump's
    # conservative allocation in the manifest and in the resource budget.
    smem = re.findall(r"\b([0-9]+) bytes smem\b", entry_report)
    require(len(smem) <= 1, "ambiguous CUDA static shared memory observation")
    resources = {"registers": counts["REG"], "stackBytes": stack, "sharedBytes": counts["SHARED"],
                 "localBytes": counts["LOCAL"], "spillStoreBytes": spill_stores, "spillLoadBytes": spill_loads}
    return resources, int(smem[0]) if smem else 0


def cuda_shared_memory_consistent(architecture, ptxas_shared, cuobjdump_shared, driver_shared, reserved_shared):
    """Only Blackwell and later can report a nonzero allocation including the device reserve."""
    if not is_cuda_target(architecture) or ptxas_shared != driver_shared:
        return False
    if min(driver_shared, cuobjdump_shared, reserved_shared) < 0:
        return False
    return (cuobjdump_shared == driver_shared or
            (int(architecture[3:]) >= 100 and driver_shared > 0 and reserved_shared > 0 and
             cuobjdump_shared == driver_shared + reserved_shared))


# EM_CUDA header decoding. Provenance, by layout:
#   Legacy (e_ident[EI_ABIVERSION] == 7, ELFABIVERSION_CUDA_V1): SM = e_flags & EF_CUDA_SM (0xff); texture/address bits
#     0x100/0x200/0x400, EF_CUDA_ACCELERATORS_V1 (0x800, sm_90a), virtual SM 0xff0000 (the header also names
#     EF_CUDA_SW_FLAG_V2 = 0x1000, which is deliberately not in the accepted mask below: it is refused). Source: LLVM 19
#     /usr/include/llvm-19/llvm/BinaryFormat/ELF.h:870-911 (where the accelerator flag is named EF_CUDA_ACCELERATORS).
#     That header has no ELFABIVERSION_CUDA_* constants and no Blackwell targets. No legacy cubin is observed here.
#   New (EI_ABIVERSION == 8, ELFABIVERSION_CUDA_V2): SM = (e_flags & EF_CUDA_SM_MASK (0xff00)) >> EF_CUDA_SM_OFFSET (8);
#     EF_CUDA_SM86 = 0x56, EF_CUDA_SM120 = 0x78. Source: llvm/include/llvm/BinaryFormat/ELF.h and
#     llvm/lib/Object/ELFObjectFile.cpp (ELFObjectFileBase::getNVPTXCPUName) on LLVM main, read 2026-12-05 (no commit id).
#     LLVM main marks accelerator variants with 0x8, but real CUDA 13.0.88 cubins do not: sm_90 and sm_90a share
#     e_flags 0x06005a04, sm_120 and sm_120a share 0x06007802.
# The ABI 8 fields outside the SM byte, from 433 retained production sm_86 cubins plus real CUDA cubins built on the
# RTX 3090 host with CUDA 13.0.88 (evidence-3445-3447-r4/host3090), none of which is documented by NVIDIA or LLVM:
#   bits 0-7   0x04 for SM < 100 and 0x02 for SM >= 100, in every cubin observed (sm_86 .. sm_120a).
#   bits 16-23 (EF_CUDA_VIRTUAL_SM) are 0 in every cubin (cubins are not virtual).
#   bits 24-31 are observed as 0x06 (plain), 0x09 and 0x0a (`-lineinfo`; 0x0a is seen in 172 of the 433 retained production sm_86
#     outputs, single- and multi-kernel alike) and 0x0e (`-G`). In all 481 ABI 8 cubins examined (433 + 48 fixtures) the value
#     equals the section index of `.note.nv.cuinfo`, so it moves with the number of leading (debug) sections; NVIDIA does
#     not document this and the decoder does not rely on it. The rule is therefore a bounded tolerance, not a derived
#     meaning: bits 28-31 must be 0 and bits 24-27 non-zero (0x01-0x0f, of which only 0x06, 0x09, 0x0a and 0x0e have been
#     observed; a cubin with 16 or more leading sections would be refused, fail closed). The byte cannot change which
#     SM a cubin targets (SM byte, `.note.nv.tkinfo`, `.nv.compat`, the manifest digest and the device check do).
#     A different low byte or a non-zero virtual byte is refused as an unknown encoding.
# Any other ABI version is refused (LLVM main treats every non-7 version as the new layout; this verifier does not guess).
# The variant (sm_90 vs sm_90a, sm_120 vs sm_120a) is NOT in e_flags. It is the `-arch` token of the ptxas command in the
# `.note.nv.tkinfo` ELF note; `cuda_elf_target` requires and compares it exactly. Layout of that SHT_NOTE (all
# little endian): note header namesz = 12, descsz, type 2000, name "NVIDIA Corp\0"; desc = u32 2, u32 0, u32 offsets of the
# tool name ("ptxas"), the toolkit string, the build string and the command, then a string area those offsets index.
# nvcc commands read `-arch sm_86 -m 64`, other commands `-arch sm_86 -fmad false` (no `-m 64`), and `-lineinfo` and `-G`
# builds carry more words; exactly one `-arch` token is extracted from the command field whatever the shape. Each string
# is bounded by the next field's offset (the last by the descriptor end), and tokens split on the six ASCII whitespace
# bytes ` \t\n\r\f\v` only, exactly as the native tokenizer does.
# `.note.nv.cuinfo` (SHT_NOTE, 32 bytes, desc u16 2, u16 SM, u32 0x82) repeats the SM: for ABI 8 it must equal the header
# and the build note (cuda_elf_cuinfo_agrees), and its sh_info (with SHF_INFO_LINK) names `.nv.compat` by original section
# index (all 30 compat-bearing genuine cubins; the other 451 have neither). A reference must resolve to the selected candidate.
# The accelerated flag is also in the `.nv.compat` section: see cuda_elf_accelerated. It must agree with the note. Any
# section with that name or that type is a candidate (counted before SHT_NOBITS rows are dropped) and there must be at
# most one, with both, and never at section index 0 (SHN_UNDEF). ABI 8 requires it from
# sm_90 up; ABI 7 allows its absence but a present section must say not accelerated. The accelerator attribute (9) is
# refused in any format but 2, before a variable-length (format 4) payload is skipped.
ELFABIVERSION_CUDA_V1 = 7
ELFABIVERSION_CUDA_V2 = 8
EF_CUDA_SM = 0xFF
EF_CUDA_SM_MASK = 0xFF00
EF_CUDA_SM_OFFSET = 8
FIRST_NEW_LOW_BYTE_SM = 100
V2_LOW_BYTE_BELOW_100, V2_LOW_BYTE_FROM_100 = 0x04, 0x02
LEGACY_V1_KNOWN_FLAGS = EF_CUDA_SM | 0x700 | 0xFF0000  # SM byte, texture/64-bit bits, virtual SM; 0x800 (sm_90a) refused
SHT_NOTE = 7
SHT_CUDA_COMPAT, COMPAT_NAME, COMPAT_ACCELERATED_ATTRIBUTE, FIRST_COMPAT_SM = 0x70000086, b".nv.compat", 9, 90
TKINFO_NAME, TKINFO_VENDOR, TKINFO_TYPE, TKINFO_VERSION = b".note.nv.tkinfo", b"NVIDIA Corp\x00", 2000, 2
CUINFO_NAME, CUINFO_TYPE, CUINFO_VERSION, SHF_INFO_LINK = b".note.nv.cuinfo", 1000, 2, 0x40
ARCH_TOKEN = re.compile(r"sm_[0-9]+[a-z]?")


def is_cuda_target(architecture):
    """Plain numeric targets representable by the ELF SM byte, without a variant suffix."""
    return (isinstance(architecture, str) and re.fullmatch(r"sm_[1-9][0-9]{1,2}", architecture) is not None
            and MIN_CUDA_SM <= int(architecture[3:]) <= EF_CUDA_SM)


def cuda_elf_header_number(data):
    """The SM number named by the ELF header alone, or None for a non-CUDA header, an unknown ABI version or e_flags
    in an encoding that has not been observed."""
    require(len(data) >= 52, "truncated CUDA ELF header")
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 190:  # ELF64, little endian, EM_CUDA
        return None
    abi = data[8]
    flags = struct.unpack_from("<I", data, 48)[0]
    if abi == ELFABIVERSION_CUDA_V1:
        if flags & ~LEGACY_V1_KNOWN_FLAGS:
            return None
        number = flags & EF_CUDA_SM
        if number >= FIRST_NEW_LOW_BYTE_SM:  # Blackwell and later require ABI 8.
            return None
    elif abi == ELFABIVERSION_CUDA_V2:
        number = (flags & EF_CUDA_SM_MASK) >> EF_CUDA_SM_OFFSET
        low = V2_LOW_BYTE_FROM_100 if number >= FIRST_NEW_LOW_BYTE_SM else V2_LOW_BYTE_BELOW_100
        if flags & 0xFF != low or (flags >> 16) & 0xFF != 0 or flags >> 28 != 0 or flags >> 24 == 0:
            return None
    else:
        return None
    return number if number >= MIN_CUDA_SM else None


def cuda_elf_tkinfo_arch(data):
    """The one `-arch` token of the ptxas command in `.note.nv.tkinfo`, or None when the note is absent, is not a
    SHT_NOTE, is not exactly the documented structure above, or has no or several `-arch` tokens. Port: tkinfoArch."""
    sections = [(kind, bytes(section)) for name, kind, section in elf_sections(data, 190) if name == TKINFO_NAME]
    if len(sections) != 1 or sections[0][0] != SHT_NOTE:
        return None
    note = sections[0][1]
    if len(note) < 24:
        return None
    name_size, desc_size, kind = struct.unpack_from("<III", note, 0)
    if name_size != 12 or kind != TKINFO_TYPE or note[12:24] != TKINFO_VENDOR or desc_size < 24 \
            or len(note) != 24 + ((desc_size + 3) & ~3):
        return None
    words = struct.unpack_from("<6I", note, 24)
    area = note[48:24 + desc_size]
    tool, toolkit, build, command = words[2:]
    if words[0] != TKINFO_VERSION or words[1] != 0 or not tool < toolkit < build < command < len(area):
        return None

    # Each string is bounded by the next field's offset; the last one by the descriptor end. A terminator that lies
    # beyond its bound would let one field run into the next, so it is refused (not searched for further on).
    bounds = {tool: toolkit, toolkit: build, build: command, command: len(area)}

    def string(offset):
        end = area.find(b"\x00", offset, bounds[offset])
        return area[offset:end] if end >= 0 else None

    if string(tool) != b"ptxas" or any(string(o) is None for o in (toolkit, build)):
        return None
    text = string(command)
    try:
        # The same six ASCII whitespace bytes as the native tokenizer (not str.split(), which also splits on 0x1c-0x1f).
        tokens = [t for t in re.split(r"[ \t\n\r\f\v]+", text.decode("ascii")) if t] if text is not None else []
    except UnicodeDecodeError:
        return None
    arch = [i for i, token in enumerate(tokens) if token == "-arch"]
    if len(arch) != 1 or arch[0] + 1 >= len(tokens) or ARCH_TOKEN.fullmatch(tokens[arch[0] + 1]) is None:
        return None
    return tokens[arch[0] + 1]


def compat_candidates(data):
    """(index, name, type, payload) of every `.nv.compat` candidate: the name or the type 0x70000086, counted from the
    section headers before SHT_NOBITS rows are dropped (their payload is None). Port: compatCandidates."""
    return [(index, name, kind, payload) for index, name, kind, _, _, payload in elf_section_rows(data, 190)
            if name == COMPAT_NAME or kind == SHT_CUDA_COMPAT]


def cuda_elf_cuinfo_agrees(data, number, modern):
    """Whether `.note.nv.cuinfo` agrees with the header. ABI 8 requires exactly one SHT_NOTE of the observed structure
    (namesz 12, descsz 8, type 1000, "NVIDIA Corp", desc = u16 2, u16 SM, u32) whose SM equals `number`; ABI 7 allows its
    absence. Any compat reference (SHF_INFO_LINK, sh_info) must be the original ELF section index of the one `.nv.compat`
    candidate; without the flag sh_info must be 0; no reference is the legacy allowance for an absent compat section.
    The 481 genuine cubins (433 + 48 fixtures) all have this structure. Port: cuinfoAgrees."""
    rows = list(elf_section_rows(data, 190))
    cuinfo = [row for row in rows if row[1] == CUINFO_NAME]  # NOBITS rows included
    if len(cuinfo) > 1 or (modern and not cuinfo):
        return False
    if not cuinfo:
        return True
    _, _, kind, flags, info, payload = cuinfo[0]
    if modern:
        if kind != SHT_NOTE or len(payload) != 32:
            return False
        name_size, desc_size, note_type = struct.unpack_from("<III", payload, 0)
        version, sm = struct.unpack_from("<HH", payload, 24)
        if name_size != 12 or desc_size != 8 or note_type != CUINFO_TYPE or bytes(payload[12:24]) != TKINFO_VENDOR \
                or version != CUINFO_VERSION or sm != number:
            return False
    if not flags & SHF_INFO_LINK:
        return info == 0
    candidates = [row for row in rows if row[1] == COMPAT_NAME or row[2] == SHT_CUDA_COMPAT]
    return len(candidates) == 1 and candidates[0][0] == info  # cuda_elf_accelerated requires the name and the type


def cuda_elf_accelerated(data, number, required):
    """Whether the `.nv.compat` section marks the cubin as an architecture-accelerated variant (sm_90a, sm_120a), or
    None when that cannot be established. Observed layout (CUDA 13.0.88: every sm_90, sm_90a, sm_100, sm_120 and
    sm_120a cubin, CUDA; none of the 445 sm_86 and 6 sm_89 cubins has the section): one SHT 0x70000086
    section named `.nv.compat` of 4-byte records `fmt attr u16` (fmt 2 or 3) and `04 attr u16-size payload` records,
    containing exactly one `02 09 <u16>` record whose value is 0 (not accelerated) or 1 (accelerated); the accelerator
    attribute is refused in any other format, before a variable-length payload is skipped. Any section with the name or
    the type is a candidate: there must be at most one and it must have both. Absent: not accelerated when `required`
    is false, unknown when true. Below sm_90 a present section must say 0. Port: compatAccelerated."""
    found = compat_candidates(data)
    if not found:
        return None if required else False
    if len(found) != 1 or found[0][1] != COMPAT_NAME or found[0][2] != SHT_CUDA_COMPAT or found[0][0] == 0:
        # index 0 is SHN_UNDEF, the reserved null section: a candidate there is no section a reference can name
        return None
    body, index, values = bytes(found[0][3]), 0, []
    while index < len(body):
        if index + 4 > len(body) or body[index] not in (2, 3, 4):
            return None
        fmt, attribute, value = body[index], body[index + 1], struct.unpack_from("<H", body, index + 2)[0]
        if attribute == COMPAT_ACCELERATED_ATTRIBUTE:
            if fmt != 2:
                return None
            values.append(value)
        elif fmt == 4:  # `value` payload bytes follow the 4-byte header
            index += value
            if index + 4 > len(body):
                return None
        index += 4
    if len(values) != 1 or values[0] not in (0, 1):
        return None
    return values[0] == 1 if number >= FIRST_COMPAT_SM else (False if values[0] == 0 else None)


def cuda_elf_target(data):
    """The exact target of a cubin: the header's SM number, confirmed by the `.note.nv.tkinfo` `-arch` token, which
    also names the variant (sm_90a, sm_120a), and by the `.nv.compat` accelerated flag, which must agree with that
    token's variant. ABI 8 requires the section from sm_90 up; ABI 7 allows its absence, but a present section must
    say not accelerated (the legacy layout cannot name a variant). None when any is missing, unknown, or they disagree."""
    number = cuda_elf_header_number(data)
    token = cuda_elf_tkinfo_arch(data) if number is not None else None
    if token is None or re.fullmatch(rf"sm_{number}a?", token) is None:
        return None
    modern = data[8] == ELFABIVERSION_CUDA_V2
    if not cuda_elf_cuinfo_agrees(data, number, modern):
        return None
    if cuda_elf_accelerated(data, number, modern and number >= FIRST_COMPAT_SM) != token.endswith("a"):
        return None
    if not modern and token.endswith("a"):  # the legacy accelerator flag (0x800) is refused, so it cannot name a variant
        return None
    return token


def check_cuda_elf(data, entry, architecture):
    require(is_cuda_target(architecture), "unsupported community target")
    sections = list(elf_sections(data, 190))  # EM_CUDA
    require(cuda_elf_target(data) == architecture, "CUDA ELF target differs from the selected architecture, "
            "or its ABI version, encoding or variant is unconfirmed")
    expected = b".text." + entry.encode("ascii")
    require(sum(name == expected and bool(section) for name, _, section in sections) == 1,
            "missing selected native CUDA entry")
    require(not any(name in {b".nv_fatbin", b".nvFatBinSegment", b".nv_ptx"} for name, _, _ in sections),
            "CUDA package requires a standalone cubin")


def cuda_parameters(data, architecture, entry, count, ordinal):
    """Use the documented Driver API for exact slot extents, never infer from ELF internals."""
    check_cuda_elf(data, entry, architecture)
    driver = C.CDLL("libcuda.so.1")
    param_info = getattr(driver, "cuFuncGetParamInfo", None)
    require(param_info is not None, "CUDA driver does not export the documented parameter query")

    def call(name, *args):
        status = getattr(driver, name)(*args)
        require(status == 0, f"{name} refused CUDA inspection ({status})")

    def attribute(fn, handle, key):
        result = C.c_int()
        call(fn, C.byref(result), C.c_int(key), handle)
        return result.value

    call("cuInit", C.c_uint(0))
    device = C.c_int()
    call("cuDeviceGet", C.byref(device), C.c_int(ordinal))
    major = attribute("cuDeviceGetAttribute", device, 75)
    minor = attribute("cuDeviceGetAttribute", device, 76)
    width = attribute("cuDeviceGetAttribute", device, 10)
    reserved_shared = attribute("cuDeviceGetAttribute", device, 111)  # RESERVED_SHARED_MEMORY_PER_BLOCK
    require(f"sm_{major}{minor}" == architecture and width == 32, "unexpected CUDA inspection device")
    context, module, function = C.c_void_p(), C.c_void_p(), C.c_void_p()
    call("cuCtxCreate_v2", C.byref(context), C.c_uint(0), device)
    try:
        image = C.create_string_buffer(data)
        call("cuModuleLoadData", C.byref(module), image)
        call("cuModuleGetFunction", C.byref(function), module, C.c_char_p(entry.encode("ascii")))
        require(attribute("cuFuncGetAttribute", function, 6) == major * 10 + minor,
                "CUDA entry binary version differs from selected target")
        result = []
        for index in range(count):
            offset, size = C.c_size_t(), C.c_size_t()
            call("cuFuncGetParamInfo", function, C.c_size_t(index), C.byref(offset), C.byref(size))
            result.append({"offset": offset.value, "size": size.value})
        offset = C.c_size_t()
        status = param_info(function, C.c_size_t(count), C.byref(offset), None)
        require(status == 1, "CUDA parameter roster has an extra slot or could not be verified")
        registers = attribute("cuFuncGetAttribute", function, 4)
        shared = attribute("cuFuncGetAttribute", function, 1)
        return result, width, registers, shared, reserved_shared
    finally:
        try:
            if module.value:
                call("cuModuleUnload", module)
        finally:
            call("cuCtxDestroy_v2", context)



def cuda_offline_parameters(data, architecture, entry, count, elf_report):
    """Read CUDA 13 cuobjdump -elf output for the checked cubin without loading a driver."""
    check_cuda_elf(data, entry, architecture)
    require(type(count) is int and 0 < count <= 256, "invalid CUDA argument count")
    section = ".nv.info." + entry
    rows = list(elf_section_rows(data, 190))
    text = [i for i, name, *_ in rows if name == (".text." + entry).encode("ascii")]
    info = [(kind, link, bool(payload)) for _, name, kind, _, link, payload in rows
            if name == section.encode("ascii")]
    require(len(text) == 1 and info == [(0x70000000, text[0], True)],
            "missing or ambiguous CUDA entry metadata")

    # The section table also contains the name. Only a standalone heading starts the dump.
    headings = re.findall(r"(?m)^64-bit ELF: .*?\bsm=(\d+),", elf_report)
    require(headings == [architecture[3:]], "CUDA report target differs from selected target")
    parts = re.split(r"(?m)^(\.[^\r\n]*)\r?$", elf_report)
    matches = [body for name, body in zip(parts[1::2], parts[2::2]) if name.rstrip() == section]
    require(len(matches) == 1, "missing or ambiguous CUDA parameter report")
    body = matches[0]
    slots = {}
    extent = None
    for record in re.split(r"(?m)^[ \t]*<0x[0-9a-fA-F]+>[ \t]*\r?$", body):
        fields = " ".join(record.split())
        if "EIATTR_CBANK_PARAM_SIZE" in fields:
            match = re.fullmatch(r"Attribute: EIATTR_CBANK_PARAM_SIZE Format: EIFMT_HVAL Value: (0x[\da-fA-F]+)", fields)
            require(extent is None and match, "invalid CUDA parameter bank size")
            extent = int(match[1], 16)
        elif "EIATTR_KPARAM_INFO" in fields:
            match = re.fullmatch(
                r"Attribute: EIATTR_KPARAM_INFO Format: EIFMT_SVAL Value: Index : 0x0 "
                r"Ordinal : (0x[\da-fA-F]+) Offset : (0x[\da-fA-F]+) Size : (0x[\da-fA-F]+) "
                r"Pointee's logAlignment : 0x[\da-fA-F]+ Space : 0x[\da-fA-F]+ "
                r"cbank : 0x[\da-fA-F]+ Parameter Space : CBANK", fields)
            require(match, "malformed CUDA parameter metadata")
            ordinal, offset, size = (int(value, 16) for value in match.groups())
            require(ordinal < count and ordinal not in slots, "unexpected or duplicate CUDA parameter")
            slots[ordinal] = {"offset": offset, "size": size}
    require(len(slots) == body.count("Ordinal") == count, "CUDA parameter count differs from ABI")
    # KPARAM_INFO is commonly printed last argument first. Allow inter-slot alignment padding.
    ordered = [slots[i] for i in range(count)]
    end = 0
    for slot in ordered:
        size, offset = slot["size"], slot["offset"]
        require(size in (4, 8) and offset == (end + size - 1) // size * size,
                "invalid CUDA parameter layout")
        end = offset + size
    require(end == extent, "CUDA parameter bank size differs from slot extents")
    return ordered
