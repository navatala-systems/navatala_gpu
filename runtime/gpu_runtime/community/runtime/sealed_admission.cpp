// SPDX-License-Identifier: Apache-2.0
#include <navatala_gpu/host/ExecutionAdmission.hpp>

#include <algorithm>
#include <array>
#include <set>
#include <limits>
#include <stdexcept>
#include <openssl/evp.h>

namespace GpuRuntime::Execution {
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
bool digestText(const std::string& value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}
}

std::uint32_t communityWaveWidth(std::string_view target) noexcept {
    if (target.substr(0, 3) == "sm_") {
        target.remove_prefix(3);
        if (target.size() < 2 || target.size() > 3 || target.front() == '0') return 0;
        unsigned sm = 0;
        for (char digit : target) {
            if (digit < '0' || digit > '9') return 0;
            sm = sm * 10 + unsigned(digit - '0');
        }
        // Both cubin layouts have exactly one byte for the SM number.
        return sm >= 70 && sm <= 255 ? 32 : 0;
    }
    const auto chip = target.substr(0, target.find(':'));
    target.remove_prefix(chip.size());
    // ELF target IDs are canonical, with optional sramecc before optional xnack.
    for (std::string_view feature : {":sramecc", ":xnack"}) {
        if (target.substr(0, feature.size()) != feature) continue;
        target.remove_prefix(feature.size());
        if (target.empty() || (target.front() != '+' && target.front() != '-')) return 0;
        target.remove_prefix(1);
    }
    if (!target.empty()) return 0;
    for (const auto& machine : communityHipMachines)
        if (chip == machine.name) return chip[3] == '9' ? 64 : 32;
    return 0;
}

std::string sha256(const std::vector<std::uint8_t>& bytes) {
    std::array<unsigned char, 32> result{};
    unsigned int size = 0;
    require(EVP_Digest(bytes.data(), bytes.size(), result.data(), &size, EVP_sha256(), nullptr) == 1 &&
            size == result.size(), "SHA-256 failure");
    constexpr char hex[] = "0123456789abcdef";
    std::string text;
    for (auto byte : result) { text += hex[byte >> 4]; text += hex[byte & 15]; }
    return text;
}

namespace {
void validateArgumentsImpl(const std::vector<Argument>& arguments, bool v16) {
    std::set<std::string> names;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const auto& arg = arguments[i];
        require(!arg.name.empty() && arg.name.find('\0') == std::string::npos &&
                names.insert(arg.name).second && arg.ordinal == i, "invalid ABI argument identity");
        if (arg.kind != ArgumentKind::Buffer) {
            require(arg.kind == ArgumentKind::U32 || arg.kind == ArgumentKind::U64 ||
                    arg.kind == ArgumentKind::F64 || (v16 && arg.kind == ArgumentKind::Aggregate),
                    "unknown ABI value kind");
            const bool aggregate = arg.kind == ArgumentKind::Aggregate;
            const auto width = aggregate ? arg.minimumBytes : arg.kind == ArgumentKind::U32 ? 4U : 8U;
            require(arg.role == 0 && arg.access == 0 && arg.memoryKind == 0 && arg.required &&
                    arg.minimumBytes == width && arg.maximumBytes == width &&
                    arg.alignment == (aggregate ? 8U : width) &&
                    arg.paramsLayout.empty() && arg.scalarCount == 0 && arg.scalarBytes == 0,
                    "noncanonical ABI value argument");
            require(aggregate ? (width == 112U || width == 288U) && digestText(arg.aggregateLayoutSha256)
                              : arg.aggregateLayoutSha256.empty(), "invalid aggregate ABI layout");
            continue;
        }
        require(arg.aggregateLayoutSha256.empty(), "aggregate ABI layout on a buffer");
        require(arg.role <= 5 && arg.access <= 2 && arg.memoryKind <= 2, "unknown ABI argument metadata");
        const bool readOnly = arg.role == 0 || arg.role == 3 || arg.role == 4;
        require(readOnly ? arg.access == 0 : arg.role == 1 ? arg.access != 0 : arg.access == 1,
                "illegal ABI role/access pair");
        require(arg.maximumBytes == 0 || arg.minimumBytes <= arg.maximumBytes, "inverted ABI extent");
        require(arg.alignment != 0 && (arg.alignment & (arg.alignment - 1)) == 0, "invalid ABI alignment");
        if (arg.role == 3) require(!arg.paramsLayout.empty(), "missing ABI params layout");
        else require(arg.paramsLayout.empty(), "unexpected ABI params layout");
        if (arg.role == 4) {
            require(arg.scalarCount != 0 && arg.scalarBytes != 0 &&
                    arg.scalarCount <= std::numeric_limits<std::uint64_t>::max() / arg.scalarBytes,
                    "invalid ABI count extent");
            const auto bytes = arg.scalarCount * arg.scalarBytes;
            require(bytes <= 64 && bytes >= arg.minimumBytes &&
                    (arg.maximumBytes == 0 || bytes <= arg.maximumBytes), "inconsistent ABI count extent");
        } else require(arg.scalarCount == 0 && arg.scalarBytes == 0, "unexpected ABI scalar metadata");
    }
}
}

void validateArguments(const std::vector<Argument>& arguments) {
    validateArgumentsImpl(arguments, false);
}

void validateArgumentsV16(const std::vector<Argument>& arguments) {
    validateArgumentsImpl(arguments, true);
}

Admission Admission::admitCommunity(const Manifest& manifest,
                                    const std::string& manifestSha256,
                                    const std::string& architecture,
                                    const std::vector<std::string>& compilerFlags) {
    require(digestText(manifestSha256), "invalid community manifest digest");
    require(manifest.profile == "SEALED_EXACT" && !manifest.packageId.empty() &&
            digestText(manifest.buildRecordSha256) && digestText(manifest.projectionSha256),
            "invalid community identity");
    require(!compilerFlags.empty(), "missing community compiler policy");
    const auto width = communityWaveWidth(architecture);
    require(width != 0, "unsupported community architecture");
    require(!manifest.modules.empty(), "empty module inventory");
    require(std::is_sorted(manifest.boundedSegmentRecipes.begin(), manifest.boundedSegmentRecipes.end()) &&
            std::adjacent_find(manifest.boundedSegmentRecipes.begin(), manifest.boundedSegmentRecipes.end()) ==
                manifest.boundedSegmentRecipes.end(), "noncanonical bounded segment recipe inventory");
    for (const auto& recipe : manifest.boundedSegmentRecipes)
        require(digestText(recipe), "invalid bounded segment recipe digest");
    std::vector<Image> images;
    std::set<std::string> ids;
    for (const auto& module : manifest.modules) {
        require(!module.id.empty() && module.id.find('\0') == std::string::npos &&
                ids.insert(module.id).second, "ambiguous module identity");
        require(module.architecture == architecture, "wrong module architecture");
#if GPU_RUNTIME_HAVE_CUDA && !GPU_RUNTIME_HAVE_HIP
        require(module.kind == Kind::Cubin && architecture.rfind("sm_", 0) == 0 &&
                architecture.size() > 3, "community CUDA target expected");
#elif GPU_RUNTIME_HAVE_HIP && !GPU_RUNTIME_HAVE_CUDA
        require(module.kind == Kind::Hsaco && architecture.rfind("gfx", 0) == 0 &&
                architecture.size() > 3, "community HIP target expected");
#else
#error "Community admission requires one backend"
#endif
        require(digestText(module.sha256) && !module.entry.empty() &&
                module.entry.find('\0') == std::string::npos && digestText(module.abiSha256),
                "invalid entry or artifact identity");
        require(module.compileFlags == compilerFlags, "conflicting compiler policy");
        if (module.kind == Kind::Cubin) {
            require(module.ptxAbsent && digestText(module.inspectionSha256) &&
                    module.inspectedArtifactSha256 == module.sha256, "invalid recorded PTX inspection");
            require(!module.bundleAbsent && !module.singleTarget && module.wavefrontSize == 0,
                    "HSACO inspection fields on a CUBIN module");
        } else {
            require(module.bundleAbsent && module.singleTarget && digestText(module.inspectionSha256) &&
                    module.inspectedArtifactSha256 == module.sha256, "invalid recorded code object inspection");
            require(module.wavefrontSize == width, "invalid recorded wavefront width");
            require(!module.ptxAbsent, "PTX inspection field on an HSACO module");
        }
        require(module.abiBound || module.arguments.empty(), "unattested ABI arguments");
        if (module.abiBound) validateArgumentsV16(module.arguments);
        images.push_back({module.id, module.kind, module.sha256, module.entry, module.abiSha256,
                          module.abiBound, module.arguments, module.wavefrontSize});
    }
    return Admission(std::move(images), architecture, manifestSha256, manifest.boundedSegmentRecipes);
}

bool Admission::allowsBoundedSegmentRecipe(const std::string& recipe) const {
    return std::binary_search(boundedRecipes_.begin(), boundedRecipes_.end(), recipe);
}

const std::vector<Argument>* Admission::arguments(const std::string& moduleId) const {
    const auto image = std::find_if(images_.begin(), images_.end(),
        [&](const Image& candidate) { return candidate.id == moduleId; });
    require(image != images_.end(), "module is not admitted");
    return image->abiBound ? &image->arguments : nullptr;
}

std::uint32_t Admission::wavefrontSize(const std::string& moduleId) const {
    const auto image = std::find_if(images_.begin(), images_.end(),
        [&](const Image& candidate) { return candidate.id == moduleId; });
    require(image != images_.end(), "module is not admitted");
    require(image->kind == Kind::Hsaco, "wavefront width is defined for code objects only");
    return image->wavefrontSize;
}

const std::string& Admission::entryPoint(const std::string& moduleId) const {
    const auto image = std::find_if(images_.begin(), images_.end(),
        [&](const Image& candidate) { return candidate.id == moduleId; });
    require(image != images_.end(), "module is not admitted");
    return image->entry;
}

std::optional<std::uint64_t> Admission::ownedExtentBytes() const noexcept {
    static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t));
    std::uint64_t total = sizeof(*this);
    const auto add = [&](std::uint64_t count, std::uint64_t width) noexcept {
        if (count > (std::numeric_limits<std::uint64_t>::max() - total) / width) return false;
        total += count * width;
        return true;
    };
    const auto stringCapacity = [&](std::uint64_t capacity) noexcept {
        return capacity != std::numeric_limits<std::uint64_t>::max() && add(capacity + 1U, 1U);
    };
    if (!add(images_.capacity(), sizeof(Image)) ||
        !add(boundedRecipes_.capacity(), sizeof(std::string)) ||
        !stringCapacity(architecture_.capacity()) ||
        !stringCapacity(identity_.capacity())) return std::nullopt;
    for (const auto& image : images_) {
        if (!stringCapacity(image.id.capacity()) ||
            !stringCapacity(image.sha256.capacity()) ||
            !stringCapacity(image.entry.capacity()) ||
            !stringCapacity(image.abiSha256.capacity()) ||
            !add(image.arguments.capacity(), sizeof(Argument))) return std::nullopt;
        for (const auto& argument : image.arguments) {
            if (!stringCapacity(argument.name.capacity()) ||
                !stringCapacity(argument.paramsLayout.capacity()) ||
                !stringCapacity(argument.aggregateLayoutSha256.capacity())) return std::nullopt;
        }
    }
    for (const auto& recipe : boundedRecipes_)
        if (!stringCapacity(recipe.capacity())) return std::nullopt;
    return total;
}

// Match tools/navatala_gpu_binary_metadata.py for standard, non-accelerated CUDA targets.
// The exact target is the header's SM number confirmed by the one `-arch` token of the ptxas command in the
// `.note.nv.tkinfo` SHT_NOTE (and, for ABI 8, agreeing with the `.nv.compat` accelerated record): e_flags cannot tell
// sm_90 from sm_90a or sm_120 from sm_120a. Returns "" whenever the
// exact target cannot be established, including every malformed ELF.
namespace {
std::uint64_t le(const std::vector<std::uint8_t>& b, std::size_t at, int width) {
    std::uint64_t v = 0;
    for (int i = width - 1; i >= 0; --i) v = v << 8 | b[at + static_cast<std::size_t>(i)];
    return v;
}
struct Section { std::string name; std::uint32_t kind; std::size_t start, length; std::uint64_t index, flags, info; };
// Port of elf_section_rows / elf_sections(data, 190); false when Python would raise. `out` holds the visible sections;
// `rows` every section header in table order including SHT_NOBITS (index = the original ELF section index).
bool elfSections(const std::vector<std::uint8_t>& b, std::vector<Section>& out, std::vector<Section>& rows) {
    static const std::uint8_t magic[] = {0x7f, 'E', 'L', 'F', 2, 1, 1};
    if (b.size() < 64 || !std::equal(magic, magic + 7, b.begin()) || le(b, 18, 2) != 190) return false;
    const std::uint64_t offset = le(b, 40, 8), size = le(b, 58, 2), count = le(b, 60, 2), strings = le(b, 62, 2);
    if (size != 64 || !(0 < strings && strings < count) || offset > b.size() || count * size > b.size() - offset)
        return false;
    const auto row = [&](std::uint64_t i) { return static_cast<std::size_t>(offset + size * i); };
    const std::size_t table = row(strings);
    const std::uint64_t tableStart = le(b, table + 24, 8), tableLength = le(b, table + 32, 8);
    if (le(b, table + 4, 4) != 3 || tableStart > b.size() || tableLength > b.size() - tableStart) return false;
    for (std::uint64_t i = 0; i < count; ++i) {
        const std::size_t r = row(i);
        const std::uint64_t name = le(b, r, 4), kind = le(b, r + 4, 4), flags = le(b, r + 8, 8), start = le(b, r + 24, 8),
                            length = le(b, r + 32, 8), info = le(b, r + 44, 4);
        if (name >= tableLength) return false;
        std::size_t end = static_cast<std::size_t>(tableStart + name);
        const std::size_t limit = static_cast<std::size_t>(tableStart + tableLength);
        while (end < limit && b[end] != 0) ++end;
        if (end >= limit) return false;
        // SHT_NOBITS has no file payload and, as in elf_sections, is not a visible section (a NOBITS section that
        // shares a name with a real one therefore neither counts as a duplicate nor can carry a note). The compat and
        // cuinfo rules read `rows`, which keeps it.
        if (kind != 8 && (start > b.size() || length > b.size() - start)) return false;
        Section section{std::string(b.begin() + static_cast<std::ptrdiff_t>(tableStart + name), b.begin() + static_cast<std::ptrdiff_t>(end)),
                        static_cast<std::uint32_t>(kind), static_cast<std::size_t>(start), static_cast<std::size_t>(length), i, flags, info};
        rows.push_back(section);
        if (kind != 8) out.push_back(std::move(section));
    }
    return true;
}
bool isSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
// Port of cuda_elf_tkinfo_arch; "" when absent, malformed or ambiguous.
std::string tkinfoArch(const std::vector<std::uint8_t>& b, const std::vector<Section>& sections) {
    const Section* found = nullptr;
    int count = 0;
    for (const auto& section : sections)
        if (section.name == ".note.nv.tkinfo") { found = &section; ++count; }
    if (count != 1 || found->kind != 7 || found->length < 24) return "";
    const std::size_t at = found->start, length = found->length;
    const std::uint64_t nameSize = le(b, at, 4), descSize = le(b, at + 4, 4), type = le(b, at + 8, 4);
    static const char vendorName[] = "NVIDIA Corp";  // plus its NUL
    if (nameSize != 12 || type != 2000 || descSize < 24 || !std::equal(vendorName, vendorName + 12, b.begin() + static_cast<std::ptrdiff_t>(at + 12)) ||
        length != 24 + ((descSize + 3) & ~std::uint64_t{3}))
        return "";
    const std::uint64_t version = le(b, at + 24, 4), reserved = le(b, at + 28, 4);
    const std::uint64_t tool = le(b, at + 32, 4), toolkit = le(b, at + 36, 4), build = le(b, at + 40, 4), command = le(b, at + 44, 4);
    const std::size_t area = at + 48, areaLength = static_cast<std::size_t>(descSize) - 24;
    if (version != 2 || reserved != 0 || !(tool < toolkit && toolkit < build && build < command && command < areaLength)) return "";
    // Each string is bounded by the next field's offset (the last by the descriptor end): a terminator beyond its
    // bound would let one field run into the next, so it is refused, as in the Python reader.
    const auto string = [&](std::uint64_t offset, std::uint64_t bound, std::string& out) {
        std::size_t end = static_cast<std::size_t>(offset);
        while (end < bound && b[area + end] != 0) ++end;
        if (end >= bound) return false;
        out.assign(b.begin() + static_cast<std::ptrdiff_t>(area + offset), b.begin() + static_cast<std::ptrdiff_t>(area + end));
        return true;
    };
    std::string name, toolkitText, buildText, text;
    if (!string(tool, toolkit, name) || name != "ptxas" || !string(toolkit, build, toolkitText) ||
        !string(build, command, buildText)) return "";
    if (!string(command, areaLength, text)) text.clear();  // Python: unterminated command -> no tokens
    for (unsigned char c : text) if (c >= 0x80) return "";
    std::vector<std::string> tokens;
    for (std::size_t i = 0; i < text.size();) {
        while (i < text.size() && isSpace(text[i])) ++i;
        std::size_t j = i;
        while (j < text.size() && !isSpace(text[j])) ++j;
        if (j > i) tokens.push_back(text.substr(i, j - i));
        i = j;
    }
    std::size_t index = tokens.size(), arches = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i)
        if (tokens[i] == "-arch") { index = i; ++arches; }
    if (arches != 1 || index + 1 >= tokens.size()) return "";
    const std::string& token = tokens[index + 1];  // sm_[0-9]+[a-z]?
    std::size_t digits = 3;
    if (token.compare(0, 3, "sm_") != 0) return "";
    while (digits < token.size() && token[digits] >= '0' && token[digits] <= '9') ++digits;
    const bool suffix = digits < token.size() && token[digits] >= 'a' && token[digits] <= 'z';
    if (digits == 3 || digits + (suffix ? 1 : 0) != token.size()) return "";
    return token;
}
// The `.nv.compat` candidates (the name or the type), counted over every row including SHT_NOBITS. Port: compat_candidates.
std::vector<const Section*> compatCandidates(const std::vector<Section>& rows) {
    constexpr std::uint32_t shtCudaCompat = 0x70000086U;
    std::vector<const Section*> out;
    for (const auto& row : rows)
        if (row.name == ".nv.compat" || row.kind == shtCudaCompat) out.push_back(&row);
    return out;
}
// Port of cuda_elf_cuinfo_agrees: `.note.nv.cuinfo` repeats the SM (ABI 8) and any compat reference must resolve to the
// one candidate by its original section index.
bool cuinfoAgrees(const std::vector<std::uint8_t>& b, const std::vector<Section>& rows, std::uint32_t number, bool modern) {
    const Section* cuinfo = nullptr;
    int count = 0;
    for (const auto& row : rows)
        if (row.name == ".note.nv.cuinfo") { cuinfo = &row; ++count; }  // NOBITS rows included
    if (count > 1 || (modern && count == 0)) return false;
    if (count == 0) return true;
    if (modern) {
        static const char vendorName[] = "NVIDIA Corp";  // plus its NUL
        const std::size_t at = cuinfo->start;
        if (cuinfo->kind != 7 || cuinfo->length != 32 || le(b, at, 4) != 12 || le(b, at + 4, 4) != 8 || le(b, at + 8, 4) != 1000 ||
            !std::equal(vendorName, vendorName + 12, b.begin() + static_cast<std::ptrdiff_t>(at + 12)) || le(b, at + 24, 2) != 2 ||
            le(b, at + 26, 2) != number)
            return false;
    }
    if ((cuinfo->flags & 0x40U) == 0) return cuinfo->info == 0;  // SHF_INFO_LINK
    const auto candidates = compatCandidates(rows);
    return candidates.size() == 1 && candidates[0]->index == cuinfo->info;  // compatAccelerated requires the name and the type
}
// Port of cuda_elf_accelerated: 1 = accelerated, 0 = not, -1 = cannot be established.
int compatAccelerated(const std::vector<std::uint8_t>& b, const std::vector<Section>& rows, std::uint32_t number,
                      bool required) {
    constexpr std::uint32_t firstCompatSm = 90, shtCudaCompat = 0x70000086U;
    const auto candidates = compatCandidates(rows);  // the name or the type; the sole one needs both
    if (candidates.empty()) return required ? -1 : 0;
    const Section* found = candidates[0];
    // index 0 is SHN_UNDEF, the reserved null section: a candidate there is no section a reference can name
    if (candidates.size() != 1 || found->name != ".nv.compat" || found->kind != shtCudaCompat || found->index == 0) return -1;
    std::size_t index = 0;
    std::vector<std::uint64_t> values;
    while (index < found->length) {
        if (index + 4 > found->length) return -1;
        const std::uint8_t fmt = b[found->start + index], attribute = b[found->start + index + 1];
        if (fmt != 2 && fmt != 3 && fmt != 4) return -1;
        const std::uint64_t value = le(b, found->start + index + 2, 2);
        if (attribute == 9) {
            if (fmt != 2) return -1;  // refused before any payload is skipped
            values.push_back(value);
        } else if (fmt == 4) {  // `value` payload bytes follow the 4-byte header
            index += static_cast<std::size_t>(value);
            if (index + 4 > found->length) return -1;
        }
        index += 4;
    }
    if (values.size() != 1 || values[0] > 1) return -1;
    if (number >= firstCompatSm) return values[0] == 1 ? 1 : 0;
    return values[0] == 0 ? 0 : -1;
}
}  // namespace

std::string cudaCubinTarget(const std::vector<std::uint8_t>& bytes, std::string_view entry) {
    constexpr std::uint32_t efSm = 0xff, efSmMask = 0xff00;
    if (bytes.size() < 52 || bytes[0] != 0x7f || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F' ||
        bytes[4] != 2 || bytes[5] != 1) return "";
    if (le(bytes, 18, 2) != 190) return "";
    const std::uint32_t flags = static_cast<std::uint32_t>(le(bytes, 48, 4));
    std::uint32_t number = 0;
    if (bytes[8] == 7) {
        if (flags & ~(efSm | 0x700U | 0xff0000U)) return "";  // LEGACY_V1_KNOWN_FLAGS; refuses sm_90a and unknown bits
        number = flags & efSm;
    } else if (bytes[8] == 8) {
        number = (flags & efSmMask) >> 8;
        const std::uint32_t low = number >= 100 ? 0x02U : 0x04U;
        if ((flags & 0xffU) != low || ((flags >> 16) & 0xffU) != 0 || (flags >> 28) != 0 || (flags >> 24) == 0) return "";
    } else return "";
    if (number < 70 || (bytes[8] == 7 && number >= 100)) return "";
    std::vector<Section> sections, rows;
    if (!elfSections(bytes, sections, rows)) return "";
    // Match the package verifier even when the host runs without a driver.
    const std::string expected = ".text." + std::string(entry);
    std::size_t matches = 0;
    for (const auto& section : sections) {
        if (section.name == ".nv_fatbin" || section.name == ".nvFatBinSegment" || section.name == ".nv_ptx")
            return "";
        if (section.name == expected && section.length) ++matches;
    }
    if (!entry.empty() && matches != 1) return "";
    const std::string token = tkinfoArch(bytes, sections);
    const std::string plain = "sm_" + std::to_string(number);
    if (token != plain) return "";
    const bool modern = bytes[8] == 8;
    if (!cuinfoAgrees(bytes, rows, number, modern)) return "";
    if (compatAccelerated(bytes, rows, number, modern && number >= 90) != 0) return "";
    return token;
}

void Admission::load(const std::string& moduleId, Kind kind,
                     const std::vector<std::uint8_t>& bytes,
                     const VendorLoad& vendorLoad) const {
    const auto image = std::find_if(images_.begin(), images_.end(),
        [&](const Image& candidate) { return candidate.id == moduleId; });
    require(image != images_.end(), "module is not admitted");
    require(kind == image->kind, "artifact kind differs from admission");
    const std::vector<std::uint8_t> snapshot = bytes;
    require(sha256(snapshot) == image->sha256, "artifact bytes differ from admission");
    require(bool(vendorLoad), "missing vendor loader");
    vendorLoad(snapshot, image->entry, image->abiSha256);
}
} // namespace GpuRuntime::Execution
