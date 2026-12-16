// SPDX-License-Identifier: Apache-2.0
#ifndef NAVATALA_GPU_HOST_EXECUTION_ADMISSION_HPP
#define NAVATALA_GPU_HOST_EXECUTION_ADMISSION_HPP

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace GpuRuntime::Execution {

enum class Kind : std::uint32_t { Cubin = 0, Ptx = 1, Source = 2, Nvrtc = 3, Hsaco = 4 };
// Fields from the generated KernelArgumentInfo snapshot, not inferred from
// source spelling. Snapshot v1 arguments are device-visible buffer bindings;
// value kinds require separately verified typed metadata, never reinterpret v1.
enum class ArgumentKind : std::uint32_t { Buffer, U32, U64, F64, Aggregate };
struct Argument {
    std::string name;
    std::uint64_t ordinal{0}, role{0}, access{0}, memoryKind{0};
    bool required{true};
    std::uint64_t minimumBytes{0}, maximumBytes{0}, alignment{0};
    std::string paramsLayout;
    std::uint64_t scalarCount{0}, scalarBytes{0};
    ArgumentKind kind{ArgumentKind::Buffer};
    std::string aggregateLayoutSha256{};
};
void validateArguments(const std::vector<Argument>& arguments);
// Additive admission only; ABI 15 validation never accepts the new kinds.
void validateArgumentsV16(const std::vector<Argument>& arguments);
struct Module {
    std::string id;
    Kind kind{Kind::Cubin};
    std::string sha256;
    std::string architecture;
    std::string entry;
    std::string abiSha256;
    std::vector<std::string> compileFlags;
    std::string inspectionSha256;
    std::string inspectedArtifactSha256;
    bool ptxAbsent{false};
    bool abiBound{false};
    std::vector<Argument> arguments{};
    // HSACO-only recorded inspection facts.
    bool bundleAbsent{false};
    bool singleTarget{false};
    std::uint32_t wavefrontSize{0};
};
struct Manifest {
    std::string packageId;
    std::string buildRecordSha256;
    std::string projectionSha256;
    std::string profile;
    std::vector<Module> modules;
    std::vector<std::string> boundedSegmentRecipes{};
};

// Concrete LLVM 21 ELF.h EF_AMDGPU_MACH_AMDGCN_* IDs. Share this table
// between the host package parser and the device loader's ELF decoder.
struct HipMachine { std::uint32_t id; std::string_view name; };
inline constexpr HipMachine communityHipMachines[] = {
    {0x02c, "gfx900"}, {0x02d, "gfx902"}, {0x02e, "gfx904"}, {0x02f, "gfx906"},
    {0x030, "gfx908"}, {0x031, "gfx909"}, {0x032, "gfx90c"}, {0x033, "gfx1010"},
    {0x034, "gfx1011"}, {0x035, "gfx1012"}, {0x036, "gfx1030"}, {0x037, "gfx1031"},
    {0x038, "gfx1032"}, {0x039, "gfx1033"}, {0x03d, "gfx1035"}, {0x03e, "gfx1034"},
    {0x03f, "gfx90a"}, {0x041, "gfx1100"}, {0x042, "gfx1013"}, {0x043, "gfx1150"},
    {0x044, "gfx1103"}, {0x045, "gfx1036"}, {0x046, "gfx1101"}, {0x047, "gfx1102"},
    {0x048, "gfx1200"}, {0x049, "gfx1250"}, {0x04a, "gfx1151"}, {0x04c, "gfx942"},
    {0x04e, "gfx1201"}, {0x04f, "gfx950"}, {0x055, "gfx1152"}, {0x058, "gfx1153"}
};

// Zero means unsupported.
std::uint32_t communityWaveWidth(std::string_view target) noexcept;
std::string sha256(const std::vector<std::uint8_t>& bytes);
std::string cudaCubinTarget(const std::vector<std::uint8_t>& bytes, std::string_view entry = {});

class Admission final {
public:
    using VendorLoad = std::function<void(const std::vector<std::uint8_t>&,
                                         const std::string&, const std::string&)>;
    // The trusted host supplies the verified SHA-256 of the package manifest.
    static Admission admitCommunity(const Manifest& manifest,
                                    const std::string& manifestSha256,
                                    const std::string& architecture,
                                    const std::vector<std::string>& compilerFlags);
    const std::string& architecture() const noexcept { return architecture_; }
    const std::string& identity() const noexcept { return identity_; }
    // Conservative inline/reserved/string-capacity extents, including SSO
    // overlap. Does not allocate or mutate; not a reservation or copy/peak guarantee.
    std::optional<std::uint64_t> ownedExtentBytes() const noexcept;
    const std::vector<Argument>* arguments(const std::string& moduleId) const;
    const std::string& entryPoint(const std::string& moduleId) const;
    // Admitted wavefront width of an HSACO module; throws for other kinds.
    std::uint32_t wavefrontSize(const std::string& moduleId) const;
    bool allowsBoundedSegmentRecipe(const std::string& recipe) const;

    // Copies first, hashes that snapshot, then supplies those exact bytes to the
    // backend boundary. No pathname or raw vendor handle is exposed.
    void load(const std::string& moduleId, Kind kind,
              const std::vector<std::uint8_t>& bytes,
              const VendorLoad& vendorLoad) const;

private:
    struct Image {
        std::string id;
        Kind kind;
        std::string sha256;
        std::string entry;
        std::string abiSha256;
        bool abiBound;
        std::vector<Argument> arguments;
        std::uint32_t wavefrontSize;
    };
    Admission(std::vector<Image> images, std::string architecture, std::string identity,
              std::vector<std::string> boundedRecipes)
        : images_(std::move(images)), architecture_(std::move(architecture)), identity_(std::move(identity)),
          boundedRecipes_(std::move(boundedRecipes)) {}
    std::vector<Image> images_;
    std::string architecture_;
    std::string identity_;
    std::vector<std::string> boundedRecipes_;
};

} // namespace GpuRuntime::Execution

#endif // NAVATALA_GPU_HOST_EXECUTION_ADMISSION_HPP
