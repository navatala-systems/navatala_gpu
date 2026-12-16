// SPDX-License-Identifier: Apache-2.0
#include <navatala_gpu/host/PackageAdmission.hpp>
#include <navatala_gpu/host/Crypto.hpp>
#if GPU_RUNTIME_HAVE_HIP
#include "../runtime/hip/sealed_hip_code_object.h"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <initializer_list>
#include <limits>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

#if !GPU_RUNTIME_SEALED_HOST_COMMUNITY || GPU_RUNTIME_SEALED_HOST_RELEASE
#error "Community package verification requires the community host purpose"
#endif

namespace GpuRuntime::ExecutionHost
{
namespace
{
using Json = nlohmann::json;
constexpr std::size_t manifestLimit = 1U << 20;
constexpr std::size_t imageLimit = 64U << 20;
constexpr std::size_t packageLimit = 256U << 20;

#if GPU_RUNTIME_HAVE_CUDA && !GPU_RUNTIME_HAVE_HIP
constexpr bool cuda = true;
#elif GPU_RUNTIME_HAVE_HIP && !GPU_RUNTIME_HAVE_CUDA
constexpr bool cuda = false;
#else
#error "Select one community backend"
#endif
constexpr auto imageKind = cuda ? Execution::Kind::Cubin : Execution::Kind::Hsaco;

void require(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

void fields(const Json& value, std::initializer_list<const char*> names, const char* message)
{
    require(value.is_object() && value.size() == names.size() &&
        std::all_of(names.begin(), names.end(), [&](const char* key) { return value.contains(key); }), message);
}

std::string canonical(const Json& value)
{
    return value.dump(-1, ' ', true) + "\n";
}

Json readManifest(const std::string& bytes, const std::string& expected)
{
    require(bytes.size() <= manifestLimit && sha256Hex(bytes) == expected,
        "invalid package manifest SHA-256");
    auto m = Json::parse(bytes, [](int depth, Json::parse_event_t, Json&) {
        require(depth <= 16, "excessive manifest nesting");
        return true;
    });
    require(canonical(m) == bytes, "package manifest is not canonical");
    fields(m, {"schema", "programs", "profile", "packageId", "backend", "kind", "architecture", "laneWidth",
        "projectionSha256", "buildRecordSha256", "buildRecord", "compileFlags", "modules"},
        "invalid community package manifest");
    require(m.at("schema") == "navatala_gpu_runtime_package_v1" && m.at("programs") == "sealed_programs_v1" &&
        m.at("profile") == "SEALED_EXACT", "unsupported community package format");
    require(m.at("backend") == (cuda ? "cuda" : "hip") && m.at("kind") == (cuda ? "cubin" : "hsaco"),
        "package backend or image kind differs from the community build");
    const auto& width = m.at("laneWidth");
    const auto architecture = m.at("architecture").get<std::string>();
    const auto expectedWidth = Execution::communityWaveWidth(architecture);
    require(expectedWidth && (architecture.rfind("sm_", 0) == 0) == cuda, "invalid package architecture");
    require(width.is_number_unsigned() && width == expectedWidth, "invalid package lane width");
    require(m.at("modules").is_array() && !m.at("modules").empty(), "invalid package module roster");
    return m;
}

bool identifier(const std::string& id)
{
    const auto alphaNumeric = [](char c) {
        return ('A' <= c && c <= 'Z') || ('a' <= c && c <= 'z') || ('0' <= c && c <= '9');
    };
    return !id.empty() && id.size() <= 128 && alphaNumeric(id[0]) &&
        std::all_of(id.begin(), id.end(), [&](char c) { return alphaNumeric(c) || c == '_' || c == '.' || c == '-'; });
}

std::string moduleId(const Json& module)
{
    const auto id = module.at("id").get<std::string>();
    const auto& file = module.at("file");
    require(identifier(id) && (cuda ? file == id + ".cubin" : file == id + ".co" || file == id + ".hsaco"),
        "invalid module image name");
    return id;
}

struct File
{
    int fd;
    ~File() { if (fd >= 0) ::close(fd); }
};

// Consume the same held directory descriptor after reading all listed images.
void checkRoster(File& root, const Json& modules)
{
    std::set<std::string> files{"manifest.json", "manifest.sha256"};
    for (const auto& module : modules) files.insert(module.at("file").get<std::string>());
    struct Directory
    {
        DIR* stream;
        ~Directory() { if (stream) ::closedir(stream); }
    } dir{::fdopendir(root.fd)};
    require(dir.stream != nullptr, "cannot inspect package directory");
    root.fd = -1; // closedir now owns the descriptor
    for (;;) {
        errno = 0;
        const auto* entry = ::readdir(dir.stream);
        if (!entry) {
            require(errno == 0 && files.empty(), "incomplete package directory");
            return;
        }
        const std::string name = entry->d_name;
        if (name != "." && name != "..") require(files.erase(name) == 1, "unlisted package entry");
    }
}

template<class Bytes>
void readFile(int directory, const std::string& name, std::size_t limit, Bytes& bytes)
{
    File file{::openat(directory, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)};
    struct stat status{};
    require(file.fd >= 0 && ::fstat(file.fd, &status) == 0 && S_ISREG(status.st_mode) &&
        status.st_size > 0 && static_cast<std::uint64_t>(status.st_size) <= limit,
        "community package file unreadable or over the byte limit");
    bytes.resize(static_cast<std::size_t>(status.st_size));
    for (std::size_t offset = 0; offset < bytes.size();) {
        const auto count = ::read(file.fd, bytes.data() + offset, bytes.size() - offset);
        if (count < 0 && errno == EINTR) continue;
        require(count > 0, "could not read community package file");
        offset += static_cast<std::size_t>(count);
    }
}

// Match the exact build policy in navatala_gpu_package.py.
std::vector<std::string> flags(const std::string& architecture)
{
    if (cuda) return {"-x", "cu", "--cubin", "-O2", "--std=c++20", "--fmad=false", "--ftz=false",
        "--prec-div=true", "--prec-sqrt=true", "-Xcompiler=-frounding-math,-ffp-contract=off,-fno-fast-math",
        "-Xptxas=-v", "-arch=" + architecture};
    return {"-x", "hip", "--genco", "-O2", "-std=c++17", "-ffp-contract=off", "-fno-fast-math",
        "-ffile-prefix-map=.=.", "-fno-unsafe-math-optimizations", "-fno-gpu-approx-transcendentals",
        "-fhip-fp32-correctly-rounded-divide-sqrt", "-fuse-cuid=none", "-mcode-object-version=6",
        "--no-gpu-bundle-output", "--offload-arch=" + architecture};
}

void checkBuild(const Json& m)
{
    const auto& build = m.at("buildRecord");
    require(sha256Hex(canonical(build)) == m.at("buildRecordSha256"), "invalid build record SHA-256");
    if (build.contains("includes")) {
        fields(build, {"specSha256", "toolchain", "includes"}, "invalid build record");
        const auto& includes = build.at("includes");
        require(includes.is_object() && !includes.empty(), "invalid header inventory");
        std::set<std::string> ids;
        for (const auto& module : m.at("modules")) ids.insert(moduleId(module));
        for (const auto& [id, headers] : includes.items()) {
            require(ids.count(id) && headers.is_array() && !headers.empty() && headers.size() <= 32,
                "invalid module header inventory");
            std::set<std::string> names;
            for (const auto& row : headers) {
                fields(row, {"name", "sha256"}, "invalid companion header");
                auto name = row.at("name").get<std::string>();
                const auto ext = name.substr(name.find_last_of('.') + 1);
                require(identifier(name) && name.find("..") == std::string::npos && name.find('.') != std::string::npos &&
                    (ext == "h" || ext == "hpp" || ext == "cuh") &&
                    lowerHex(row.at("sha256").get<std::string>(), 64), "invalid companion header identity");
                for (auto& c : name) if ('A' <= c && c <= 'Z') c += 'a' - 'A';
                require(names.insert(name).second, "duplicate companion header name");
            }
        }
    } else fields(build, {"specSha256", "toolchain"}, "invalid build record");
    require(lowerHex(build.at("specSha256").get<std::string>(), 64), "invalid specification digest");
    const auto& tools = build.at("toolchain");
    if (cuda) {
        fields(tools, {"compiler", "compilerSha256", "version", "inspectorVersion", "inspectorSha256"}, "invalid CUDA tools");
        require(lowerHex(tools.at("inspectorSha256").get<std::string>(), 64) &&
            !tools.at("inspectorVersion").get<std::string>().empty(), "invalid CUDA inspector");
    } else fields(tools, {"compiler", "compilerSha256", "version"}, "invalid HIP tools");
    require(tools.at("compiler") == (cuda ? "nvcc" : "hipcc") &&
        lowerHex(tools.at("compilerSha256").get<std::string>(), 64) &&
        !tools.at("version").get<std::string>().empty(), "invalid package compiler");
}

void checkResources(const Json& limits, const Json& resources, std::uint32_t laneWidth)
{
    require(resources.is_object() && limits.is_object() &&
        resources.size() == 8 && limits.size() == (cuda ? 6 : 7) &&
        resources.at("laneWidth").is_number_unsigned() && resources.at("laneWidth") == laneWidth,
        "invalid inspection resources or lane width");
    if (cuda) {
        require(resources.at("dynamicStack").is_null(), "unexpected CUDA dynamic stack observation");
    } else {
        require(resources.at("dynamicStack") == false && limits.at("dynamicStack") == false,
            "HIP dynamic stack is present or unobserved");
    }
    const auto check = [&](const char* name, bool spill = false) {
        const auto& actual = resources.at(name);
        const auto& limit = limits.at(name);
        require(actual.is_number_unsigned() && limit.is_number_unsigned() && actual <= limit,
            "invalid or exceeded resource limit");
        if (spill) require(actual == 0, "module register spills");
    };
    check("sharedBytes");
    check("localBytes");
    if (cuda) {
        check("registers");
        check("stackBytes");
        check("spillStoreBytes", true);
        check("spillLoadBytes", true);
    } else {
        check("vgpr");
        check("sgpr");
        check("sgprSpills", true);
        check("vgprSpills", true);
    }
}

Execution::Argument argument(const Json& a, const Json& observed, std::uint64_t& end)
{
    fields(a, {"name", "ordinal", "role", "access", "memoryKind", "required", "minimumBytes", "maximumBytes",
        "alignment", "paramsLayout", "scalarCount", "scalarBytes", "kind", "offset", "size"}, "invalid ABI argument shape");
    const auto number = [&](const char* key) {
        require(a.at(key).is_number_unsigned(), "invalid ABI argument integer");
        return a.at(key).get<std::uint64_t>();
    };
    Execution::Argument out;
    out.name = a.at("name").get<std::string>();
    require(identifier(out.name), "invalid ABI argument name");
    out.ordinal = number("ordinal");
    out.role = number("role");
    out.access = number("access");
    out.memoryKind = number("memoryKind");
    out.required = a.at("required").get<bool>();
    out.minimumBytes = number("minimumBytes");
    out.maximumBytes = number("maximumBytes");
    out.alignment = number("alignment");
    out.paramsLayout = a.at("paramsLayout").get<std::string>();
    out.scalarCount = number("scalarCount");
    out.scalarBytes = number("scalarBytes");
    const auto& kind = a.at("kind");
    if (kind == "buffer") out.kind = Execution::ArgumentKind::Buffer;
    else if (kind == "u32") out.kind = Execution::ArgumentKind::U32;
    else if (kind == "u64") out.kind = Execution::ArgumentKind::U64;
    else if (kind == "f64") out.kind = Execution::ArgumentKind::F64;
    else throw std::runtime_error("unsupported ABI argument kind");
    const auto size = kind == "u32" ? 4U : 8U;
    const auto offset = number("offset");
    require(number("size") == size && offset % size == 0 && offset >= end &&
        offset <= std::numeric_limits<std::uint64_t>::max() - size, "invalid ABI argument extent");
    end = offset + size;
    if (cuda) fields(observed, {"offset", "size"}, "invalid CUDA parameter");
    else {
        fields(observed, {"offset", "size", "byPointer"}, "invalid HIP parameter");
        require(observed.at("byPointer") == (kind == "buffer"), "observed pointer kind differs from ABI");
    }
    require(observed.at("offset").is_number_unsigned() && observed.at("size").is_number_unsigned() &&
        observed.at("offset") == offset && observed.at("size") == size, "observed parameter differs from ABI");
    return out;
}

void appendModule(AdmittedPackage& package, int directory, const Json& row, std::size_t& remaining)
{
    fields(row, {"id", "entry", "file", "sha256", "sourceSha256", "abiSha256", "inspectionSha256",
        "arguments", "limits", "inspection"}, "invalid community module");
    Execution::Module module;
    module.id = moduleId(row);
    module.kind = imageKind;
    module.architecture = package.architecture;
    module.compileFlags = package.compilerFlags;
    module.entry = row.at("entry").get<std::string>();
    require(!module.entry.empty() && !(module.entry[0] >= '0' && module.entry[0] <= '9') &&
        module.entry.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789")
            == std::string::npos, "invalid module entry");
    module.sha256 = row.at("sha256").get<std::string>();
    module.abiSha256 = row.at("abiSha256").get<std::string>();
    module.inspectionSha256 = row.at("inspectionSha256").get<std::string>();
    const auto source = row.at("sourceSha256").get<std::string>();
    require(lowerHex(source, 64), "invalid module source digest");
    auto [it, inserted] = package.images.try_emplace(module.id);
    require(inserted, "duplicate package image");
    auto& image = it->second;
    readFile(directory, row.at("file").get<std::string>(), std::min(imageLimit, remaining), image);
    require(sha256Hex(image.data(), image.size()) == module.sha256, "module image SHA-256 mismatch");
    remaining -= image.size();
#if GPU_RUNTIME_HAVE_CUDA
    require(Execution::cudaCubinTarget(image, module.entry) == module.architecture, "cubin target or entry mismatch");
#else
    const auto object = Sealed::inspectCodeObject(image);
    const auto& entry = Sealed::codeObjectEntry(object, module.entry);
    require(object.abiVersion == 4 && object.targetId == module.architecture && entry.descriptorPresent &&
        entry.wavefront32 == (package.laneWidth == 32), "code object target, descriptor or wave mismatch");
#endif

    const auto& inspection = row.at("inspection");
    fields(inspection, {"resources", "parameters"}, "invalid module inspection");
    const auto& params = inspection.at("parameters");
    const auto& args = row.at("arguments");
    require(sha256Hex(canonical(inspection)) == module.inspectionSha256 && args.is_array() &&
        sha256Hex(canonical(args)) == module.abiSha256, "module inspection or ABI digest differs");
    checkResources(row.at("limits"), inspection.at("resources"), package.laneWidth);
    require(params.is_array() && !args.empty() && args.size() <= 256 && args.size() == params.size(),
        "invalid argument roster");
    std::uint64_t end = 0;
    for (std::size_t i = 0; i < args.size(); ++i)
        module.arguments.push_back(argument(args.at(i), params.at(i), end));
    module.abiBound = true;
    module.inspectedArtifactSha256 = module.sha256;
    module.ptxAbsent = cuda;
    module.bundleAbsent = module.singleTarget = !cuda;
    module.wavefrontSize = cuda ? 0U : package.laneWidth;
    package.modules.push_back({module.id, module.entry, source, module.sha256, module.abiSha256});
    package.typed.modules.push_back(std::move(module));
}
}

PackageAdmission admitPackage(const std::string& directory,
    const std::string& expectedArchitecture, const std::string& expectedManifestSha256) noexcept
{
    try {
        require(!directory.empty() && directory.find('\0') == std::string::npos, "invalid package directory");
        File root{::open(directory.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_DIRECTORY)};
        require(root.fd >= 0, "cannot open package directory");
        std::string expected, manifest;
        readFile(root.fd, "manifest.sha256", 65, expected);
        require(expected.size() == 65 && expected.back() == '\n', "invalid manifest checksum");
        expected.pop_back();
        require(expectedManifestSha256.empty() || expectedManifestSha256 == expected, "unexpected manifest SHA-256");
        readFile(root.fd, "manifest.json", manifestLimit, manifest);
        const auto m = readManifest(manifest, expected);
        checkBuild(m);

        AdmittedPackage package;
        package.kind = imageKind;
        package.manifestSha256 = expected;
        package.architecture = m.at("architecture").get<std::string>();
        require(expectedArchitecture.empty() || expectedArchitecture == package.architecture,
            "unexpected package architecture");
        package.laneWidth = m.at("laneWidth").get<std::uint32_t>();
        package.compilerFlags = flags(package.architecture);
        require(m.at("compileFlags") == Json(package.compilerFlags), "invalid community compiler flags");
        auto& typed = package.typed;
        typed.packageId = m.at("packageId").get<std::string>();
        require(identifier(typed.packageId), "invalid community package id");
        typed.buildRecordSha256 = m.at("buildRecordSha256").get<std::string>();
        typed.projectionSha256 = m.at("projectionSha256").get<std::string>();
        typed.profile = m.at("profile").get<std::string>();
        auto remaining = packageLimit;
        for (const auto& row : m.at("modules")) appendModule(package, root.fd, row, remaining);
        checkRoster(root, m.at("modules"));
        package.admission = std::make_unique<const Execution::Admission>(Execution::Admission::admitCommunity(
            typed, package.manifestSha256, package.architecture, package.compilerFlags));
        return {std::move(package), {}};
    } catch (const std::exception& e) { return {std::nullopt, e.what()}; }
    catch (...) { return {std::nullopt, "community package admission failed"}; }
}
}
