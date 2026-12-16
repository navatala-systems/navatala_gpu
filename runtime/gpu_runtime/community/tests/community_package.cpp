// SPDX-License-Identifier: Apache-2.0
// Exercise the installed host entry point on a disposable directory and synthetic ELF images.
#include "CommunityTestKit.hpp"
#include <navatala_gpu/host/PackageAdmission.hpp>
#include "device/cubin.hpp"
#include "device/hsaco.hpp"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace GpuRuntime::ExecutionHost;
using TestKit::labelSha;
using Json = nlohmann::json;
using Bytes = std::vector<std::uint8_t>;
namespace fs = std::filesystem;
constexpr bool cuda = GPU_RUNTIME_HAVE_CUDA;
constexpr auto filename = cuda ? "module.cubin" : "module.co";
constexpr auto target = cuda ? "sm_80" : "gfx942:sramecc+:xnack-";
constexpr auto other = cuda ? "sm_86" : "gfx942:sramecc+:xnack+";
constexpr unsigned width = cuda ? 32 : 64;
constexpr unsigned hipFlags = 0x04c | 0xc00 | 0x200; // gfx942, sramecc+, xnack-

void check(bool ok, const std::string& message)
{
    if (!ok) throw std::runtime_error(message);
}

std::string canonical(const Json& value) { return value.dump(-1, ' ', true) + "\n"; }
std::string digest(const Bytes& data) { return sha256Hex(data.data(), data.size()); }

Json makeManifest(const Bytes& image)
{
    Json compiler = {{"compiler", cuda ? "nvcc" : "hipcc"}, {"version", "test compiler"},
        {"compilerSha256", labelSha("compiler")}};
    if (cuda) {
        compiler["inspectorVersion"] = "test inspector";
        compiler["inspectorSha256"] = labelSha("inspector");
    }
    const Json build = {{"toolchain", compiler}, {"specSha256", labelSha("spec")}};
    const Json flags = cuda
        ? Json::array({"-x", "cu", "--cubin", "-O2", "--std=c++20", "--fmad=false", "--ftz=false",
            "--prec-div=true", "--prec-sqrt=true", "-Xcompiler=-frounding-math,-ffp-contract=off,-fno-fast-math",
            "-Xptxas=-v", "-arch=sm_80"})
        : Json::array({"-x", "hip", "--genco", "-O2", "-std=c++17", "-ffp-contract=off", "-fno-fast-math",
            "-ffile-prefix-map=.=.", "-fno-unsafe-math-optimizations", "-fno-gpu-approx-transcendentals",
            "-fhip-fp32-correctly-rounded-divide-sqrt", "-fuse-cuid=none", "-mcode-object-version=6",
            "--no-gpu-bundle-output", "--offload-arch=gfx942:sramecc+:xnack-"});
    const Json args = Json::array({{{"name", "n"}, {"ordinal", 0}, {"role", 0}, {"access", 0},
        {"memoryKind", 0}, {"required", true}, {"minimumBytes", 4}, {"maximumBytes", 4}, {"alignment", 4},
        {"paramsLayout", ""}, {"scalarCount", 0}, {"scalarBytes", 0}, {"kind", "u32"}, {"offset", 0}, {"size", 4}}});
    Json param = {{"offset", 0}, {"size", 4}};
    if (!cuda) param["byPointer"] = false;
    const Json limits = cuda
        ? Json{{"stackBytes", 0}, {"sharedBytes", 0}, {"localBytes", 0}, {"registers", 24},
            {"spillStoreBytes", 0}, {"spillLoadBytes", 0}}
        : Json{{"sharedBytes", 0}, {"localBytes", 0}, {"vgpr", 8}, {"sgpr", 24},
            {"vgprSpills", 0}, {"sgprSpills", 0}, {"dynamicStack", false}};
    Json resources = limits;
    resources["laneWidth"] = width;
    if (cuda) resources["dynamicStack"] = nullptr;
    const Json inspection = {{"resources", resources}, {"parameters", Json::array({param})}};
    const Json module = {{"id", "module"}, {"entry", "copy"}, {"file", filename}, {"sha256", digest(image)},
        {"sourceSha256", labelSha("source")}, {"abiSha256", sha256Hex(canonical(args))}, {"arguments", args},
        {"inspectionSha256", sha256Hex(canonical(inspection))}, {"inspection", inspection}, {"limits", limits}};
    return {{"schema", "navatala_gpu_runtime_package_v1"}, {"programs", "sealed_programs_v1"},
        {"profile", "SEALED_EXACT"}, {"packageId", "test-package"}, {"backend", cuda ? "cuda" : "hip"},
        {"kind", cuda ? "cubin" : "hsaco"}, {"architecture", target}, {"laneWidth", width},
        {"projectionSha256", labelSha("projection")}, {"buildRecord", build},
        {"buildRecordSha256", sha256Hex(canonical(build))}, {"compileFlags", flags},
        {"modules", Json::array({module})}};
}

struct Fixture
{
    const Bytes image = cuda ? cubinImage(80, 7) : hipImage(hipFlags, false);
    const Json manifest = makeManifest(image);
    const std::string identity = sha256Hex(canonical(manifest));
    fs::path directory;

    Fixture()
    {
        auto pattern = (fs::temp_directory_path() / "community-test-XXXXXX").string();
        check(::mkdtemp(pattern.data()) != nullptr, "cannot create package directory");
        directory = pattern;
    }
    ~Fixture()
    {
        std::error_code ignored;
        fs::remove_all(directory, ignored);
    }

    void write(const char* name, const std::string& data) const
    {
        std::ofstream out(directory / name, std::ios::binary);
        out << data;
        out.close();
        check(out.good(), std::string("could not write ") + name);
    }

    void publish(const std::string& text, const Bytes& bytes) const
    {
        write("manifest.json", text);
        write("manifest.sha256", sha256Hex(text) + "\n");
        write(filename, std::string(bytes.begin(), bytes.end()));
    }

    PackageAdmission admit(const std::string& architecture = {}, const std::string& pin = {}) const
    {
        return admitPackage(directory.string(), architecture, pin);
    }
};

void refused(const PackageAdmission& result, const std::string& control)
{
    check(!result.package && !result.refusal.empty(), "missing refusal for " + control);
}

void verifyDirectory(const Fixture& f)
{
    const auto text = canonical(f.manifest);
    f.publish(text, f.image);
    const auto result = f.admit();
    check(result.package && result.refusal.empty(), result.refusal);
    const auto& p = *result.package;
    const auto& admission = p.admission;
    check(p.manifestSha256 == f.identity && p.architecture == target && p.laneWidth == width &&
        p.compilerFlags == f.manifest.at("compileFlags") && p.images.at("module") == f.image &&
        admission && admission->identity() == f.identity && admission->architecture() == target &&
        admission->entryPoint("module") == "copy" && admission->arguments("module") &&
        admission->arguments("module")->size() == 1 && p.modules.at(0).imageSha256 == digest(f.image),
        "incomplete community package admission");
    if (!cuda) check(admission->wavefrontSize("module") == width, "HIP wave width lost");
    check(f.admit(target, f.identity).package.has_value(), "valid target and manifest pin refused");
    refused(f.admit(other), "wrong expected target");
    refused(f.admit(target, labelSha("different")), "wrong manifest pin");

    auto renamed = f.manifest;
    renamed["packageId"] = "changed";
    f.write("manifest.json", canonical(renamed));
    refused(f.admit(), "manifest changed under original checksum");
    f.publish(canonical(renamed), f.image);
    check(f.admit().package.has_value(), "valid independent package refused");
    refused(f.admit(target, f.identity), "alternate valid package with original caller pin");

    f.publish(text + " ", f.image);
    refused(f.admit(), "non-canonical manifest with matching checksum");
    f.publish(text, f.image);
    f.write("manifest.sha256", f.identity + "\nextra");
    refused(f.admit(), "trailing checksum data");
    fs::remove(f.directory / "manifest.sha256");
    refused(f.admit(), "missing checksum");
    f.publish(text, f.image);
    fs::remove(f.directory / "manifest.json");
    refused(f.admit(), "missing manifest");

    auto changed = f.image;
    changed.back() ^= 1;
    f.publish(text, changed);
    refused(f.admit(), "modified module");
    check(p.images.at("module") == f.image, "changed file affected the admitted snapshot");
    fs::remove(f.directory / filename);
    refused(f.admit(), "missing image");
    f.publish(text, f.image);
    f.write("extra", "unlisted");
    refused(f.admit(), "unlisted file");
    fs::remove(f.directory / "extra");
    fs::create_directory(f.directory / "package");
    for (const auto* name : {"manifest.json", "manifest.sha256"})
        fs::copy_file(f.directory / name, f.directory / "package" / name);
    fs::create_symlink(fs::path("..") / filename, f.directory / "package" / filename);
    refused(admitPackage((f.directory / "package").string()), "symbolic link in place of module");
    fs::remove_all(f.directory / "package");
}

void verifyMetadata(const Fixture& f)
{
    // Recompute the outer checksum on every case to exercise the independent inner checks.
    auto invalid = [&](const char* control, auto mutate) {
        auto m = f.manifest;
        mutate(m);
        f.publish(canonical(m), f.image);
        refused(f.admit(), control);
    };
    invalid("wrong width", [](Json& m) { m["laneWidth"] = cuda ? 64 : 32; });
    invalid("unrecognized target", [](Json& m) { m["architecture"] = std::string(target) + "a"; });
    invalid("wrong compiler flags", [](Json& m) { m["compileFlags"][3] = "-O0"; });
    invalid("invalid projection digest", [](Json& m) { m["projectionSha256"] = "bad"; });
    invalid("changed build record", [](Json& m) { m["buildRecord"]["toolchain"]["version"] = "changed"; });
    invalid("empty roster", [](Json& m) { m["modules"] = Json::array(); });
    invalid("duplicate module", [](Json& m) { m["modules"].push_back(m["modules"][0]); });
    invalid("ABI digest", [](Json& m) { m["modules"][0]["arguments"][0]["name"] = "x"; });
    invalid("argument ordinal", [](Json& m) {
        auto& row = m["modules"][0];
        row["arguments"][0]["ordinal"] = 1;
        row["abiSha256"] = sha256Hex(canonical(row["arguments"]));
    });
    invalid("inspection digest", [](Json& m) {
        auto& row = m["modules"][0];
        row["inspection"]["resources"]["sharedBytes"] = row["limits"]["sharedBytes"] = 1;
    });

    auto invalidObservation = [&](const char* control, auto mutate) {
        invalid(control, [&](Json& m) {
            auto& row = m["modules"][0];
            mutate(row["inspection"], row["limits"]);
            row["inspectionSha256"] = sha256Hex(canonical(row["inspection"]));
        });
    };
    invalidObservation("wrong parameter offset", [](Json& i, Json&) { i["parameters"][0]["offset"] = 4; });
    invalidObservation("observed wave drift", [](Json& i, Json&) { i["resources"]["laneWidth"] = cuda ? 64 : 32; });
    invalidObservation("resource limit exceeded", [](Json& i, Json&) { i["resources"]["localBytes"] = 4; });
    invalidObservation("dynamic stack", [](Json& i, Json&) { i["resources"]["dynamicStack"] = true; });
    invalidObservation("spill even if limits raised", [](Json& i, Json& limits) {
        const auto key = cuda ? "spillLoadBytes" : "sgprSpills";
        i["resources"][key] = limits[key] = 1;
    });
    if (!cuda) {
        invalidObservation("pointer kind", [](Json& i, Json&) { i["parameters"][0]["byPointer"] = true; });
    }
    invalid("absent image entry", [](Json& m) { m["modules"][0]["entry"] = "missing"; });
}

void verifyImages(const Fixture& f)
{
    // A valid first image cannot hide a modification to a later module.
    auto pair = f.manifest;
    auto second = pair["modules"][0];
    const auto name = cuda ? "other.cubin" : "other.co";
    second["id"] = "other";
    second["file"] = name;
    pair["modules"].push_back(second);
    f.publish(canonical(pair), f.image);
    fs::copy_file(f.directory / filename, f.directory / name);
    const auto result = f.admit();
    check(result.package && result.package->images.size() == 2, "two-module roster refused: " + result.refusal);
    auto altered = f.image;
    altered.back() ^= 1;
    f.write(name, std::string(altered.begin(), altered.end()));
    refused(f.admit(), "second module digest mismatch");
    fs::remove(f.directory / name);
    refused(f.admit(), "missing second module");

    // Give each replacement the correct SHA-256 so the binary checks must reject it.
    auto swapped = [&](const char* label, const Bytes& bytes) {
        auto manifest = f.manifest;
        manifest["modules"][0]["sha256"] = digest(bytes);
        f.publish(canonical(manifest), bytes);
        refused(f.admit(), label);
    };
    swapped("wrong target", cuda ? cubinImage(86, 7) : hipImage(0x04c | 0xc00 | 0x300, false));
    if (cuda) {
        for (const auto sm : {90U, 120U}) {
            const auto arch = "sm_" + std::to_string(sm);
            auto m = f.manifest;
            m["architecture"] = arch;
            m["compileFlags"].back() = "-arch=" + arch;
            auto supply = [&](const Bytes& bytes) {
                m["modules"][0]["sha256"] = digest(bytes);
                f.publish(canonical(m), bytes);
                return f.admit(arch);
            };
            const auto standard = supply(cubinImage(sm, 8));
            check(standard.package.has_value(), standard.refusal);
            refused(supply(cubinImage(sm, 8, 0, {}, arch + "a")), "accelerated " + arch + "a");
            refused(supply(cubinImage(sm, 8, 0, {}, arch, "", 1)), "accelerated .nv.compat for " + arch);
        }
        swapped("wrong ELF flags", cubinImage(80, 7, 1));
    } else {
        swapped("ANY xnack", hipImage(0x04c | 0xc00 | 0x100, false));
        swapped("ANY sramecc", hipImage(0x04c | 0x400 | 0x200, false));
        swapped("wrong hardware wave", hipImage(hipFlags, true));
    }
}
}

int main()
{
    try {
        Fixture f;
        verifyDirectory(f);
        verifyMetadata(f);
        verifyImages(f);
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
