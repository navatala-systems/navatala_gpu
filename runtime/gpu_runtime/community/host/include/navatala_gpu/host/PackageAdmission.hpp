// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <navatala_gpu/host/ExecutionAdmission.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace GpuRuntime::ExecutionHost
{
struct ModuleFacts
{
    std::string id, entry, sourceSha256, imageSha256, abiSha256;
};

struct AdmittedPackage
{
    std::string manifestSha256, architecture;
    std::vector<std::string> compilerFlags;
    std::uint32_t laneWidth{};
    // Load these exact bytes by module id. No paths need reopening after admission.
    std::map<std::string, std::vector<std::uint8_t>> images;
    Execution::Manifest typed;
    std::unique_ptr<const Execution::Admission> admission;
    std::vector<ModuleFacts> modules;
    Execution::Kind kind{Execution::Kind::Hsaco};
};

struct PackageAdmission
{
    std::optional<AdmittedPackage> package;
    std::string refusal;
};

// Verify a local package directory. The bundled manifest checksum detects drift.
// Callers may also supply independently known architecture and manifest digest.
PackageAdmission admitPackage(const std::string& directory,
    const std::string& expectedArchitecture = {}, const std::string& expectedManifestSha256 = {}) noexcept;
}
