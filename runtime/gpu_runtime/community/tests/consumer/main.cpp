// SPDX-License-Identifier: Apache-2.0
#include <navatala_gpu/host/Crypto.hpp>
#include <navatala_gpu/host/ExecutionAdmission.hpp>
#include <navatala_gpu/host/PackageAdmission.hpp>
#include <navatala_gpu/exec.h>
#include <iostream>
#include <string>

static_assert(NAVATALA_GPU_EXEC_ABI_VERSION == 15);
static_assert(NAVATALA_GPU_COMMUNITY == 1 && NAVATALA_GPU_VERSION_MINOR == 4);
static_assert((1U | NAVATALA_GPU_EXEC_COMMUNITY_RECEIPT_BIT) == 0x40000001U);
extern "C" int probe(void);

int main(int argc, char** argv)
{
    using namespace GpuRuntime::ExecutionHost;
    if (argc == 1) {
        const std::string bytes = "package";
        if (sha256Hex(bytes) != GpuRuntime::Execution::sha256({bytes.begin(), bytes.end()})) return 1;
        const auto invalid = admitPackage("");
        if (invalid.package || invalid.refusal.empty()) return 1;
        return probe();
    }
    std::string directory, target, digest;
    for (int i = 1; i < argc; i += 2) {
        const std::string option = argv[i];
        auto* arg = option == "--package" ? &directory : option == "--architecture" ? &target :
                    option == "--manifest-sha256" ? &digest : nullptr;
        if (!arg || !arg->empty() || i + 1 == argc || !argv[i + 1][0]) return 2;
        *arg = argv[i + 1];
    }
    if (directory.empty()) return 2;
    const auto result = admitPackage(directory, target, digest);
    if (!result.package) {
        std::cerr << result.refusal << '\n';
        return 1;
    }
    const auto& package = *result.package;
    std::cout << "mode=community uncertified manifest_sha256=" << package.manifestSha256
              << " architecture=" << package.architecture << " lane_width=" << package.laneWidth
              << " images=" << package.images.size() << '\n';
    return 0;
}
