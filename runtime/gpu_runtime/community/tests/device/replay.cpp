// SPDX-License-Identifier: Apache-2.0
// Real Community C entry points, synthetic manifest and image, host-side vendor calls.
#include <navatala_gpu/exec.h>
#include "driver.hpp"
#include <navatala_gpu/host/ExecutionAdmission.hpp>
#if GPU_RUNTIME_HAVE_HIP
#include "hsaco.hpp"
#include "sealed_hip_code_object.h"
#else
#include "cubin.hpp"
#endif

#include <iostream>
#include <stdexcept>
#include <string_view>

namespace
{
using Id = NavatalaGpuExecId;
using Bytes = std::vector<std::uint8_t>;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)
#define OK(expr) do { const auto code = (expr); if (code != NAVATALA_SUCCESS) \
    throw std::runtime_error(std::string(#expr) + " returned " + std::to_string(code)); } while (false)
NavatalaGpuExecText text(std::string_view s) { return {s.data(), s.size()}; }

void checkTargets()
{
    using namespace GpuRuntime::Execution;
#if GPU_RUNTIME_HAVE_HIP
    for (const auto& pair : {HipMachine{0x2f, "gfx906"}, {0x30, "gfx908"}, {0x3f, "gfx90a"},
             {0xe4c, "gfx942:sramecc+:xnack-"}, {0xb4f, "gfx950:sramecc-:xnack+"},
             {0x36, "gfx1030"}, {0x41, "gfx1100"}, {0x48, "gfx1200"}, {0x4e, "gfx1201"}}) {
        const auto width = pair.name.substr(0, 4) == "gfx9" ? 64U : 32U;
        CHECK(communityWaveWidth(pair.name) == width);
        const auto object = GpuRuntime::Sealed::inspectCodeObject(hipImage(pair.id, width == 32));
        CHECK(object.targetId == pair.name);
        CHECK(GpuRuntime::Sealed::codeObjectEntry(object, "copy").wavefront32 == (width == 32));
    }
    for (auto flags : {0x14c, 0x44c, 0x54c, 0x104c, 0x51}) {
        try { (void)GpuRuntime::Sealed::inspectCodeObject(hipImage(flags)); }
        catch (const std::runtime_error&) { continue; }
        throw std::runtime_error("invalid HSACO flags accepted");
    }
    for (auto bad : {"gfx", "gfx999", "gfx942:xnack-:sramecc+", "gfx942:sramecc+:sramecc+", "gfx942:xnack"})
        CHECK(communityWaveWidth(bad) == 0);
#else
    for (unsigned sm : {70, 75, 80, 86, 89, 90, 100, 120, 121}) {
        const auto name = "sm_" + std::to_string(sm);
        CHECK(communityWaveWidth(name) == 32U);
        CHECK(cudaCubinTarget(cubinImage(sm)) == name);
        CHECK(cudaCubinTarget(cubinImage(sm, 7)) == (sm < 100 ? name : ""));
        CHECK(cudaCubinTarget(cubinImage(sm, 8, 1)).empty());
        CHECK(cudaCubinTarget(cubinImage(sm, 8, 0x100)).empty());
        if (sm >= 90) {
            CHECK(cudaCubinTarget(cubinImage(sm, 8, 0, {}, name + "a", "", 1)).empty());
            CHECK(cudaCubinTarget(cubinImage(sm, 8, 0, {}, name, "", 1)).empty());
            CHECK(cudaCubinTarget(cubinImage(sm, 8, 0, {}, name, "", -1)).empty());
        }
    }
    CHECK(cudaCubinTarget(cubinImage(60)).empty());
    for (auto bad : {"sm_60", "sm_090", "sm_90a", "sm_120a", "sm_256"})
        CHECK(communityWaveWidth(bad) == 0);
#endif
}

Id admit(const Bytes& bytes, std::string& digest)
{
#if GPU_RUNTIME_HAVE_HIP
    constexpr auto target = "gfx1030", other = "gfx1100";
#else
    constexpr auto target = "sm_86", other = "sm_80";
#endif
    // The host checks the package directory separately. Exercise the C contract
    // with an identity that changes whenever the synthetic image changes.
    auto sha = [](const std::string& value) {
        return GpuRuntime::Execution::sha256(Bytes(value.begin(), value.end()));
    };
    const auto hash = GpuRuntime::Execution::sha256(bytes);
    const auto abi = sha("abi"), inspection = sha("inspection");
    const auto build = sha("build"), projection = sha("projection");
    digest = sha("fixture-manifest:" + hash);
    const NavatalaGpuExecText flags[]{text("-O3"), text("-ffp-contract=off")};
    NavatalaGpuExecCommunityAuthority authority{text(digest), text(target), flags, 2};
    const NavatalaGpuExecArgument args[]{
        {text("in"), 0, 0, 0, 0, 1, 4, 4, 4, {}, 0, 0}, {text("out"), 1, 1, 2, 0, 1, 4, 4, 4, {}, 0, 0}};
    NavatalaGpuExecImage image{text("module"), GPU_RUNTIME_HAVE_CUDA ? NAVATALA_GPU_EXEC_CUBIN : NAVATALA_GPU_EXEC_HSACO,
        text(hash), text(target), text("copy"), text(abi), flags, 2, text(inspection), text(hash),
        GPU_RUNTIME_HAVE_CUDA, 1, args, 2};
    const NavatalaGpuExecManifest manifest{text("test-package"), text(build), text(projection),
        text("SEALED_EXACT"), &image, 1};
    Id id = 999;
    auto attempt = [&]() {
#if GPU_RUNTIME_HAVE_HIP
        const NavatalaGpuExecHipImage facts{0, 1, 1, 32};
        return navatala_gpu_exec_programs_admit_hip(0, &manifest, &authority,
            nullptr, 0, nullptr, 0, &facts, 1, &id);
#else
        return navatala_gpu_exec_programs_admit(0, &manifest, &authority, &id);
#endif
    };
    authority.manifest_sha256 = text("invalid");
    CHECK(attempt() != NAVATALA_SUCCESS && id == 999);
    authority.manifest_sha256 = text(digest);
    authority.compile_flag_count = 1;
    CHECK(attempt() != NAVATALA_SUCCESS && id == 999);
    authority.compile_flag_count = 2;
    // A coherent package for another supported target cannot use this device.
    image.architecture = authority.architecture = text(other);
    CHECK(attempt() != NAVATALA_SUCCESS && id == 999);
    image.architecture = authority.architecture = text(target);
    OK(attempt());
    return id;
}

template<class Receipt>
void verify(const Receipt& r, Id id, const std::string& digest)
{
    CHECK(r.version == (1U | NAVATALA_GPU_EXEC_COMMUNITY_RECEIPT_BIT));
    CHECK(r.authority_sha256 == digest && r.occurrence == id);
    CHECK(r.completion == NAVATALA_GPU_EXEC_PENDING && r.finite_status == 0);
    CHECK(std::strlen(r.command_sha256) == (id ? 64 : 0));
}
}

int main()
try {
    checkTargets();
#if GPU_RUNTIME_HAVE_HIP
    const auto bytes = hipImage();
    const auto swapped = hipImage(0x41); // gfx1100 on gfx1030
    constexpr auto kind = NAVATALA_GPU_EXEC_HSACO;
#else
    const auto bytes = cubinImage(86);
    const auto swapped = cubinImage(80); // sm_80 on sm_86
    constexpr auto kind = NAVATALA_GPU_EXEC_CUBIN;
#endif
    std::string digest;
    const auto admission = admit(bytes, digest);
    NavatalaGpuExecIdentity identity{};
    NavatalaGpuExecLifetime life{0, 3, 5};
    OK(navatala_gpu_exec_device_identity(0, &identity));
    OK(navatala_gpu_exec_context_create(0, &identity, life.session, life.epoch, &life.context));
    const NavatalaGpuExecEpochProtocol protocol{5, 3};
    OK(navatala_gpu_exec_epoch_configure(life, &protocol));
    Id queue{}, program{}, input{}, output{};
    OK(navatala_gpu_exec_queue_create(life, &queue));
    auto tampered = bytes;
    tampered.back() ^= 1;
    Id changedProgram = 999;
    CHECK(navatala_gpu_exec_program_load(life, admission, text("module"), kind,
        tampered.data(), tampered.size(), &changedProgram) != NAVATALA_SUCCESS);
    CHECK(changedProgram == 999);
    // Bind the swapped bytes' own digest. Refusal must come from target inspection.
    std::string swappedDigest;
    const auto wrong = admit(swapped, swappedDigest);
    CHECK(swappedDigest != digest);
    Id wrongProgram = 999;
    CHECK(navatala_gpu_exec_program_load(life, wrong, text("module"), kind,
        swapped.data(), swapped.size(), &wrongProgram) != NAVATALA_SUCCESS);
    CHECK(wrongProgram == 999);
    OK(navatala_gpu_exec_programs_release(wrong));
    OK(navatala_gpu_exec_program_load(life, admission, text("module"), kind, bytes.data(), bytes.size(), &program));
    OK(navatala_gpu_exec_buffer_allocate(life, 4, &input));
    OK(navatala_gpu_exec_buffer_allocate(life, 4, &output));
    const std::uint32_t word = 0x12345678;
    OK(navatala_gpu_exec_upload(life, queue, input, 0, &word, 4));
    const NavatalaGpuExecLaunchShape shape{{1, 1, 1}, {32, 1, 1}, 0};
    const NavatalaGpuExecBinding bindings[]{{input, 0, 4}, {output, 0, 4}};
    Id launch{};
    OK(navatala_gpu_exec_launch(life, queue, program, &shape, bindings, 2, &launch));
    NavatalaGpuExecLaunchReceipt receipt{};
    OK(navatala_gpu_exec_launch_receipt(life, launch, &receipt));
    verify(receipt, launch, digest);
    CHECK(receipt.program == program && receipt.queue == queue && TestDriver::launches == 1);
    OK(navatala_gpu_exec_memset(life, queue, output, 0, 4, 0));

    const NavatalaGpuExecGraphResource resources[]{{1, 4}, {2, 4}};
    const NavatalaGpuExecGraphBinding ports[]{{1, 0, 4}, {2, 0, 4}};
    const NavatalaGpuExecGraphNode node{NAVATALA_GPU_EXEC_GRAPH_KERNEL, nullptr, 0, text("module"), shape, ports, 2};
    const NavatalaGpuExecGraphDescriptor descriptor{resources, 2, &node, 1};
    NavatalaGpuExecGraphValue values[]{{1, bindings[0]}, {2, bindings[1]}};
    const std::uint8_t fill = 0;
    Id graph{}, replay{}, download{};
    OK(navatala_gpu_exec_graph_create(life, admission, &descriptor, &program, 1, values, 2, &fill, 1, &graph));
    NavatalaGpuExecGraphReceipt before{}, after{};
    OK(navatala_gpu_exec_graph_identity(life, queue, graph, &before));
    verify(before, 0, digest);
    CHECK(TestDriver::replays == 0);
    OK(navatala_gpu_exec_graph_replay(life, queue, graph, &replay));
    OK(navatala_gpu_exec_graph_receipt(life, replay, &after));
    verify(after, replay, digest);
    CHECK(after.graph == graph && after.queue == queue && TestDriver::replays == 1);
    CHECK(std::strcmp(before.topology_sha256, after.topology_sha256) == 0);
    OK(navatala_gpu_exec_download(life, queue, output, 0, 4, &download));

    NavatalaGpuExecEpochStats stats{};
    OK(navatala_gpu_exec_epoch_stats(life, &stats));
    CHECK(stats.commit_epoch == 1 && stats.commands == 5 && stats.live_handles == 3);
    Id refused = 999;
    CHECK(navatala_gpu_exec_graph_replay(life, queue, graph, &refused) == NAVATALA_OUT_OF_MEMORY);
    CHECK(refused == 999 && TestDriver::replays == 1);
    CHECK(navatala_gpu_exec_epoch_commit(life, 1) == NAVATALA_TIMEOUT);
    std::uint32_t value = 42;
    CHECK(navatala_gpu_exec_download_read(life, download, &value, 4) == NAVATALA_TIMEOUT && value == 42);
    TestDriver::finished = true;
    NavatalaGpuExecCompletion status{};
    OK(navatala_gpu_exec_queue_poll(life, queue, &status));
    CHECK(status == NAVATALA_GPU_EXEC_COMPLETE);
    OK(navatala_gpu_exec_download_read(life, download, &value, 4));
    CHECK(value == word);
    OK(navatala_gpu_exec_launch_receipt(life, launch, &receipt));
    OK(navatala_gpu_exec_graph_receipt(life, replay, &after));
    CHECK(receipt.completion == NAVATALA_GPU_EXEC_COMPLETE && after.completion == NAVATALA_GPU_EXEC_COMPLETE);
    OK(navatala_gpu_exec_epoch_commit(life, 1));
    OK(navatala_gpu_exec_epoch_stats(life, &stats));
    CHECK(stats.commit_epoch == 2 && !stats.commands && !stats.live_handles);
    CHECK(navatala_gpu_exec_launch_receipt(life, launch, &receipt) == NAVATALA_INVALID_HANDLE);
    CHECK(navatala_gpu_exec_graph_receipt(life, replay, &after) == NAVATALA_INVALID_HANDLE);

    std::swap(values[0].binding, values[1].binding);
    OK(navatala_gpu_exec_graph_update(life, graph, values, 2, &fill, 1));
    Id next{};
    OK(navatala_gpu_exec_graph_replay(life, queue, graph, &next));
    OK(navatala_gpu_exec_graph_receipt(life, next, &after));
    verify(after, next, digest);
    CHECK(TestDriver::replays == 2 && next != replay && std::strcmp(before.values_sha256, after.values_sha256) != 0);
    OK(navatala_gpu_exec_queue_poll(life, queue, &status));
    OK(navatala_gpu_exec_graph_receipt_release(life, next));
    OK(navatala_gpu_exec_graph_release(life, graph));
    OK(navatala_gpu_exec_program_release(life, program));
    OK(navatala_gpu_exec_buffer_release(life, input));
    OK(navatala_gpu_exec_buffer_release(life, output));
    OK(navatala_gpu_exec_queue_release(life, queue));
    OK(navatala_gpu_exec_context_release(life));
    OK(navatala_gpu_exec_programs_release(admission));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
