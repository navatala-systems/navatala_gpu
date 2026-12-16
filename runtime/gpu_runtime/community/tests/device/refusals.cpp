// SPDX-License-Identifier: Apache-2.0
// Link the shipped C interface. No valid device, context, or driver call is needed.
#include <navatala_gpu/exec.h>

#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace
{
void refused(NavatalaErrorCode status, const char* operation)
{
    if (status != NAVATALA_INVALID_PARAM && status != NAVATALA_INVALID_HANDLE)
        throw std::runtime_error(std::string(operation) + " returned " + std::to_string(status));
}

template<class T, class Call>
void unchanged(const char* operation, Call call)
{
    T value{};
    std::array<unsigned char, sizeof(T)> before{};
    before.fill(0x5a);
    std::memcpy(&value, before.data(), before.size());
    refused(call(&value), operation);
    if (std::memcmp(&value, before.data(), before.size()) != 0)
        throw std::runtime_error(std::string(operation) + " changed output on refusal");
}
}

int main()
try {
    const NavatalaGpuExecLifetime life{0, 1, 2};
    using Id = NavatalaGpuExecId;
    unchanged<Id>("context without identity", [](auto* out) {
        return navatala_gpu_exec_context_create(0, nullptr, 1, 2, out);
    });
    unchanged<Id>("buffer", [&](auto* out) { return navatala_gpu_exec_buffer_allocate(life, 4, out); });
    unchanged<Id>("queue", [&](auto* out) { return navatala_gpu_exec_queue_create(life, out); });
    unchanged<NavatalaGpuExecCompletion>("poll", [&](auto* out) { return navatala_gpu_exec_queue_poll(life, 1, out); });
    unchanged<Id>("download", [&](auto* out) { return navatala_gpu_exec_download(life, 1, 2, 0, 4, out); });
    unchanged<uint32_t>("download read", [&](auto* out) { return navatala_gpu_exec_download_read(life, 1, out, 4); });
    refused(navatala_gpu_exec_upload(life, 1, 2, 0, nullptr, 4), "upload without data");
    refused(navatala_gpu_exec_memset(life, 1, 2, 0, 4, 0), "fill");
    refused(navatala_gpu_exec_copy(life, 1, 2, 0, 3, 0, 4), "copy");
    refused(navatala_gpu_exec_epoch_configure(life, nullptr), "configure without protocol");
    refused(navatala_gpu_exec_epoch_commit(life, 1), "commit");
    unchanged<NavatalaGpuExecEpochStats>("stats", [&](auto* out) { return navatala_gpu_exec_epoch_stats(life, out); });
    unchanged<Id>("admission without manifest", [](auto* out) {
#if GPU_RUNTIME_HAVE_CUDA
        return navatala_gpu_exec_programs_admit(0, nullptr, nullptr, out);
#else
        return navatala_gpu_exec_programs_admit_hip(0, nullptr, nullptr, nullptr, 0, nullptr, 0,
            nullptr, 0, out);
#endif
    });
    unchanged<Id>("v16 admission without manifest", [](auto* out) {
#if GPU_RUNTIME_HAVE_CUDA
        return navatala_gpu_exec_programs_admit_typed_v16(0, nullptr, nullptr, nullptr, 0, nullptr, 0, out);
#else
        return navatala_gpu_exec_programs_admit_hip_v16(0, nullptr, nullptr, nullptr, 0, nullptr, 0,
            nullptr, 0, out);
#endif
    });
    unchanged<Id>("load without image", [&](auto* out) {
        return navatala_gpu_exec_program_load(life, 1, {}, 0, nullptr, 0, out);
    });
    unchanged<Id>("launch without shape", [&](auto* out) {
        return navatala_gpu_exec_launch(life, 1, 2, nullptr, nullptr, 0, out);
    });
    unchanged<Id>("typed launch without shape", [&](auto* out) {
        return navatala_gpu_exec_launch_typed_v16(life, 1, 2, nullptr, nullptr, 0, out);
    });
    unchanged<NavatalaGpuExecLaunchReceipt>("launch receipt", [&](auto* out) {
        return navatala_gpu_exec_launch_receipt(life, 1, out);
    });
    unchanged<Id>("graph without descriptor", [&](auto* out) {
        return navatala_gpu_exec_graph_create(life, 1, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, out);
    });
    unchanged<NavatalaGpuExecGraphReceipt>("graph identity", [&](auto* out) {
        return navatala_gpu_exec_graph_identity(life, 1, 2, out);
    });
    unchanged<Id>("replay", [&](auto* out) { return navatala_gpu_exec_graph_replay(life, 1, 2, out); });
    unchanged<NavatalaGpuExecGraphReceipt>("graph receipt", [&](auto* out) {
        return navatala_gpu_exec_graph_receipt(life, 1, out);
    });
    refused(navatala_gpu_exec_context_release(life), "context release");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
