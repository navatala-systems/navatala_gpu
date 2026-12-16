// SPDX-License-Identifier: Apache-2.0
#include "sealed_hip_loader.h"
#include "sealed_hip_context.h"
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <stdexcept>

namespace GpuRuntime::Sealed {
namespace {
// Code-object version 6 is ELF ABI version 4; the Community package admits no other.
constexpr std::uint32_t ADMITTED_CODE_OBJECT_ABI_VERSION = 4;
void success(hipError_t result, const char* operation) {
    if (result != hipSuccess) throw std::runtime_error(operation);
}
// A failed device remains quarantined for the lifetime of the process.
struct DeviceState {
    std::shared_ptr<std::atomic<bool>> quarantine{std::make_shared<std::atomic<bool>>(false)};
    std::size_t owners{0};
};
struct ProcessState {
    std::mutex mutex;
    std::map<std::string, DeviceState> devices;
};
// Never destroyed: owners released by exit handlers must still find the
// registry, whatever the static destruction order of the embedding process.
// It lives in static storage rather than on the heap, and a device entry is
// erased when its last owner closes unless the device is quarantined, so an
// embedder that unloads the runtime after a clean run leaves no allocation.
ProcessState& processState() {
    alignas(ProcessState) static unsigned char storage[sizeof(ProcessState)];
    static ProcessState* state = new (storage) ProcessState;
    return *state;
}
bool degenerate(const hipUUID& uuid) {
    // Degenerate: all zero, or at most two nonzero leading bytes followed by zeros
    // (this consumer runtime reports the zero-padded pair 0x58 0x58).
    std::size_t nonzero = 0, lastNonzero = 0;
    for (std::size_t i = 0; i < 16; ++i) if (uuid.bytes[i] != 0) { ++nonzero; lastNonzero = i; }
    return nonzero == 0 || (nonzero <= 2 && lastNonzero < 2);
}
}

HipIdentity HipOwner::probe(int ordinal) {
    if (ordinal < 0) throw std::runtime_error("explicit HIP ordinal required");
    int count = 0;
    success(hipGetDeviceCount(&count), "HIP device query failed");
    if (ordinal >= count) throw std::runtime_error("HIP ordinal exceeds device count");
    hipDeviceProp_t properties{};
    success(hipGetDevicePropertiesR0600(&properties, ordinal), "hipGetDevicePropertiesR0600 failed");
    int driver = 0;
    success(hipDriverGetVersion(&driver), "HIP driver query failed");
    HipIdentity identity;
    identity.architecture = properties.gcnArchName;
    hipUUID uuid{};
    if (hipDeviceGetUuid(&uuid, ordinal) == hipSuccess && !degenerate(uuid)) {
        constexpr char hex[] = "0123456789abcdef";
        std::string name = "GPU-";
        for (int i = 0; i < 16; ++i) {
            if (i == 4 || i == 6 || i == 8 || i == 10) name += '-';
            const auto byte = static_cast<unsigned char>(uuid.bytes[i]);
            name += hex[byte >> 4]; name += hex[byte & 15];
        }
        identity.uuid = name;
    } else {
        char bus[32] = {};
        success(hipDeviceGetPCIBusId(bus, sizeof bus, ordinal), "HIP PCI bus identity query failed");
        if (bus[0] == 0) throw std::runtime_error("HIP device has neither a usable UUID nor a PCI identity");
        identity.uuid = std::string("pci:") + bus;
    }
    identity.driverVersion = driver;
    if (const char* override = std::getenv("HSA_OVERRIDE_GFX_VERSION")) identity.exposedOverride = override;
    return identity;
}

std::shared_ptr<HipOwner> HipOwner::create(int ordinal, const HipIdentity& expected,
                                           std::uint64_t session, std::uint64_t epoch) {
    if (session == 0 || epoch == 0) throw std::runtime_error("missing owner lifetime identity");
    const auto identity = probe(ordinal);
    if (identity.architecture != expected.architecture || identity.uuid != expected.uuid ||
        identity.driverVersion != expected.driverVersion)
        throw std::runtime_error("HIP identity differs from owner target");
    auto owner = std::shared_ptr<HipOwner>(new HipOwner(identity, session, epoch));
    owner->ordinal_ = ordinal;
    const std::array<hipDeviceAttribute_t, 8> attributes{hipDeviceAttributeMaxThreadsPerBlock,
        hipDeviceAttributeMaxBlockDimX, hipDeviceAttributeMaxBlockDimY, hipDeviceAttributeMaxBlockDimZ,
        hipDeviceAttributeMaxGridDimX, hipDeviceAttributeMaxGridDimY, hipDeviceAttributeMaxGridDimZ,
        hipDeviceAttributeMaxSharedMemoryPerBlock};
    for (std::size_t i = 0; i < owner->launchLimits_.size(); ++i) {
        success(hipDeviceGetAttribute(&owner->launchLimits_[i], attributes[i], ordinal), "HIP launch limit query failed");
        if (owner->launchLimits_[i] <= 0) throw std::runtime_error("invalid HIP launch limit");
    }
    {
        auto& state = processState();
        std::lock_guard<std::mutex> lock(state.mutex);
        auto& device = state.devices[identity.uuid];
        if (device.quarantine->load()) throw std::runtime_error("HIP device is quarantined");
        if (device.owners != 0) throw std::runtime_error("HIP context already open on this device");
        ++device.owners;
        owner->quarantined_ = device.quarantine;
        owner->registered_ = true;
    }
    // Establish the process-local primary context for this device once, with the
    // caller's selection restored; no retain or release call exists on this path.
    HipCurrent current(ordinal, *owner->quarantined_);
    current.check(hipFree(nullptr), "HIP primary context initialisation failed");
    current.close();
    return owner;
}

HipOwner::~HipOwner() {
    if (!closed_.load()) (void)close(session_, epoch_);
}

PinnedHostStaging::Checkout HipOwner::acquireStaging(std::size_t bytes, HipCurrent& current) {
    return pinnedStaging_.acquire(bytes, [&](void** pointer, std::size_t size) {
        auto result = hipHostMalloc(pointer, size, hipHostMallocDefault);
        if (result == hipErrorOutOfMemory && !*pointer && !pendingOperations_ && !quarantined()) {
            const auto trimmed = pinnedStaging_.trimIdle([&](void* address) {
                current.check(hipHostFree(address), "HIP idle staging trim failed");
            });
            if (trimmed && !quarantined()) result = hipHostMalloc(pointer, size, hipHostMallocDefault);
        }
        current.check(result, "HIP staging allocation failed");
        if (!*pointer) { quarantine(); throw std::runtime_error("HIP staging allocation returned no address"); }
    });
}

bool HipOwner::close(std::uint64_t session, std::uint64_t epoch) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    // A factory refusal never acquired a registry slot or initialised the
    // context. Its destructor must not decrement another owner's slot.
    if (!registered_) { closed_ = true; return true; }
    if (closed_.load() || quarantined() || pendingOperations_ || weak_from_this().use_count() > 1 ||
        session != session_ || epoch != epoch_) return false;
    try {
        HipCurrent current(ordinal_, *quarantined_);
        current.check(hipDeviceSynchronize(), "HIP device synchronisation at close failed");
        pinnedStaging_.drain([&](void* address) {
            current.check(hipHostFree(address), "HIP cached staging release failed");
        });
        current.close();
    } catch (...) { quarantine(); return false; }
    {
        auto& state = processState();
        std::lock_guard<std::mutex> processLock(state.mutex);
        const auto found = state.devices.find(identity_.uuid);
        if (found != state.devices.end()) {
            auto& device = found->second;
            if (device.owners) --device.owners;
            if (device.owners == 0 && !device.quarantine->load()) state.devices.erase(found);
        }
    }
    closed_ = true;
    return true;
}

HipLoader::HipLoader(Admission admission, std::shared_ptr<HipOwner> owner)
    : admission_(std::move(admission)), owner_(std::move(owner)) {
    if (!owner_ || owner_->quarantined() || admission_.architecture().empty() ||
        owner_->identity().architecture != admission_.architecture())
        throw std::runtime_error("invalid HIP loader owner");
}

std::shared_ptr<HipModule> HipLoader::load(const std::string& id, Kind kind,
    const std::vector<std::uint8_t>& bytes, std::uint64_t session, std::uint64_t epoch) {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    if (owner_->quarantined() || session != owner_->session_ || epoch != owner_->epoch_)
        throw std::runtime_error("HIP loader lifetime or quarantine refusal");
    if (kind != Kind::Hsaco) throw std::runtime_error("HIP loader admits code objects only");
    const auto wavefrontSize = admission_.wavefrontSize(id);
    std::shared_ptr<HipModule> result;
    admission_.load(id, kind, bytes, [&](const auto& image, const auto& entry, const auto& abi) {
        const auto inspection = inspectCodeObject(image);
        if (inspection.targetId != admission_.architecture() || owner_->identity().architecture != inspection.targetId)
            throw std::runtime_error("code object target differs from the Community package or device");
        if (inspection.abiVersion != ADMITTED_CODE_OBJECT_ABI_VERSION) throw std::runtime_error("code object ABI version differs from the admitted manifest");
        const auto& function = codeObjectEntry(inspection, entry);
        if (!function.descriptorPresent) throw std::runtime_error("admitted entry has no kernel descriptor");
        if ((wavefrontSize == 32) != function.wavefront32 || (wavefrontSize != 32 && wavefrontSize != 64))
            throw std::runtime_error("code object wavefront width differs from the admitted manifest");
        auto module = std::shared_ptr<HipModule>(new HipModule(owner_));
        module->abiSha256_ = abi;
        module->authority_ = admission_.identity();
        module->imageId_ = id;
        if (const auto* arguments = admission_.arguments(id)) {
            module->arguments_ = *arguments;
            module->abiBound_ = true;
        }
        HipCurrent current(owner_->ordinal_, *owner_->quarantined_);
        const auto loaded = hipModuleLoadData(&module->module_, image.data());
        hipError_t functionResult = hipSuccess;
        if (loaded == hipSuccess)
            functionResult = hipModuleGetFunction(&module->function_, module->module_, entry.c_str());
        if (loaded == hipSuccess && functionResult == hipSuccess)
            functionResult = hipFuncGetAttribute(&module->maximumThreads_, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, module->function_);
        if (loaded == hipSuccess && functionResult == hipSuccess)
            functionResult = hipFuncGetAttribute(&module->staticSharedBytes_, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, module->function_);
        if (loaded != hipSuccess || functionResult != hipSuccess) {
            if (module->module_ && hipModuleUnload(module->module_) != hipSuccess) owner_->quarantine();
            module->module_ = nullptr; module->function_ = nullptr;
        }
        try { current.close(); }
        catch (...) {
            // Unknown device state: the module is abandoned, never unloaded, and the
            // owner mutex is still held here, so its destructor must not try to close it.
            module->module_ = nullptr; module->function_ = nullptr;
            throw;
        }
        success(loaded, "HIP module load failed");
        success(functionResult, "HIP admitted entry lookup failed");
        result = std::move(module);
    });
    return result;
}

HipModule::~HipModule() {
    if (module_) (void)close(owner_->session_, owner_->epoch_);
}

bool HipModule::close(std::uint64_t session, std::uint64_t epoch) noexcept {
    try {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        if (!module_ || owner_->quarantined() || weak_from_this().use_count() > 1 ||
            session != owner_->session_ || epoch != owner_->epoch_) return false;
        HipCurrent current(owner_->ordinal_, *owner_->quarantined_);
        const bool unloaded = hipModuleUnload(module_) == hipSuccess;
        if (unloaded) { module_ = nullptr; function_ = nullptr; }
        current.close();
        if (!unloaded) owner_->quarantine();
        return unloaded;
    } catch (...) { owner_->quarantine(); return false; }
}
} // namespace GpuRuntime::Sealed
