#include "sealed_cuda_loader.h"
#include "sealed_cuda_context.h"
#include <stdexcept>
#include <map>

namespace GpuRuntime::Sealed {
namespace {
void success(CUresult result, const char* operation) {
    if (result != CUDA_SUCCESS) throw std::runtime_error(operation);
}
bool restore(CUcontext expected) noexcept {
    CUcontext popped = nullptr;
    return cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == expected;
}
std::shared_ptr<std::atomic<bool>> primaryQuarantine(const std::string& uuid) {
    // A failed shared primary context is never silently re-admitted by a new
    // wrapper. Only a fresh process gets a new latch; we do not reset CUDA.
    static std::mutex mutex;
    static std::map<std::string,std::shared_ptr<std::atomic<bool>>> states;
    std::lock_guard<std::mutex> lock(mutex);
    auto& state = states[uuid];
    if (!state) state = std::make_shared<std::atomic<bool>>(false);
    return state;
}
}

CudaIdentity CudaOwner::probe(int ordinal) {
    if (ordinal < 0) throw std::runtime_error("explicit CUDA ordinal required");
    success(cuInit(0), "CUDA initialization failed");
    CUdevice device;
    success(cuDeviceGet(&device, ordinal), "CUDA device query failed");
    int major = 0, minor = 0, driver = 0;
    success(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "CUDA architecture query failed");
    success(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "CUDA architecture query failed");
    success(cuDriverGetVersion(&driver), "CUDA driver query failed");
    CUuuid uuid{};
    success(cuDeviceGetUuid(&uuid, device), "CUDA UUID query failed");
    constexpr char hex[] = "0123456789abcdef";
    std::string name = "GPU-";
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) name += '-';
        const auto byte = static_cast<unsigned char>(uuid.bytes[i]);
        name += hex[byte >> 4]; name += hex[byte & 15];
    }
    return {"sm_" + std::to_string(major) + std::to_string(minor), name, driver};
}

std::shared_ptr<CudaOwner> CudaOwner::create(int ordinal, const CudaIdentity& expected,
                                          std::uint64_t session, std::uint64_t epoch) {
    return createImpl(ordinal, expected, session, epoch, false);
}

std::shared_ptr<CudaOwner> CudaOwner::createInteractive(int ordinal, const CudaIdentity& expected,
                                          std::uint64_t session, std::uint64_t epoch) {
    return createImpl(ordinal, expected, session, epoch, true);
}

std::shared_ptr<CudaOwner> CudaOwner::createImpl(int ordinal, const CudaIdentity& expected,
                                          std::uint64_t session, std::uint64_t epoch, bool interactive) {
    if (session == 0 || epoch == 0) throw std::runtime_error("missing owner lifetime identity");
    const auto identity = probe(ordinal);
    if (identity.architecture != expected.architecture || identity.uuid != expected.uuid ||
        identity.driverVersion != expected.driverVersion)
        throw std::runtime_error("CUDA identity differs from owner target");
    CUdevice device;
    success(cuDeviceGet(&device, ordinal), "CUDA device query failed");
    auto owner = std::shared_ptr<CudaOwner>(new CudaOwner(identity, session, epoch));
    owner->primary_ = interactive; owner->device_ = device; owner->ordinal_ = ordinal;
    if (interactive) {
        owner->quarantined_ = primaryQuarantine(identity.uuid);
        if (owner->quarantined()) throw std::runtime_error("CUDA primary context is quarantined");
    }
    const CUdevice_attribute attributes[] = {CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
        CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
        CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK};
    for (std::size_t i = 0; i < owner->launchLimits_.size(); ++i) {
        success(cuDeviceGetAttribute(&owner->launchLimits_[i], attributes[i], device),
                "CUDA launch limit query failed");
        if (owner->launchLimits_[i] <= 0) throw std::runtime_error("invalid CUDA launch limit");
    }
    if (interactive) {
        // Retain does not change the caller's current context or primary flags.
        const auto retained = cuDevicePrimaryCtxRetain(&owner->context_, device);
        if (retained != CUDA_SUCCESS || !owner->context_) {
            owner->quarantine();
            throw std::runtime_error("CUDA interactive context retain failed");
        }
        return owner;
    }
#if CUDA_VERSION >= 13000
    success(cuCtxCreate(&owner->context_, nullptr, 0, device), "CUDA context creation failed");
#else
    success(cuCtxCreate(&owner->context_, 0, device), "CUDA context creation failed");
#endif
    if (!restore(owner->context_)) {
        owner->quarantine();
        throw std::runtime_error("CUDA context restoration failed");
    }
    return owner;
}

CudaOwner::~CudaOwner() {
    // Children retain the owner. Abandoned pending work retains native resources.
    if (context_) (void)close(session_, epoch_);
}

PinnedHostStaging::Checkout CudaOwner::acquireStaging(std::size_t bytes, CudaCurrent& current) {
    return pinnedStaging_.acquire(bytes, [&](void** pointer, std::size_t size) {
        auto result = cuMemHostAlloc(pointer, size, 0);
        if (result == CUDA_ERROR_OUT_OF_MEMORY && !*pointer && !pendingOperations_ && !quarantined()) {
            const auto trimmed = pinnedStaging_.trimIdle([&](void* address) {
                current.check(cuMemFreeHost(address), "CUDA idle staging trim failed");
            });
            if (trimmed && !quarantined()) result = cuMemHostAlloc(pointer, size, 0);
        }
        current.check(result, "CUDA staging allocation failed");
        if (!*pointer) { quarantine(); throw std::runtime_error("CUDA staging allocation returned no address"); }
    });
}

bool CudaOwner::close(std::uint64_t session, std::uint64_t epoch) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!context_ || quarantined() || pendingOperations_ || weak_from_this().use_count() > 1 ||
        session != session_ || epoch != epoch_) return false;
    if (!pinnedStaging_.empty()) {
        try {
            CudaCurrent current(context_, *quarantined_);
            pinnedStaging_.drain([&](void* address) {
                current.check(cuMemFreeHost(address), "CUDA cached staging release failed");
            });
            current.close();
        } catch (...) { quarantine(); return false; }
    }
    const auto result = primary_ ? cuDevicePrimaryCtxRelease(device_) : cuCtxDestroy(context_);
    if (result != CUDA_SUCCESS) { quarantine(); return false; }
    context_ = nullptr;
    closed_ = true; // Closing one primary retain must not poison peer owners.
    return true;
}

CudaLoader::CudaLoader(Admission admission, std::shared_ptr<CudaOwner> owner)
    : admission_(std::move(admission)), owner_(std::move(owner)) {
    if (!owner_ || owner_->interactive() || owner_->quarantined() || admission_.architecture() != owner_->identity().architecture)
        throw std::runtime_error("invalid CUDA loader owner");
}

std::shared_ptr<CudaModule> CudaLoader::load(const std::string& id, Kind kind,
    const std::vector<std::uint8_t>& bytes, std::uint64_t session, std::uint64_t epoch) {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    if (owner_->quarantined() || session != owner_->session_ || epoch != owner_->epoch_)
        throw std::runtime_error("CUDA loader lifetime or quarantine refusal");
    // Only CUBIN reaches the Driver API: a code-object record must not skip the CUBIN-only hold and target check.
    if (kind != Kind::Cubin) throw std::runtime_error("CUDA loader accepts CUBIN modules only");
    std::shared_ptr<CudaModule> result;
    admission_.load(id, kind, bytes, [&](const auto& image, const auto& entry, const auto& abi) {
        // The Driver API accepts an sm_86 cubin on an 8.9 device, so the cubin's own target must equal the admitted
        // target before cuModuleLoadData is ever called.
        if (cudaCubinTarget(image) != admission_.architecture())
            throw std::runtime_error("CUDA cubin target differs from the admitted architecture");
        auto module = std::shared_ptr<CudaModule>(new CudaModule(owner_));
        module->abiSha256_ = abi;
        module->authority_ = admission_.identity();
        module->imageId_ = id;
        if (const auto* arguments = admission_.arguments(id)) {
            module->arguments_ = *arguments;
            module->abiBound_ = true;
        }
        success(cuCtxPushCurrent(owner_->context_), "CUDA context entry failed");
        const auto loaded = cuModuleLoadData(&module->module_, image.data());
        CUresult functionResult = CUDA_SUCCESS;
        if (loaded == CUDA_SUCCESS)
            functionResult = cuModuleGetFunction(&module->function_, module->module_, entry.c_str());
        if (loaded == CUDA_SUCCESS && functionResult == CUDA_SUCCESS)
            functionResult = cuFuncGetAttribute(&module->maximumThreads_, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                               module->function_);
        if (loaded == CUDA_SUCCESS && functionResult == CUDA_SUCCESS)
            functionResult = cuFuncGetAttribute(&module->staticSharedBytes_, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                                               module->function_);
        if (loaded != CUDA_SUCCESS || functionResult != CUDA_SUCCESS) {
            if (module->module_ && cuModuleUnload(module->module_) != CUDA_SUCCESS) owner_->quarantine();
            module->module_ = nullptr;
        }
        if (!restore(owner_->context_)) {
            owner_->quarantine();
            module->module_ = nullptr; // Unknown context state: do not attempt another unload.
            throw std::runtime_error("CUDA module context restoration failed");
        }
        success(loaded, "CUDA module load failed");
        success(functionResult, "CUDA admitted entry lookup failed");
        result = std::move(module);
    });
    return result;
}

CudaModule::~CudaModule() {
    if (module_) (void)close(owner_->session_, owner_->epoch_);
}

bool CudaModule::close(std::uint64_t session, std::uint64_t epoch) noexcept {
    try {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        if (!module_ || owner_->quarantined() || weak_from_this().use_count() > 1 ||
            session != owner_->session_ || epoch != owner_->epoch_) return false;
        if (cuCtxPushCurrent(owner_->context_) != CUDA_SUCCESS) { owner_->quarantine(); return false; }
        const bool unloaded = cuModuleUnload(module_) == CUDA_SUCCESS;
        if (unloaded) { module_ = nullptr; function_ = nullptr; }
        const bool restored = restore(owner_->context_);
        if (!unloaded || !restored) owner_->quarantine();
        return unloaded && restored;
    } catch (...) { owner_->quarantine(); return false; }
}
} // namespace GpuRuntime::Sealed
