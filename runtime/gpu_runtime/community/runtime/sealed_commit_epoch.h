// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "navatala_gpu/exec.h"
#include <algorithm>
#include <limits>
#include <vector>

namespace GpuRuntime::Sealed {

// One bank per community context. A successful cut retires the entire bank before
// the next one opens. IDs remain globally monotonic and are never recycled.
class CommitEpoch {
public:
    enum class Kind { Download, Launch, GraphLaunch, Marker };
    struct Entry {
        NavatalaGpuExecId id;
        Kind kind;
    };

    NavatalaErrorCode configure(const NavatalaGpuExecEpochProtocol& protocol) {
        if (configured_ || used_) return NAVATALA_INVALID_HANDLE;
        if (!protocol.max_commands || protocol.max_handles > protocol.max_commands ||
            protocol.max_handles > entries_.max_size()) return NAVATALA_INVALID_PARAM;
        entries_.reserve(protocol.max_handles);
        protocol_ = protocol;
        configured_ = true;
        return NAVATALA_SUCCESS;
    }

    NavatalaErrorCode admission(bool producesHandle) const noexcept {
        if (configured_ && (commands_ == protocol_.max_commands ||
             (producesHandle && entries_.size() == protocol_.max_handles)))
            return NAVATALA_OUT_OF_MEMORY;
        return NAVATALA_SUCCESS;
    }

    // Whole-action ceiling check: `commands` more commands and `handles`
    // more handle slots must all fit. Pure check; nothing is consumed or marked used.
    NavatalaErrorCode admissionFor(size_t commands, size_t handles) const noexcept {
        if (!configured_) return NAVATALA_SUCCESS;
        if (commands > protocol_.max_commands - std::min(commands_, protocol_.max_commands) ||
            handles > protocol_.max_handles - std::min(entries_.size(), protocol_.max_handles))
            return NAVATALA_OUT_OF_MEMORY;
        return NAVATALA_SUCCESS;
    }

    void record() noexcept {
        used_ = true;
        if (configured_) ++commands_;
    }

    void record(NavatalaGpuExecId id, Kind kind) noexcept {
        record();
        if (!configured_) return;
        entries_.push_back({id, kind}); // Admission reserved space before submission.
        highWater_ = std::max(highWater_, ++liveHandles_);
    }

    void releaseHandle() noexcept {
        if (configured_) --liveHandles_;
    }

    bool configured() const noexcept { return configured_; }
    const std::vector<Entry>& entries() const noexcept { return entries_; }
    NavatalaGpuExecEpochStats stats() const noexcept {
        return {epoch_, commands_, liveHandles_, highWater_, protocol_.max_handles};
    }

    NavatalaErrorCode checkCut(uint64_t expected) const noexcept {
        if (!configured_ || expected != epoch_) return NAVATALA_INVALID_HANDLE;
        if (epoch_ == std::numeric_limits<uint64_t>::max()) return NAVATALA_OVERFLOW_ERROR;
        return NAVATALA_SUCCESS;
    }

    void advance() noexcept {
        ++epoch_;
        entries_.clear();
        liveHandles_ = 0;
        commands_ = 0;
    }

private:
    bool configured_{false};
    bool used_{false};
    uint64_t epoch_{1};
    size_t commands_{0};
    size_t liveHandles_{0};
    size_t highWater_{0};
    NavatalaGpuExecEpochProtocol protocol_{};
    std::vector<Entry> entries_;
};

// Called only after the backend has observed and retired every pending use.
// Explicit release before the cut is allowed. A stale ID cannot name a newer
// handle because the shared registry never reuses IDs.
template<class Registry>
bool retireCommitEpochHandles(Registry& registry, const CommitEpoch& epoch) {
    for (const auto& entry : epoch.entries()) {
        switch (entry.kind) {
        case CommitEpoch::Kind::Download: {
            const auto found = registry.downloads.find(entry.id);
            if (found != registry.downloads.end()) {
                if (!found->second.value->release()) return false;
                registry.downloads.erase(found);
            }
            break;
        }
        case CommitEpoch::Kind::Launch:
            registry.launches.erase(entry.id);
            break;
        case CommitEpoch::Kind::Marker:
#if GPU_RUNTIME_HAVE_HIP
            if (!registry.retireMarker(entry.id)) return false;
#else
            return false; // Markers are not submitted on CUDA.
#endif
            break;
        case CommitEpoch::Kind::GraphLaunch:
            registry.graphLaunches.erase(entry.id);
            break;
        }
    }
    return true;
}

} // namespace GpuRuntime::Sealed
