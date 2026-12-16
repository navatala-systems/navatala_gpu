#pragma once

#include <cstddef>
#include <list>
#include <map>
#include <stdexcept>

namespace GpuRuntime::Sealed {

// The owning device serializes every checkout, return and drain. A checked-out
// address is retained until its transfer or graph has ended vendor use.
class PinnedHostStaging final {
    struct Bucket;
    struct Slot;
    using Slots = std::list<Slot>;
    struct Slot {
        Bucket* bucket{nullptr};
        Slots::iterator position;
        void* address{nullptr};
    };
    struct Bucket {
        Slots live;
        Slots idle;
    };

public:
    using Checkout = Slot*;

    PinnedHostStaging() = default;
    PinnedHostStaging(const PinnedHostStaging&) = delete;
    PinnedHostStaging& operator=(const PinnedHostStaging&) = delete;

    template <class Allocate>
    Checkout acquire(std::size_t bytes, Allocate allocate) {
        if (!bytes) return nullptr;
        auto& bucket = buckets_[bytes];
        if (!bucket.idle.empty()) {
            bucket.live.splice(bucket.live.begin(), bucket.idle, bucket.idle.begin());
        } else {
            bucket.live.emplace_front();
            auto& slot = bucket.live.front();
            slot.bucket = &bucket;
            slot.position = bucket.live.begin();
            try {
                allocate(&slot.address, bytes);
            } catch (...) {
                bucket.live.pop_front();
                if (bucket.live.empty()) buckets_.erase(bytes);
                throw;
            }
        }
        ++checkedOut_;
        return &bucket.live.front();
    }

    static void* address(Checkout slot) noexcept {
        return slot ? slot->address : nullptr;
    }

    void returnCheckout(Checkout& slot) noexcept {
        if (!slot) return;
        auto& bucket = *slot->bucket;
        bucket.idle.splice(bucket.idle.begin(), bucket.live, slot->position);
        slot = nullptr;
        --checkedOut_;
    }

    bool empty() const noexcept { return buckets_.empty(); }

    template <class Free>
    bool trimIdle(Free free) {
        bool trimmed = false;
        for (auto it = buckets_.begin(); it != buckets_.end();) {
            auto& bucket = it->second;
            while (!bucket.idle.empty()) {
                free(bucket.idle.front().address);
                bucket.idle.pop_front();
                trimmed = true;
            }
            if (bucket.live.empty()) it = buckets_.erase(it);
            else ++it;
        }
        return trimmed;
    }

    template <class Free>
    void drain(Free free) {
        if (checkedOut_) throw std::logic_error("pinned staging remains checked out at owner close");
        trimIdle(free);
    }

private:
    std::map<std::size_t, Bucket> buckets_;
    std::size_t checkedOut_{0};
};

} // namespace GpuRuntime::Sealed
