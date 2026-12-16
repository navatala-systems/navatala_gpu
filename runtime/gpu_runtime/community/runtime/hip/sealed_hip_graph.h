// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sealed_hip_memory.h"
#include "sealed_graph_plan.h"
#include <map>

namespace GpuRuntime::Sealed {
struct HipGraphValue {
    std::uint64_t coordinate;
    HipBinding binding;
};
// One native hipGraph instantiation for kernels, fills and device copies.
// Value updates reuse its topology. Readback graphs have fixed bindings.
class HipGraph final : public HipGraphWork, public std::enable_shared_from_this<HipGraph> {
public:
    static constexpr const char* predicateArgumentName = "navatala_hip_predicate_slots";
    static std::shared_ptr<HipGraph> create(std::shared_ptr<HipOwner> owner, GraphPlan plan,
        std::map<std::string, std::shared_ptr<HipModule>> modules,
        const std::vector<HipGraphValue>& values, const std::vector<std::uint8_t>& fills,
        std::uint64_t session, std::uint64_t epoch);
    static std::shared_ptr<HipGraph> createV16(std::shared_ptr<HipOwner> owner, GraphPlan plan,
        std::map<std::string, std::shared_ptr<HipModule>> modules,
        const std::vector<HipGraphValue>& values, const std::vector<std::uint8_t>& fills,
        std::uint64_t session, std::uint64_t epoch);
    ~HipGraph();
    HipGraph(const HipGraph&) = delete;
    HipGraph& operator=(const HipGraph&) = delete;
    void update(const std::vector<HipGraphValue>& values, const std::vector<std::uint8_t>& fills,
        std::uint64_t session, std::uint64_t epoch);
    bool close(std::uint64_t session, std::uint64_t epoch) noexcept;
    bool hasReadback() const noexcept { return plan_.readback().has_value(); }
    std::string valuesIdentity() const;
private:
    struct State;
    HipGraph(std::shared_ptr<HipOwner> owner, GraphPlan plan,
        std::map<std::string, std::shared_ptr<HipModule>> modules, std::uint64_t session, std::uint64_t epoch,
        bool v16);
    static std::shared_ptr<HipGraph> createImpl(std::shared_ptr<HipOwner> owner, GraphPlan plan,
        std::map<std::string, std::shared_ptr<HipModule>> modules,
        const std::vector<HipGraphValue>& values, const std::vector<std::uint8_t>& fills,
        std::uint64_t session, std::uint64_t epoch, bool v16);
    void materialize(HipCurrent& current);
    void updateLocked(HipCurrent& current, const State& replacement);
    std::unique_ptr<State> prepare(const std::vector<HipGraphValue>& values,
        const std::vector<std::uint8_t>& fills) const;
    void lifetime(std::uint64_t session, std::uint64_t epoch) const;
    std::shared_ptr<HipOwner> owner_;
    const GraphPlan plan_;
    std::map<std::string, std::shared_ptr<HipModule>> modules_;
    const std::uint64_t session_, epoch_;
    const bool v16_;
    hipGraph_t graph_{nullptr};
    hipGraphExec_t executable_{nullptr};
    PinnedHostStaging::Checkout readbackStaging_{nullptr};
    std::vector<hipGraphNode_t> nodes_;
    std::unique_ptr<State> state_;
    friend class HipQueue;
};
}
