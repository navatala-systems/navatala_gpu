#pragma once
#include "sealed_cuda_memory.h"
#include "sealed_graph_plan.h"
#include <map>

namespace GpuRuntime::Sealed {
struct CudaGraphValue {
    std::uint64_t coordinate;
    CudaBinding binding;
};
class CudaGraph final : public CudaGraphWork, public std::enable_shared_from_this<CudaGraph> {
public:
    static std::shared_ptr<CudaGraph> create(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
        std::map<std::string, std::shared_ptr<CudaModule>> modules,
        const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
        std::uint64_t session, std::uint64_t epoch, bool fixedValues = false);
    // Private composition path: prepare every body before mutating any graph.
    // Bodies cannot be replayed or updated independently.
    static std::shared_ptr<CudaGraph> prepareBody(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
        std::map<std::string, std::shared_ptr<CudaModule>> modules,
        const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
        std::uint64_t session, std::uint64_t epoch);
    void materializeBody(std::uint64_t session, std::uint64_t epoch);
    ~CudaGraph();
    CudaGraph(const CudaGraph&) = delete;
    CudaGraph& operator=(const CudaGraph&) = delete;
    // A graph created with fixed-size values accepts only updates that say so, and
    // a graph created without them accepts only updates that do not.
    void update(const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
        std::uint64_t session, std::uint64_t epoch, bool fixedValues = false);
    bool fixedValues() const noexcept { return fixedValues_; }
    const std::vector<GraphResource>& resources() const noexcept { return plan_.resources(); }
    bool close(std::uint64_t session, std::uint64_t epoch) noexcept;
    std::string valuesIdentity() const;
private:
    struct State;
    CudaGraph(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
        std::map<std::string, std::shared_ptr<CudaModule>> modules, std::uint64_t session, std::uint64_t epoch,
        bool bodyOnly, bool fixedValues);
    static std::shared_ptr<CudaGraph> createImpl(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
        std::map<std::string, std::shared_ptr<CudaModule>> modules,
        const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
        std::uint64_t session, std::uint64_t epoch, bool bodyOnly, bool fixedValues);
    void materialize(class CudaCurrent& current);
    // Caller holds the owner lock across preflight and native graph updates.
    static std::shared_ptr<CudaGraph> prepareBodyLocked(std::shared_ptr<CudaOwner> owner, GraphPlan plan,
        std::map<std::string, std::shared_ptr<CudaModule>> modules,
        const std::vector<CudaGraphValue>& values, const std::vector<std::uint8_t>& fills,
        std::uint64_t session, std::uint64_t epoch);
    std::unique_ptr<State> prepare(const std::vector<CudaGraphValue>& values,
        const std::vector<std::uint8_t>& fills) const;
    void lifetime(std::uint64_t session, std::uint64_t epoch) const;
    std::shared_ptr<CudaOwner> owner_;
    const GraphPlan plan_;
    std::map<std::string, std::shared_ptr<CudaModule>> modules_;
    const std::uint64_t session_, epoch_;
    const bool bodyOnly_, fixedValues_;
    CUgraph graph_{nullptr};
    CUgraphExec executable_{nullptr};
    std::vector<CUgraphNode> nodes_;
    std::unique_ptr<State> state_;
    friend class CudaQueue;
    friend class CudaBoundedGraph;
};
}
