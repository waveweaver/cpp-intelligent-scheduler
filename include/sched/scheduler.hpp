// Downlink scheduler interface and the conventional policies.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sched/phy.hpp"
#include "sched/traffic.hpp"

namespace sched {

// What a scheduler may see about one UE at the start of a TTI.
struct UeView {
    TrafficClass cls;
    std::span<const uint8_t> cqi;  // per-RBG CQI reported for this TTI
    double avg_bits_per_tti;       // EWMA of delivered bits (PF denominator)
    int64_t queued_bytes;
    int32_t hol_delay_tti;         // age of the head-of-line packet (0 if queue empty)
    int32_t deadline_tti;          // 0 = no deadline
};

struct SlotContext {
    int64_t tti;
    const Grid* grid;
    std::span<const UeView> ues;
};

class Scheduler {
public:
    virtual ~Scheduler() = default;
    [[nodiscard]] virtual std::string_view name() const = 0;
    // Fill owner[rbg] with a UE index or -1. owner.size() == grid->n_rbg().
    virtual void schedule(const SlotContext& ctx, std::span<int32_t> owner) = 0;
    // Bytes of scheduler state, for the memory comparison.
    [[nodiscard]] virtual std::size_t state_bytes() const { return 0; }
};

// Round robin: RBGs are handed out in turn to backlogged UEs, continuing where the previous
// TTI stopped. Channel-blind.
class RoundRobin final : public Scheduler {
public:
    [[nodiscard]] std::string_view name() const override { return "RR"; }
    void schedule(const SlotContext& ctx, std::span<int32_t> owner) override;
    [[nodiscard]] std::size_t state_bytes() const override {
        return sizeof(next_) + remaining_.capacity() * sizeof(double);
    }

private:
    std::size_t next_ = 0;
    std::vector<double> remaining_;  // reused across TTIs: no allocation in steady state
};

// Base for per-RBG greedy schedulers: each RBG goes to the eligible UE with the highest
// metric. A UE stops being eligible once this TTI's grants cover its queue, so RBGs are not
// wasted on UEs with nothing left to send.
class GreedyMetricScheduler : public Scheduler {
public:
    void schedule(const SlotContext& ctx, std::span<int32_t> owner) override;
    [[nodiscard]] std::size_t state_bytes() const override {
        return granted_bits_.capacity() * sizeof(double);
    }

protected:
    // rate_bits: bits this RBG would carry for this UE.
    virtual double metric(const UeView& ue, double rate_bits) = 0;
    // Called once per TTI before RBGs are assigned (e.g. to batch feature computation).
    virtual void begin_slot(const SlotContext&) {}

private:
    std::vector<double> granted_bits_;
};

class MaxCI final : public GreedyMetricScheduler {
public:
    [[nodiscard]] std::string_view name() const override { return "MaxCI"; }

protected:
    double metric(const UeView&, double rate_bits) override { return rate_bits; }
};

class ProportionalFair final : public GreedyMetricScheduler {
public:
    [[nodiscard]] std::string_view name() const override { return "PF"; }

protected:
    double metric(const UeView& ue, double rate_bits) override;
};

// Modified Largest Weighted Delay First: for flows with a deadline T and target violation
// probability delta, metric = (-ln(delta) / T) * HOL delay * PF metric; others use PF.
class MLWDF final : public GreedyMetricScheduler {
public:
    explicit MLWDF(double delta = 0.01) : delta_(delta) {}
    [[nodiscard]] std::string_view name() const override { return "M-LWDF"; }

protected:
    double metric(const UeView& ue, double rate_bits) override;

private:
    double delta_;
};

std::unique_ptr<Scheduler> make_scheduler(const std::string& name);

}  // namespace sched
