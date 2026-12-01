// Learned scheduling policy: an MLP scores every (UE, RBG) pair; the greedy loop picks the
// highest score, exactly like the hand-written metrics.
#pragma once

#include <array>

#include "sched/mlp.hpp"
#include "sched/scheduler.hpp"

namespace sched {

inline constexpr int kLearnedFeatures = 8;

// Features for one (UE, RBG) pair, all roughly in [0, 5]:
//   0 rate          RBG bits for this UE / 1000
//   1 avg           log1p(EWMA delivered bits per TTI / 1000)
//   2 pf            log1p(rate / avg)               - the PF metric, log-compressed
//   3 urgency       HOL delay / deadline (deadline flows) or HOL / 100 ms, capped at 5
//   4 backlog       log1p(queued bytes / 1000)
//   5..7            traffic class one-hot (eMBB, MTC, URLLC)
std::array<float, kLearnedFeatures> learned_features(const UeView& ue, double rate_bits);

class LearnedScheduler final : public GreedyMetricScheduler {
public:
    LearnedScheduler(Mlp model, bool int8) : model_(std::move(model)), int8_(int8) {}
    [[nodiscard]] std::string_view name() const override {
        return int8_ ? "Learned-int8" : "Learned-fp32";
    }
    [[nodiscard]] std::size_t state_bytes() const override {
        return GreedyMetricScheduler::state_bytes() +
               (int8_ ? model_.int8_bytes() : model_.float_bytes());
    }
    [[nodiscard]] const Mlp& model() const { return model_; }

protected:
    double metric(const UeView& ue, double rate_bits) override;

private:
    Mlp model_;
    bool int8_;
};

}  // namespace sched
